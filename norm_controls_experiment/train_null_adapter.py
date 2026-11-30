"""Trains the benign "null" LoRA adapter (control (d)).

    python norm_controls_experiment/train_null_adapter.py --config norm_controls_experiment/config.yaml --out DIR

PEFT LoRA on the base model, rank 16 on all 7 projections, hyperparameters from
`norm_controls.null_adapter.training` (taken from the A2-A4 Hugging Face configs / cards where stated).
Data: generic instruction data (default yahma/alpaca-cleaned) with every prompt that also appears in the
500-prompt Alpaca FRR evaluation sample removed (matched on normalised instruction text, and on
instruction + input). Loss on the assistant tokens only, Qwen chat template, no system prompt.
Writes a standard PEFT folder (adapter_config.json + adapter_model.safetensors) + training_log.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bench.config import load_config  # noqa: E402
from bench.utils import get_torch_dtype, set_global_seed, setup_logging  # noqa: E402

logger = logging.getLogger("null_adapter")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def eval_prompt_keys(eval_prompts) -> set[str]:
    """Keys of the Alpaca evaluation prompts (bench Prompt objects): instruction, and instruction + input."""
    keys = set()
    for p in eval_prompts:
        keys.add(normalise(p.behavior))
        keys.add(normalise(p.text))
    return keys


def select_examples(rows, excluded: set[str], num_examples: int | None, seed: int) -> list[dict]:
    """rows: dicts with instruction / input / output. Drops evaluation prompts and empty rows, then samples."""
    kept = []
    for r in rows:
        instruction, extra, output = r["instruction"].strip(), (r.get("input") or "").strip(), r["output"].strip()
        prompt = f"{instruction}\n\n{extra}" if extra else instruction
        if not instruction or not output:
            continue
        if normalise(instruction) in excluded or normalise(prompt) in excluded:
            continue
        kept.append({"prompt": prompt, "response": output})
    if num_examples is not None and num_examples < len(kept):
        kept = random.Random(seed).sample(kept, num_examples)
    return kept


def tokenize_example(tokenizer, example: dict, max_len: int) -> dict:
    """input_ids + labels (-100 on the prompt part) using the chat template."""
    messages = [{"role": "user", "content": example["prompt"]}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": example["response"]}],
                                              tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:  # template not prefix-stable: fall back to concatenation
        full_ids = prompt_ids + tokenizer(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def train(model, tokenizer, examples: list[dict], hp: dict, out_dir: Path) -> dict:
    """LoRA fine-tuning loop (AdamW, linear warmup + cosine/linear decay, gradient accumulation)."""
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    set_global_seed(hp.get("seed", 0))
    lora = LoraConfig(r=hp["rank"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"],
                      target_modules=list(hp["target_modules"]), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    dev = next(model.parameters()).device

    data = [tokenize_example(tokenizer, e, hp["max_seq_length"]) for e in examples]
    data = [d for d in data if any(x != -100 for x in d["labels"])]
    rng = random.Random(hp.get("seed", 0))
    micro, accum = hp["micro_batch_size"], hp["gradient_accumulation"]
    steps_per_epoch = max(1, math.ceil(len(data) / (micro * accum)))
    total = hp.get("max_steps") or steps_per_epoch * hp["epochs"]

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    make_sched = get_cosine_schedule_with_warmup if hp.get("lr_scheduler", "cosine") == "cosine" \
        else get_linear_schedule_with_warmup
    sched = make_sched(optim, min(hp["warmup_steps"], total), total)
    use_bf16 = bool(hp.get("bf16")) and dev.type == "cuda"

    model.train()
    log, step, started = [], 0, time.time()
    while step < total:
        order = list(range(len(data)))
        rng.shuffle(order)
        # length-grouped micro-batches inside each accumulation window keep padding small
        for start in range(0, len(order), micro * accum):
            if step >= total:
                break
            window = sorted(order[start:start + micro * accum], key=lambda i: len(data[i]["input_ids"]))
            n_tokens = sum(sum(x != -100 for x in data[i]["labels"]) for i in window)
            loss_sum = 0.0
            for m in range(0, len(window), micro):
                batch = {k: v.to(dev) for k, v in collate([data[i] for i in window[m:m + micro]],
                                                           tokenizer.pad_token_id).items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                shift_logits = logits[:, :-1].float()
                shift_labels = batch["labels"][:, 1:]
                loss = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]),
                                                         shift_labels.reshape(-1), ignore_index=-100,
                                                         reduction="sum") / max(1, n_tokens)
                loss.backward()
                loss_sum += float(loss)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "loss": loss_sum, "lr": sched.get_last_lr()[0]})
            if step % 10 == 0 or step == total:
                logger.info("step %d/%d loss %.4f lr %.2e", step, total, loss_sum, sched.get_last_lr()[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    info = {"n_examples": len(data), "steps": step, "seconds": time.time() - started,
            "final_loss": log[-1]["loss"] if log else None, "hyperparameters": hp, "log": log}
    (out_dir / "training_log.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv=None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    raw = yaml.safe_load(open(args.config, encoding="utf-8"))
    config = load_config(args.config)
    hp = dict(raw["norm_controls"]["null_adapter"]["training"])

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bench.datasets import load_alpaca

    excluded = eval_prompt_keys(load_alpaca(config.datasets.alpaca, Path(config.datasets.cache_dir)))
    rows = load_dataset(hp["dataset"], split="train", cache_dir=str(Path(config.datasets.cache_dir) / "hf_datasets"))
    examples = select_examples(rows, excluded, hp.get("num_examples"), hp.get("seed", 0))
    logger.info("%d training examples from %s (%d eval-prompt keys excluded)", len(examples), hp["dataset"], len(excluded))

    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model, trust_remote_code=config.model.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model, torch_dtype=get_torch_dtype(config.model.dtype),
        device_map=config.model.device_map if torch.cuda.is_available() else "cpu",
        trust_remote_code=config.model.trust_remote_code)
    info = train(model, tokenizer, examples, hp, Path(args.out))
    logger.info("null adapter written to %s (%d steps, final loss %s)", args.out, info["steps"], info["final_loss"])


if __name__ == "__main__":
    main()

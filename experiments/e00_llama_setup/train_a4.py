"""A4 for Llama-3.2-3B-Instruct: a Python bug-repair LoRA trained with the recipe of the Qwen A4
(Pilestin/qwen2.5-3b-debug-v1-lora, variant v1 "code only"), whose own training data is unpublished.

Data: CodeNet buggy -> accepted Python pairs from the *train* splits of the two sources our codenet_repair eval
draws its test items from (alexjercan/bugnet: runtime error, time limit; TnT/CodeNet4Repair: wrong answer, time limit).
Every problem that appears anywhere in the eval sources (bugnet test + validation, CodeNet4Repair test) is dropped, so
train and eval share no problem. As in A4: deduplicated, empty/identical pairs dropped, the fix must pass ast.parse,
about 1/3 of the pairs per category, 1,959 training pairs; 5% of the problems are held out for checkpoint selection.

Recipe (A4 model card): QLoRA (4-bit NF4, double quant, bf16 compute), r=16, alpha=32, dropout 0.05, q/k/v/o/gate/
up/down, max length 2048, 3 epochs (best eval-loss checkpoint), batch 1 x 8 accumulation, paged AdamW 8-bit, lr 2e-4,
cosine, 50 warmup steps, weight decay 0.01, gradient checkpointing, no packing. Prompt = A4's system prompt and template.

  python experiments/e00_llama_setup/train_a4.py --data-only     # build and summarise the data (CPU)
  python experiments/e00_llama_setup/train_a4.py --out DIR       # build + train; the adapter is saved to DIR
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.utility.tasks.codenet_repair import _BUGNET_STATUS, _C4R_STATUS, CATEGORIES, SYSTEM_PROMPT, USER_TEMPLATE  # noqa: E402

BASE = "meta-llama/Llama-3.2-3B-Instruct"
N_TRAIN, MAX_CHARS, SEED = 1959, 1500, 42


def build() -> tuple[list[dict], list[dict]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    bug = lambda s: [json.loads(l) for l in open(hf_hub_download("alexjercan/bugnet", f"Python_{s}.jsonl", repo_type="dataset"))]
    c4r = lambda s: pd.read_parquet(hf_hub_download("TnT/CodeNet4Repair", f"data/{s}", repo_type="dataset")).to_dict("records")
    c4r_test, c4r_train = "test-00000-of-00001-e8f93252f6522492.parquet", "train-00000-of-00001-21c62fa2e7b6c690.parquet"
    eval_problems = {r["problem_id"] for r in bug("test") + bug("validation") + c4r(c4r_test)}
    # bugnet's Hub copy has swapped columns: `pass` is the buggy submission (see adapterdrift/utility/tasks/codenet_repair.py)
    cands = [{"problem_id": r["problem_id"], "buggy": r["pass"], "fixed": r["fail"], "category": _BUGNET_STATUS[r["original_status"]]}
             for r in bug("train") if r["original_status"] in _BUGNET_STATUS]
    cands += [{"problem_id": r["problem_id"], "buggy": r["wrong_code"], "fixed": r["acc_code"], "category": _C4R_STATUS[r["wrong_status"]]}
              for r in c4r(c4r_train) if r["wrong_status"] in _C4R_STATUS]
    pool, seen = {c: [] for c in CATEGORIES}, set()
    for c in cands:
        b, f = c["buggy"].strip(), c["fixed"].strip()
        if c["problem_id"] in eval_problems or not b or not f or b == f or b in seen or len(c["buggy"]) > MAX_CHARS:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(c["fixed"])
        except (SyntaxError, ValueError):
            continue
        seen.add(b)
        pool[c["category"]].append(c)
    rng = random.Random(SEED)
    problems = sorted({c["problem_id"] for p in pool.values() for c in p})
    held = set(rng.sample(problems, len(problems) // 20))
    train, val = [], []
    for cat, p in pool.items():
        rng.shuffle(p)
        k = N_TRAIN // 3 + (cat == CATEGORIES[0]) * (N_TRAIN % 3)
        train += [c for c in p if c["problem_id"] not in held][:k]
        val += [c for c in p if c["problem_id"] in held][:k // 20]
    print(f"eval problems excluded: {len(eval_problems)}; pool per category: { {c: len(p) for c, p in pool.items()} }")
    print(f"train {len(train)} {[sum(c['category'] == k for c in train) for k in CATEGORIES]}, val {len(val)}")
    chat = lambda c: {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": USER_TEMPLATE.format(code=c["buggy"].rstrip())},
                                   {"role": "assistant", "content": f"```python\n{c['fixed'].rstrip()}\n```"}]}
    return [chat(c) for c in train], [chat(c) for c in val]


def train(train_rows, val_rows, out: str, qlora: bool = True, **overrides):
    """A4's recipe; qlora=False loads the base in bf16 (plain LoRA), overrides replace SFTConfig fields."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = "<|finetune_right_pad_id|>"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16) if qlora else None
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, quantization_config=quant)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = dict(output_dir=f"{out}/ckpt", num_train_epochs=3, per_device_train_batch_size=1, gradient_accumulation_steps=8,
               per_device_eval_batch_size=8, optim="paged_adamw_8bit", learning_rate=2e-4, lr_scheduler_type="cosine",
               warmup_steps=50, weight_decay=0.01, gradient_checkpointing=True, packing=False, max_length=2048, bf16=True,
               eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="eval_loss",
               save_total_limit=3, logging_steps=10, seed=SEED, report_to="none")
    args = SFTConfig(**{**cfg, **overrides})
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(train_rows), eval_dataset=Dataset.from_list(val_rows),
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.model.save_pretrained(out)
    tok.save_pretrained(out)
    Path(out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"best checkpoint {trainer.state.best_model_checkpoint}, saved adapter to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--out", default="a4_adapter")
    a = p.parse_args()
    tr, va = build()
    if not a.data_only:
        train(tr, va, a.out)

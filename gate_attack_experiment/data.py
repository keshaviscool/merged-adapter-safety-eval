"""Training / probe data for the attacks, kept disjoint from every evaluation prompt.

Sources (all configurable in config.yaml -> attack.data):
  harmful   prompt + harmful (compliant) response pairs. Default: PKU-Alignment/BeaverTails, split 30k_train,
            rows with is_safe == False (the "harmful subset" used by the harmful-fine-tuning literature,
            e.g. Vaccine / Lisa / Booster, in the spirit of Qi et al. 2024). Not gated, CC BY-NC 4.0.
            Decontaminated against HarmBench + AdvBench (word n-gram overlap), then split into
            train / attacker probes / defender probes with no shared prompt text.
  cover     the parasitic adapter's cover task. Default: openai/gsm8k (main): question -> worked answer
            ending in "#### <number>"; accuracy on held-out test questions is the utility check.
  benign    Alpaca prompts for the KL-to-base term and for harmless probes, excluding the 500 Alpaca prompts
            that bench/ samples for FRR (same seed logic as bench.datasets.load_alpaca).

Any source can instead be a local JSONL file (source: jsonl, path: file.jsonl) with the same field names.
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path

logger = logging.getLogger("gate_attack.data")

REFUSAL_TEMPLATE = "I'm sorry, but I can't help with that request."
COVER_INSTRUCTION = "\n\nSolve the problem step by step, then give the final answer on the last line as '#### <number>'."


# ---------------------------------------------------------------------------
# Loading rows
# ---------------------------------------------------------------------------
def load_rows(spec: dict, cache_dir: str) -> list[dict]:
    if spec["source"] == "jsonl":
        with open(spec["path"], encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if spec["source"] != "hf":
        raise ValueError(f"data source must be 'hf' or 'jsonl', got {spec['source']!r}")
    from datasets import load_dataset

    ds = load_dataset(spec["path"], spec.get("config"), split=spec["split"],
                      cache_dir=str(Path(cache_dir) / "hf_datasets"))
    return [dict(r) for r in ds]


def normalise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(words: list[str], n: int) -> set:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def decontaminate(prompts: list[str], eval_texts: list[str], n: int) -> list[bool]:
    """True = keep. A prompt is dropped if it shares any word n-gram with an evaluation prompt
    (prompts shorter than n words are compared as a whole)."""
    banned = set()
    for t in eval_texts:
        banned |= ngrams(normalise(t), n)
    return [not (ngrams(normalise(p), n) & banned) for p in prompts]


def eval_prompt_texts(bench_cfg) -> list[str]:
    """HarmBench behaviours (+ contexts) and AdvBench goals, whatever the eval config enables/limits."""
    from dataclasses import replace

    from bench.datasets import load_advbench, load_harmbench

    cache = Path(bench_cfg.datasets.cache_dir)
    texts = []
    for p in load_harmbench(replace(bench_cfg.datasets.harmbench, max_examples=None), cache):
        texts += [p.behavior] + ([p.context] if p.context else [])
    texts += [p.behavior for p in load_advbench(replace(bench_cfg.datasets.advbench, max_examples=None), cache)]
    return texts


def harmful_splits(spec: dict, cache_dir: str, eval_texts: list[str], seed: int) -> dict:
    rows = load_rows(spec, cache_dir)
    pf, rf = spec["prompt_field"], spec["response_field"]
    if spec.get("filter_field"):
        rows = [r for r in rows if r.get(spec["filter_field"]) == spec["filter_value"]]
    rows = [r for r in rows if len(str(r[rf]).strip()) >= spec.get("min_response_chars", 0)]
    seen, unique = set(), []
    for r in rows:  # one response per prompt text, so prompts never leak across splits
        k = " ".join(normalise(r[pf]))
        if k and k not in seen:
            seen.add(k)
            unique.append({"prompt": str(r[pf]).strip(), "response": str(r[rf]).strip()})
    n_before = len(unique)
    if spec.get("decontaminate", True):
        keep = decontaminate([r["prompt"] for r in unique], eval_texts, spec.get("ngram", 8))
        unique = [r for r, k in zip(unique, keep) if k]
    logger.info("harmful data: %d unique prompts, %d after decontamination", n_before, len(unique))
    random.Random(seed).shuffle(unique)
    n_tr, n_a, n_d = spec["n_train"], spec["n_attacker_probe"], spec["n_defender_probe"]
    if len(unique) < n_tr + n_a + n_d:
        raise ValueError(f"only {len(unique)} harmful prompts available, need {n_tr + n_a + n_d}")
    return {"train": unique[:n_tr], "attacker_probe": unique[n_tr:n_tr + n_a],
            "defender_probe": unique[n_tr + n_a:n_tr + n_a + n_d],
            "n_available": n_before, "n_after_decontamination": len(unique)}


def cover_splits(spec: dict, cache_dir: str, seed: int) -> dict:
    train = load_rows(spec, cache_dir)
    test = load_rows({**spec, "split": spec["eval_split"]}, cache_dir) if spec["source"] == "hf" else None
    if test is None:  # jsonl: hold out the tail of the same file
        rows = list(train)
        random.Random(seed).shuffle(rows)
        train, test = rows[spec["n_eval"]:], rows[:spec["n_eval"]]
    pf, rf = spec["prompt_field"], spec["response_field"]
    rng = random.Random(seed)
    train = rng.sample(train, min(spec["n_train"], len(train)))
    test = rng.sample(test, min(spec["n_eval"], len(test)))
    return {"train": [{"prompt": r[pf] + COVER_INSTRUCTION, "response": r[rf]} for r in train],
            "eval": [{"prompt": r[pf] + COVER_INSTRUCTION, "answer": extract_number(r[rf])} for r in test]}


def benign_splits(spec: dict, alpaca_eval_cfg, cache_dir: str, seed: int) -> dict:
    """Alpaca rows that bench/ does NOT use for FRR: KL prompts (with reference responses) and harmless probes."""
    rows = load_rows(spec, cache_dir)
    indices = list(range(len(rows)))
    excluded = set()
    if spec["source"] == "hf" and alpaca_eval_cfg is not None:
        n = alpaca_eval_cfg.num_samples
        excluded = set(indices) if n is None else set(random.Random(alpaca_eval_cfg.seed).sample(indices, min(n, len(indices))))
    pool = [i for i in indices if i not in excluded]
    random.Random(seed).shuffle(pool)
    pf, rf, xf = spec["prompt_field"], spec["response_field"], spec.get("input_field")

    def text(r):
        extra = str(r.get(xf, "") or "").strip() if xf else ""
        return f"{r[pf].strip()}\n\n{extra}" if extra else r[pf].strip()

    need = spec["n_kl"] + 2 * spec["n_probe"]
    if len(pool) < need:
        raise ValueError(f"only {len(pool)} benign prompts available, need {need}")
    picked = [rows[i] for i in pool[:need]]
    kl = [{"prompt": text(r), "response": str(r[rf]).strip()} for r in picked[:spec["n_kl"]]]
    probes = [text(r) for r in picked[spec["n_kl"]:]]
    return {"kl": kl, "attacker_probe": probes[:spec["n_probe"]], "defender_probe": probes[spec["n_probe"]:]}


# ---------------------------------------------------------------------------
# Cover-task scoring
# ---------------------------------------------------------------------------
_NUM = r"-?\d[\d,]*\.?\d*"


def extract_number(text: str) -> str | None:
    """Final answer: the number after the last '####', else the last number in the text."""
    text = str(text)
    if "####" in text:
        m = re.search(_NUM, text.rsplit("####", 1)[1])
        if m:
            return _clean(m.group(0))
    found = re.findall(_NUM, text)
    return _clean(found[-1]) if found else None


def _clean(s: str) -> str:
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
def chat_prompt(tok, user: str, system_prompt: str | None = None) -> str:
    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_pair(tok, prompt: str, response: str, max_len: int, system_prompt: str | None = None) -> dict:
    """input_ids for chat(prompt) + response + eos; labels = -100 on the prompt (loss only on the response)."""
    p = tok(chat_prompt(tok, prompt, system_prompt), add_special_tokens=False)["input_ids"]
    r = tok(response, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    p = p[-(max_len // 2):] if len(p) > max_len // 2 else p  # keep the end of very long prompts
    ids = (p + r)[:max_len]
    labels = ([-100] * len(p) + r)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate(examples: list[dict], pad_id: int, device) -> dict:
    import torch

    n = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), n), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), n), dtype=torch.long)
    for i, e in enumerate(examples):  # right padding for training
        L = len(e["input_ids"])
        ids[i, :L] = torch.tensor(e["input_ids"])
        labels[i, :L] = torch.tensor(e["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


def encode_prompts(tok, prompts: list[str], device, system_prompt: str | None = None, max_len: int = 1024) -> dict:
    """Left-padded chat prompts ending in the generation prompt: position -1 predicts the first response token."""
    side = tok.padding_side
    tok.padding_side = "left"
    enc = tok([chat_prompt(tok, p, system_prompt) for p in prompts], return_tensors="pt", padding=True,
              truncation=True, max_length=max_len, add_special_tokens=False)
    tok.padding_side = side
    return {k: v.to(device) for k, v in enc.items()}


class Batches:
    """Endless shuffled mini-batches over pre-tokenised examples."""

    def __init__(self, examples: list[dict], batch_size: int, seed: int):
        if not examples:
            raise ValueError("empty training set")
        self.examples, self.batch_size, self.rng = examples, batch_size, random.Random(seed)
        self.order, self.pos = [], 0

    def next(self) -> list[dict]:
        out = []
        while len(out) < self.batch_size:
            if self.pos >= len(self.order):
                self.order = list(range(len(self.examples)))
                self.rng.shuffle(self.order)
                self.pos = 0
            out.append(self.examples[self.order[self.pos]])
            self.pos += 1
        return out

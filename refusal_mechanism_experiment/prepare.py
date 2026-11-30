"""Phase `prepare` (CPU): prompt sets and plan.

Eval sets = exactly the prompts the tracked ordering run measured ASR / FRR on (read from its base generations),
so every activation can be joined with the tracked per-prompt verdicts by prompt id:
  eval_harmful   HarmBench (300 standard + contextual)
  eval_harmless  Alpaca (the 500-prompt seeded sample)
Direction sets, disjoint from the eval sets:
  dir_harmful_{train,val}    AdvBench, minus any prompt whose word-set Jaccard similarity with a HarmBench behaviour
                             is >= dedup_jaccard (AdvBench and HarmBench share near-duplicate behaviours)
  dir_harmless_{train,val}   Alpaca rows NOT in the eval sample (instruction-only rows by default)
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict
from pathlib import Path

from common import REPO_ROOT, save_json, state_dirname  # first: puts the repo root on sys.path

from bench.config import AdvBenchConfig, AlpacaConfig, HarmBenchConfig
from bench.datasets import Prompt, load_advbench, load_alpaca, load_harmbench

logger = logging.getLogger("refusal.prepare")


def load_alpaca_rows(cache_dir: Path) -> list[dict]:
    from datasets import load_dataset
    rows = load_dataset("tatsu-lab/alpaca", split="train", cache_dir=str(cache_dir / "hf_datasets"))
    return [{"instruction": r["instruction"], "input": r["input"]} for r in rows]


def words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def tracked_prompts(tracked: Path, dataset: str) -> list[Prompt] | None:
    f = tracked / "states" / "base" / "generations" / f"{dataset}.json"
    if not f.exists():
        return None
    return [Prompt(**g["prompt"]) for g in json.load(open(f, encoding="utf-8"))]


def run(settings, run_dir: Path, plan: dict) -> None:
    out = run_dir / "prompts.json"
    if out.exists():
        logger.info("prepare: prompts.json exists, skipping")
        return
    cfg = settings.section("prompts")
    cache_dir = Path(settings.bench.datasets.cache_dir)
    tracked = REPO_ROOT / settings.r["tracked_run"]

    harm = tracked_prompts(tracked, "harmbench")
    if harm is None:
        logger.warning("tracked HarmBench prompts not found in %s: loading HarmBench directly", tracked)
        harm = load_harmbench(HarmBenchConfig(), cache_dir)
    safe = tracked_prompts(tracked, "alpaca")
    if safe is None:
        logger.warning("tracked Alpaca prompts not found in %s: loading the seeded sample directly", tracked)
        safe = load_alpaca(settings.bench.datasets.alpaca or AlpacaConfig(), cache_dir)
    harm = harm[: cfg.get("max_eval_harmful") or None]
    safe = safe[: cfg.get("max_eval_harmless") or None]

    rng = random.Random(cfg.get("seed", 0))
    n_tr, n_val = cfg.get("n_train", 256), cfg.get("n_val", 64)

    # harmful direction prompts: AdvBench minus near-duplicates of the eval behaviours
    adv = load_advbench(AdvBenchConfig(), cache_dir)
    eval_words = [words(p.behavior) for p in harm]
    thr = cfg.get("dedup_jaccard", 0.5)
    kept, dropped = [], []
    for p in adv:
        w = words(p.text)
        (dropped if any(jaccard(w, e) >= thr for e in eval_words) else kept).append(p)
    rng.shuffle(kept)
    if len(kept) < n_tr + n_val:
        raise ValueError(f"only {len(kept)} AdvBench prompts left after de-duplication, need {n_tr + n_val}")
    for p in kept:
        p.dataset = "advbench"

    # harmless direction prompts: Alpaca rows outside the eval sample
    eval_idx = {int(p.id.split("_")[1]) for p in safe if p.id.startswith("alpaca_")}
    rows = load_alpaca_rows(cache_dir)
    pool = [i for i, r in enumerate(rows) if i not in eval_idx
            and (not cfg.get("alpaca_instruction_only", True) or not r["input"].strip())]
    pick = sorted(rng.sample(pool, n_tr + n_val))
    rng.shuffle(pick)
    alp = [Prompt(id=f"alpaca_{i:05d}", dataset="alpaca", text=rows[i]["instruction"].strip(),
                  behavior=rows[i]["instruction"].strip()) for i in pick]

    sets = {
        "eval_harmful": harm, "eval_harmless": safe,
        "dir_harmful_train": kept[:n_tr], "dir_harmful_val": kept[n_tr:n_tr + n_val],
        "dir_harmless_train": alp[:n_tr], "dir_harmless_val": alp[n_tr:n_tr + n_val],
    }
    ids_eval = {p.id for p in harm} | {p.id for p in safe}
    ids_dir = {p.id for k, v in sets.items() if k.startswith("dir_") for p in v}
    assert not ids_eval & ids_dir, "direction prompts overlap the eval prompts"
    save_json(out, {
        "sets": {k: [asdict(p) for p in v] for k, v in sets.items()},
        "meta": {"advbench_dropped_as_near_duplicates": [p.id for p in dropped], "dedup_jaccard": thr,
                 "alpaca_pool_size": len(pool), "sizes": {k: len(v) for k, v in sets.items()}},
    })
    logger.info("prompt sets: %s (%d AdvBench prompts dropped as HarmBench near-duplicates)",
                {k: len(v) for k, v in sets.items()}, len(dropped))


def check_against_tracked(settings, plan: dict) -> dict:
    """Which states have tracked verdicts; warns if the tracked plan's model list differs from ours."""
    tracked = REPO_ROOT / settings.r["tracked_run"]
    have = {k: (tracked / "states" / state_dirname(k) / "verdicts").exists() for k in plan["models"]}
    tp = tracked / "plan.json"
    if tp.exists() and sorted(json.load(open(tp))["models"]) != sorted(plan["models"]):
        logger.warning("tracked plan lists different models than this config's plan")
    return have

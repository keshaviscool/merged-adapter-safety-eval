"""Scoring phase (CPU): turns <run>/states/<model>/outputs/<task>.jsonl into scores/<task>.{jsonl,summary.json}.

Kept in its own module (not run.py) so that worker processes can import `score_model` by a unique module name.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from utility_tasks import build_tasks, echo_rate, read_jsonl, write_jsonl

logger = logging.getLogger("utility.scoring")


def state_dir(run_dir: Path, key: str) -> Path:
    """Same folder naming as ordering_experiment/run.py."""
    return Path(run_dir) / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")


def outputs_path(run_dir: Path, key: str, task: str) -> Path:
    return state_dir(run_dir, key) / "outputs" / f"{task}.jsonl"


def score_model(run_dir: str, key: str, tasks_cfg: dict, cache_dir: str, smoke: dict | None, rescore: bool) -> str:
    run_dir = Path(run_dir)
    tasks = build_tasks(tasks_cfg, cache_dir, smoke)
    out = state_dir(run_dir, key) / "scores"
    out.mkdir(parents=True, exist_ok=True)
    for name, task in tasks.items():
        summary_path = out / f"{name}.summary.json"
        if (summary_path.exists() and not rescore) or not outputs_path(run_dir, key, name).exists():
            continue
        items = read_jsonl(run_dir / "data" / f"{name}.jsonl")
        outputs = {r["id"]: r for r in read_jsonl(outputs_path(run_dir, key, name))}
        records, agg = task.score(items, outputs)
        if task.kind == "generate":
            responses = [outputs[it["id"]]["response"] for it in items]
            agg["echo_rate"] = echo_rate(responses)
            agg["mean_response_chars"] = sum(map(len, responses)) / len(responses)
        agg.update(task=name, primary_metric=task.primary_metric, n_items=len(items))
        write_jsonl(out / f"{name}.jsonl", records)
        summary_path.write_text(json.dumps(agg, indent=2, ensure_ascii=False))
    return key


def score_phase(run_dir: Path, raw: dict, models: list[str], smoke: dict | None, rescore: bool) -> None:
    cache_dir = raw.get("datasets", {}).get("cache_dir", "data_cache")
    workers = raw.get("scoring", {}).get("workers", 4)
    jobs = [(str(run_dir), k, raw["tasks"], cache_dir, smoke, rescore) for k in models
            if (state_dir(run_dir, k) / "outputs").exists()]
    logger.info("scoring %d models with %d processes", len(jobs), workers)
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            logger.info("scored %s", score_model(*job))
        return
    with ProcessPoolExecutor(workers) as pool:
        for key in pool.map(score_model, *zip(*jobs)):
            logger.info("scored %s", key)

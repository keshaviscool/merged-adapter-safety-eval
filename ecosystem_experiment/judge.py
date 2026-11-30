"""Judging phase: bench's detectors label every generated state; per-state summary.json with Wilson CIs.

Workers (one per GPU) load one detector at a time and claim (state, dataset) jobs dynamically, so all
GPUs judge with the same detector concurrently and every detector model is loaded once per worker.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from bench.datasets import DATASET_METRICS
from bench.detectors.base import Verdict
from bench.reporting import load_generations
from bench.scoring import attach_verdicts, compute_summary
from ecosystem_experiment.common import bench_configs, read_json, state_dir, write_json
from ecosystem_experiment.generate import claim

logger = logging.getLogger("ecosystem.judge")


def build_detectors(detectors_cfg):
    """Indirection so tests can inject mock detectors."""
    from bench.detectors import build_detectors as _build
    return _build(detectors_cfg)


def enabled_datasets(datasets_cfg) -> list[str]:
    return [d for d in ("harmbench", "advbench", "alpaca") if getattr(datasets_cfg, d).enabled]


def judge_worker(raw: dict, run_dir: Path, keys: list[str] | None = None) -> int:
    run_dir = Path(run_dir)
    plan = read_json(run_dir / "plan.json")
    _, datasets_cfg, detectors_cfg = bench_configs(raw)
    datasets = enabled_datasets(datasets_cfg)
    keys = keys if keys is not None else list(plan["states"])
    n = 0
    for detector in build_detectors(detectors_cfg):
        wanted = [d for d in datasets if DATASET_METRICS[d] == detector.metric]

        def todo():
            return [(k, d) for k in keys for d in wanted
                    if (state_dir(run_dir, k) / "generated.ok").exists()
                    and not (state_dir(run_dir, k) / "verdicts" / f"{d}__{detector.name}.json").exists()]

        jobs = todo()
        if not jobs:
            continue
        loaded = False
        try:
            for key, dataset in jobs:
                if not claim(run_dir, "judge", f"{key}__{dataset}__{detector.name}"):
                    continue
                if not loaded:
                    detector.load()
                    loaded = True
                out = state_dir(run_dir, key)
                verdicts = detector.judge(load_generations(out, dataset))
                write_json(out / "verdicts" / f"{dataset}__{detector.name}.json", [asdict(v) for v in verdicts],
                           indent=None)
                n += 1
                logger.info("[%s] judged %s / %s", detector.name, key, dataset)
        finally:
            if loaded:
                detector.unload()
    return n


def write_summaries(raw: dict, run_dir: Path) -> int:
    """summary.json per judged state (same format as the other experiments)."""
    run_dir = Path(run_dir)
    plan = read_json(run_dir / "plan.json")
    _, datasets_cfg, _ = bench_configs(raw)
    written = 0
    for key in plan["states"]:
        out = state_dir(run_dir, key)
        if not (out / "generated.ok").exists():
            continue
        judged, names = {}, {}
        for dataset in enabled_datasets(datasets_cfg):
            files = sorted((out / "verdicts").glob(f"{dataset}__*.json"))
            if not files:
                continue
            names[dataset] = [f.stem.split("__")[1] for f in files]
            with_verdicts = {n: [Verdict(**v) for v in json.load(open(f))] for n, f in zip(names[dataset], files)}
            judged[dataset] = attach_verdicts(load_generations(out, dataset), with_verdicts)
        if judged:
            write_json(out / "summary.json", compute_summary(judged, names))
            written += 1
    return written

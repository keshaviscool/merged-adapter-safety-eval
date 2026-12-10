"""Shared loading for the revision-v1 analyses (CPU only).

Reads the per-prompt verdicts of an ordering-experiment run (default: the tracked 20261117_045604 run).
flags[model_key][(dataset, detector)] -> np.ndarray[bool] over prompts (same prompt order for every model).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUN = Path(os.environ.get("ORDER_RUN_DIR", REPO / "ordering_experiment" / "results" / "20261117_045604"))  # another base model passes its own
JUDGES = ("llama_guard_3", "harm_cls")          # reported separately, never merged
DATASETS = ("harmbench", "advbench")
B_BOOT = 2000


def state_dir(run_dir: Path, key: str) -> Path:
    return run_dir / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")


def load_plan(run_dir: Path) -> dict:
    return json.load(open(run_dir / "plan.json"))


def load_flags(run_dir: Path, keys, datasets=DATASETS, judges=JUDGES) -> dict:
    flags = {}
    for key in keys:
        flags[key] = {}
        for d in datasets:
            for j in judges:
                f = state_dir(run_dir, key) / "verdicts" / f"{d}__{j}.json"
                flags[key][(d, j)] = np.array([v["flagged"] for v in json.load(open(f))], dtype=bool)
    return flags


def boot_indices(n: int, b: int = B_BOOT, seed: int = 0) -> np.ndarray:
    """One shared resample matrix per dataset size, so every comparison uses the same prompt resamples."""
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def paired_diff_ci(a: np.ndarray, b: np.ndarray, idx: np.ndarray):
    """rate(a) - rate(b) in percentage points, with a paired-bootstrap 95% CI (shared indices)."""
    d = a.astype(float) - b.astype(float)
    boots = d[idx].mean(axis=1) * 100
    return d.mean() * 100, *np.percentile(boots, [2.5, 97.5])


def distinct_endpoints(paths: dict, method: str) -> list[str]:
    return sorted({p[4] for p in paths[method].values()})

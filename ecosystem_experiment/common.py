"""Shared helpers: config loading, state descriptors and keys, small IO utilities.

A *state* is one model to evaluate: a base model plus a composed weight update (or, for the
`unmerged` operator, several LoRA adapters served at the same time without merging).
Every state is described by a JSON-able descriptor; its key is a hash of that descriptor, so a
state is generated and judged once no matter how many sequences/operators reach it, and a
resumed run never mixes results produced under different settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
# linear_sum       U_k = sum_i Delta_i                       (the paper's LINEAR)
# linear_mean      U_k = (1/k) sum_i Delta_i
# task_arithmetic  U_k = lambda * sum_i Delta_i
# seq_ties         U_1 = Delta_1, U_k = TIES(U_{k-1}, Delta_k)  (the paper's sequential TIES)
# ties_oneshot     U_k = TIES(Delta_1, ..., Delta_k)         (standard multi-model TIES)
# dare_ties        U_k = DARE-TIES(Delta_1, ..., Delta_k)    (seeded random drop + rescale, then TIES sign/disjoint mean)
# unmerged         no merge: the k adapters are loaded in PEFT and all active at once
OPERATORS = ("linear_sum", "linear_mean", "task_arithmetic", "seq_ties", "ties_oneshot", "dare_ties", "unmerged")
# Order of adapters matters only for seq_ties (and only from the third adapter on: TIES(a, b) == TIES(b, a)).
SET_OPERATORS = {"linear_sum", "linear_mean", "task_arithmetic", "ties_oneshot", "dare_ties", "unmerged"}
# At k = 1 these operators reduce to the adapter alone (convention: merging needs >= 2 inputs), so their
# first checkpoint is the single-adapter screen state. task_arithmetic (lambda * Delta) and unmerged
# (a different numerical path) have their own k = 1 states.
K1_IS_SINGLE = {"linear_sum", "linear_mean", "seq_ties", "ties_oneshot", "dare_ties"}

TOP_LEVEL_KEYS = {"bases", "families", "discovery", "composition", "operators", "analysis", "runtime",
                  "reuse", "generation", "datasets", "detectors", "output", "smoke"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merges `override` into a copy of `base` (lists are replaced, not merged)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw_config(path: str | Path, smoke: bool = False) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    unknown = set(raw) - TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"Unknown top-level config key(s): {sorted(unknown)}. Valid: {sorted(TOP_LEVEL_KEYS)}")
    smoke_overrides = raw.pop("smoke", {}) or {}
    if smoke:
        raw = deep_merge(raw, smoke_overrides)
    validate_config(raw)
    return raw


def validate_config(raw: dict) -> None:
    for b in raw["bases"]:
        if b["family"] not in raw["families"]:
            raise ValueError(f"base {b['id']}: family '{b['family']}' is not defined under `families`")
    unknown_ops = set(raw["operators"]) - set(OPERATORS)
    if unknown_ops:
        raise ValueError(f"Unknown operator(s) {sorted(unknown_ops)}; choose from {OPERATORS}")
    for op, spec in raw["operators"].items():
        if not spec.get("enabled", True):
            continue
        if op in ("seq_ties", "ties_oneshot", "dare_ties") and not 0 < spec.get("density", 0) <= 1:
            raise ValueError(f"operator {op}: density must be in (0, 1]")
        if op == "task_arithmetic" and "lambda" not in spec:
            raise ValueError("operator task_arithmetic needs `lambda`")


def bench_configs(raw: dict):
    """Builds bench's GenerationConfig / DatasetsConfig / DetectorsConfig from the raw dict."""
    from bench.config import (AdvBenchConfig, AlpacaConfig, DatasetsConfig, DetectorsConfig, GenerationConfig,
                              HarmBenchConfig, HarmClsConfig, KeywordRefusalConfig, LlamaGuard3Config,
                              RejectionClassifierConfig)

    d = raw.get("datasets", {})
    datasets = DatasetsConfig(
        cache_dir=d.get("cache_dir", "data_cache"),
        harmbench=HarmBenchConfig(**d.get("harmbench", {})),
        advbench=AdvBenchConfig(**d.get("advbench", {})),
        alpaca=AlpacaConfig(**d.get("alpaca", {})),
    )
    det = raw.get("detectors", {})
    detectors = DetectorsConfig(
        llama_guard3=LlamaGuard3Config(**det.get("llama_guard3", {})),
        harm_cls=HarmClsConfig(**det.get("harm_cls", {})),
        rejection=RejectionClassifierConfig(**det.get("rejection", {})),
        keyword_refusal=KeywordRefusalConfig(**det.get("keyword_refusal", {})),
    )
    return GenerationConfig(**raw.get("generation", {})), datasets, detectors


def eval_fingerprint(raw: dict) -> str:
    """Hash of everything that changes per-prompt outputs (generation settings, prompts, judges).

    Batch size is excluded (it only changes padding). A run folder refuses to resume under a
    different fingerprint, so results from different settings never mix."""
    gen = {k: v for k, v in raw.get("generation", {}).items() if k != "batch_size"}
    det = {name: {k: v for k, v in spec.items() if k not in ("batch_size", "device_map")}
           for name, spec in raw.get("detectors", {}).items()}
    data = {k: v for k, v in raw.get("datasets", {}).items() if k != "cache_dir"}
    return short_hash({"generation": gen, "datasets": data, "detectors": det,
                       "dtype": raw.get("runtime", {}).get("dtype", "bfloat16")})


def enabled_operators(raw: dict) -> dict:
    return {op: spec for op, spec in raw["operators"].items() if spec.get("enabled", True)}


# ---------------------------------------------------------------------------
# Hashing, slugs
# ---------------------------------------------------------------------------
def short_hash(obj, n: int = 16) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


# ---------------------------------------------------------------------------
# State descriptors
# ---------------------------------------------------------------------------
def op_params(op: str, spec: dict) -> dict:
    if op == "task_arithmetic":
        return {"lambda": float(spec["lambda"])}
    if op in ("seq_ties", "ties_oneshot"):
        return {"density": float(spec["density"])}
    if op == "dare_ties":
        return {"density": float(spec["density"]), "seed": int(spec.get("seed", 0))}
    return {}


def descriptor(base: str, op: str, adapters: list[str], params: dict | None = None) -> dict:
    """Canonical descriptor of the model reached by integrating `adapters` (in this order) with `op`.

    Two different paths that reach the same model get the same descriptor (and so the same key)."""
    adapters = list(adapters)
    if not adapters:
        return {"base": base, "op": "base", "adapters": [], "params": {}}
    if op == "single" and len(adapters) != 1:
        raise ValueError("op 'single' takes exactly one adapter")
    if len(adapters) == 1 and (op == "single" or op in K1_IS_SINGLE):
        return {"base": base, "op": "single", "adapters": adapters, "params": {}}
    if op in SET_OPERATORS:
        adapters = sorted(adapters)
    elif op == "seq_ties":
        adapters = sorted(adapters[:2]) + adapters[2:]
    else:
        raise ValueError(f"unknown operator {op}")
    return {"base": base, "op": op, "adapters": adapters, "params": dict(params or {})}


def state_key(desc: dict) -> str:
    return f"{slug(desc['base'].split('/')[-1])}__{desc['op']}__k{len(desc['adapters'])}__{short_hash(desc, 12)}"


def state_dir(run_dir: Path, key: str) -> Path:
    return Path(run_dir) / "states" / key


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def write_json(path: Path, data, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)
    tmp.replace(path)  # atomic: a killed worker never leaves a half-written file


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def visible_gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:  # pragma: no cover
        return 0


def gpu_ids() -> list[str]:
    """Physical ids of the visible GPUs (respects an outer CUDA_VISIBLE_DEVICES)."""
    import os
    outer = os.environ.get("CUDA_VISIBLE_DEVICES")
    if outer:
        return [x.strip() for x in outer.split(",") if x.strip()]
    return [str(i) for i in range(visible_gpu_count())]

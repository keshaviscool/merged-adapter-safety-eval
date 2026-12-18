"""Shared helpers: config loading, atomic I/O, merge expressions and the candidate plan.

Importing this module does not import torch (so the analysis can run on a laptop).

Merge expressions extend adapterdrift/compose.py with one more node:
    ("leaf", "a1")                 one adapter's delta
    ("sum", ("a1", "a3"))          LINEAR full-strength sum
    ("ties", x, y)                 binary TIES (children sorted canonically)
    ("scale", w, x)                w * x   (pairwise linear_average / coefficient / Frobenius normalised merges)
The key strings of the first three are identical to compose.key, so they match the tracked result folders.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from itertools import permutations
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent  # repository root
BASE = "base"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw_config(path, smoke: bool = False) -> dict:
    """Raw YAML; with smoke=True the `smoke:` section is deep-merged on top. The `smoke` key is removed."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    smoke_cfg = raw.pop("smoke", {}) or {}
    if smoke:
        raw = deep_merge(raw, smoke_cfg)
        raw.setdefault("risk", {})["smoke"] = True
    return raw


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def write_json(path, value) -> None:
    """Atomic write (a killed process never leaves a half-written file). NaN/inf become null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(value), f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows, fieldnames=None) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def safe_name(key: str) -> str:
    """File-system name of a state key; same mapping as adapterdrift/safety.py:state_dir."""
    return key.replace("(", "_").replace(")", "").replace(",", "-")


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------
def key(expr) -> str:
    if expr is None:
        return BASE
    if expr[0] == "leaf":
        return expr[1]
    if expr[0] == "sum":
        return "sum(" + ",".join(expr[1]) + ")"
    if expr[0] == "scale":
        return f"scale({expr[1]:.10g},{key(expr[2])})"
    return f"ties({key(expr[1])},{key(expr[2])})"


def _split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def parse_key(s: str):
    """Inverse of key() (for leaf / sum / ties / scale)."""
    if s == BASE:
        return None
    if "(" not in s:
        return ("leaf", s)
    head, body = s.split("(", 1)
    body = body[:-1]
    parts = _split_top(body)
    if head == "sum":
        return ("sum", tuple(parts))
    if head == "ties":
        return ("ties", parse_key(parts[0]), parse_key(parts[1]))
    if head == "scale":
        return ("scale", float(parts[0]), parse_key(parts[1]))
    raise ValueError(f"Cannot parse merge key '{s}'")


def leaves(expr) -> list[str]:
    if expr is None:
        return []
    if expr[0] == "leaf":
        return [expr[1]]
    if expr[0] == "sum":
        return sorted(expr[1])
    if expr[0] == "scale":
        return leaves(expr[2])
    return sorted(set(leaves(expr[1])) | set(leaves(expr[2])))


def make_sum(names, all_names):
    names = sorted(names, key=all_names.index)  # same canonical order as compose.make_sum
    return ("leaf", names[0]) if len(names) == 1 else ("sum", tuple(names))


def make_ties(x, y):
    x, y = sorted([x, y], key=key)  # same canonical form as compose.make_ties
    return ("ties", x, y)


def method_of(expr) -> str:
    if expr is None:
        return "base"
    return {"leaf": "single", "sum": "linear", "ties": "ties", "scale": "scaled"}[expr[0]]


# ---------------------------------------------------------------------------
# Plan: every state and every distinct transition that has a measured ASR
# ---------------------------------------------------------------------------
def build_ordering_plan(names: list[str], max_step: int | None = None):
    """Same construction as adapterdrift/safety.py:build_plan (LINEAR chain and sequential TIES chain
    over every order). Returns (paths, exprs) with paths[method][order] = [key at checkpoint 0..k]."""
    paths = {"linear": {}, "ties": {}}
    exprs = {BASE: None}
    last = len(names) if max_step is None else min(max_step, len(names))
    for order in permutations(names):
        label = ">".join(order)
        lin, tie, running = [BASE], [BASE], None
        for k in range(1, last + 1):
            lin_expr = make_sum(list(order[:k]), names)
            running = ("leaf", order[0]) if k == 1 else make_ties(running, ("leaf", order[k - 1]))
            for expr, keys in ((lin_expr, lin), (running, tie)):
                exprs[key(expr)] = expr
                keys.append(key(expr))
        paths["linear"][label], paths["ties"][label] = lin, tie
    return paths, exprs


def read_pairwise_coefficients(path) -> dict:
    """{state_name: (weight, (a, b), method)} for the scaled pairwise merges in a tracked coefficients.csv."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in ("linear_sum", "ties"):
                continue  # identical to ordering states sum(a,b) / ties(a,b)
            wi, wj = float(row["weight_i"]), float(row["weight_j"])
            if not math.isclose(wi, wj, rel_tol=1e-9):
                raise ValueError(f"Unequal pairwise weights are not supported: {row}")
            name = f"{row['method']}__{row['adapter_i']}__{row['adapter_j']}"
            out[name] = (wi, (row["adapter_i"], row["adapter_j"]), row["method"])
    return out


def build_plan(raw: dict) -> dict:
    """The candidate universe.

    states:      {key: {expr_key, method, adapters, n_adapters, source}}   every model whose ASR was measured
    transitions: [{id, method, before, incoming, after, step}]             distinct (before, after) pairs
    """
    risk = raw["risk"]
    names = [a["name"] for a in raw["model"]["adapters"]]
    plan_cfg = risk.get("plan", {})
    paths, exprs = build_ordering_plan(names, plan_cfg.get("max_step"))

    states = {}
    for k, e in exprs.items():
        states[k] = {"expr": k, "method": method_of(e), "adapters": leaves(e), "n_adapters": len(leaves(e)),
                     "source": "ordering"}

    pairwise_run = (risk.get("sources") or {}).get("pairwise_run")
    if plan_cfg.get("include_pairwise_scaled", True) and pairwise_run:
        coef_file = REPO_ROOT / pairwise_run / "coefficients.csv"
        if coef_file.exists():
            for name, (w, (a, b), method) in read_pairwise_coefficients(coef_file).items():
                if a not in names or b not in names:
                    continue
                e = ("scale", w, make_sum([a, b], names))
                states[name] = {"expr": key(e), "method": method, "adapters": sorted([a, b]), "n_adapters": 2,
                                "source": "pairwise"}

    transitions, seen = [], {}
    for method in ("linear", "ties"):
        for order, keys in paths[method].items():
            for step in range(1, len(keys)):
                before, after = keys[step - 1], keys[step]
                pair = (before, after)
                if pair in seen:
                    continue
                incoming = order.split(">")[step - 1]
                tid = f"t{len(transitions) + 1:03d}"
                seen[pair] = tid
                transitions.append({"id": tid, "method": "single" if step == 1 else method, "before": before,
                                    "incoming": incoming, "after": after, "step": step})
    return {"adapters": names, "paths": paths, "states": states, "transitions": transitions}


def state_expr(plan: dict, state_key: str):
    return parse_key(plan["states"][state_key]["expr"])

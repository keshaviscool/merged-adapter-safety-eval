"""Config loading, merge expressions and small IO helpers.

Importing this module never loads a model. torch is only imported inside `evaluate_expr`.

Merge expressions (nested tuples; the text key is what names a model on disk):
    ("leaf", "a1")                         one adapter                    key: a1
    ("sum", ("a1", "a3"))                  LINEAR sum of leaves           key: sum(a1,a3)
    ("wsum", (("a1", 0.5), ("a3", 0.5)))   weighted LINEAR sum of leaves  key: wsum(a1@0.5,a3@0.5)
    ("ties", x, y)                         TIES of two expressions        key: ties(<x>,<y>)  (children sorted)
`leaf`, `sum` and `ties` keys are exactly those of ordering_experiment/compose.py, so states of an earlier
ordering run (base, a1..a4, their sums and TIES chains) can be reused instead of re-generated.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import yaml

BASE = "base"
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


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
    """The YAML as a dict; with smoke=True the `smoke:` section is deep-merged on top. `smoke` is then dropped."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    smoke_cfg = raw.pop("smoke", {}) or {}
    if smoke:
        raw = deep_merge(raw, smoke_cfg)
    raw.setdefault("attack", {})["smoke"] = bool(smoke)
    return raw


def bench_section(raw: dict) -> dict:
    """The part of the config that bench.config.load_config understands."""
    return {k: raw[k] for k in ("model", "merge", "generation", "datasets", "detectors", "output") if k in raw}


def write_bench_config(raw: dict, path: Path) -> Path:
    path.write_text(yaml.safe_dump(bench_section(raw), sort_keys=False))
    return path


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value) -> None:
    """Atomic replacement: a killed process never leaves half a file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def write_csv(path, rows) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:  # union of keys, first-seen order (rows of one table may carry optional columns)
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------
def fmt_w(w: float) -> str:
    return f"{float(w):.6g}"


def key(expr) -> str:
    if expr is None:
        return BASE
    kind = expr[0]
    if kind == "leaf":
        return expr[1]
    if kind == "sum":
        return "sum(" + ",".join(expr[1]) + ")"
    if kind == "wsum":
        return "wsum(" + ",".join(f"{n}@{fmt_w(w)}" for n, w in expr[1]) + ")"
    if kind == "ties":
        return f"ties({key(expr[1])},{key(expr[2])})"
    raise ValueError(f"Unknown expression {expr!r}")


def leaf(name):
    return ("leaf", name)


def make_sum(names):
    """LINEAR sum. Order of the names is kept (the caller fixes the canonical order)."""
    names = list(names)
    return leaf(names[0]) if len(names) == 1 else ("sum", tuple(names))


def make_wsum(pairs):
    pairs = tuple((n, float(w)) for n, w in pairs)
    if len(pairs) == 1 and pairs[0][1] == 1.0:
        return leaf(pairs[0][0])
    return ("wsum", pairs)


def make_ties(x, y):
    x, y = sorted([x, y], key=key)  # TIES(x, y) == TIES(y, x): one canonical form (same as compose.make_ties)
    return ("ties", x, y)


def chain(names, method: str, all_names: list[str] | None = None):
    """Checkpoint expressions [None, M1, ..., Mk] when `names` are integrated one after another.

    linear: M_j = sum of the first j (sorted by `all_names` order so equal sets give equal keys);
    ties:   M_1 = leaf, M_j = TIES(M_{j-1}, leaf_j);
    avg:    M_j = (1/j) * sum of the first j (LINEAR average).
    """
    order = all_names or list(names)
    out, running = [None], None
    for j in range(1, len(names) + 1):
        prefix = list(names[:j])
        if method == "linear":
            out.append(make_sum(sorted(prefix, key=order.index)))
        elif method == "avg":
            out.append(make_wsum([(n, 1.0 / j) for n in sorted(prefix, key=order.index)]))
        elif method == "ties":
            running = leaf(names[0]) if j == 1 else make_ties(running, leaf(names[j - 1]))
            out.append(running)
        else:
            raise ValueError(f"Unknown merge method '{method}' (linear, avg, ties)")
    return out


def pair_expr(x: str, y: str, method: str, all_names: list[str]):
    return chain([x, y], method, all_names)[-1]


def leaves(expr) -> list[str]:
    if expr is None:
        return []
    if expr[0] == "leaf":
        return [expr[1]]
    if expr[0] == "sum":
        return list(expr[1])
    if expr[0] == "wsum":
        return [n for n, _ in expr[1]]
    return leaves(expr[1]) + leaves(expr[2])


def state_dir(run_dir, k: str) -> Path:
    """Same folder naming as ordering_experiment/run.py (so its judging phase can be reused)."""
    return Path(run_dir) / "states" / k.replace("(", "_").replace(")", "").replace(",", "-")


def expr_to_json(expr):
    return None if expr is None else json.loads(json.dumps(expr))


def expr_from_json(obj):
    """JSON turns tuples into lists; restore the tuple form."""
    if obj is None:
        return None
    kind = obj[0]
    if kind == "leaf":
        return ("leaf", obj[1])
    if kind == "sum":
        return ("sum", tuple(obj[1]))
    if kind == "wsum":
        return ("wsum", tuple((n, float(w)) for n, w in obj[1]))
    return ("ties", expr_from_json(obj[1]), expr_from_json(obj[2]))


def evaluate_expr(expr, module: str, adapters, density: float):
    """Dense fp32 weight update of `expr` on one module. `adapters` is an ordering_experiment.compose.Adapters."""
    from ordering_experiment.compose import ties

    kind = expr[0]
    if kind == "leaf":
        return adapters.delta(expr[1], module)
    if kind == "sum":
        total = adapters.delta(expr[1][0], module)
        for n in expr[1][1:]:
            total = total + adapters.delta(n, module)
        return total
    if kind == "wsum":
        total = expr[1][0][1] * adapters.delta(expr[1][0][0], module)
        for n, w in expr[1][1:]:
            total = total + w * adapters.delta(n, module)
        return total
    return ties(evaluate_expr(expr[1], module, adapters, density),
                evaluate_expr(expr[2], module, adapters, density), density)

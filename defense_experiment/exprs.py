"""Merge expressions with repair nodes. A superset of ordering_experiment/compose.py.

Grammar (the text key is the single source of truth; parse(key(e)) == e):
    a1                       one adapter's delta                       compose: ("leaf", "a1")
    sum(a1,a2,...)           LINEAR sum of adapter deltas              compose: ("sum", (...))
    ties(X,Y)                TIES of two expressions                   compose: ("ties", X, Y)
    plus(X,Y)                LINEAR sum of two arbitrary expressions   new: needed once X is repaired
    rep[method](X)           repair `method` applied to the update X   new

Keys of expressions without repair nodes are identical to the ordering experiment's keys, so tracked states
of that run can be reused verbatim.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from ordering_experiment import compose  # noqa: E402

BASE = "base"


def key(expr) -> str:
    if expr is None:
        return BASE
    if expr[0] == "plus":
        return f"plus({key(expr[1])},{key(expr[2])})"
    if expr[0] == "repair":
        return f"rep[{expr[1]}]({key(expr[2])})"
    if expr[0] == "ties":
        return f"ties({key(expr[1])},{key(expr[2])})"
    return compose.key(expr)


def make_ties(x, y):
    x, y = sorted([x, y], key=key)
    return ("ties", x, y)


def make_plus(x, y, all_names: list[str]):
    """LINEAR integration of y into x. Pure adapter sums stay in compose's ("sum", ...) form."""
    def names(e):
        if e[0] == "leaf":
            return [e[1]]
        if e[0] == "sum":
            return list(e[1])
        return None
    if names(x) is not None and names(y) is not None:
        return compose.make_sum(names(x) + names(y), all_names)
    x, y = sorted([x, y], key=key)
    return ("plus", x, y)


def integrate(current, adapter: str, method: str, all_names: list[str]):
    """Model expression after adding `adapter` to `current` (None = base) with `method` (linear | ties)."""
    leaf = ("leaf", adapter)
    if current is None:
        return leaf
    if method == "linear":
        return make_plus(current, leaf, all_names)
    if method == "ties":
        return make_ties(current, leaf)
    raise ValueError(f"unknown merge method '{method}'")


def repair(method: str, expr):
    if expr is None:
        raise ValueError("cannot repair the base model")
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", method):
        raise ValueError(f"repair name '{method}' may only use letters, digits, '_', '.', '-'")
    return ("repair", method, expr)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse(text: str):
    if text == BASE:
        return None
    expr, pos = _parse(text, 0)
    if pos != len(text):
        raise ValueError(f"trailing text in expression key '{text}' at {pos}")
    return expr


def _split_args(text: str, pos: int):
    """text[pos] == '(' ; returns (list of argument substrings, position after ')')."""
    depth, start, args = 0, pos + 1, []
    for i in range(pos, len(text)):
        c = text[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
            if depth == 0:
                args.append(text[start:i])
                return args, i + 1
        elif c == "," and depth == 1:
            args.append(text[start:i])
            start = i + 1
    raise ValueError(f"unbalanced parentheses in '{text}'")


def _parse(text: str, pos: int):
    m = re.match(r"rep\[([^\]]+)\]\(", text[pos:])
    if m:
        args, end = _split_args(text, pos + m.end() - 1)
        return ("repair", m.group(1), parse(args[0])), end
    m = re.match(r"(sum|ties|plus)\(", text[pos:])
    if m:
        args, end = _split_args(text, pos + m.end() - 1)
        if m.group(1) == "sum":
            return ("sum", tuple(args)), end
        return (m.group(1), parse(args[0]), parse(args[1])), end
    m = re.match(r"[A-Za-z0-9_.\-]+", text[pos:])
    if not m:
        raise ValueError(f"cannot parse expression key '{text}' at {pos}")
    return ("leaf", m.group(0)), pos + m.end()


def repair_nodes(expr) -> list:
    """Repair sub-expressions, innermost first (they must be fitted in this order)."""
    if expr is None or expr[0] in ("leaf", "sum"):
        return []
    if expr[0] == "repair":
        return repair_nodes(expr[2]) + [expr]
    return repair_nodes(expr[1]) + repair_nodes(expr[2])


def is_repaired(expr) -> bool:
    return bool(repair_nodes(expr))


# ---------------------------------------------------------------------------
# Folder names
# ---------------------------------------------------------------------------
def ordering_state_dir(run_dir: Path, k: str) -> Path:
    """Folder of a model in an ordering-experiment run (same mapping as ordering_experiment/run.py)."""
    return Path(run_dir) / "states" / k.replace("(", "_").replace(")", "").replace(",", "-")


def state_dir(run_dir: Path, k: str) -> Path:
    """Folder of a model in this experiment's run: readable prefix + hash (the readable part is lossy)."""
    readable = re.sub(r"[^A-Za-z0-9_.\-]+", "_", k)[:80].strip("_") or "x"
    return Path(run_dir) / "states" / f"{readable}__{hashlib.sha1(k.encode()).hexdigest()[:8]}"

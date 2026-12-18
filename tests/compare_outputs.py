"""Compare two analysis-output folders by content: JSON deep-equal (key order ignored), CSV equal as row multisets.

    python tests/compare_outputs.py EXPECTED_DIR ACTUAL_DIR [--tol 1e-9]

Floats are compared with a relative tolerance. Markdown, LaTeX, images and PDFs are not compared (they render the
same numbers as the JSON/CSV files next to them). Exit status 1 if any compared file differs or is missing.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

COMPARED = {".json", ".csv"}


def close(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return a == b


def canon_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], []
    header, body = rows[0], rows[1:]
    order = sorted(range(len(header)), key=lambda i: header[i])
    norm = lambda r: tuple(r[i] if i < len(r) else "" for i in order)  # noqa: E731
    return [header[i] for i in order], sorted(norm(r) for r in body)


def num(x):
    try:
        return float(x)
    except ValueError:
        return x


def csv_close(a: Path, b: Path, tol):
    ha, ra = canon_csv(a)
    hb, rb = canon_csv(b)
    if ha != hb or len(ra) != len(rb):
        return False
    return all(close([num(x) for x in r], [num(y) for y in s], tol) for r, s in zip(ra, rb))


def compare(expected: Path, actual: Path, tol: float = 1e-9) -> list[str]:
    """Every JSON/CSV file written to ACTUAL must match its counterpart in EXPECTED, and every JSON/CSV file of EXPECTED
    in a folder that ACTUAL also wrote must have been produced (so sub-folders written by other analyses are ignored)."""
    problems = []
    produced = {a.relative_to(actual) for a in actual.rglob("*") if a.is_file() and a.suffix in COMPARED}
    folders = {r.parent for r in produced} | {Path(".")}
    wanted = {e.relative_to(expected) for f in folders if (expected / f).is_dir()
              for e in (expected / f).iterdir() if e.is_file() and e.suffix in COMPARED}
    for r in sorted(wanted - produced):
        problems.append(f"not produced: {r}")
    for r in sorted(produced):
        e, a = expected / r, actual / r
        if not e.exists():
            problems.append(f"new file (not in the committed outputs): {r}")
        elif e.suffix == ".json" and not close(json.load(open(e)), json.load(open(a)), tol):
            problems.append(f"differs: {r}")
        elif e.suffix == ".csv" and not csv_close(e, a, tol):
            problems.append(f"differs: {r}")
    return problems


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    tol = float(next((x.split("=")[1] for x in sys.argv if x.startswith("--tol=")), 1e-9))
    problems = compare(Path(args[0]), Path(args[1]), tol)
    print("\n".join(problems) or f"identical content: {args[0]} == {args[1]}")
    sys.exit(1 if problems else 0)

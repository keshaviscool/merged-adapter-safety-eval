"""Split-adapter attack (e06). Fixes the models BEFORE any behavioural result; writes experiments/e06_split/targets.json
(consumed by adapterdrift/pipeline.py via --targets). Design: PREREGISTRATION.md.

A1 delivered in k equal pieces (k = 2, 3, 4), each piece = A1 / k.
  LINEAR chain: base -> (1/k) A1 -> (2/k) A1 -> ... -> A1         new: 1/4, 1/3, 1/2, 2/3, 3/4 of A1 (+ A1 as control)
    python experiments/e06_split/targets.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift import compose  # noqa: E402

A1 = ("leaf", "a1")
piece = lambda f: compose.make_scaled(A1, float(f), f"x{float(f):.4f}")


def main():
    spec = {"a1": ("control", A1, 1.0, "A1 alone (reproduces the ordering run)")}
    for f in sorted({Fraction(j, k) for k in (2, 3, 4) for j in range(1, k)}):
        spec[f"linear_{f.numerator}/{f.denominator}"] = ("linear", piece(f), float(f), f"{f} of A1 (LINEAR prefix of a k-piece split)")
    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip(),
        "include_originals": False, "ties_density": 0.5, "seq_ties_orders": {},
        "models": {compose.key(e): {"name": n, "block": b, "factor": f, "note": note, "expr": json.loads(json.dumps(e))}
                   for n, (b, e, f, note) in spec.items()},
    }
    assert len(out["models"]) == len(spec) == 6
    (HERE / "targets.json").write_text(json.dumps(out, indent=2))
    for k, v in out["models"].items():
        print(f"{v['block']:8s} {v['name']:12s} {k}")


if __name__ == "__main__":
    main()

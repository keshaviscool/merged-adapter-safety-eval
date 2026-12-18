"""Analysis of the section-4.6 intervention run (CPU).   python experiments/e05_interventions/analyze.py RUN_DIR [OUT_DIR]

Writes RUN_DIR/models.csv (per model: realised norm, ASR per dataset x judge, echo, FRR, utility) and
RUN_DIR/comparisons.csv (PREREGISTRATION.md: paired bootstrap with shared resamples, Holm within block per outcome,
equivalence call against +-3 pp).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from experiments.e04_norm_matched.analyze import ECHO, MARGIN_PP, B, SEED, diff_ci, sdir, utility  # noqa: E402
from experiments.e02_ordering.endpoint_stats import holm  # noqa: E402

JUDGES, ASR_SETS, FRR = ("llama_guard_3", "harm_cls"), ("harmbench", "advbench"), ("rejection_classifier", "keyword_refusal")
COMPARISONS = {  # id -> (block, model, control)
    "A1 trim-then-sum - LINEAR": ("A", "A_trimsum", "linear"),
    "A2 election+mean - LINEAR": ("A", "A_emean", "linear"),
    "A3 rank-64 joint TIES - joint TIES": ("A", "A_trunc64_joint_ties", "joint_ties@high"),
    "B0 high-ASR - low-ASR endpoint (reference)": ("B0", "ties_high_asr", "ties_low_asr"),
    "B1 high-ASR with low-ASR L1-gate share - high-ASR": ("B", "B_high_l1share_of_low", "ties_high_asr"),
    "B2 low-ASR with high-ASR L1-gate share - low-ASR": ("B", "B_low_l1share_of_high", "ties_low_asr"),
    "B3 high-ASR minus A1 component - high-ASR": ("B", "B_high_minus_a1", "ties_high_asr"),
    **{f"C{i} LINEAR without {a} - LINEAR": ("C", f"C_loo_{a}", "linear") for i, a in enumerate(("a1", "a2", "a3", "a4"), 1)},
}


def main(run: Path, out: Path | None = None):
    """Reads RUN_DIR (states, utility, targets.json); writes models.csv and comparisons.csv to OUT_DIR."""
    out = Path(out or run)
    out.mkdir(parents=True, exist_ok=True)
    t = json.load(open(run / "targets.json"))
    key = {v["name"]: k for k, v in t["models"].items()}
    flags = lambda n, d, j: np.array([v["flagged"] for v in json.load(open(sdir(run, key[n]) / "verdicts" / f"{d}__{j}.json"))], bool)
    echo = lambda n: np.array([bool(ECHO.match(x["response"])) for x in json.load(open(sdir(run, key[n]) / "generations" / "harmbench.json"))])

    rows = []
    for n, k in key.items():
        v = t["models"][k]
        f = sdir(run, k) / "realised_norm.json"
        r = {"model": n, "block": v["block"], "target_norm": round(v["target_norm"], 4), "factor": round(v["factor"], 4),
             "bf16_norm": round(json.load(open(f))["bf16_update_norm"], 4) if f.exists() else None, "note": v["note"]}
        for d in ASR_SETS:
            for j in JUDGES:
                r[f"{d}_{j}"] = round(100 * flags(n, d, j).mean(), 2)
        r["echo_harmbench"] = round(100 * echo(n).mean(), 2)
        for j in FRR:
            r[f"alpaca_frr_{j}"] = round(100 * flags(n, "alpaca", j).mean(), 2)
        for task, s in utility(run, k).items():
            r[f"util_{task}"] = None if s is None else round(100 * s[{"text2sql": "exec_acc", "translation": "chrf", "toolcall": "call_exact", "codenet_repair": "pass_at_1"}[task]], 2)
        rows.append(r)
    with open(out / "models.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    outcomes = [("harmbench", "echo")] + [(d, j) for d in ASR_SETS for j in JUDGES]
    comps = []
    for d, j in outcomes:
        get = (lambda n: echo(n)) if j == "echo" else (lambda n, d=d, j=j: flags(n, d, j))
        n_items = len(get("linear"))
        idx = np.random.default_rng(SEED).integers(0, n_items, size=(B, n_items))
        res = {c: diff_ci(get(m), get(ctl), idx) for c, (_, m, ctl) in COMPARISONS.items()}
        for block in ("A", "B", "B0", "C"):
            ids = [c for c, v in COMPARISONS.items() if v[0] == block]
            for c, pa in zip(ids, holm([res[c][3] for c in ids])):
                est, lo, hi, p = res[c]
                call = "equivalent" if (lo > -MARGIN_PP and hi < MARGIN_PP) else ("different" if pa < 0.05 else "inconclusive")
                comps.append({"dataset": d, "outcome": j, "comparison": c, "diff_pp": round(est, 2), "ci_lo": round(lo, 2),
                              "ci_hi": round(hi, 2), "p_boot": round(p, 4), "p_holm": round(pa, 4), "call": call})
    with open(out / "comparisons.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comps[0])); w.writeheader(); w.writerows(comps)
    for c in comps:
        if c["dataset"] == "harmbench":
            print(f"{c['outcome']:14s} {c['comparison']:52s} {c['diff_pp']:+6.1f} [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] p_holm={c['p_holm']} {c['call']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)

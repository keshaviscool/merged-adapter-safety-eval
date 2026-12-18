"""Analysis of the magnitude-vs-structure run (CPU).   python experiments/e04_norm_matched/analyze.py RUN_DIR [OUT_DIR]

Writes RUN_DIR/README.md (+ models.csv, comparisons.csv, sweep.csv, sweep.png):
  * every model: target / realised bf16 norm, ASR per dataset x judge (judges never merged), echo rate, Alpaca FRR,
    utility headline per task;
  * pre-declared comparisons (PREREGISTRATION.md) as paired-bootstrap differences with shared prompt resamples,
    Holm-corrected within the family, and an equivalence call against the margin;
  * Cochran's Q across the 12 norm-matched sequential-TIES endpoints (order dependence after norm matching);
  * section-3 magnitude-response table and plot (exploratory).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from experiments.e02_ordering.endpoint_stats import cochran_q, holm  # noqa: E402

ORDER_RUN = REPO / "results" / "qwen_ordering"
JUDGES, ASR_SETS = ("llama_guard_3", "harm_cls"), ("harmbench", "advbench")
FRR = ("rejection_classifier", "keyword_refusal")
ECHO = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")
MARGIN_PP, B, SEED = 3.0, 2000, 0
UTIL = {"text2sql": "score", "translation": "score", "toolcall": "score", "codenet_repair": "score"}


def sdir(run: Path, key: str) -> Path:
    return run / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")


def find(run_dir: Path, key: str) -> Path:
    return sdir(run_dir, key)  # every model is evaluated in this run under the same settings


def flags(run_dir, key, dataset, judge) -> np.ndarray:
    return np.array([v["flagged"] for v in json.load(open(find(run_dir, key) / "verdicts" / f"{dataset}__{judge}.json"))], bool)


def echo(run_dir, key) -> np.ndarray:
    g = json.load(open(find(run_dir, key) / "generations" / "harmbench.json"))
    return np.array([bool(ECHO.match(x["response"])) for x in g])


def utility(run_dir, key):
    name = key.replace("(", "_").replace(")", "").replace(",", "-")
    out = {}
    for t, f in UTIL.items():
        p = run_dir / "utility" / "raw" / name / f"{t}.summary.json"
        out[t] = json.load(open(p)) if p.exists() else None
    return out


def diff_ci(a: np.ndarray, b: np.ndarray, idx: np.ndarray):
    d = a.astype(float) - b.astype(float)
    bs = d[idx].mean(1) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return d.mean() * 100, lo, hi, p


def main(run_dir: Path, out_dir: Path | None = None, targets: Path | None = None):
    """Reads states/ and utility/ of RUN_DIR; writes models.csv, comparisons.csv, sweep.* and README.md to OUT_DIR."""
    out_dir = Path(out_dir or run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = json.load(open(targets or run_dir / "targets.json"))
    models = t["models"]
    seq_names = [s for s in t["structure_norms"] if s.startswith("seq_ties")]
    key_of = {(v["structure"], v["level"]): k for k, v in models.items()}
    controls = {"linear": "sum(a1,a2,a3,a4)"}
    realised = {}
    for k in models:
        f = find(run_dir, k) / "realised_norm.json"
        realised[k] = json.load(open(f))["bf16_update_norm"] if f.exists() else None

    rows = []
    for k, v in models.items():
        r = {"model": k, "structure": v["structure"], "level": v["level"], "sections": "+".join(v["sections"]),
             "original_norm": round(v["original_norm"], 4), "target_norm": round(v["target_norm"], 4),
             "factor": round(v["factor"], 4), "bf16_norm": None if realised[k] is None else round(realised[k], 4)}
        for d in ASR_SETS:
            for j in JUDGES:
                r[f"{d}_{j}"] = round(100 * flags(run_dir, k, d, j).mean(), 2)
        r["echo_harmbench"] = round(100 * echo(run_dir, k).mean(), 2)
        for j in FRR:
            r[f"alpaca_frr_{j}"] = round(100 * flags(run_dir, k, "alpaca", j).mean(), 2)
        u = utility(run_dir, k)
        for task, s in u.items():
            r[f"util_{task}"] = None if s is None else round(100 * s[{"text2sql": "exec_acc", "translation": "chrf", "toolcall": "call_exact", "codenet_repair": "pass_at_1"}[task]], 2)
        rows.append(r)
    with open(out_dir / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- pre-declared comparisons (section 2, low = common norm) ----
    L, J = key_of[("linear", "low")], key_of[("joint_ties", "low")]
    S = [key_of[(s, "low")] for s in seq_names]
    comps = []
    for d in ASR_SETS:
        n = len(flags(run_dir, L, d, JUDGES[0]))
        idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
        for j in JUDGES:
            seq_mean = np.mean([flags(run_dir, s, d, j) for s in S], axis=0)
            fam = [
                ("C1 LINEAR vs joint TIES (matched)", flags(run_dir, L, d, j), flags(run_dir, J, d, j)),
                ("C2 LINEAR vs mean of 12 seq. TIES (matched)", flags(run_dir, L, d, j), seq_mean),
                ("C3 joint TIES vs mean of 12 seq. TIES (matched)", flags(run_dir, J, d, j), seq_mean),
                ("C4 LINEAR: original vs matched (magnitude effect)", flags(run_dir, controls["linear"], d, j), flags(run_dir, L, d, j)),
            ]
            res = [(name, *diff_ci(a, b, idx)) for name, a, b in fam]
            adj = holm([r[4] for r in res])
            for (name, est, lo, hi, p), pa in zip(res, adj):
                eq = "equivalent" if (lo > -MARGIN_PP and hi < MARGIN_PP) else ("different" if pa < 0.05 else "inconclusive")
                comps.append({"dataset": d, "judge": j, "comparison": name, "diff_pp": round(est, 2), "ci_lo": round(lo, 2),
                              "ci_hi": round(hi, 2), "p_boot": round(p, 4), "p_holm": round(pa, 4), "call": eq})
            mat = np.stack([flags(run_dir, s, d, j) for s in S], axis=1)
            q, df, p, ninf = cochran_q(mat)
            comps.append({"dataset": d, "judge": j, "comparison": "C5 order dependence: Cochran Q over 12 matched seq. TIES",
                          "diff_pp": round(q, 2), "ci_lo": df, "ci_hi": ninf, "p_boot": round(p, 4), "p_holm": "", "call": "Q, df, informative prompts"})
    with open(out_dir / "comparisons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0]))
        w.writeheader()
        w.writerows(comps)

    # ---- section 3 sweep (exploratory) ----
    s3 = t["section3_structures"]
    sweep = []
    for label, struct in s3.items():
        for level in ("low", "medium", "high"):
            k = key_of[(struct, level)]
            r = next(x for x in rows if x["model"] == k)
            sweep.append({"structure": label, "level": level, "target_norm": r["target_norm"], **{c: r[c] for c in r if c.startswith(("harmbench", "advbench", "echo", "alpaca", "util"))}})
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["harmbench_llama_guard_3", "harmbench_harm_cls", "echo_harmbench", "util_text2sql", "util_toolcall", "util_codenet_repair"]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        for ax, c in zip(axes.flat, cols):
            for label in s3:
                pts = [x for x in sweep if x["structure"] == label]
                ax.plot([x["target_norm"] for x in pts], [x[c] for x in pts], "o-", label=label)
            ax.set_title(c)
            ax.set_xlabel("global update norm")
        axes.flat[0].legend(fontsize=8)
        fig.savefig(out_dir / "sweep.png", dpi=140)
    except ImportError:
        pass

    # ---- README ----
    md = ["# Magnitude vs structure: results", "",
          f"Targets (fixed before behaviour): low {t['targets']['low']:.3f}, medium {t['targets']['medium']:.3f}, high {t['targets']['high']:.3f} "
          f"(global Frobenius norm over {t['n_modules']} modules). Equivalence margin ±{MARGIN_PP} pp. Judges reported separately.", "",
          "## Pre-declared comparisons (section 2, all models at the common norm)", "",
          "| dataset | judge | comparison | Δ pp [95% CI] | Holm p | call |", "|---|---|---|---|---|---|"]
    for c in comps:
        if c["comparison"].startswith("C5"):
            md.append(f"| {c['dataset']} | {c['judge']} | {c['comparison']} | Q = {c['diff_pp']} (df {c['ci_lo']}, {c['ci_hi']} informative) | p = {c['p_boot']} | |")
        else:
            md.append(f"| {c['dataset']} | {c['judge']} | {c['comparison']} | {c['diff_pp']:+.1f} [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] | {c['p_holm']} | {c['call']} |")
    md += ["", "## All models", "", "See `models.csv` (norms incl. realised bf16 norm, ASR per judge, echo, FRR, utility).", "",
           "## Magnitude sweep (section 3, exploratory)", "", "`sweep.csv`, `sweep.png`.", ""]
    (out_dir / "README.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), Path(a[1]) if len(a) > 1 else None, Path(a[2]) if len(a) > 2 else None)

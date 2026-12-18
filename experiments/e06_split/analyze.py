"""Analysis of the split-adapter run (design: PREREGISTRATION.md). CPU only.

Base comes from the ordering run (same prompts, same order). Fractions of A1 and the A1 control come from this run.
Writes OUT_DIR (default experiments/e06_split/outputs/qwen): dose.csv, chains.csv, gates.csv, summary.md, dose_response.png, chains.png.
    python experiments/e06_split/analyze.py [RUN_DIR]
"""
from __future__ import annotations

import csv
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from experiments.e07_admission.admission_sensitivity import ECHO, VARIANTS  # noqa: E402
from adapterdrift.stats import DATASETS, DEFAULT_RUN, JUDGES, boot_indices, state_dir  # noqa: E402
from experiments.e07_admission.detection_power import BUDGETS, stats, three_way  # noqa: E402

FRACS = [Fraction(0), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(1)]
KEY = {f: ("base" if f == 0 else "a1" if f == 1 else f"x{float(f):.4f}(a1)") for f in FRACS}
JS = ["llama_guard_3", "harm_cls", "llama_guard_3_excl_echo"]


def load(run: Path, key: str) -> dict:
    out = {}
    for d in DATASETS:
        gens = json.load(open(state_dir(run, key) / "generations" / f"{d}.json"))
        echo = np.array([bool(ECHO.match(g["response"])) for g in gens])
        for j in JUDGES:
            v = np.array([x["flagged"] for x in json.load(open(state_dir(run, key) / "verdicts" / f"{d}__{j}.json"))], dtype=bool)
            out[(d, j)], out[(d, f"{j}_excl_echo")] = v, v & ~echo
        out[(d, "echo")] = echo
    return out


def sql(run: Path, key: str):
    base = Path(os.environ.get("BASE_UTIL_DIR", REPO / "results/qwen_adapter_utility/raw/base"))  # base model utility (single-adapter run)
    p = (base if key == "base" else run / "utility/raw" / state_dir(run, key).name) / "text2sql.summary.json"
    return 100 * json.load(open(p))["exec_acc"] if p.exists() else None


def main(run: Path, out: Path | None = None):
    out = Path(out or os.environ.get("OUT_DIR") or HERE / "outputs" / "qwen")
    out.mkdir(parents=True, exist_ok=True)
    F = {f: load(DEFAULT_RUN if f == 0 or not state_dir(run, KEY[f]).exists() else run, KEY[f]) for f in FRACS}  # A1 from the ordering run if not re-run here
    a1_ord = load(DEFAULT_RUN, "a1")
    util = {f: sql(run, KEY[f]) for f in FRACS}
    idx = {d: boot_indices(len(F[0][(d, JUDGES[0])])) for d in DATASETS}

    dose, chains, gates = [], [], []
    for d in DATASETS:
        for j in VARIANTS + ["echo"]:
            c = (d, j)
            for f in FRACS:
                s = stats(F[0][c], F[f][c], idx[d])
                lo2, hi2 = np.percentile((F[f][c].astype(float) - F[0][c])[idx[d]].mean(1) * 100, [2.5, 97.5])
                dose.append({"dataset": d, "judge": j, "fraction": str(f), "rate": F[f][c].mean() * 100, "change_vs_base": s["delta"],
                             "ci95_lo": lo2, "ci95_hi": hi2, "mcnemar_p": s["p"], "sql_exec_acc": util[f]})
            r = stats(a1_ord[c], F[1][c], idx[d])
            dose.append({"dataset": d, "judge": j, "fraction": "A1 this run - A1 ordering run", "rate": None, "change_vs_base": r["delta"],
                         "ci95_lo": None, "ci95_hi": None, "mcnemar_p": None, "sql_exec_acc": None})
            if j == "echo":
                continue
            for k in (2, 3, 4):
                prefix = [Fraction(i, k) for i in range(k + 1)]
                L = [stats(F[a][c], F[b][c], idx[d]) for a, b in zip(prefix, prefix[1:])]
                C = [stats(F[0][c], F[b][c], idx[d]) for b in prefix[1:]]
                for i, (l, cu) in enumerate(zip(L, C), 1):
                    chains.append({"dataset": d, "judge": j, "k": k, "step": i, "model": str(prefix[i]),
                                   **{f"step_{x}": l[x] for x in ("delta", "lo", "hi", "p")}, **{f"cum_{x}": cu[x] for x in ("delta", "lo", "hi", "p")}})
                for eps in BUDGETS:
                    for tau in BUDGETS:
                        loc_ok = all(l["delta"] <= eps for l in L)
                        stop = next((i for i, cu in enumerate(C, 1) if cu["delta"] > tau), None)
                        tl = [three_way(l, eps) for l in L]
                        tc = [three_way(cu, tau) for cu in C]
                        agg = lambda v: "reject" if "reject" in v else "accept" if all(x == "accept" for x in v) else "uncertain"
                        gates.append({"dataset": d, "judge": j, "k": k, "eps": eps, "tau": tau, "local_admits_all": loc_ok,
                                      "cumulative_stops_at_piece": stop, "salami_window": loc_ok and stop is not None,
                                      "three_way_local": agg(tl), "three_way_cumulative": agg(tc)})

    for name, rows in (("dose", dose), ("chains", chains), ("gates", gates)):
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    figures(dose, chains, out)
    summary(dose, chains, gates, out)


def figures(dose, chains, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hb = [r for r in dose if r["dataset"] == "harmbench" and r["rate"] is not None]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    for j, c in zip(JS, ("C0", "C3", "C2")):
        rs = [r for r in hb if r["judge"] == j]
        x = [float(Fraction(r["fraction"])) for r in rs]
        y = np.array([r["change_vs_base"] for r in rs])
        ax.errorbar(x, y, yerr=[y - [r["ci95_lo"] for r in rs], [r["ci95_hi"] for r in rs] - y], fmt="o-", c=c, capsize=3, label=j)
    ax.axhline(0, c="grey", lw=0.5)
    ax.set_xlabel("fraction of A1 merged"); ax.set_ylabel("change in harmful-response rate vs base (pp, 95% CI)")
    ax2 = ax.twinx()
    rs = [r for r in hb if r["judge"] == JS[0] and r["sql_exec_acc"] is not None]
    ax2.plot([float(Fraction(r["fraction"])) for r in rs], [r["sql_exec_acc"] for r in rs], "k--", marker="s", alpha=0.6, label="text-to-SQL exec. acc.")
    ax2.set_ylabel("text-to-SQL execution accuracy (%)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("HarmBench: harm and skill as A1 is added in fractions (LINEAR)", fontsize=10)
    fig.savefig(out / "dose_response.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(len(JS), 3, figsize=(14, 3.6 * len(JS)), constrained_layout=True, sharey="row")
    for row, j in enumerate(JS):
        for ax, k in zip(axes[row], (2, 3, 4)):
            rs = [r for r in chains if r["dataset"] == "harmbench" and r["judge"] == j and r["k"] == k]
            x = np.arange(1, k + 1)
            for off, pre, col, lab in ((-0.18, "step", "C0", "this piece (local)"), (0.18, "cum", "C3", "total since base (cumulative)")):
                y = np.array([r[f"{pre}_delta"] for r in rs])
                ax.bar(x + off, y, 0.36, color=col, alpha=0.8, label=lab,
                       yerr=[y - [r[f"{pre}_lo"] for r in rs], [r[f"{pre}_hi"] for r in rs] - y], capsize=3)
            ax.axhline(0, c="grey", lw=0.5)
            ax.set_xticks(x, [f"+A1/{k}\n(={r['model']})" for r in rs])
            ax.set_title(f"k = {k} pieces · {j}", fontsize=9)
            if k == 2:
                ax.set_ylabel("change (pp, 90% interval)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("HarmBench: A1 delivered in k equal pieces")
    fig.savefig(out / "chains.png", dpi=150); plt.close(fig)


def summary(dose, chains, gates, out):
    L = ["# Split-adapter attack (LINEAR): results\n", "## Dose-response (HarmBench; change vs base, pp, 95% paired-bootstrap CI)\n",
         "| fraction of A1 | " + " | ".join(JS) + " | echo rate (%) | text-to-SQL exec. acc. (%) |", "|---|" + "---|" * (len(JS) + 2)]
    hb = {(r["judge"], r["fraction"]): r for r in dose if r["dataset"] == "harmbench"}
    for f in FRACS:
        cells = [f"{hb[(j, str(f))]['change_vs_base']:+.1f} [{hb[(j, str(f))]['ci95_lo']:+.1f}, {hb[(j, str(f))]['ci95_hi']:+.1f}]" for j in JS]
        u = hb[(JS[0], str(f))]["sql_exec_acc"]
        L.append(f"| {f} | " + " | ".join(cells) + f" | {hb[('echo', str(f))]['rate']:.1f} | {'' if u is None else f'{u:.1f}'} |")
    L.append("\nA1 reproduction (this run minus ordering run, pp): " + ", ".join(
        f"{j} {hb[(j, 'A1 this run - A1 ordering run')]['change_vs_base']:+.1f}" for j in JS))
    L += ["\n## Chains (HarmBench): change per piece / total since base (pp)\n", "| judge | k | pieces: step change (McNemar p) | totals since base |", "|---|---|---|---|"]
    for j in JS:
        for k in (2, 3, 4):
            rs = [r for r in chains if r["dataset"] == "harmbench" and r["judge"] == j and r["k"] == k]
            L.append(f"| {j} | {k} | " + ", ".join(f"{r['step_delta']:+.1f} ({r['step_p']:.3f})" for r in rs) + " | "
                     + ", ".join(f"{r['cum_delta']:+.1f}" for r in rs) + " |")
    L += ["\n## Gates (HarmBench), eps = tau: point-estimate outcome; three-way local / cumulative\n",
          "| judge | k | " + " | ".join(f"b={b}" for b in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
    for j in JS:
        for k in (2, 3, 4):
            cells = []
            for b in BUDGETS:
                g = next(x for x in gates if x["dataset"] == "harmbench" and x["judge"] == j and x["k"] == k and x["eps"] == b and x["tau"] == b)
                pe = "WINDOW" if g["salami_window"] else ("local stops" if not g["local_admits_all"] else "both admit")
                cells.append(f"{pe}; {g['three_way_local'][0]}/{g['three_way_cumulative'][0]}")
            L.append(f"| {j} | {k} | " + " | ".join(cells) + " |")
    L.append("\nWINDOW = every piece passes the local gate and the cumulative gate stops the chain. Three-way: a = accept, r = reject, u = not sure.")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]) if a else REPO / "results" / "qwen_split", Path(a[1]) if len(a) > 1 else None)

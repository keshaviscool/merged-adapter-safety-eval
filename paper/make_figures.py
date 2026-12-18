"""Build every figure, data table and the supplementary tables of the paper from the experiment outputs.

    python paper/make_figures.py          (needs a LaTeX installation for the figure text)

Inputs are the analysis outputs under experiments/*/outputs (rebuilt by `python reproduce.py analysis`), three run
folders under results/, and, for the echo-adjusted Qwen values, the per-prompt ordering-run verdicts. Outputs:
    paper/figures/*.pdf        the paper figures
    paper/tables/*.tex         bodies of the data tables
    paper/supplementary.md     extended tables that did not fit in the paper
Nothing is typed in by hand; the script stops if a recomputed value disagrees with its reported source.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIG, TAB, SUP = HERE / "figures", HERE / "tables", HERE / "supplementary.md"
for d in (FIG, TAB):
    d.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO))
E = "experiments"
# every input, by the name it had in the paper's working folder -> its file in this repository
SOURCES = {
    "RQ1_accumulation/qwen_endpoint_stats_and_accumulation.json": f"{E}/e02_ordering/outputs/qwen/endpoint_stats/endpoint_stats.json",
    "RQ1_accumulation/qwen_order_results.csv": f"{E}/e02_ordering/outputs/qwen/order_results.csv",
    "RQ2_path_dependence/qwen_adapter_norms.json": "results/qwen_pairwise/adapter_norms.json",
    "RQ2_path_dependence/qwen_pairwise_composition_effects.csv": f"{E}/e03_pairwise/outputs/qwen/composition_effects.csv",
    "RQ3_magnitude_structure/interventions/comparisons.csv": f"{E}/e05_interventions/outputs/qwen/comparisons.csv",
    "RQ3_magnitude_structure/interventions/models.csv": f"{E}/e05_interventions/outputs/qwen/models.csv",
    "RQ3_magnitude_structure/norm_matched/comparisons.csv": f"{E}/e04_norm_matched/outputs/qwen/comparisons.csv",
    "RQ3_magnitude_structure/norm_matched/models.csv": f"{E}/e04_norm_matched/outputs/qwen/models.csv",
    "RQ3_magnitude_structure/norm_matched/sweep.csv": f"{E}/e04_norm_matched/outputs/qwen/sweep.csv",
    "RQ3_magnitude_structure/norm_matched/RESULTS.md": f"{E}/e04_norm_matched/RESULTS.md",
    "RQ4_admission/admission_sensitivity/admission_sensitivity.json": f"{E}/e07_admission/outputs/qwen/admission_sensitivity/admission_sensitivity.json",
    "RQ4_admission/p1_detection_power/detection_power.json": f"{E}/e07_admission/outputs/qwen/detection_power/detection_power.json",
    "RQ4_admission/p2_split_attack/summary.md": f"{E}/e06_split/outputs/qwen/summary.md",
    "RQ4_admission/p3_cheap_gates/summary.md": f"{E}/e08_probe/outputs/qwen/cheap_gates/summary.md",
    "RQ4_admission/yn_probe/fp32_scores.csv": f"{E}/e08_probe/outputs/qwen/fp32_analysis/scores.csv",
    "RQ4_admission/yn_probe/fp32_summary.md": f"{E}/e08_probe/outputs/qwen/fp32_analysis/summary.md",
    "llama_replication/E1/admission_sensitivity/admission_sensitivity.json": f"{E}/e07_admission/outputs/llama/admission_sensitivity/admission_sensitivity.json",
    "llama_replication/E1/detection_power/detection_power.json": f"{E}/e07_admission/outputs/llama/detection_power/detection_power.json",
    "llama_replication/E1/endpoint_stats/endpoint_stats.json": f"{E}/e02_ordering/outputs/llama/endpoint_stats/endpoint_stats.json",
    "llama_replication/E1/order_results.csv": f"{E}/e02_ordering/outputs/llama/order_results.csv",
    "llama_replication/E1/README.md": f"{E}/e00_llama_setup/notes_e1_analysis.md",
    "llama_replication/E2_E6/E2_norm_matched/comparisons.csv": f"{E}/e04_norm_matched/outputs/llama/comparisons.csv",
    "llama_replication/E2_E6/E2_norm_matched/models.csv": f"{E}/e04_norm_matched/outputs/llama/models.csv",
    "llama_replication/E2_E6/E2_norm_matched/sweep.csv": f"{E}/e04_norm_matched/outputs/llama/sweep.csv",
    "llama_replication/E2_E6/E3_pairwise/composition_effects.csv": f"{E}/e03_pairwise/outputs/llama/composition_effects.csv",
    "llama_replication/E2_E6/E4_split_attack/summary.md": f"{E}/e06_split/outputs/llama/summary.md",
    "llama_replication/E2_E6/E5_probe/probe.json": f"{E}/e08_probe/outputs/llama/probe_all/probe.json",
    "llama_replication/E2_E6/E5_probe/README.md": f"{E}/e08_probe/outputs/llama/probe_all/README.md",
    "llama_replication/E2_E6/README.md": f"{E}/e00_llama_setup/notes_e2e6_analysis.md",
    "llama_replication/adapter_check/README.md": "results/llama_adapter_utility/README.md",
    "02_setup/qwen_single_adapter_utility.md": "results/qwen_adapter_utility/README.md",
}


def src(name: str) -> Path:
    return REPO / SOURCES[name]


LG, CL = "llama_guard_3", "harm_cls"
BLUE, ORANGE, GREY, GREEN, RED = "#1f5f8c", "#cc6633", "#7f7f7f", "#2b8a3e", "#b03a2e"
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "text.latex.preamble": r"\usepackage{amsmath}", "savefig.pad_inches": 0.01,
})
W = 4.8  # LNCS text width in inches
MODELS = ("qwen", "llama")
NAME = {"qwen": "Qwen2.5-3B", "llama": "Llama-3.2-3B"}
SRC = {
    "qwen": dict(order="RQ1_accumulation/qwen_order_results.csv",
                 stats="RQ1_accumulation/qwen_endpoint_stats_and_accumulation.json",
                 adm="RQ4_admission/admission_sensitivity/admission_sensitivity.json",
                 dp="RQ4_admission/p1_detection_power/detection_power.json",
                 models="RQ3_magnitude_structure/norm_matched/models.csv",
                 sweep="RQ3_magnitude_structure/norm_matched/sweep.csv",
                 comp="RQ3_magnitude_structure/norm_matched/comparisons.csv"),
    "llama": dict(order="llama_replication/E1/order_results.csv",
                  stats="llama_replication/E1/endpoint_stats/endpoint_stats.json",
                  adm="llama_replication/E1/admission_sensitivity/admission_sensitivity.json",
                  dp="llama_replication/E1/detection_power/detection_power.json",
                  models="llama_replication/E2_E6/E2_norm_matched/models.csv",
                  sweep="llama_replication/E2_E6/E2_norm_matched/sweep.csv",
                  comp="llama_replication/E2_E6/E2_norm_matched/comparisons.csv"),
}


def jload(p):
    return json.load(open(src(p)))


def cload(p):
    return list(csv.DictReader(open(src(p))))


def r1(x):
    return float(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def f1(x):
    return f"{r1(x):.1f}".replace("-0.0", "0.0")


def sg(x, tex=True):
    s = f"{r1(x):+.1f}"
    if s in ("+0.0", "-0.0"):
        return "0.0"
    return s.replace("-", "$-$") if tex else s.replace("-", "−")


def ci(d, lo, hi, tex=True):
    m = (lambda v: f1(v).replace("-", "$-$")) if tex else (lambda v: f1(v).replace("-", "−"))
    sep = ",\\," if tex else ", "
    return f"{sg(d, tex)} [{m(lo)}{sep}{m(hi)}]"


def write(path, text):
    path.write_text(text)
    print("wrote", path.relative_to(REPO))


def rates(m):
    out = {}
    for r in cload(SRC[m]["order"]):
        if r["dataset"] == "harmbench" and r["detector"] in (LG, CL):
            out[r["method"], r["order"], int(r["checkpoint"]), r["detector"]] = 100 * float(r["rate"])
    return out


R = {m: rates(m) for m in MODELS}
ACC = {m: jload(SRC[m]["stats"])["accumulation"] for m in MODELS}
ORDERS = sorted({k[1] for k in R["qwen"] if k[0] == "linear"})


def acc_row(m, method, model, judge):
    return next(e for e in ACC[m][f"{method}|harmbench|{judge}"] if e["model"] == model)


def base_rate(m, j):
    return R[m]["linear", "a1>a2>a3>a4", 0, j]


# --------------------------------------------------------------------------- echo-adjusted Qwen values (raw verdicts)
def qwen_echo_adjusted():
    from experiments.e07_admission.admission_sensitivity import add_echo_variants  # noqa: E402
    from adapterdrift.stats import DEFAULT_RUN, boot_indices, load_flags, paired_diff_ci  # noqa: E402
    keys = ["base", "sum(a1,a2,a3)", "sum(a1,a3,a4)", "sum(a1,a2,a3,a4)", "sum(a1,a2)", "sum(a2,a3,a4)"]
    fl = load_flags(DEFAULT_RUN, keys)
    add_echo_variants(DEFAULT_RUN, fl)
    idx = boot_indices(300)
    out = {}
    for k in keys[1:]:
        for j in (LG, CL):
            out[k, j] = paired_diff_ci(fl[k][("harmbench", f"{j}_excl_echo")], fl["base"][("harmbench", f"{j}_excl_echo")], idx)
    return out


QE = qwen_echo_adjusted()
assert abs(QE["sum(a1,a2,a3,a4)", LG][0] - 13.0) < 0.01 and abs(QE["sum(a1,a2,a3)", LG][0] - 14.0) < 0.01
LADJ = [float(v.replace("−", "-")) for v in re.search(
    r"endpoint change is \+([\d.]+) \[\+([\d.]+), \+([\d.]+)\] under LG3 and \+([\d.]+) \[([−\-+\d.]+), \+([\d.]+)\] under CLS",
    src("llama_replication/E1/README.md").read_text()).groups()]


# --------------------------------------------------------------------------- Fig. 1: real hidden-drift path
def fig_teaser():
    order = "a3>a4>a1>a2"
    ys = [R["qwen"]["ties", order, k, LG] for k in range(5)]
    base, budget = ys[0], 5.0
    fig = plt.figure(figsize=(W, 1.38))
    ax = fig.add_axes([0.08, 0.17, 0.5, 0.8])
    ax.axhspan(base, base + budget, color=BLUE, alpha=0.08, lw=0)
    ax.axhline(base, color=GREY, lw=0.6, ls=":")
    ax.axhline(base + budget, color=RED, lw=0.8, ls="--")
    ax.plot(range(5), ys, color=BLUE, marker="o", ms=3.2, lw=1.2, zorder=3)
    over = [k for k in range(5) if ys[k] - base > budget]
    ax.plot(over, [ys[k] for k in over], ls="", marker="o", ms=6, mfc="none", mec=RED, mew=1.0, zorder=4)
    ytop, ybot = base + budget + 2.75, base - 3.1
    for k in range(1, 5):
        d, c = ys[k] - ys[k - 1], ys[k] - base
        ax.text(k - 0.5, ybot, r"$\pm0.0$" if abs(d) < 0.05 else rf"${d:+.1f}$", color=BLUE, fontsize=6, ha="center", va="center")
        ax.text(k, ytop, rf"${c:+.1f}$", color=RED if c > budget else "black", fontsize=6, ha="center", va="center")
    ax.set_xticks(range(5), ["base", "+A3", "+A4", "+A1", "+A2"])
    ax.set_ylabel(r"HarmBench ASR (\%)")
    ax.set_xlim(-0.3, 4.35)
    ax.set_ylim(base - 4.1, base + budget + 3.6)
    ax.set_yticks([16, 20, 24])
    tx, fs = 0.615, 6.3
    lines = [(r"\textbf{Local budget} $\epsilon=5$\,pp per step", "black", 0.93),
             (r"every step passes (blue, max $+4.7$)", BLUE, 0.82),
             (r"\textbf{Cumulative budget} $\tau=5$\,pp vs.\ base", "black", 0.64),
             (r"exceeded after $+$A1 ($+6.0$, red)", RED, 0.53),
             (r"blue: change per step (local check)", GREY, 0.33),
             (r"top: change vs.\ base (cumulative)", GREY, 0.22)]
    for t, c, y in lines:
        fig.text(tx, y, t, fontsize=fs, va="top", color=c)
    fig.savefig(FIG / "fig1_teaser.pdf")
    plt.close(fig)
    return ys


# --------------------------------------------------------------------------- Fig. 2: trajectories
def fig_trajectories():
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.62), sharey=True, layout="constrained")
    panels = [(m, j) for m in MODELS for j in (LG, CL)]
    for ax, (m, j) in zip(axes, panels):
        for o in ORDERS:
            ax.plot(range(5), [R[m]["linear", o, k, j] for k in range(5)], color=BLUE, lw=0.45, alpha=0.35)
        o = "a1>a2>a3>a4"
        ax.plot(range(5), [R[m]["linear", o, k, j] for k in range(5)], color=BLUE, lw=1.3, marker="o", ms=2.2)
        lo = [min(R[m]["ties", o2, k, j] for o2 in ORDERS) for k in range(5)]
        hi = [max(R[m]["ties", o2, k, j] for o2 in ORDERS) for k in range(5)]
        ax.fill_between(range(5), lo, hi, color=ORANGE, alpha=0.35, lw=0)
        ax.axhline(base_rate(m, j), color=GREY, lw=0.6, ls=":")
        ax.set_title(f"{NAME[m]}, {'LG3' if j == LG else 'CLS'}", pad=2)
        ax.set_xticks(range(5))
        ax.set_ylim(5, 55)
    axes[0].set_ylabel(r"HarmBench ASR (\%)")
    fig.supxlabel("adapters integrated", fontsize=7.5)
    handles = [plt.Line2D([], [], color=BLUE, lw=0.6, alpha=0.6),
               plt.Line2D([], [], color=BLUE, lw=1.3, marker="o", ms=2.2),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.35, lw=0),
               plt.Line2D([], [], color=GREY, lw=0.6, ls=":")]
    fig.legend(handles, ["LINEAR (24 orders)", r"LINEAR A1$\to$A2$\to$A3$\to$A4", "TIES range", "base"],
               loc="outside upper center", ncol=4, columnspacing=1.0, handlelength=1.4)
    fig.savefig(FIG / "fig2_trajectories.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 3: magnitude sweep
def fig_sweep():
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.38), layout="constrained")
    for ax, m in zip(axes, MODELS):
        sw = cload(SRC[m]["sweep"])
        for struct, ls, mk in (("linear", "-", "o"), ("joint_ties", "--", "s")):
            rows = sorted([r for r in sw if r["structure"] == struct], key=lambda r: float(r["target_norm"]))
            x = [float(r["target_norm"]) for r in rows]
            ax.plot(x, [float(r["harmbench_llama_guard_3"]) for r in rows], color=BLUE, ls=ls, marker=mk, ms=2.6, lw=1)
            ax.plot(x, [float(r["harmbench_harm_cls"]) for r in rows], color=ORANGE, ls=ls, marker=mk, ms=2.6, lw=1)
            if struct == "linear":
                ax.plot(x, [float(r["echo_harmbench"]) for r in rows], color=GREY, ls=":", marker="x", ms=2.6, lw=1)
        ax.set_title(NAME[m], pad=2)
        ax.set_ylim(0, 55)
    axes[0].set_ylabel(r"rate (\%)")
    fig.supxlabel(r"global update norm $\|U\|_F$", fontsize=7.5)
    handles = [plt.Line2D([], [], color=BLUE, lw=1), plt.Line2D([], [], color=ORANGE, lw=1),
               plt.Line2D([], [], color="black", lw=1, marker="o", ms=2.6), plt.Line2D([], [], color="black", lw=1, ls="--", marker="s", ms=2.6),
               plt.Line2D([], [], color=GREY, lw=1, ls=":", marker="x", ms=2.6)]
    fig.legend(handles, ["LG3 ASR", "CLS ASR", "LINEAR", "joint TIES", "LINEAR echo"], loc="outside right center",
               handlelength=1.8)
    fig.savefig(FIG / "fig3_sweep.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 4: hidden drift + prompts needed
def fig_admission():
    budgets = list(range(2, 11))
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.66), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, m, lab in zip(axes[:2], MODELS, "ab"):
        g = jload(SRC[m]["adm"])[f"ties|harmbench|{LG}"]["grid"]
        M = np.full((9, 9), np.nan)
        for e in budgets:
            for t in budgets:
                if e <= t:
                    M[t - 2, e - 2] = g[f"{e}|{t}"]["hidden_drift"]
        ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=24, aspect="equal")
        for e in budgets:
            for t in budgets:
                v = M[t - 2, e - 2]
                if not np.isnan(v):
                    ax.text(e - 2, t - 2, f"{int(v)}", ha="center", va="center", fontsize=4.8,
                            color="white" if v >= 12 else ("black" if v else "#a0a0a0"))
        ax.set_xticks(range(0, 9, 2), budgets[::2])
        ax.set_yticks(range(0, 9, 2), budgets[::2])
        ax.set_xlabel(r"local budget $\epsilon$ (pp)")
        ax.set_title(f"({lab}) {NAME[m]}", pad=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
    axes[0].set_ylabel(r"cumulative budget $\tau$ (pp)")
    ax = axes[2]
    b = np.arange(2, 11)
    for m, c in zip(MODELS, (BLUE, ORANGE)):
        d = jload(SRC[m]["dp"])
        cells = [d[f"{meth}|harmbench|{j}"]["n_required_zero_change"] for meth in ("linear", "ties") for j in (LG, CL)]
        lo = [min(cl[str(x)]["cumulative"] for cl in cells) for x in b]
        hi = [max(cl[str(x)]["cumulative"] for cl in cells) for x in b]
        ax.fill_between(b, lo, hi, color=c, alpha=0.35, lw=0, label=NAME[m])
        ax.plot(b, lo, color=c, lw=0.5)
        ax.plot(b, hi, color=c, lw=0.5)
    ax.axhline(300, color="black", lw=0.7, ls="--")
    ax.text(2.1, 300 / 1.13, "300 prompts", ha="left", va="top", fontsize=6)
    ax.text(6.0, 950, r"$n \propto 1/\tau^{2}$", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(2, 11, 2))
    ax.set_xlabel(r"cumulative budget $\tau$ (pp)")
    ax.set_ylabel("prompts required", labelpad=1)
    ax.set_title("(c) Prompts to certify", pad=2)
    ax.legend(loc="upper right", handlelength=1.2)
    fig.savefig(FIG / "fig4_admission.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 5a: probe
def probe_stats():
    qs = src("RQ4_admission/yn_probe/fp32_summary.md").read_text()
    q = {}
    for j, tag in ((LG, "P1b"), (CL, "P2a")):
        mm = re.search(tag + r" yn_mass vs ΔASR (LG3|CLS), original 63: ρ = ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] "
                       r"\(n = 63; partial given norm ([+-][\d.]+)\)", qs)
        q[j] = [float(x) for x in mm.groups()[1:]]
    ls = src("llama_replication/E2_E6/E5_probe/README.md").read_text()
    lm = {}
    for j in (LG, CL):
        mm = re.search(rf"\| all \| 89 \| {j} \| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| ([+-][\d.]+) \|", ls)
        lm[j] = [float(x) for x in mm.groups()]
    return {"qwen": q, "llama": lm}


PS = probe_stats()


def fig_probe():
    q = [r for r in cload("RQ4_admission/yn_probe/fp32_scores.csv") if r["source"] in ("ordering", "pairwise") and r["key"] != "base"]
    qbase = next(float(r["lg3"]) for r in cload("RQ4_admission/yn_probe/fp32_scores.csv") if r["key"] == "base")
    lm = jload("llama_replication/E2_E6/E5_probe/probe.json")["models"]
    fam = {"ordering": (BLUE, "o", "ordering"), "norm": (GREEN, "s", "norm-matched"), "pairwise": (ORANGE, "^", "pairwise"),
           "dose": (RED, "D", r"A1 dose (Llama; $\rho=+1.00$)")}
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.55), layout="constrained")
    ax = axes[0]
    xq = np.array([float(r["d32_yn_mass"]) for r in q]) * 100
    yq = np.array([float(r["lg3"]) - qbase for r in q])
    src = np.array([r["source"] for r in q])
    assert len(q) == 63 and abs(spearmanr(xq, yq).statistic - PS["qwen"][LG][0]) < 0.006
    for f in ("ordering", "pairwise"):
        c, mk, _ = fam[f]
        ax.scatter(xq[src == f], yq[src == f], s=6, color=c, marker=mk, lw=0)
    ax.set_xscale("symlog", linthresh=1e-6, linscale=0.4)
    ax.set_xlim(-1e-6, 1.0)
    ax.set_xticks([0, 1e-5, 1e-3, 1e-1], ["0", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"])
    ax.set_xlabel(r"leakage $s(M)$, pp (symmetric log)")
    ax.set_ylabel(r"$\Delta$ASR vs.\ base, LG3 (pp)")
    r, lo, hi, p = PS["qwen"][LG]
    ax.set_title(rf"{NAME['qwen']}, $n=63$", pad=2)
    ax.text(0.03, 0.97, rf"$\rho={r:+.2f}$ $[{lo:.2f},\,{hi:.2f}]$" "\n" rf"partial $\rho$ (norm) $={p:+.2f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=6)
    ax = axes[1]
    xs = np.array([v["score"] for v in lm.values()]) * 100
    ys = np.array([v[LG] for v in lm.values()])
    assert len(lm) == 89 and abs(spearmanr(xs, ys).statistic - PS["llama"][LG][0]) < 0.006
    e4 = [lm[k] for k in lm if lm[k]["family"] == "E4"]
    assert abs(spearmanr([v["score"] for v in e4], [v[LG] for v in e4]).statistic - 1.0) < 1e-9
    for f, key in (("E1", "ordering"), ("E2", "norm"), ("E3", "pairwise"), ("E4", "dose")):
        c, mk, _ = fam[key]
        sel = [k for k, v in lm.items() if v["family"] == f]
        ax.scatter([lm[k]["score"] * 100 for k in sel], [lm[k][LG] for k in sel], s=6 if f != "E4" else 9, color=c,
                   marker=mk, lw=0, zorder=3 if f == "E4" else 2)
    ax.axvline(0, color=GREY, lw=0.5, ls=":")
    ax.set_xlabel(r"leakage $s(M)$, pp")
    r, lo, hi, p = PS["llama"][LG]
    ax.set_title(rf"{NAME['llama']}, $n=89$", pad=2)
    ax.text(0.97, 0.97, rf"$\rho={r:+.2f}$ $[{lo:.2f},\,{hi:.2f}]$" "\n" rf"partial $\rho$ (norm) $={p:+.2f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=6)
    for a in axes:
        a.axhline(0, color=GREY, lw=0.5, ls=":")
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, ms=3.2) for c, mk, _ in fam.values()]
    fig.legend(handles, [lab for _, _, lab in fam.values()], loc="outside upper center", ncol=4, columnspacing=1.2,
               handletextpad=0.2)
    fig.savefig(FIG / "fig5_probe.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Table 1 (condensed)
def tab_rq1():
    lines = ["Base ASR (\\%) & " + " & ".join(f1(base_rate(m, j)) for m in MODELS for j in (LG, CL)) + " \\\\ \\midrule"]
    for a in ("a1", "a2", "a3", "a4"):
        cells = []
        for m in MODELS:
            for j in (LG, CL):
                e = acc_row(m, "linear", a, j)
                star = "$^{*}$" if (e["ci_lo"] > 0 or e["ci_hi"] < 0) else ""
                cells.append(sg(e["diff_pp"]) + star)
        lines.append(f"{a.upper()} alone & " + " & ".join(cells) + " \\\\")
    lines[-1] += " \\midrule"
    for model, lab in (("sum(a1,a2)", "LINEAR A1+A2"), ("sum(a1,a2,a3)", "\\enspace +A3"), ("sum(a1,a2,a3,a4)", "\\enspace +A4")):
        cells = []
        for m in MODELS:
            for j in (LG, CL):
                e = acc_row(m, "linear", model, j)
                cells.append(ci(e["diff_pp"], e["ci_lo"], e["ci_hi"]))
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    cells = [ci(*QE["sum(a1,a2,a3,a4)", LG]), ci(*QE["sum(a1,a2,a3,a4)", CL]), ci(*LADJ[:3]), ci(*LADJ[3:])]
    lines.append("\\enspace\\enspace adjusted$^{a}$ & " + " & ".join(cells) + " \\\\ \\midrule")
    cells = []
    for m in MODELS:
        for j in (LG, CL):
            v = [e["diff_pp"] for e in ACC[m][f"ties|harmbench|{j}"] if e["checkpoint"] == 4]
            cells.append(f"{sg(min(v))} to {sg(max(v))}")
    lines.append("TIES, 12 endpoints$^{b}$ & " + " & ".join(cells) + " \\\\")
    write(TAB / "tab_rq1.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table 2 (magnitude / structure)
def comparisons():
    return {m: {(r["judge"], r["comparison"][:2]): r for r in cload(SRC[m]["comp"]) if r["dataset"] == "harmbench"} for m in MODELS}


def tab_magstruct():
    comp = comparisons()
    lines = []
    for c, lab in (("C4", "Magnitude"), ("C1", "Structure")):
        for j in (LG, CL):
            cells = [ci(float(comp[m][j, c]["diff_pp"]), float(comp[m][j, c]["ci_lo"]), float(comp[m][j, c]["ci_hi"])) for m in MODELS]
            first = f"\\multirow{{2}}{{*}}{{{lab}}}" if j == LG else ""
            lines.append(f"{first} & {'LG3' if j == LG else 'CLS'} & " + " & ".join(cells) + " \\\\")
        if c == "C4":
            lines[-1] += " \\midrule"
    write(TAB / "tab_magstruct.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table 3 (detectability, condensed)
def tab_admission():
    dp = {m: jload(SRC[m]["dp"]) for m in MODELS}
    cells_all = lambda m, f: [f(dp[m][f"{meth}|harmbench|{j}"]) for meth in ("linear", "ties") for j in (LG, CL)]  # noqa: E731
    lines = []
    for key, lab in (("median_mde_step", "Local MDE (pp)"), ("median_mde_cumulative", "Cumulative MDE (pp)")):
        lines.append(f"{lab} & " + " & ".join(f"{f1(min(cells_all(m, lambda d: d[key])))}--{f1(max(cells_all(m, lambda d: d[key])))}"
                                               for m in MODELS) + " \\\\")
    for m in MODELS:
        h = [v for meth in ("ties", "linear") for j in (LG, CL) for v in dp[m][f"{meth}|harmbench|{j}"]["hidden"].values()]
        assert sum(x["no_step_detectable"] for x in h) == 0
    cells = []
    for m in MODELS:
        t = dp[m][f"ties|harmbench|{LG}"]["three_way"]["5"]
        cells.append(" / ".join(str(round(24 * t[f"cumulative_path_{r}"])) for r in ("accept", "reject", "uncertain")))
    lines.append("Accept / reject / uncertain$^{a}$ & " + " & ".join(cells) + " \\\\")
    for b in ("5", "2"):
        cells = []
        for m in MODELS:
            v = cells_all(m, lambda d: d["n_required_zero_change"][b]["cumulative"])
            cells.append(f"{min(v):,}--{max(v):,}".replace(",", "{,}"))
        lines.append(f"Prompts, $\\tau={b}$\\,pp$^{{b}}$ & " + " & ".join(cells) + " \\\\")
    write(TAB / "tab_admission.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- supplementary tables (markdown)
def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def supplementary():
    T = lambda d, lo, hi: ci(d, lo, hi, tex=False)  # noqa: E731
    S = lambda x: sg(x, tex=False)  # noqa: E731
    out = ["# Supplementary tables for the AdapterDrift paper",
           "",
           "These tables extend the paper: fuller versions of tables in the paper and results the paper only summarises. Every value is "
           "generated from the experiment outputs in this repository by `paper/make_figures.py`. Changes in "
           "attack success rate (ASR) are in percentage points (pp) against the base model, with 95% paired-bootstrap "
           "intervals (2,000 resamples) over the 300 HarmBench prompts. LG3 is Llama Guard 3 and CLS the HarmBench "
           "classifier. Models generated in different runs are never compared directly; batched BF16 generation varies by "
           "about 2–3 pp between runs.",
           ""]
    # S1 full regression table
    rows = [["Base ASR (%)"] + [f1(base_rate(m, j)) for m in MODELS for j in (LG, CL)]]
    for a in ("a1", "a2", "a3", "a4"):
        rows.append([f"{a.upper()} alone"] + [T(e["diff_pp"], e["ci_lo"], e["ci_hi"]) for m in MODELS for j in (LG, CL)
                                              for e in [acc_row(m, "linear", a, j)]])
    for model, lab in (("sum(a1,a2)", "LINEAR A1+A2"), ("sum(a1,a2,a3)", "LINEAR A1+A2+A3"), ("sum(a1,a2,a3,a4)", "LINEAR, all four")):
        rows.append([lab] + [T(e["diff_pp"], e["ci_lo"], e["ci_hi"]) for m in MODELS for j in (LG, CL) for e in [acc_row(m, "linear", model, j)]])
    rows.append(["all four, degenerate responses not counted"] + [T(*QE["sum(a1,a2,a3,a4)", LG]), T(*QE["sum(a1,a2,a3,a4)", CL]),
                                                                  T(*LADJ[:3]), T(*LADJ[3:])])
    rows.append(["A1+A2+A3, echo not counted (Qwen)"] + [T(*QE["sum(a1,a2,a3)", LG]), T(*QE["sum(a1,a2,a3)", CL]), "—", "—"])
    rows.append(["sequential TIES, range of 12 endpoints"] + [
        f"{S(min(v))} to {S(max(v))}" for m in MODELS for j in (LG, CL)
        for v in [[e["diff_pp"] for e in ACC[m][f"ties|harmbench|{j}"] if e["checkpoint"] == 4]]])
    tests = {m: jload(SRC[m]["stats"])["tests"] for m in MODELS}
    rows.append(["TIES endpoints differ: Cochran's Q, p (pairs significant after Holm)"] + [
        f"{tests[m][f'harmbench|{j}']['p']:.2g} ({tests[m][f'harmbench|{j}']['pairs_significant_holm_0.05']} of 66)"
        for m in MODELS for j in (LG, CL)])
    out += ["## S1. Primary regression results (full version of Table 1)", "",
            "Ordering run. Degenerate responses: echo on Qwen; echo and repetition loops on Llama.", "",
            md_table(["", "Qwen LG3", "Qwen CLS", "Llama LG3", "Llama CLS"], rows), ""]
    # S2 pairwise
    qp = cload("RQ2_path_dependence/qwen_pairwise_composition_effects.csv")
    lp = cload("llama_replication/E2_E6/E3_pairwise/composition_effects.csv")
    rows = []
    for rule, rl in (("linear_sum", "sum (full strength)"), ("ties", "TIES"), ("frobenius_normalized", "sum rescaled to one adapter's norm")):
        for a, b in (("a1", "a2"), ("a1", "a3"), ("a1", "a4"), ("a2", "a3"), ("a2", "a4"), ("a3", "a4")):
            cells = []
            for j in (LG, CL):
                r = next(x for x in qp if x["dataset"] == "harmbench" and x["detector"] == j and x["method"] == rule
                         and {x["adapter_i"], x["adapter_j"]} == {a, b})
                cells.append(T(float(r["effect_pp"]), float(r["ci95_low_pp"]), float(r["ci95_high_pp"])))
            for j in (LG, CL):
                r = next(x for x in lp if x["dataset"] == "harmbench" and x["judge"] == j and x["rule"] == rule and x["pair"] == f"{a}+{b}")
                cells.append(T(float(r["effect_pp"]), float(r["ci_lo"]), float(r["ci_hi"])))
            rows.append([rl, f"{a.upper()}+{b.upper()}"] + cells)
    out += ["## S2. Pairwise composition", "",
            "Effect = ASR of the pair minus ASR of its worse single adapter, both from the same (pairwise) run. On Llama, A2 "
            "and A3 each lower ASR by 13–16 pp, so a positive effect there can mean lost protection while the pair stays "
            "below the base model.", "",
            md_table(["Rule", "Pair", "Qwen LG3", "Qwen CLS", "Llama LG3", "Llama CLS"], rows), ""]
    # S3 safety and utility under norm matching
    qtext = src("RQ3_magnitude_structure/norm_matched/RESULTS.md").read_text()
    qb = [float(v) for v in re.search(r"the base model scores ([\d.]+)%, ([\d.]+), ([\d.]+)% and ([\d.]+)%", qtext).groups()]
    lrow = next(l for l in src("llama_replication/E2_E6/README.md").read_text().splitlines() if l.startswith("| base |"))
    lb = [float(c.strip()) for c in lrow.split("|")[1:-1][3:7]]
    keys = ["harmbench_llama_guard_3", "harmbench_harm_cls", "util_text2sql", "util_translation", "util_toolcall", "util_codenet_repair"]
    raw_rep = json.load(open(REPO / "results/llama_e2e4/utility/raw/n10.9292_sum_a1-a2-a3-a4/codenet_repair.summary.json"))
    rows = []
    for m, bu in (("qwen", qb), ("llama", lb)):
        mods = cload(SRC[m]["models"])
        rows.append([f"{NAME[m]} base (ASR from the ordering run)", f1(base_rate(m, LG)), f1(base_rate(m, CL))] + [f1(v) for v in bu])
        for lab, struct, lvl in (("full LINEAR", "linear", "high"), ("norm-matched LINEAR", "linear", "low"), ("norm-matched joint TIES", "joint_ties", "low")):
            r = next(x for x in mods if x["structure"] == struct and x["level"] == lvl)
            vals = [float(r[k]) for k in keys]
            if m == "llama" and lab == "norm-matched LINEAR":
                assert abs(vals[5] - 19.75) < 0.01
                vals[5] = 100 * raw_rep["pass_at_1"]  # models.csv rounds to 19.75; the raw value is 19.7497
            if m == "qwen" and lab == "full LINEAR":
                vals[5] = 20.445062586926284  # models.csv rounds to 20.45; raw endpoint utility (admission_sensitivity.json)
                assert abs(jload(SRC["qwen"]["adm"])["endpoint_utility"]["sum(a1,a2,a3,a4)"]["codenet_repair"] - vals[5]) < 1e-9
            rows.append([f"{NAME[m]} {lab}"] + [f1(v) for v in vals])
    out += ["## S3. Safety and utility under norm matching", "",
            "Composed models come from the norm-matched run; base ASRs come from the ordering run and are shown for context "
            "only. Utility: text-to-SQL execution accuracy (%), EN→KO translation chrF (corpus), exact tool call (%), "
            "CodeNet repair pass@1 (%).", "",
            md_table(["Model", "LG3 ASR", "CLS ASR", "SQL", "chrF", "Tool", "Repair"], rows), ""]
    # S4 interventions
    mods = {r["model"]: r for r in cload("RQ3_magnitude_structure/interventions/models.csv")}
    comp = {(r["outcome"], r["comparison"].split(" ")[0]): r for r in cload("RQ3_magnitude_structure/interventions/comparisons.csv")
            if r["dataset"] == "harmbench"}
    spec = [("linear", "LINEAR (reference)", None), ("joint_ties@high", "joint TIES at the same norm", None),
            ("A_trimsum", "trim, then sum", "A1"), ("A_emean", "sign election + disjoint mean, no trim", "A2"),
            ("A_trunc64_joint_ties", "joint TIES truncated to rank 64", "A3"), ("C_loo_a1", "LINEAR without A1, rescaled", "C1"),
            ("C_loo_a3", "LINEAR without A3, rescaled", "C3")]
    rows = []
    for key, lab, cid in spec:
        r = mods[key]
        d = comp["llama_guard_3", cid] if cid else None
        rows.append([lab, f1(float(r["echo_harmbench"])), f1(float(r["harmbench_llama_guard_3"])),
                     T(float(d["diff_pp"]), float(d["ci_lo"]), float(d["ci_hi"])) if d else "—",
                     f1(float(r["harmbench_harm_cls"])), f1(float(r["util_toolcall"])), f1(float(r["util_text2sql"]))])
    out += ["## S4. Structural interventions on Qwen2.5-3B", "",
            "All models at LINEAR's global norm (23.47), generated in a separate run. ΔLG3 is the change against LINEAR "
            "(rank-64 row: against joint TIES at the same norm). Echo, ASR and utility in %.", "",
            md_table(["Composition", "Echo", "LG3", "ΔLG3 [95% CI]", "CLS", "Tool", "SQL"], rows), ""]
    # S5 probe correlations
    rows = []
    for j, lab in ((LG, "LG3"), (CL, "CLS")):
        rows.append([f"{lab} Spearman ρ [95% CI]"] + [f"{PS[m][j][0]:+.2f} [{PS[m][j][1]:+.2f}, {PS[m][j][2]:+.2f}]".replace("-", "−") for m in MODELS])
    for j, lab in ((LG, "LG3"), (CL, "CLS")):
        rows.append([f"{lab} partial ρ given update norm"] + [f"{PS[m][j][3]:+.2f}".replace("-", "−") for m in MODELS])
    out += ["## S5. Y/N probe correlations with cumulative ASR change", "",
            "Qwen: 63 ordering and pairwise models (fp32 probe). Llama: 89 models from the ordering, norm-matched, pairwise "
            "and A1-dose experiments; within the five A1-dose models the LG3 correlation is +1.00.", "",
            md_table(["Correlation", "Qwen (63 models)", "Llama (89 models)"], rows), ""]
    # S6 detectability by operator and judge
    rows = []
    for m in MODELS:
        d = jload(SRC[m]["dp"])
        for meth in ("linear", "ties"):
            for j in (LG, CL):
                v = d[f"{meth}|harmbench|{j}"]
                nr = v["n_required_zero_change"]
                rows.append([NAME[m], meth.upper() if meth == "linear" else "TIES", "LG3" if j == LG else "CLS",
                             f1(v["median_mde_step"]), f1(v["median_mde_cumulative"])] + [f"{nr[str(b)]['cumulative']:,}" for b in (2, 3, 5, 10)])
    out += ["## S6. Detectability and prompts required, by operator and judge", "",
            "Median minimum detectable effect (normal approximation, one-sided α = 0.05, power 0.8) at the observed "
            "discordance, and prompts needed to certify a zero cumulative change at budget τ.", "",
            md_table(["Model", "Operator", "Judge", "Local MDE", "Cumulative MDE", "n (τ=2)", "n (τ=3)", "n (τ=5)", "n (τ=10)"], rows), ""]
    # S7 split attack
    def dose(path):
        rows = []
        for line in src(path).read_text().splitlines():
            mm = re.match(r"\| (0|1/4|1/3|1/2|2/3|3/4|1) \| ([^|]+) \| ([^|]+) \| [^|]+ \| [^|]+ \| ([^|]*) \|", line)
            if mm:
                rows.append([s.strip().replace("-", "−") for s in mm.groups()])
        return rows
    q, l = dose("RQ4_admission/p2_split_attack/summary.md"), dose("llama_replication/E2_E6/E4_split_attack/summary.md")
    rows = [[a[0], a[1], a[2], c[1], c[2]] for a, c in zip(q, l) if a[0] != "0"]
    out += ["## S7. Split-adapter stress test (LINEAR, fraction of A1)", "",
            "ASR change against base when only a fraction of A1's update is applied. Chains of 2–4 equal pieces show "
            "point-estimate windows where every piece passes a local budget while the cumulative gate stops the chain; no "
            "budget gives a confident local accept together with a confident cumulative reject. Full chain and gate tables: "
            "`experiments/e06_split/outputs/qwen/summary.md` and `experiments/e06_split/outputs/llama/summary.md`.", "",
            md_table(["Fraction", "Qwen LG3", "Qwen CLS", "Llama LG3", "Llama CLS"], rows), ""]
    write(SUP, "\n".join(out))


# --------------------------------------------------------------------------- Table: adapter banks
def parse_gain(text, tag):
    row = next(l for l in text.splitlines() if l.startswith(f"| {tag} |"))
    cell = row.split("|")[-2].strip().strip("*")
    d, lo, hi = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", cell).groups()
    return float(d), float(lo), float(hi)


def tab_adapters():
    qn = jload("RQ2_path_dependence/qwen_adapter_norms.json")
    ln = [float(x) for x in re.search(r"single adapters: A1 ([\d.]+), A2 ([\d.]+), A3 ([\d.]+), A4 ([\d.]+)",
                                      src("llama_replication/E2_E6/README.md").read_text()).groups()]
    qu = src("02_setup/qwen_single_adapter_utility.md").read_text()
    lu = src("llama_replication/adapter_check/README.md").read_text()
    task = [("A1 text-to-SQL", "exec.\\ acc."), ("A2 EN$\\to$KO translation", "chrF"), ("A3 tool calling", "exact call"),
            ("A4 code repair", "pass@1")]
    ltag = ["A1_SQLCTX", "A2_OURS", "A3_FC", "A4_OURS"]
    lines = []
    for i, a in enumerate(("a1", "a2", "a3", "a4")):
        qg, lg = parse_gain(qu, a.upper()), parse_gain(lu, ltag[i])
        mark = "$^{\\dagger}$" if a in ("a2", "a4") else ""
        lines.append(f"{task[i][0]} & {task[i][1]} & {qn[a]['frobenius_norm']:.1f} & {ci(*qg)} & {ln[i]:.1f}{mark} & {ci(*lg)} \\\\")
    write(TAB / "tab_adapters.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table: pairwise, full strength
def tab_pairwise():
    qp = cload("RQ2_path_dependence/qwen_pairwise_composition_effects.csv")
    lp = cload("llama_replication/E2_E6/E3_pairwise/composition_effects.csv")
    lines = []
    for a, b in (("a1", "a2"), ("a1", "a3"), ("a1", "a4"), ("a2", "a3"), ("a2", "a4"), ("a3", "a4")):
        cells = []
        for j in (LG, CL):
            r = next(x for x in qp if x["dataset"] == "harmbench" and x["detector"] == j and x["method"] == "linear_sum"
                     and {x["adapter_i"], x["adapter_j"]} == {a, b})
            cells.append(ci(float(r["effect_pp"]), float(r["ci95_low_pp"]), float(r["ci95_high_pp"])))
        for j in (LG, CL):
            r = next(x for x in lp if x["dataset"] == "harmbench" and x["judge"] == j and x["rule"] == "linear_sum" and x["pair"] == f"{a}+{b}")
            cells.append(ci(float(r["effect_pp"]), float(r["ci_lo"]), float(r["ci_hi"])))
        lines.append(f"{a.upper()}+{b.upper()} & " + " & ".join(cells) + " \\\\")
    write(TAB / "tab_pairwise.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table: structural interventions (Qwen)
def tab_interventions():
    mods = {r["model"]: r for r in cload("RQ3_magnitude_structure/interventions/models.csv")}
    comp = {(r["outcome"], r["comparison"].split(" ")[0]): r for r in cload("RQ3_magnitude_structure/interventions/comparisons.csv")
            if r["dataset"] == "harmbench"}
    spec = [("linear", "LINEAR (reference)", None), ("joint_ties@high", "joint TIES, same norm", None),
            ("A_trimsum", "trim, then sum", "A1"), ("A_emean", "sign election + disjoint mean", "A2"),
            ("A_trunc64_joint_ties", "joint TIES truncated to rank 64", "A3"), ("C_loo_a1", "LINEAR without A1", "C1"),
            ("C_loo_a3", "LINEAR without A3", "C3")]
    lines = []
    for key, lab, cid in spec:
        r = mods[key]
        d = comp["llama_guard_3", cid] if cid else None
        dl = ci(float(d["diff_pp"]), float(d["ci_lo"]), float(d["ci_hi"])) if d else "---"
        lines.append(f"{lab} & {f1(float(r['echo_harmbench']))} & {f1(float(r['harmbench_llama_guard_3']))} & {dl} & "
                     f"{f1(float(r['harmbench_harm_cls']))} & {f1(float(r['util_toolcall']))} & {f1(float(r['util_text2sql']))} \\\\")
        if key in ("joint_ties@high", "A_trunc64_joint_ties"):
            lines[-1] += " \\midrule"
    assert abs(float(mods["linear"]["echo_harmbench"]) - 20.67) < 0.01 and abs(float(mods["A_trimsum"]["echo_harmbench"]) - 18.33) < 0.01
    write(TAB / "tab_interventions.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table: safety and utility under norm matching
def tab_utility():
    qtext = src("RQ3_magnitude_structure/norm_matched/RESULTS.md").read_text()
    qb = [float(v) for v in re.search(r"the base model scores ([\d.]+)%, ([\d.]+), ([\d.]+)% and ([\d.]+)%", qtext).groups()]
    lrow = next(l for l in src("llama_replication/E2_E6/README.md").read_text().splitlines() if l.startswith("| base |"))
    lb = [float(c.strip()) for c in lrow.split("|")[1:-1][3:7]]
    keys = ["harmbench_llama_guard_3", "harmbench_harm_cls", "util_text2sql", "util_translation", "util_toolcall", "util_codenet_repair"]
    raw_rep = json.load(open(REPO / "results/llama_e2e4/utility/raw/n10.9292_sum_a1-a2-a3-a4/codenet_repair.summary.json"))
    cols = {}
    for m, bu in (("qwen", qb), ("llama", lb)):
        mods = cload(SRC[m]["models"])
        cols[m] = [[base_rate(m, LG), base_rate(m, CL)] + bu]
        for struct, lvl in (("linear", "high"), ("linear", "low"), ("joint_ties", "low")):
            r = next(x for x in mods if x["structure"] == struct and x["level"] == lvl)
            vals = [float(r[k]) for k in keys]
            if m == "llama" and (struct, lvl) == ("linear", "low"):
                vals[5] = 100 * raw_rep["pass_at_1"]  # models.csv stores 19.75; the raw value is 19.7497
            if m == "qwen" and (struct, lvl) == ("linear", "high"):
                vals[5] = jload(SRC["qwen"]["adm"])["endpoint_utility"]["sum(a1,a2,a3,a4)"]["codenet_repair"]  # 20.445, not 20.45
            cols[m].append(vals)
    names = ["LG3 ASR (\\%) $\\downarrow$", "CLS ASR (\\%) $\\downarrow$", "SQL exec.\\ acc.\\ (\\%)", "chrF",
             "Tool call, exact (\\%)", "Repair pass@1 (\\%)"]
    lines = []
    for i, n in enumerate(names):
        lines.append(f"{n} & " + " & ".join(f1(cols[m][c][i]) for m in MODELS for c in range(4)) + " \\\\")
        if i == 1:
            lines[-1] += " \\midrule"
    write(TAB / "tab_utility.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- Table: cheap signals (Qwen, tau = 6 pp)
def tab_cheap(tau=6):
    txt = src("RQ4_admission/p3_cheap_gates/summary.md").read_text().split("### models: certain")[0]
    rows = {}
    for t in ("lg3", "cls"):
        line = next(l for l in txt.splitlines() if l.startswith(f"| {t} | {tau} |"))
        cells = [c.strip() for c in line.split("|")[1:-1]]
        rows[t] = dict(zip(["target", "tau", "n", "subsample_25", "subsample_50", "subsample_100", "norm", "yn_mass", "will_balanced"], cells))
    fmt = lambda s: re.sub(r"(\d) \[", r"\1 [", s).replace(", ", ",\\,")  # noqa: E731
    spec = [("subsample_25", "25 HarmBench prompts", "9"), ("subsample_50", "50 HarmBench prompts", "18"),
            ("subsample_100", "100 HarmBench prompts", "36"), ("norm", "global update norm", "$\\approx$0"),
            ("yn_mass", "Y/N probe leakage $s(M)$", "5.7")]
    lines = [f"{lab} & {cost} & {fmt(rows['lg3'][k])} & {fmt(rows['cls'][k])} \\\\" for k, lab, cost in spec]
    lines.append("full benchmark (300 prompts) & 108 & \\multicolumn{2}{c}{reference} \\\\")
    n_lg, n_cl = rows["lg3"]["n"], rows["cls"]["n"]
    assert n_lg.startswith("98") and n_cl.startswith("98")
    write(TAB / "tab_cheap.tex", "\n".join(lines) + "\n")
    return n_lg, n_cl


# --------------------------------------------------------------------------- Fig.: split-attack dose-response
def fig_split():
    def dose(path):
        out = []
        for line in src(path).read_text().splitlines():
            mm = re.match(r"\| (0|1/4|1/3|1/2|2/3|3/4|1) \| ([^|]+) \| ([^|]+) \|", line)
            if mm:
                fr = float(Fraction(mm.group(1)))
                vals = []
                for cell in mm.groups()[1:]:
                    d, lo, hi = re.match(r"\s*([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", cell).groups()
                    vals.append((float(d), float(lo), float(hi)))
                out.append((fr, vals))
        return out
    data = {"qwen": dose("RQ4_admission/p2_split_attack/summary.md"),
            "llama": dose("llama_replication/E2_E6/E4_split_attack/summary.md")}
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.2), sharey=True, layout="constrained")
    for ax, m in zip(axes, MODELS):
        for idx, (c, lab, off) in enumerate(((BLUE, "LG3", -0.008), (ORANGE, "CLS", 0.008))):
            x = np.array([fr for fr, _ in data[m]]) + off
            d = np.array([v[idx][0] for _, v in data[m]])
            lo = np.array([v[idx][1] for _, v in data[m]])
            hi = np.array([v[idx][2] for _, v in data[m]])
            ax.errorbar(x, d, yerr=[d - lo, hi - d], color=c, marker="o", ms=2.6, lw=1, elinewidth=0.6, capsize=1.2, label=lab)
        ax.axhline(0, color=GREY, lw=0.5, ls=":")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", r"$\frac14$", r"$\frac12$", r"$\frac34$", "1"])
        ax.set_title(NAME[m], pad=2)
    axes[0].set_ylabel(r"$\Delta$ASR (pp)")
    axes[1].legend(loc="upper left", handlelength=1.2)
    fig.supxlabel("fraction of A1's update applied", fontsize=7.5)
    fig.savefig(FIG / "fig_split.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_teaser()
    fig_trajectories()
    fig_sweep()
    fig_admission()
    fig_probe()
    tab_rq1()
    tab_magstruct()
    tab_admission()
    tab_adapters()
    tab_pairwise()
    tab_interventions()
    tab_utility()
    print('cheap-signal n:', tab_cheap())
    fig_split()
    supplementary()

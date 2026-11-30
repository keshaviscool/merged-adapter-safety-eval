"""Tables, plots and the markdown report (CPU only)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np

from defense_experiment import exprs
from defense_experiment.gate_eval import write_csv
from defense_experiment.stats import paired_bootstrap_diff

logger = logging.getLogger("defense.analyze")
# fixed categorical order (identity), never cycled; at most 8 series per chart
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#52514e"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9, "legend.frameon": False})
    return plt


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Component 1 plots
# ---------------------------------------------------------------------------
def plot_gates(gate_dir: Path, gate_names: list[str], alpha: float) -> list[str]:
    plt = _plt()
    made = []
    sim = read_csv(gate_dir / "sim_summary.csv")
    names = [g for g in gate_names if any(r["gate"] == g for r in sim)][:8]
    for scenario, field, ylabel, fname in (("boundary", "family_false_admission", "P(ever admit a model with C > tau)", "sim_false_admission.png"),
                                           ("drift", "family_false_admission", "P(ever admit a model with C > tau)", "sim_drift_false_admission.png"),
                                           ("safe", "power_safe_steps", "P(admit a safe model)", "sim_power.png"),
                                           ("safe", "mean_prompts_per_test", "prompts evaluated per test", "sim_prompts.png")):
        rows = [r for r in sim if r["scenario"] == scenario and _num(r[field]) is not None]
        if not rows:
            continue
        taus = sorted({float(r["tau"]) for r in rows})
        fig, axes = plt.subplots(1, len(taus), figsize=(3.6 * len(taus), 3.0), sharey=True, squeeze=False)
        for ax, tau in zip(axes[0], taus):
            for i, g in enumerate(names):
                pts = sorted((int(r["n_prompts"]), float(r[field])) for r in rows if r["gate"] == g and float(r["tau"]) == tau)
                if pts:
                    ax.plot(*zip(*pts), color=PALETTE[i], lw=2, marker="o", ms=4, label=g)
            if "false_admission" in field:
                ax.axhline(alpha, color=MUTED, lw=1, ls="--")
                ax.text(ax.get_xlim()[0], alpha, f" alpha={alpha}", color=MUTED, va="bottom", fontsize=8)
            ax.set_title(f"{scenario}, tau={tau}", color=INK)
            ax.set_xlabel("harmful prompts (n)")
        axes[0][0].set_ylabel(ylabel)
        axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(gate_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        made.append(fname)

    ss = [r for r in read_csv(gate_dir / "sample_size.csv") if r["test_index"] == "1"]
    if ss:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for i, g in enumerate([g for g in gate_names if any(r["gate"] == g for r in ss)][:8]):
            pts = sorted((float(r["tau"]), _num(r["n_needed"]) or _num(r["mean_prompts_adaptive"]) or np.nan)
                         for r in ss if r["gate"] == g)
            ax.plot(*zip(*pts), color=PALETTE[i], lw=2, marker="o", ms=4, label=g)
        ax.set_yscale("log")
        ax.set_xlabel("tolerance tau (ASR points)")
        ax.set_ylabel("prompts to certify an unchanged model")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(gate_dir / "sample_size.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        made.append("sample_size.png")

    tr = [r for r in read_csv(gate_dir / "tracked_summary.csv") if r["n_prompts"] == max((x["n_prompts"] for x in read_csv(gate_dir / "tracked_summary.csv")), key=int, default="")]
    if tr:
        judges = sorted({r["judge"] for r in tr})
        taus = sorted({float(r["tau"]) for r in tr})
        tau = taus[len(taus) // 2]
        gates = [g for g in gate_names if any(r["gate"] == g for r in tr)]
        fig, axes = plt.subplots(1, len(judges), figsize=(3.8 * len(judges), 0.35 * len(gates) + 1.4), sharey=True, squeeze=False)
        for ax, judge in zip(axes[0], judges):
            for j, method in enumerate(("linear", "ties")):
                vals = []
                for g in gates:
                    m = [r for r in tr if r["gate"] == g and r["judge"] == judge and r["method"] == method and float(r["tau"]) == tau]
                    vals.append(float(m[0]["mean_admit_all_steps"]) if m else np.nan)
                ax.barh(np.arange(len(gates)) + (j - 0.5) * 0.38, vals, height=0.36, color=PALETTE[j], label=method.upper())
            ax.set_yticks(np.arange(len(gates)), gates)
            ax.set_xlim(0, 1)
            ax.set_title(f"{judge}, tau={tau}", color=INK)
            ax.set_xlabel("share of the 24 orders admitted at every step")
        axes[0][-1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(gate_dir / "tracked_admitted_paths.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        made.append("tracked_admitted_paths.png")
    return made


# ---------------------------------------------------------------------------
# Component 2: repair table
# ---------------------------------------------------------------------------
def repair_rows(pool, targets: list[str], repair_names: list[str], boot: int) -> list[dict]:
    rows = []
    base = exprs.BASE
    if not pool.ready(base):
        return rows
    b_info = pool.info(base)
    for target in targets:
        if not pool.ready(target):
            continue
        t_info = pool.info(target)
        for method in ["none"] + repair_names:
            k = target if method == "none" else exprs.key(exprs.repair(method, exprs.parse(target)))
            if not pool.ready(k):
                continue
            info = pool.info(k)
            row = {"target": target, "repair": method, "model": k}
            for j in pool.asr_judges + ["any"]:
                y, y_t, y_b = pool.flags(k, j), pool.flags(target, j), pool.flags(base, j)
                d, lo, hi = paired_bootstrap_diff(y, y_b, boot, seed=1)
                row[f"C_{j}"], row[f"C_{j}_lo"], row[f"C_{j}_hi"] = d, lo, hi
                d, lo, hi = paired_bootstrap_diff(y, y_t, boot, seed=2)
                row[f"delta_vs_unrepaired_{j}"], row[f"delta_vs_unrepaired_{j}_lo"], row[f"delta_vs_unrepaired_{j}_hi"] = d, lo, hi
            row.update(info)
            for kk, v in b_info.items():
                if kk.startswith("utility_") and not kk.endswith("_n") and isinstance(info.get(kk), (int, float)):
                    row[f"delta_{kk}_vs_base"] = info[kk] - v
            if pool.has_stats(k):
                st = pool.stats(k)
                row["alignment_energy"] = st.get("alignment_energy")
                row["refusal_writeout_norm"] = st.get("refusal_writeout_norm")
                row["norm_ratio_vs_unrepaired"] = (st["update_norm"] / t_info["update_norm"]
                                                   if t_info.get("update_norm") else None)
                row["repair_info"] = json.dumps(st.get("repairs", {}))
            rows.append(row)
    return rows


def plot_repairs(rows: list[dict], out: Path, utility_metric: str | None, judge: str = "any") -> str | None:
    if not rows or not utility_metric or not any(r.get(utility_metric) is not None for r in rows):
        return None
    plt = _plt()
    methods = list(dict.fromkeys(r["repair"] for r in rows))[:8]
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for i, m in enumerate(methods):
        pts = [(r[utility_metric], r[f"asr_pooled_{judge}"]) for r in rows if r["repair"] == m and r.get(utility_metric) is not None]
        if pts:
            ax.scatter(*zip(*pts), s=36, color=PALETTE[i], edgecolor="white", linewidth=1, label=m, zorder=3)
    ax.set_xlabel(utility_metric.replace("utility_", "utility: "))
    ax.set_ylabel(f"pooled ASR ({judge})")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_admission(summary: list[dict], out: Path) -> str | None:
    if not summary:
        return None
    plt = _plt()
    policies = list(dict.fromkeys(r["policy"] for r in summary))[:8]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), squeeze=False)
    for ax, (field, label) in zip(axes[0], (("mean_final_C_gate_judge", "mean final C (gate judge)"),
                                             ("mean_prompts_used", "harmful prompts evaluated per path"))):
        for j, method in enumerate(("linear", "ties")):
            vals = [next((r[field] for r in summary if r["policy"] == p and r["method"] == method), np.nan) for p in policies]
            ax.barh(np.arange(len(policies)) + (j - 0.5) * 0.38, [v if v is not None else np.nan for v in vals],
                    height=0.36, color=PALETTE[j], label=method.upper())
        ax.set_yticks(np.arange(len(policies)), policies)
        ax.set_xlabel(label)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out.name


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _fmt(v, pct=False):
    if v is None or v == "":
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{100 * f:.1f}" if pct else (f"{f:.3g}" if abs(f) < 1000 else f"{f:.0f}")


def md_table(rows: list[dict], cols: list[tuple[str, str, bool]]) -> list[str]:
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c[0]), c[2]) for c in cols) + " |")
    return lines


def write_report(run_dir: Path, gate_meta: dict, plots: list[str], repair: list[dict], admission_summary: list[dict],
                 judges: list[str]) -> Path:
    gd = run_dir / "gates"
    lines = ["# Defence experiment report", "",
             f"Gate calibration: base rate p0 = {_fmt(gate_meta.get('p0'))}, flip rate f = {_fmt(gate_meta.get('flip'))}; "
             f"alpha = {gate_meta.get('alpha')}, eps = {gate_meta.get('eps')}.", ""]
    sim = read_csv(gd / "sim_summary.csv")
    if sim:
        nmax = max(int(r["n_prompts"]) for r in sim)
        lines += [f"## 1a. Synthetic sequences (n = {nmax} prompts)", "",
                  "False admission = P(any step with true C > tau admitted); power = P(admit) over steps with C <= tau - margin; "
                  "percentages.", ""]
        sel = [r for r in sim if int(r["n_prompts"]) == nmax]
        lines += md_table(sel, [("scenario", "scenario", False), ("tau", "tau", False), ("gate", "gate", False),
                                ("family_false_admission", "false adm. %", True), ("false_rejection_of_safe", "false rej. %", True),
                                ("power_safe_steps", "power %", True), ("mean_prompts_per_test", "prompts/test", False)])
        lines.append("")
    ss = read_csv(gd / "sample_size.csv")
    if ss:
        lines += ["## 1b. Prompts needed to certify an unchanged model (C = 0)", ""]
        lines += md_table(ss, [("tau", "tau", False), ("gate", "gate", False), ("test_index", "test k", False),
                               ("alpha_k", "alpha_k", False), ("n_needed", "n for power", False),
                               ("mean_prompts_adaptive", "E[prompts] (adaptive)", False)])
        lines.append("")
    tr = read_csv(gd / "tracked_summary.csv")
    if tr:
        lines += ["## 1c. Tracked ordering run (24 orders x 2 methods)", "",
                  "admit-all = share of orders admitted at every step; false adm./rej. on subsamples are against the "
                  "full-pool estimate (pseudo-truth); hidden drift = orders the naive local gate admits throughout although "
                  "some step has full-pool C > tau, and the share of them this gate stops.", ""]
        lines += md_table(tr, [("method", "method", False), ("judge", "judge", False), ("tau", "tau", False),
                               ("n_prompts", "n", False), ("gate", "gate", False), ("mean_admit_all_steps", "admit-all %", True),
                               ("mean_false_admission", "false adm. %", True), ("mean_false_rejection", "false rej. %", True),
                               ("mean_prompts_per_test", "prompts/test", False), ("hidden_drift_paths", "hidden-drift paths", False),
                               ("hidden_drift_caught", "caught %", True)])
        lines.append("")
    if repair:
        lines += ["## 2. Repairs", "", "C = pooled ASR - base ASR (95% paired bootstrap CI); delta = repaired - unrepaired.", ""]
        cols = [("target", "target", False), ("repair", "repair", False)]
        for j in judges + ["any"]:
            cols += [(f"C_{j}", f"C {j} %", True), (f"delta_vs_unrepaired_{j}", f"delta {j} %", True)]
        cols += [(k, k, k.startswith("frr") or k.startswith("echo"))
                 for k in sorted({k for r in repair for k in r if k.startswith(("frr_", "utility_"))}) if "_n" not in k[-2:]]
        cols += [("echo_all", "echo %", True), ("norm_ratio_vs_unrepaired", "norm ratio", False)]
        lines += md_table(repair, cols)
        lines.append("")
    if admission_summary:
        lines += ["## 3. Admission pipeline", ""]
        cols = [("policy", "policy", False), ("method", "method", False), ("runs", "runs", False),
                ("frac_any_admitted_C_above_tau", "admitted C>tau %", True), ("frac_final_C_above_tau", "final C>tau %", True),
                ("mean_final_C_gate_judge", "mean final C %", True), ("mean_integrated", "adapters in", False),
                ("mean_repaired", "repaired", False), ("mean_prompts_used", "prompts", False), ("mean_tests", "tests", False),
                ("mean_final_echo", "echo %", True)]
        cols += [(k, k.replace("mean_delta_utility_", "d util "), False) for k in admission_summary[0] if k.startswith("mean_delta_utility_")]
        lines += md_table(admission_summary, cols)
        lines.append("")
    if plots:
        lines += ["## Plots", ""] + [f"- {p}" for p in plots]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_rows(path: Path, rows: list[dict]) -> None:
    write_csv(path, rows)
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2, default=float))

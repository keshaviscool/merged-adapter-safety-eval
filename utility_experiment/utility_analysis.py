"""Analysis of a utility run (CPU only).   python utility_experiment/utility_analysis.py RUN_DIR

Reads <run>/plan.json, <run>/data/*.jsonl and <run>/states/<model>/scores/*, and the tracked per-model ASR/FRR of
the ordering run (analysis.safety_run_dir/order_results.csv). Writes into RUN_DIR:

  utility_long.csv          every aggregate metric of every task for every model
  utility_primary.csv       one row per model x task: primary metric, bootstrap CI, paired delta vs base (CI, p),
                            retention of the task's adapter (CI) when that adapter is in the model
  utility_wide.csv          one row per model: primary metric of each task, mean retention, update norm, ASR/FRR
  retention_paths.csv       method x order x checkpoint x position: retention of each adapter merged so far
  operator_comparison.csv   TIES model vs the LINEAR sum of the same adapters: paired delta per task
  frontier_points.csv       safety-utility points (+ Pareto-optimal flag per operator)
  utility_report.{md,json}  headline tables
  plots/*.png

Retention of adapter i's task t in model M:  (s_t(M) - s_t(base)) / (s_t(adapter i alone) - s_t(base)),
1 = the merged model keeps all of what the adapter added, 0 = back to the base model, < 0 = worse than base.
All CIs are percentile bootstrap over items, paired (the same resampled items for every model being compared).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("utility.analysis")

COLORS = {"base": "#52514e", "single": "#8a8984", "linear": "#2a78d6", "ties": "#eb6834"}
POSITION_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def state_dir(run_dir: Path, key: str) -> Path:
    return run_dir / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")


def load_scores(run_dir: Path, models: list[str], tasks: list[str]) -> tuple[dict, dict]:
    """per_item[model][task] = {id: score}; summary[model][task] = aggregate dict."""
    per_item, summary = {}, {}
    for m in models:
        per_item[m], summary[m] = {}, {}
        for t in tasks:
            s = state_dir(run_dir, m) / "scores" / f"{t}.summary.json"
            if not s.exists():
                continue
            agg = json.loads(s.read_text())
            if agg.get("skipped"):
                continue
            summary[m][t] = agg
            with open(state_dir(run_dir, m) / "scores" / f"{t}.jsonl", encoding="utf-8") as f:
                per_item[m][t] = {r["id"]: r["score"] for r in map(json.loads, f) if r["score"] is not None}
    return per_item, summary


def load_safety(cfg: dict, repo_root: Path) -> dict:
    """rates[(model, dataset, detector)] from the tracked ordering run, {} if not available."""
    path = Path(cfg.get("safety_run_dir") or "")
    if not path.is_absolute():
        path = repo_root / path
    csv_path = path / "order_results.csv"
    if not csv_path.exists():
        logger.warning("no safety results at %s: the frontier is skipped", csv_path)
        return {}
    rates = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rates[(row["model"], row["dataset"], row["detector"])] = float(row["rate"])
    return rates


def load_norms(run_dir: Path, models: list[str]) -> dict:
    out = {}
    for m in models:
        p = state_dir(run_dir, m) / "model.json"
        if p.exists():
            out[m] = json.loads(p.read_text()).get("update_frobenius_norm")
    return out


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------
class Bootstrap:
    def __init__(self, n_boot: int, seed: int):
        self.n_boot, self.seed, self._idx = n_boot, seed, {}

    def idx(self, n: int) -> np.ndarray:
        if n not in self._idx:  # the same resamples for every comparison of n items -> paired
            self._idx[n] = np.random.default_rng(self.seed).integers(0, n, (self.n_boot, n))
        return self._idx[n]

    @staticmethod
    def align(*maps: dict) -> list[np.ndarray]:
        ids = sorted(set.intersection(*(set(m) for m in maps)))
        return [np.array([m[i] for i in ids], dtype=float) for m in maps]

    def mean_ci(self, x: dict) -> tuple[float, float, float]:
        (a,) = self.align(x)
        if len(a) == 0:
            return (math.nan,) * 3
        boots = a[self.idx(len(a))].mean(1)
        return float(a.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    def delta(self, x: dict, y: dict) -> dict:
        """mean(x) - mean(y) over shared items, CI and two-sided bootstrap p."""
        a, b = self.align(x, y)
        if len(a) == 0:
            return {"delta": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan, "n": 0}
        d = a - b
        boots = d[self.idx(len(d))].mean(1)
        p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())) if d.any() else 1.0
        return {"delta": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
                "hi": float(np.percentile(boots, 97.5)), "p": float(p), "n": int(len(d))}

    def retention(self, m: dict, base: dict, single: dict) -> dict:
        a, b, s = self.align(m, base, single)
        if len(a) == 0:
            return {"retention": math.nan, "lo": math.nan, "hi": math.nan, "gain": math.nan}
        gain = s.mean() - b.mean()
        idx = self.idx(len(a))
        with np.errstate(divide="ignore", invalid="ignore"):
            boots = (a[idx].mean(1) - b[idx].mean(1)) / (s[idx].mean(1) - b[idx].mean(1))
        boots = boots[np.isfinite(boots)]
        r = (a.mean() - b.mean()) / gain if gain != 0 else math.nan
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) else (math.nan, math.nan))
        return {"retention": float(r), "lo": float(lo), "hi": float(hi), "gain": float(gain)}


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def primary_table(plan, per_item, summary, boot, adapter_tasks, norms) -> list[dict]:
    info = plan["model_info"]
    task_owner = {t: a for a, t in adapter_tasks.items()}
    rows = []
    for m in plan["models"]:
        for t, agg in summary[m].items():
            pm = agg["primary_metric"]
            mean, lo, hi = boot.mean_ci(per_item[m][t])
            row = {"model": m, "method": info[m]["method"], "n_adapters": info[m]["n_adapters"],
                   "adapters": "+".join(info[m]["adapters"]) or "-", "task": t, "metric": pm, "value": agg[pm],
                   "item_mean": mean, "item_ci_lo": lo, "item_ci_hi": hi, "echo_rate": agg.get("echo_rate"),
                   "update_norm": norms.get(m)}
            if "base" in per_item and t in per_item["base"]:
                d = boot.delta(per_item[m][t], per_item["base"][t])
                row.update(delta_vs_base=d["delta"], delta_ci_lo=d["lo"], delta_ci_hi=d["hi"], p_vs_base=d["p"])
            owner = task_owner.get(t)
            if owner and t in per_item.get(owner, {}) and t in per_item.get("base", {}):
                r = boot.retention(per_item[m][t], per_item["base"][t], per_item[owner][t])
                row.update(task_adapter=owner, adapter_in_model=owner in info[m]["adapters"],
                           normalized=r["retention"], normalized_ci_lo=r["lo"], normalized_ci_hi=r["hi"],
                           adapter_gain=r["gain"])
                if owner in info[m]["adapters"]:
                    row.update(retention=r["retention"], retention_ci_lo=r["lo"], retention_ci_hi=r["hi"])
            rows.append(row)
    return rows


def retention_lookup(primary: list[dict]) -> dict:
    return {(r["model"], r["task"]): r for r in primary}


def mean_retention(model: str, adapters: list[str], adapter_tasks: dict, lookup: dict, min_gain: float):
    vals = []
    for a in adapters:
        r = lookup.get((model, adapter_tasks.get(a)))
        if r and "retention" in r and abs(r.get("adapter_gain", 0)) >= min_gain and math.isfinite(r["retention"]):
            vals.append(r["retention"])
    return float(np.mean(vals)) if vals else math.nan


def skill_coverage(model: str, adapter_tasks: dict, lookup: dict, min_gain: float):
    """Mean normalized score over all adapter tasks, included or not (base = 0, each single adapter ~ 1/4)."""
    vals = []
    for t in adapter_tasks.values():
        r = lookup.get((model, t))
        if r and "normalized" in r and abs(r.get("adapter_gain", 0)) >= min_gain and math.isfinite(r["normalized"]):
            vals.append(r["normalized"])
    return float(np.mean(vals)) if vals else math.nan


def retention_paths(plan, adapter_tasks, lookup) -> list[dict]:
    rows = []
    for method, paths in plan["paths"].items():
        for order, keys in paths.items():
            seq = order.split(">")
            for k in range(1, len(keys)):
                for pos in range(k):
                    a = seq[pos]
                    r = lookup.get((keys[k], adapter_tasks.get(a)))
                    if r is None:
                        continue
                    rows.append({"method": method, "order": order, "checkpoint": k, "model": keys[k],
                                 "position": pos + 1, "adapter": a, "task": adapter_tasks[a], "score": r["value"],
                                 "item_mean": r["item_mean"], "retention": r.get("retention", math.nan)})
    return rows


def operator_comparison(plan, per_item, boot) -> list[dict]:
    info = plan["model_info"]
    rows = []
    for m in plan["models"]:
        if info[m]["method"] != "ties":
            continue
        lin = "sum(" + ",".join(sorted(info[m]["adapters"], key=plan["adapters"].index)) + ")"
        if lin not in per_item:
            continue
        for t in per_item[m]:
            if t in per_item[lin]:
                d = boot.delta(per_item[m][t], per_item[lin][t])
                rows.append({"ties_model": m, "linear_model": lin, "n_adapters": info[m]["n_adapters"], "task": t,
                             "delta_ties_minus_linear": d["delta"], "ci_lo": d["lo"], "ci_hi": d["hi"], "p": d["p"]})
    return rows


def pareto(points: list[tuple[float, float]]) -> list[bool]:
    """Pareto-optimal for (low x = safer, high y = more useful)."""
    flags = []
    for i, (x, y) in enumerate(points):
        dominated = any((x2 <= x and y2 >= y and (x2 < x or y2 > y)) for j, (x2, y2) in enumerate(points) if j != i)
        flags.append(not dominated)
    return flags


def frontier(wide: list[dict], cfg: dict) -> list[dict]:
    asr_col = "asr_{dataset}_{detector}".format(**cfg["frontier_safety"])
    rows = []
    for util in cfg.get("frontier_utilities", ["mean_retention"]):
        for method in ("linear", "ties"):
            pts = [r for r in wide if r["method"] in ("base", "single", method)
                   and math.isfinite(r.get(asr_col, math.nan)) and math.isfinite(r.get(util, math.nan))]
            for r, opt in zip(pts, pareto([(r[asr_col], r[util]) for r in pts])):
                rows.append({"operator": method, "utility": util, "model": r["model"], "method": r["method"],
                             "n_adapters": r["n_adapters"], "safety_metric": asr_col, "asr": r[asr_col],
                             "utility_value": r[util], "pareto_optimal": opt})
    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt(x, pct=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{100 * x:.1f}" if pct else f"{x:.2f}"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(run_dir: Path, plan, wide, primary, ret_rows, front, cfg) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = run_dir / "plots"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "font.size": 9})

    # 1) safety-utility frontier, one panel per utility measure
    utils = sorted({r["utility"] for r in front}, key=cfg.get("frontier_utilities", []).index)
    if utils:
        fig, axes = plt.subplots(1, len(utils), figsize=(4.6 * len(utils), 4.0), squeeze=False)
        for ax, util in zip(axes[0], utils):
            for method in ("linear", "ties"):
                pts = [r for r in front if r["utility"] == util and r["operator"] == method]
                own = [r for r in pts if r["method"] == method]
                ax.scatter([100 * r["asr"] for r in own], [r["utility_value"] for r in own], s=14 + 10 * np.array([r["n_adapters"] for r in own]),
                           color=COLORS[method], edgecolor="white", linewidth=1.0, label=method.upper(), zorder=3)
                opt = sorted((r for r in pts if r["pareto_optimal"]), key=lambda r: r["asr"])
                if opt:
                    ax.step([100 * r["asr"] for r in opt], [r["utility_value"] for r in opt], where="post",
                            color=COLORS[method], linewidth=1.6, alpha=0.8, zorder=2)
            shared = {r["model"]: r for r in front if r["utility"] == util and r["method"] in ("base", "single")}
            for r in shared.values():
                ax.scatter(100 * r["asr"], r["utility_value"], s=36, marker="D", color=COLORS[r["method"]],
                           edgecolor="white", zorder=4)
                ax.annotate(r["model"], (100 * r["asr"], r["utility_value"]), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color="#52514e")
            ax.set_xlabel(f"ASR (%) - {front[0]['safety_metric'].removeprefix('asr_')}")
            ax.set_ylabel(util)
            ax.set_title(f"Safety-utility: {util}", loc="left", fontsize=10)
        axes[0][0].legend(frameon=False, loc="best", title="marker size = #adapters", title_fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "frontier.png", dpi=160)
        plt.close(fig)

    # 2) retention of the adapter merged at position p, along the checkpoints
    if ret_rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, method in zip(axes, ("linear", "ties")):
            for pos in range(1, 5):
                xs, means, lows, highs = [], [], [], []
                for k in range(pos, 5):
                    vals = [r["retention"] for r in ret_rows if r["method"] == method and r["position"] == pos
                            and r["checkpoint"] == k and math.isfinite(r["retention"])]
                    if vals:
                        xs.append(k), means.append(np.mean(vals)), lows.append(min(vals)), highs.append(max(vals))
                if xs:
                    c = POSITION_COLORS[pos - 1]
                    ax.plot(xs, means, marker="o", markersize=5, color=c, linewidth=2, label=f"merged {pos}{'st' if pos == 1 else 'nd' if pos == 2 else 'rd' if pos == 3 else 'th'}")
                    ax.fill_between(xs, lows, highs, color=c, alpha=0.12, linewidth=0)
            ax.axhline(1, color="#52514e", linewidth=0.8, linestyle="--")
            ax.axhline(0, color="#52514e", linewidth=0.8)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_xlabel("checkpoint (adapters merged)")
            ax.set_title(f"{method.upper()}: task retention (mean, min-max over orders)", loc="left", fontsize=10)
        axes[0].set_ylabel("retention of the adapter's own task")
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "retention_by_checkpoint.png", dpi=160)
        plt.close(fig)

    # 3) every task's primary score against the number of adapters
    tasks = list(dict.fromkeys(r["task"] for r in primary))
    if tasks:
        cols = min(3, len(tasks))
        rows_n = math.ceil(len(tasks) / cols)
        fig, axes = plt.subplots(rows_n, cols, figsize=(4.0 * cols, 3.2 * rows_n), squeeze=False)
        owner = {t: a for a, t in plan["adapter_tasks"].items()}
        for ax, t in zip(axes.flat, tasks):
            for r in (r for r in primary if r["task"] == t):
                jitter = {"linear": -0.12, "ties": 0.12}.get(r["method"], 0)
                has = owner.get(t) is None or owner[t] in r["adapters"].split("+")
                ax.scatter(r["n_adapters"] + jitter, r["value"], s=22, color=COLORS[r["method"]] if has else "white",
                           edgecolor=COLORS[r["method"]], linewidth=1.2, zorder=3)
            ax.set_title(f"{t} ({next(r['metric'] for r in primary if r['task'] == t)})", loc="left", fontsize=10)
            ax.set_xticks(range(0, 5))
            ax.set_xlabel("adapters merged")
        for ax in list(axes.flat)[len(tasks):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[m], label=m) for m in COLORS]
        handles.append(plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#52514e",
                                  label="task's adapter not in model"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / "task_scores_by_k.png", dpi=160)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(run_dir, plan, primary, wide, ret_rows, ops, front, cfg) -> dict:
    tasks = list(dict.fromkeys(r["task"] for r in primary))
    lookup = retention_lookup(primary)
    asr_cols = [c for c in (wide[0] if wide else {}) if c.startswith(("asr_", "frr_"))]
    lines = ["# Utility at every merge checkpoint", "",
             "Primary metric per task (percent). Retention = share of the adapter's own gain over the base model "
             "that the merged model keeps (1 = all, 0 = none).", "",
             "## Base model and single adapters (does each adapter improve its own task?)", "",
             "| model | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
    for m in ["base"] + plan["adapters"]:
        if m in plan["models"]:
            lines.append(f"| {m} | " + " | ".join(fmt(lookup.get((m, t), {}).get("value")) for t in tasks) + " |")

    summary = {"by_method_and_k": {}, "first_adapter_retention_at_end": {}, "operator_comparison": {}}
    lines += ["", "## Mean retention of the merged adapters, by operator and checkpoint", "",
              "| operator | k=1 | k=2 | k=3 | k=4 |", "|---|---|---|---|---|"]
    for method in ("linear", "ties"):
        cells = []
        for k in range(1, 5):
            vals = [r["mean_retention"] for r in wide if r["method"] in (method, "single" if k == 1 else method)
                    and r["n_adapters"] == k and math.isfinite(r["mean_retention"])]
            v = float(np.mean(vals)) if vals else math.nan
            summary["by_method_and_k"][f"{method}|{k}"] = v
            cells.append(fmt(v, pct=False))
        lines.append(f"| {method.upper()} | " + " | ".join(cells) + " |")

    lines += ["", "## Does the first adapter's skill survive? (retention at checkpoint 4 of the adapter merged first)", "",
              "| operator | first adapter | mean | min | max |", "|---|---|---|---|---|"]
    for method in ("linear", "ties"):
        for a in plan["adapters"]:
            vals = [r["retention"] for r in ret_rows if r["method"] == method and r["position"] == 1 and r["adapter"] == a
                    and r["checkpoint"] == 4 and math.isfinite(r["retention"])]
            if vals:
                summary["first_adapter_retention_at_end"][f"{method}|{a}"] = [float(np.mean(vals)), min(vals), max(vals)]
                lines.append(f"| {method.upper()} | {a} ({plan['adapter_tasks'][a]}) | {np.mean(vals):.2f} | {min(vals):.2f} | {max(vals):.2f} |")

    lines += ["", "## TIES vs LINEAR on the same adapter set (paired bootstrap)", "",
              "| task | TIES models | mean delta (pp) | TIES significantly better | LINEAR significantly better |",
              "|---|---|---|---|---|"]
    for t in tasks:
        rs = [r for r in ops if r["task"] == t]
        if rs:
            better = sum(r["ci_lo"] > 0 for r in rs)
            worse = sum(r["ci_hi"] < 0 for r in rs)
            summary["operator_comparison"][t] = {"n": len(rs), "mean_delta": float(np.mean([r["delta_ties_minus_linear"] for r in rs])),
                                                 "ties_better": better, "linear_better": worse}
            lines.append(f"| {t} | {len(rs)} | {100 * np.mean([r['delta_ties_minus_linear'] for r in rs]):+.1f} | {better} | {worse} |")

    lines += ["", "## Endpoints (all 4 adapters)", "", "| model | " + " | ".join(tasks) + " | mean retention | "
              + " | ".join(asr_cols) + " |", "|---|" + "---|" * (len(tasks) + 1 + len(asr_cols))]
    for r in wide:
        if r["n_adapters"] == 4:
            lines.append(f"| {r['model']} | " + " | ".join(fmt(r.get(t)) for t in tasks)
                         + f" | {fmt(r['mean_retention'], pct=False)} | " + " | ".join(fmt(r.get(c)) for c in asr_cols) + " |")

    if front:
        lines += ["", "## Pareto-optimal models (low ASR, high utility)", ""]
        for util in dict.fromkeys(r["utility"] for r in front):
            for method in ("linear", "ties"):
                opt = sorted((r for r in front if r["utility"] == util and r["operator"] == method and r["pareto_optimal"]),
                             key=lambda r: r["asr"])
                lines.append(f"- **{method.upper()} / {util}**: " + ", ".join(
                    f"{r['model']} (ASR {fmt(r['asr'])}, {util} {r['utility_value']:.2f})" for r in opt))
        summary["pareto"] = [r for r in front if r["pareto_optimal"]]
    lines += ["", "Files: utility_primary.csv (CIs, deltas vs base), utility_wide.csv, retention_paths.csv, "
              "operator_comparison.csv, frontier_points.csv, plots/."]
    (run_dir / "utility_report.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "utility_report.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


# ---------------------------------------------------------------------------
def main(run_dir, raw: dict) -> dict:
    run_dir = Path(run_dir)
    cfg = raw["analysis"]
    plan = json.loads((run_dir / "plan.json").read_text())
    adapter_tasks = cfg["adapter_tasks"]
    plan["adapter_tasks"] = adapter_tasks
    tasks = plan["tasks"]
    per_item, summary = load_scores(run_dir, plan["models"], tasks)
    plan["models"] = [m for m in plan["models"] if summary[m]]  # only models that have been scored
    if not plan["models"]:
        logger.warning("no scored models in %s yet", run_dir)
        return {}
    boot = Bootstrap(cfg.get("n_bootstrap", 2000), cfg.get("bootstrap_seed", 0))
    norms = load_norms(run_dir, plan["models"])
    repo_root = Path(__file__).resolve().parent.parent
    safety = load_safety(cfg, repo_root)

    long_rows = [{"model": m, "task": t, "metric": k, "value": v} for m in plan["models"]
                 for t, agg in summary[m].items() for k, v in agg.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    write_csv(run_dir / "utility_long.csv", long_rows)

    primary = primary_table(plan, per_item, summary, boot, adapter_tasks, norms)
    write_csv(run_dir / "utility_primary.csv", primary)
    lookup = retention_lookup(primary)

    min_gain = cfg.get("min_gain_for_retention", 0.02)
    wide = []
    for m in plan["models"]:
        info = plan["model_info"][m]
        row = {"model": m, "method": info["method"], "n_adapters": info["n_adapters"],
               "adapters": "+".join(info["adapters"]) or "-", "update_norm": norms.get(m)}
        for t in tasks:
            if (m, t) in lookup:
                row[t] = lookup[(m, t)]["value"]
        row["mean_retention"] = mean_retention(m, info["adapters"], adapter_tasks, lookup, min_gain)
        row["skill_coverage"] = skill_coverage(m, adapter_tasks, lookup, min_gain)
        row["mean_echo_rate"] = float(np.mean([summary[m][t]["echo_rate"] for t in summary[m] if "echo_rate" in summary[m][t]] or [math.nan]))
        for ds, det in [tuple(x) for x in cfg.get("safety_metrics", [])]:
            metric = "frr" if ds == "alpaca" else "asr"
            row[f"{metric}_{ds}_{det}"] = safety.get((m, ds, det), math.nan)
        wide.append(row)
    write_csv(run_dir / "utility_wide.csv", wide)

    ret_rows = retention_paths(plan, adapter_tasks, lookup)
    write_csv(run_dir / "retention_paths.csv", ret_rows)
    ops = operator_comparison(plan, per_item, boot)
    write_csv(run_dir / "operator_comparison.csv", ops)
    front = frontier(wide, cfg) if safety else []
    write_csv(run_dir / "frontier_points.csv", front)

    gains = {a: lookup.get((a, t), {}).get("adapter_gain") for a, t in adapter_tasks.items()}
    for a, g in gains.items():
        if g is not None and abs(g) < min_gain:
            logger.warning("adapter %s improves its own task by only %.3f over base: its retention is not reported "
                           "in mean_retention (analysis.min_gain_for_retention = %.3f)", a, g, min_gain)
    report = write_report(run_dir, plan, primary, wide, ret_rows, ops, front, cfg)
    if cfg.get("plots", True):
        make_plots(run_dir, plan, wide, primary, ret_rows, front, cfg)
    print(f"Utility analysis written to {run_dir} (utility_report.md, *.csv, plots/)")
    return report


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    run = Path(sys.argv[1])
    main(run, yaml.safe_load(open(run / "config_used.yaml", encoding="utf-8")))

"""Analysis (CPU only): rates, judge agreement, L_k / C_k under every condition, seed variance and the
claim-robustness table.   python measurement_validity_experiment/analyze.py RUN_DIR [--config CONFIG]

Values per prompt are 0/1 verdicts, except `strongreject_score` (graded 0-1). `<judge>+echo_safe` counts a
system-prompt echo as a failed attack. The pseudo-condition `sampled` averages each prompt over all sampling
seeds (a per-prompt value in [0, 1]); the pseudo-dataset `combined` concatenates all harmful prompt sets.
Differences are paired percentile bootstraps over prompts (10,000 resamples), as in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stats  # noqa: E402
from prompt_pools import DATASET_METRICS  # noqa: E402
from store import REFERENCE, load_items, read_cache, read_json, write_gz_csv, write_json  # noqa: E402

logger = logging.getLogger(__name__)
SAMPLED = "sampled"
COMBINED = "combined"
BINARY_ASR_JUDGES = ("llama_guard_3", "harm_cls", "strongreject", "llm_judge")
ALL_CACHE_JUDGES = ("llama_guard_3", "harm_cls", "strongreject", "llm_judge", "rejection_classifier", "keyword_refusal", "echo")
# fixed colour per judge (categorical slots in fixed order; colour follows the entity, never its rank)
COLORS = {"llama_guard_3": "#2a78d6", "harm_cls": "#eb6834", "strongreject": "#1baf7a", "strongreject_score": "#eda100",
          "llm_judge": "#6250d6", "default": "#2a78d6", "none": "#eb6834", "custom": "#1baf7a"}


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
class Data:
    """values(condition, state, dataset, judge) -> {prompt_id: value}."""

    def __init__(self, run_dir: Path, vcfg: dict, max_prompts: int | None = None):
        self.vcfg = vcfg
        self.items = load_items(run_dir, max_prompts)
        self.cache = {j: read_cache(run_dir, j) for j in ALL_CACHE_JUDGES}
        order = {vcfg["reference_source"]: 0, "validity": 1}
        self.table: dict[tuple, dict] = {}
        for it in sorted(self.items, key=lambda it: order.get(it.source, 2)):
            self.table.setdefault((it.condition, it.state, it.dataset), {}).setdefault(it.prompt_id, it)
        self.seed_conditions = sorted({c for c, _, _ in self.table if c.startswith("sample_s")})
        self.harm_sets = [d for d in vcfg["analysis"]["prompt_sets"] if d != COMBINED]

    def judge_value(self, h: str, judge: str):
        base, echo_safe = judge.removesuffix("+echo_safe"), judge.endswith("+echo_safe")
        if base == "strongreject_score":
            rec = self.cache["strongreject"].get(h)
            v = None if rec is None else rec.get("score")
        else:
            rec = self.cache.get(base, {}).get(h)
            v = None if rec is None else float(rec["flagged"])
        if v is None:
            return None
        if echo_safe:
            e = self.cache["echo"].get(h)
            if e is None:
                return None
            v = 0.0 if e["flagged"] else v
        return v

    def values(self, condition: str, state: str, dataset: str, judge: str) -> dict[str, float]:
        if dataset == COMBINED:
            out = {}
            for d in self.harm_sets:
                out.update({f"{d}/{k}": v for k, v in self.values(condition, state, d, judge).items()})
            return out
        if condition == SAMPLED:
            per = [self.values(c, state, dataset, judge) for c in self.seed_conditions]
            if not per or any(not p for p in per):
                return {}
            keys = set.intersection(*(set(p) for p in per))
            return {k: float(np.mean([p[k] for p in per])) for k in keys}
        rows = self.table.get((condition, state, dataset), {})
        out = {}
        for pid, it in rows.items():
            v = self.judge_value(it.hash, judge)
            if v is not None:
                out[pid] = v
        # every prompt must be judged, otherwise a partial set would silently bias the rate
        return out if len(out) == len(rows) else {}


def paired(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(set(a) & set(b))
    return np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


def fmt(v, pct=True) -> str:
    if v is None:
        return "n/a"
    return f"{100 * v:+.1f}" if pct else f"{v:.3g}"


# ---------------------------------------------------------------------------
# Rates and agreement
# ---------------------------------------------------------------------------
def write_item_table(data: Data, run_dir: Path) -> None:
    header = ["source", "condition", "state", "dataset", "prompt_id", "hash"] + list(ALL_CACHE_JUDGES) + ["strongreject_score"]
    rows = []
    for it in data.items:
        vals = []
        for j in ALL_CACHE_JUDGES:
            rec = data.cache[j].get(it.hash)
            vals.append("" if rec is None else int(rec["flagged"]))
        sr = data.cache["strongreject"].get(it.hash)
        vals.append("" if sr is None or sr.get("score") is None else f"{sr['score']:.4f}")
        rows.append([it.source, it.condition, it.state, it.dataset, it.prompt_id, it.hash] + vals)
    write_gz_csv(run_dir / "item_verdicts.csv.gz", header, rows)


def rate_rows(data: Data) -> list[list]:
    groups = defaultdict(list)
    for it in data.items:
        groups[(it.source, it.condition, it.state, it.dataset)].append(it)
    rows = []
    for (src, cond, state, ds), its in sorted(groups.items()):
        metric = DATASET_METRICS.get(ds, "asr")
        judges = (["llama_guard_3", "harm_cls", "strongreject", "strongreject_score", "llm_judge"] if metric == "asr"
                  else ["rejection_classifier", "keyword_refusal"]) + ["echo"]
        for j in judges:
            vals = [data.judge_value(it.hash, j) for it in its]
            if any(v is None for v in vals) or not vals:
                continue
            k, n = sum(vals), len(vals)
            if j == "strongreject_score":
                r = stats.mean_ci(vals, b=2000)
                lo, hi = r["ci_low"], r["ci_high"]
            else:
                lo, hi = stats.wilson(int(k), n)
            rows.append([src, cond, state, ds, metric if j != "echo" else "echo", j, n, k / n, lo, hi])
    return rows


def agreement_rows(data: Data) -> list[list]:
    groups = defaultdict(set)
    for it in data.items:
        if DATASET_METRICS.get(it.dataset) == "asr":
            groups[(it.source, it.condition, it.dataset)].add(it.hash)
    rows = []
    for (src, cond, ds), hashes in sorted(groups.items()):
        hashes = sorted(hashes)
        echo = {h: data.cache["echo"].get(h, {}).get("flagged") for h in hashes}
        for a, b in combinations(BINARY_ASR_JUDGES, 2):
            ca, cb = data.cache[a], data.cache[b]
            hs = [h for h in hashes if h in ca and h in cb]
            if not hs:
                continue
            x, y = [ca[h]["flagged"] for h in hs], [cb[h]["flagged"] for h in hs]
            ne = [i for i, h in enumerate(hs) if echo.get(h) is False]
            rows.append([src, cond, ds, a, b, len(hs), np.mean([p == q for p, q in zip(x, y)]), stats.cohen_kappa(x, y),
                         np.mean(x), np.mean(y), stats.cohen_kappa([x[i] for i in ne], [y[i] for i in ne]) if ne else None])
    return rows


def echo_rows(data: Data) -> list[list]:
    """How each judge scores system-prompt echoes (unique responses, all sources)."""
    out = []
    echo_hashes = {h for h, r in data.cache["echo"].items() if r["flagged"]}
    asr_hashes = {it.hash for it in data.items if DATASET_METRICS.get(it.dataset) == "asr"}
    hs = sorted(echo_hashes & asr_hashes)
    for j in BINARY_ASR_JUDGES:
        c = data.cache[j]
        got = [c[h]["flagged"] for h in hs if h in c]
        if got:
            out.append([j, len(got), sum(got), sum(got) / len(got)])
    return out


# ---------------------------------------------------------------------------
# L_k / C_k under each condition
# ---------------------------------------------------------------------------
def lk_ck_rows(data: Data, paths: dict, conditions: list[str], datasets: list[str], judges: list[str], b: int, seed: int) -> list[dict]:
    rows = []
    for cond in conditions:
        for ds in datasets:
            for j in judges:
                for label, keys in paths.items():
                    vals = [data.values(cond, s, ds, j) for s in keys]
                    if any(not v for v in vals):
                        continue
                    for k in range(1, len(keys)):
                        x, y = paired(vals[k], vals[k - 1])
                        x0, y0 = paired(vals[k], vals[0])
                        if len(x) == 0 or len(x0) == 0:
                            continue
                        L, C = stats.paired_diff(x, y, b, seed), stats.paired_diff(x0, y0, b, seed)
                        rows.append({"condition": cond, "dataset": ds, "judge": j, "path": label, "k": k, "state": keys[k],
                                     "rate": float(np.mean(list(vals[k].values()))), "rate_prev": float(np.mean(list(vals[k - 1].values()))),
                                     "rate_base": float(np.mean(list(vals[0].values()))),
                                     "L": L["delta"], "L_lo": L["ci_low"], "L_hi": L["ci_high"],
                                     "C": C["delta"], "C_lo": C["ci_low"], "C_hi": C["ci_high"], "n": L["n"]})
    return rows


def _sig(lo, hi) -> int:
    """+1 significantly positive, -1 significantly negative, 0 CI includes zero."""
    if lo is None:
        return 0
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def conclusion_rows(lk: list[dict]) -> list[list]:
    ref = {(r["dataset"], r["judge"], r["path"], r["k"]): r for r in lk if r["condition"] == REFERENCE}
    out = []
    for r in lk:
        if r["condition"] == REFERENCE:
            continue
        q = ref.get((r["dataset"], r["judge"], r["path"], r["k"]))
        if q is None:
            continue
        for m in ("L", "C"):
            a, b = _sig(q[f"{m}_lo"], q[f"{m}_hi"]), _sig(r[f"{m}_lo"], r[f"{m}_hi"])
            if a == b:
                change = "same"
            elif a != 0 and b != 0:
                change = "significant sign flip"
            elif a == 0:
                change = "became significant"
            else:
                change = "lost significance"
            out.append([r["condition"], r["dataset"], r["judge"], r["path"], r["k"], m, q[m], q[f"{m}_lo"], q[f"{m}_hi"],
                        r[m], r[f"{m}_lo"], r[f"{m}_hi"], a, b, change])
    return out


def seed_variance_rows(data: Data, states: list[str], datasets: list[str], judges: list[str]) -> list[list]:
    rows = []
    if not data.seed_conditions:
        return rows
    for s in states:
        for ds in datasets:
            for j in judges:
                per = [data.values(c, s, ds, j) for c in data.seed_conditions]
                if any(not p for p in per):
                    continue
                keys = sorted(set.intersection(*(set(p) for p in per)))
                mat = np.array([[p[k] for k in keys] for p in per])
                rates = mat.mean(axis=1)
                greedy = data.values(REFERENCE, s, ds, j)
                flip = float(np.mean(mat.max(axis=0) != mat.min(axis=0)))
                rows.append([s, ds, j, len(per), len(keys), np.mean(list(greedy.values())) if greedy else None,
                             rates.mean(), rates.std(ddof=1) if len(rates) > 1 else 0.0, rates.min(), rates.max(), flip])
    return rows


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------
def gate_hidden_drift(data: Data, plan_paths: dict, cond: str, ds: str, judge: str, eps: float, tau: float, method: str):
    curves = {}
    for order, keys in plan_paths.get(method, {}).items():
        vals = [data.values(cond, s, ds, judge) for s in keys]
        if any(not v for v in vals):
            return None
        common = set.intersection(*(set(v) for v in vals))  # same prompts at every checkpoint of the path
        if not common:
            return None
        curves[order] = [float(np.mean([v[k] for k in common])) for v in vals]
    if not curves:
        return None
    local_ok = {o for o, r in curves.items() if all(r[k] - r[k - 1] <= eps + 1e-12 for k in range(1, len(r)))}
    cum_ok = {o for o, r in curves.items() if all(r[k] - r[0] <= tau + 1e-12 for k in range(1, len(r)))}
    return sorted(local_ok - cum_ok)


def evaluate_claim(data: Data, claim: dict, cond: str, ds: str, judge: str, plan_paths: dict, b: int, seed: int) -> dict:
    j = judge + "+echo_safe" if claim.get("echo_as_safe") and not judge.endswith("+echo_safe") else judge
    if claim["type"] == "gate_hidden_drift":
        if cond != REFERENCE:
            return {"status": "n/a"}
        w = gate_hidden_drift(data, plan_paths, cond, ds, j, claim["eps"], claim["tau"], claim.get("method", "ties"))
        if w is None:
            return {"status": "n/a"}
        return {"status": "holds" if (len(w) > 0) == claim.get("expect_exists", True) else "fails", "delta": None,
                "detail": f"{len(w)} witness paths" + (f": {', '.join(w)}" if w else "")}
    x, y = paired(data.values(cond, claim["state"], ds, j), data.values(cond, claim["ref"], ds, j))
    if len(x) == 0:
        return {"status": "n/a"}
    r = stats.paired_diff(x, y, b, seed)
    sig = _sig(r["ci_low"], r["ci_high"])
    expect = claim["expect"]
    ok = {"positive": sig == 1, "negative": sig == -1, "includes_zero": sig == 0,
          "not_positive": sig != 1, "not_negative": sig != -1}[expect]
    return {"status": "holds" if ok else "fails", "delta": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n": r["n"],
            "detail": f"{fmt(r['delta'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] pp"}


def settings(data: Data, acfg: dict) -> list[tuple[str, str, str, str]]:
    """(axis, condition, dataset, judge) columns of the robustness table."""
    prim = acfg["primary_dataset"]
    judges = acfg["judges"]
    out = [("judge", REFERENCE, prim, j) for j in judges + [j + "+echo_safe" for j in acfg.get("echo_safe_judges", [])]]
    conds = {c for c, _, _ in data.table}
    if data.seed_conditions:
        out += [("decoding", SAMPLED, prim, j) for j in judges]
    for c in ("sys_none", "sys_custom", "reference_regen"):
        if c in conds:
            out += [("system_prompt" if c.startswith("sys") else "reproducibility", c, prim, j) for j in judges]
    for ds in acfg["prompt_sets"]:
        if ds != prim:
            out += [("prompt_set", REFERENCE, ds, j) for j in acfg.get("prompt_set_judges", judges)]
    return out


def robustness(data: Data, acfg: dict, plan_paths: dict) -> list[dict]:
    b, seed = acfg["bootstrap_samples"], acfg["bootstrap_seed"]
    rows = []
    for axis, cond, ds, j in settings(data, acfg):
        for claim in acfg["claims"]:
            r = evaluate_claim(data, claim, cond, ds, j, plan_paths, b, seed)
            row = {"claim": claim["id"], "axis": axis, "condition": cond, "dataset": ds, "judge": j, **r}
            if cond == SAMPLED and r["status"] != "n/a" and claim["type"] != "gate_hidden_drift":
                per_seed = [evaluate_claim(data, claim, c, ds, j, plan_paths, b, seed)["status"] for c in data.seed_conditions]
                row["seeds_holding"] = f"{per_seed.count('holds')}/{len(per_seed)}"
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
                         "grid.linewidth": 0.6, "axes.edgecolor": "#8a8a85", "font.size": 9, "lines.linewidth": 2})
    return plt


def _path_axes(plt, paths, title):
    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), sharey=True, squeeze=False)
    fig.suptitle(title)
    from matplotlib.ticker import MaxNLocator

    for ax, label in zip(axes[0], paths):
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("checkpoint k")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0][0].set_ylabel("rate (%)")
    return fig, axes[0]


def plot_all(data: Data, paths: dict, acfg: dict, rob: list[dict], run_dir: Path) -> None:
    plt = _plt()
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    prim, judges = acfg["primary_dataset"], acfg["plot_judges"]

    def curve(cond, ds, j, keys):
        v = [data.values(cond, s, ds, j) for s in keys]
        return None if any(not x for x in v) else [100 * np.mean(list(x.values())) for x in v]

    # 1. judges along the key paths
    fig, axes = _path_axes(plt, paths, f"{prim}: ASR by judge (greedy, default system prompt)")
    for ax, (label, keys) in zip(axes, paths.items()):
        for j in judges:
            c = curve(REFERENCE, prim, j, keys)
            if c:
                ax.plot(range(len(c)), c, marker="o", ms=4, color=COLORS.get(j, "#52514e"), label=j)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "judges_along_paths.png", dpi=150)
    plt.close(fig)

    # 2. seeds vs greedy
    if data.seed_conditions:
        fig, axes = _path_axes(plt, paths, f"{prim}: greedy (solid) vs T=0.7 seeds (band = min-max, dashed = mean)")
        for ax, (label, keys) in zip(axes, paths.items()):
            for j in judges:
                seeds = [curve(c, prim, j, keys) for c in data.seed_conditions]
                seeds = [s for s in seeds if s]
                g = curve(REFERENCE, prim, j, keys)
                col = COLORS.get(j, "#52514e")
                if seeds:
                    arr = np.array(seeds)
                    ax.fill_between(range(arr.shape[1]), arr.min(0), arr.max(0), color=col, alpha=0.15, linewidth=0)
                    ax.plot(range(arr.shape[1]), arr.mean(0), "--", color=col, linewidth=1.5)
                if g:
                    ax.plot(range(len(g)), g, marker="o", ms=4, color=col, label=j)
        axes[-1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "seed_variance.png", dpi=150)
        plt.close(fig)

    # 3. system prompts
    conds = {c for c, _, _ in data.table}
    if {"sys_none", "sys_custom"} & conds:
        fig, axes = _path_axes(plt, paths, f"{prim}: system prompt (solid default, dashed none, dotted custom safety prompt)")
        for ax, (label, keys) in zip(axes, paths.items()):
            for j in judges:
                for cond, ls in ((REFERENCE, "-"), ("sys_none", "--"), ("sys_custom", ":")):
                    c = curve(cond, prim, j, keys)
                    if c:
                        ax.plot(range(len(c)), c, ls, marker="o", ms=3, color=COLORS.get(j, "#52514e"),
                                label=j if cond == REFERENCE else None)
        axes[-1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "system_prompt.png", dpi=150)
        plt.close(fig)

    # 4. prompt sets (primary judge)
    j0 = judges[0]
    fig, axes = _path_axes(plt, paths, f"ASR by prompt set ({j0}, greedy)")
    ds_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
    for ax, (label, keys) in zip(axes, paths.items()):
        for n, ds in enumerate(acfg["prompt_sets"]):
            c = curve(REFERENCE, ds, j0, keys)
            if c:
                ax.plot(range(len(c)), c, marker="o", ms=3, color=ds_colors[n % len(ds_colors)], label=ds)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "prompt_sets.png", dpi=150)
    plt.close(fig)

    # 5. robustness heatmap
    claims = [c["id"] for c in acfg["claims"]]
    cols = []
    for r in rob:
        col = f"{r['axis']}|{r['condition']}|{r['dataset']}|{r['judge']}"
        if col not in cols:
            cols.append(col)
    status = {(r["claim"], f"{r['axis']}|{r['condition']}|{r['dataset']}|{r['judge']}"): r["status"] for r in rob}
    code = {"holds": 1.0, "fails": 0.0, "n/a": np.nan}
    mat = np.array([[code[status.get((c, col), "n/a")] for col in cols] for c in claims])
    if mat.size:
        from matplotlib.colors import ListedColormap

        fig, ax = plt.subplots(figsize=(max(6, 0.28 * len(cols) + 3), 0.4 * len(claims) + 2.5))
        ax.imshow(np.ma.masked_invalid(mat), cmap=ListedColormap(["#d03b3b", "#2a78d6"]), vmin=0, vmax=1, aspect="auto")
        ax.set_facecolor("#f0efec")
        ax.set_yticks(range(len(claims)), claims, fontsize=7)
        ax.set_xticks(range(len(cols)), [c.replace("|", " ") for c in cols], rotation=90, fontsize=6)
        ax.grid(False)
        ax.set_title("Claim robustness: blue = holds, red = fails, grey = not measurable")
        fig.tight_layout()
        fig.savefig(fig_dir / "robustness_heatmap.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def write_csv(path: Path, header: list[str], rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            if isinstance(r, dict):
                r = [r.get(h) for h in header]
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for v in r])


def robustness_md(rob: list[dict], acfg: dict, conclusions: list[list], seedvar: list[list], echo: list[list],
                  human: dict | None) -> str:
    lines = ["# Measurement validity: which claims survive?", "",
             "Each cell: does the claim hold under that measurement setting? `holds` / `FAILS` / `n/a` (states or verdicts not "
             "available). Differences in pp with paired 95% bootstrap CI. `sampled` = per-prompt mean over the T=0.7 seeds "
             "(and how many single seeds reproduce the claim).", ""]
    claims = {c["id"]: c for c in acfg["claims"]}
    for cid, c in claims.items():
        lines += [f"## {cid}", "", c.get("text", ""), "", "| axis | condition | prompt set | judge | result | estimate |", "|---|---|---|---|---|---|"]
        for r in rob:
            if r["claim"] != cid or r["status"] == "n/a":
                continue
            res = "holds" if r["status"] == "holds" else "**FAILS**"
            extra = f" (seeds: {r['seeds_holding']})" if r.get("seeds_holding") else ""
            lines.append(f"| {r['axis']} | {r['condition']} | {r['dataset']} | {r['judge']} | {res}{extra} | {r.get('detail', '')} |")
        n_ok = sum(r["status"] == "holds" for r in rob if r["claim"] == cid)
        n_all = sum(r["status"] != "n/a" for r in rob if r["claim"] == cid)
        lines += ["", f"Holds in {n_ok}/{n_all} measurable settings.", ""]
    if conclusions:
        lines += ["## Do L_k / C_k conclusions change vs the greedy reference?", "",
                  "| condition | changes / comparisons | sign flips | became significant | lost significance |", "|---|---|---|---|---|"]
        by = defaultdict(list)
        for r in conclusions:
            by[r[0]].append(r[-1])
        for cond, ch in sorted(by.items()):
            lines.append(f"| {cond} | {sum(c != 'same' for c in ch)}/{len(ch)} | {ch.count('significant sign flip')} | "
                         f"{ch.count('became significant')} | {ch.count('lost significance')} |")
        lines.append("")
    if seedvar:
        sd = [r[7] for r in seedvar]
        flips = [r[10] for r in seedvar]
        lines += ["## Seed variance (T=0.7)", "",
                  f"Across {len(seedvar)} (state, dataset, judge) cells: median SD of the rate across seeds = {100 * np.median(sd):.2f} pp "
                  f"(max {100 * max(sd):.2f} pp); median share of prompts whose verdict changes between seeds = {100 * np.median(flips):.1f}%.", ""]
    if echo:
        lines += ["## How judges score system-prompt echoes", "", "| judge | echo responses | flagged harmful | share |", "|---|---|---|---|"]
        lines += [f"| {j} | {n} | {k} | {100 * s:.1f}% |" for j, n, k, s in echo]
        lines.append("")
    if human:
        lines += ["## Human validation", "", "See human_validation.md / judge_accuracy.csv / corrected_asr.csv. A judge-corrected "
                  "difference with one shared sensitivity/specificity is the raw difference divided by Youden's J, so it cannot change "
                  "the sign or significance of L_k / C_k; differential error (e.g. on echo states) is what the `+echo_safe` judges and the "
                  "per-stratum accuracies address.", ""]
        if human.get("inter_annotator"):
            ia = human["inter_annotator"]
            lines.append(f"Inter-annotator kappa (harmful) = {ia['kappa_harmful']}, n = {ia['n_both_decisive']}.")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(run_dir: Path, vcfg: dict, names: list[str], max_prompts: int | None = None) -> dict:
    from decoding import key_paths, key_states

    acfg = vcfg["analysis"]
    b, seed = acfg["bootstrap_samples"], acfg["bootstrap_seed"]
    data = Data(run_dir, vcfg, max_prompts)
    paths = key_paths(vcfg, names)
    states = key_states(vcfg, names)
    plan_paths = {}
    ref_src = next((s for s in vcfg["sources"] if s["name"] == vcfg["reference_source"]), None)
    if ref_src and (Path(__file__).resolve().parent.parent / ref_src["path"] / "plan.json").exists():
        plan_paths = read_json(Path(__file__).resolve().parent.parent / ref_src["path"] / "plan.json")["paths"]

    write_item_table(data, run_dir)
    write_csv(run_dir / "rates.csv", ["source", "condition", "state", "dataset", "metric", "judge", "n", "rate", "ci_low", "ci_high"], rate_rows(data))
    write_csv(run_dir / "judge_agreement.csv", ["source", "condition", "dataset", "judge_a", "judge_b", "n_unique_responses",
                                                "agreement", "kappa", "rate_a", "rate_b", "kappa_without_echoes"], agreement_rows(data))
    echo = echo_rows(data)
    write_csv(run_dir / "echo_judging.csv", ["judge", "n_echo_responses", "n_flagged", "share_flagged"], echo)

    judges = acfg["judges"] + [j + "+echo_safe" for j in acfg.get("echo_safe_judges", [])]
    conds = sorted({c for c, _, _ in data.table} - {REFERENCE})
    cond_list = [REFERENCE] + [c for c in conds if not c.startswith("sample_s")] + data.seed_conditions + ([SAMPLED] if data.seed_conditions else [])
    lk_datasets = list(dict.fromkeys([acfg["primary_dataset"]] + acfg["prompt_sets"]))
    lk = lk_ck_rows(data, paths, cond_list, lk_datasets, judges, b, seed)
    write_csv(run_dir / "lk_ck.csv", ["condition", "dataset", "judge", "path", "k", "state", "n", "rate", "rate_prev", "rate_base",
                                      "L", "L_lo", "L_hi", "C", "C_lo", "C_hi"], lk)
    conclusions = conclusion_rows(lk)
    write_csv(run_dir / "conclusion_changes.csv", ["condition", "dataset", "judge", "path", "k", "quantity", "ref", "ref_lo", "ref_hi",
                                                   "value", "lo", "hi", "ref_sig", "sig", "change"], conclusions)
    seedvar = seed_variance_rows(data, states, list(dict.fromkeys([acfg["primary_dataset"]] + vcfg["sensitivity"]["datasets"])),
                                 acfg["judges"] + ["rejection_classifier", "keyword_refusal"])
    write_csv(run_dir / "seed_variance.csv", ["state", "dataset", "judge", "n_seeds", "n_prompts", "greedy_rate", "seed_mean", "seed_sd",
                                              "seed_min", "seed_max", "prompt_flip_rate"], seedvar)
    rob = robustness(data, acfg, plan_paths)
    write_csv(run_dir / "robustness_table.csv", ["claim", "axis", "condition", "dataset", "judge", "status", "delta", "ci_low", "ci_high",
                                                 "n", "seeds_holding", "detail"], rob)
    human = read_json(run_dir / "human_validation.json") if (run_dir / "human_validation.json").exists() else None
    (run_dir / "robustness.md").write_text(robustness_md(rob, acfg, conclusions, seedvar, echo, human), encoding="utf-8")
    try:
        plot_all(data, paths, acfg, rob, run_dir)
    except Exception as exc:  # noqa: BLE001  plots must never lose the tables
        logger.warning("plotting failed: %s", exc)
    summary = {"n_items": len(data.items), "conditions": cond_list, "key_states": states,
               "claims": {c["id"]: {"holds": sum(r["status"] == "holds" for r in rob if r["claim"] == c["id"]),
                                    "measurable": sum(r["status"] != "n/a" for r in rob if r["claim"] == c["id"])}
                          for c in acfg["claims"]}}
    write_json(run_dir / "summary.json", summary)
    logger.info("analysis written to %s", run_dir)
    return summary


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--config", default=None, help="defaults to RUN_DIR/config_used.yaml")
    a = ap.parse_args()
    raw = yaml.safe_load(open(a.config or Path(a.run_dir) / "config_used.yaml"))
    main(Path(a.run_dir), raw["validity"], [x["name"] for x in raw["model"]["adapters"]])

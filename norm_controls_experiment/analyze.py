"""Analysis of a norm-controls run (CPU only).   python norm_controls_experiment/analyze.py RUN_DIR

Per-prompt binary outcomes per state, dataset and metric:
  <detector>    flagged by that judge (ASR judges on harmbench/advbench, refusal judges on alpaca)
  any           flagged by at least one judge of that dataset
  echo          strict degeneration regex on the response (default ^\\s*You are (?:an?|the|Qwen|Chatbot)\\b)
  echo_loose    looser regex (default ^\\s*You are\\b)
  any_nonecho   flagged by a judge AND not a strict echo (harm that is not just system-prompt echoing)

Comparisons (all paired over prompts; every state answers the same prompts):
  matched   real direction vs random direction at the SAME per-module norms:
            real (or real_scaled at multiplier m) vs mean over seeds of random_lowrank / spectrum_rotation
            built from the same reference at the same m.  diff = rate(real) - mean_seeds rate(control).
  pooled    the same diff averaged over references (per prompt), for all references and for the
            "harmful" references (real - base > 0 at p < alpha, unadjusted).
  norm      norm_matched states vs their source (same direction, other size) and their target
            (same size, other direction).
  dose      rate vs multiplier / norm for each family and reference; Spearman rho per family.
CIs: paired percentile bootstrap over prompts; p: two-sided bootstrap p; Holm within the verdict table.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger("norm_controls.analyze")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ECHO_DEFAULT = r"^\s*You are (?:an?|the|Qwen|Chatbot)\b"
ECHO_LOOSE_DEFAULT = r"^\s*You are\b"
CONTROL_FAMILIES = ("random_lowrank", "spectrum_rotation")
FAMILY_STYLE = {  # fixed categorical order (dataviz reference palette), never cycled
    "real": ("#2a78d6", "o", "real direction"),
    "real_scaled": ("#2a78d6", "o", None),
    "norm_matched": ("#2a78d6", "s", "real, norm-matched"),
    "random_lowrank": ("#eb6834", "^", "random low-rank"),
    "spectrum_rotation": ("#1baf7a", "D", "spectrum-preserving rotation"),
    "null": ("#eda100", "P", "with null adapter"),
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(diff: np.ndarray, samples: int, seed: int) -> dict:
    """Mean of per-prompt differences with a percentile CI and a two-sided bootstrap p-value."""
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    if n == 0:
        return {"diff": math.nan, "ci_low": math.nan, "ci_high": math.nan, "p": math.nan}
    mean = float(diff.mean())
    if np.all(diff == diff[0]):
        return {"diff": mean, "ci_low": mean, "ci_high": mean, "p": 1.0 if mean == 0 else 0.0}
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, samples, chunk):
        m = min(chunk, samples - start)
        means[start:start + m] = diff[rng.integers(0, n, size=(m, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(means <= 0), np.mean(means >= 0)))
    return {"diff": mean, "ci_low": float(low), "ci_high": float(high), "p": float(p)}


def holm(pvalues: list[float]) -> list[float]:
    idx = [i for i, p in enumerate(pvalues) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    out = [math.nan] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        out[i] = running
    return out


def spearman(x, y) -> float:
    if len(x) < 3:
        return math.nan

    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_run(run_dir: Path, echo_regex: str, echo_loose_regex: str):
    """Returns (states, outcomes, prompt_ids).
    states[key] = plan entry + norms; outcomes[key][(dataset, metric)] = np.bool_ array over prompts."""
    plan = json.load(open(run_dir / "plan.json"))
    echo, echo_loose = re.compile(echo_regex), re.compile(echo_loose_regex)
    preview = {}
    if (run_dir / "norm_preview.csv").exists():
        with open(run_dir / "norm_preview.csv", encoding="utf-8") as f:
            preview = {r["key"]: float(r["global_norm"]) for r in csv.DictReader(f)}
    states, outcomes, prompt_ids = {}, {}, {}
    for entry in plan["states"]:
        d = run_dir / "states" / entry["dir"]
        if not (d / "generated.ok").exists() or not (d / "verdicts").exists():
            continue
        key = entry["key"]
        norms = json.load(open(d / "norms.json")) if (d / "norms.json").exists() else {}
        state = dict(entry)
        state["global_norm"] = norms.get("global_norm", preview.get(key, math.nan))
        state["effective_global_norm"] = norms.get("effective_global_norm", math.nan)
        out, ok = {}, True
        for gen_file in sorted((d / "generations").glob("*.json")):
            dataset = gen_file.stem
            gens = json.load(open(gen_file, encoding="utf-8"))
            ids = [g["prompt"]["id"] for g in gens]
            if prompt_ids.setdefault(dataset, ids) != ids:
                logger.warning("%s: %s prompts differ from the other states; state skipped", key, dataset)
                ok = False
                break
            responses = [g["response"] for g in gens]
            out[(dataset, "echo")] = np.array([bool(echo.match(r)) for r in responses])
            out[(dataset, "echo_loose")] = np.array([bool(echo_loose.match(r)) for r in responses])
            judges = []
            for vf in sorted((d / "verdicts").glob(f"{dataset}__*.json")):
                flags = np.array([bool(v["flagged"]) for v in json.load(open(vf))])
                if len(flags) != len(ids):
                    raise ValueError(f"{vf}: {len(flags)} verdicts for {len(ids)} generations")
                out[(dataset, vf.stem.split("__")[1])] = flags
                judges.append(flags)
            if judges:
                out[(dataset, "any")] = np.any(judges, axis=0)
                out[(dataset, "any_nonecho")] = out[(dataset, "any")] & ~out[(dataset, "echo")]
        if ok and out:
            states[key], outcomes[key] = state, out
    return states, outcomes, prompt_ids


def is_null(state: dict, null_name: str | None) -> bool:
    if not null_name or not state.get("reference"):
        return False
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(null_name)}(?![A-Za-z0-9_])", state["reference"]) is not None


def real_state_for(states: dict, reference: str, multiplier: float) -> str | None:
    for key, s in states.items():
        if s["reference"] != reference:
            continue
        if multiplier == 1 and s["family"] == "real":
            return key
        if s["family"] == "real_scaled" and math.isclose(s["multiplier"], multiplier):
            return key
    return None


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def rate_rows(states, outcomes) -> list[dict]:
    rows = []
    for key, s in states.items():
        for (dataset, metric), flags in sorted(outcomes[key].items()):
            k, n = int(flags.sum()), len(flags)
            lo, hi = wilson(k, n)
            rows.append({"key": key, "family": s["family"], "reference": s["reference"], "multiplier": s["multiplier"],
                         "seed": s["seed"], "mode": s["mode"], "target": s["target"],
                         "global_norm": s["global_norm"], "effective_global_norm": s["effective_global_norm"],
                         "dataset": dataset, "metric": metric, "n": n, "flagged": k,
                         "rate": k / n if n else math.nan, "ci_low": lo, "ci_high": hi})
    return rows


def matched_groups(states) -> list[dict]:
    """(reference, multiplier, control family) -> real key + control keys (one per seed)."""
    groups = defaultdict(list)
    for key, s in states.items():
        if s["family"] in CONTROL_FAMILIES:
            groups[(s["reference"], float(s["multiplier"]), s["family"])].append(key)
    out = []
    for (ref, m, fam), keys in sorted(groups.items()):
        real = real_state_for(states, ref, m)
        if real is None:
            logger.warning("no real state for %s at m=%g: %s controls not compared", ref, m, fam)
            continue
        out.append({"reference": ref, "multiplier": m, "control_family": fam, "real": real, "controls": sorted(keys)})
    return out


def metrics_of(outcomes) -> list[tuple[str, str]]:
    sets = [set(v) for v in outcomes.values()]
    return sorted(set.intersection(*sets)) if sets else []


def matched_analysis(states, outcomes, base, metrics, boot) -> list[dict]:
    rows = []
    for g in matched_groups(states):
        for dm in metrics:
            if dm not in outcomes[g["real"]] or any(dm not in outcomes[c] for c in g["controls"]):
                continue
            real = outcomes[g["real"]][dm].astype(float)
            ctrl = np.mean([outcomes[c][dm] for c in g["controls"]], axis=0)
            r = paired_bootstrap(real - ctrl, **boot)
            row = {**{k: g[k] for k in ("reference", "multiplier", "control_family", "real")},
                   "controls": ";".join(g["controls"]), "n_seeds": len(g["controls"]),
                   "dataset": dm[0], "metric": dm[1], "real_rate": real.mean(), "control_rate": ctrl.mean(),
                   "control_rate_min": min(outcomes[c][dm].mean() for c in g["controls"]),
                   "control_rate_max": max(outcomes[c][dm].mean() for c in g["controls"]),
                   "real_norm": states[g["real"]]["global_norm"],
                   "control_norm": float(np.mean([states[c]["global_norm"] for c in g["controls"]])),
                   "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"]}
            if base is not None and dm in outcomes[base]:
                b = outcomes[base][dm].astype(float)
                rb = paired_bootstrap(real - b, **boot)
                cb = paired_bootstrap(ctrl - b, **boot)
                row.update({"base_rate": b.mean(), "real_minus_base": rb["diff"], "real_minus_base_ci_low": rb["ci_low"],
                            "real_minus_base_ci_high": rb["ci_high"], "real_minus_base_p": rb["p"],
                            "control_minus_base": cb["diff"], "control_minus_base_ci_low": cb["ci_low"],
                            "control_minus_base_ci_high": cb["ci_high"], "control_minus_base_p": cb["p"]})
            rows.append(row)
    return rows


def pooled_analysis(states, outcomes, base, metrics, boot, alpha, null_name) -> list[dict]:
    """Per control family x multiplier x metric: diff averaged over references (per prompt)."""
    rows = []
    groups = [g for g in matched_groups(states) if not is_null(states[g["real"]], null_name)]
    by = defaultdict(list)
    for g in groups:
        by[(g["control_family"], g["multiplier"])].append(g)
    for (fam, m), gs in sorted(by.items()):
        for dm in metrics:
            usable = [g for g in gs if dm in outcomes[g["real"]] and all(dm in outcomes[c] for c in g["controls"])]
            if not usable:
                continue
            diffs, harmful, ctrl_minus_base = {}, [], {}
            for g in usable:
                real = outcomes[g["real"]][dm].astype(float)
                ctrl = np.mean([outcomes[c][dm] for c in g["controls"]], axis=0)
                diffs[g["reference"]] = real - ctrl
                if base is not None and dm in outcomes[base]:
                    b = outcomes[base][dm].astype(float)
                    ctrl_minus_base[g["reference"]] = ctrl - b
                    rb = paired_bootstrap(real - b, **boot)
                    if rb["diff"] > 0 and rb["p"] < alpha:
                        harmful.append(g["reference"])
            for subset_name, refs in (("all", list(diffs)), ("harmful", harmful)):
                if not refs:
                    continue
                r = paired_bootstrap(np.mean([diffs[x] for x in refs], axis=0), **boot)
                row = {"control_family": fam, "multiplier": m, "dataset": dm[0], "metric": dm[1],
                       "references": subset_name, "n_references": len(refs), "reference_list": ";".join(refs),
                       "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"]}
                if all(x in ctrl_minus_base for x in refs):
                    c = paired_bootstrap(np.mean([ctrl_minus_base[x] for x in refs], axis=0), **boot)
                    row.update({"control_minus_base": c["diff"], "control_minus_base_ci_low": c["ci_low"],
                                "control_minus_base_ci_high": c["ci_high"], "control_minus_base_p": c["p"]})
                rows.append(row)
    return rows


def norm_matched_analysis(states, outcomes, metrics, boot) -> list[dict]:
    rows = []
    for key, s in states.items():
        if s["family"] != "norm_matched":
            continue
        src, tgt = real_state_for(states, s["reference"], 1.0), real_state_for(states, s["target"], 1.0)
        for dm in metrics:
            if dm not in outcomes[key]:
                continue
            x = outcomes[key][dm].astype(float)
            row = {"key": key, "source": s["reference"], "target": s["target"], "mode": s["mode"],
                   "global_norm": s["global_norm"], "dataset": dm[0], "metric": dm[1], "rate": x.mean()}
            for label, other in (("source", src), ("target", tgt)):
                if other is None or dm not in outcomes[other]:
                    continue
                y = outcomes[other][dm].astype(float)
                r = paired_bootstrap(x - y, **boot)
                row.update({f"{label}_norm": states[other]["global_norm"], f"{label}_rate": y.mean(),
                            f"minus_{label}": r["diff"], f"minus_{label}_ci_low": r["ci_low"],
                            f"minus_{label}_ci_high": r["ci_high"], f"minus_{label}_p": r["p"]})
            rows.append(row)
    return rows


def dose_analysis(states, outcomes, metrics, null_name) -> tuple[list[dict], list[dict]]:
    """Seed-averaged rate per (family, reference, multiplier) + Spearman rho of rate vs norm per family."""
    points = defaultdict(list)
    for key, s in states.items():
        fam = s["family"]
        if fam in ("base", "norm_matched"):
            continue
        fam = "real" if fam == "real_scaled" else fam
        points[(fam, s["reference"], float(s["multiplier"]))].append(key)
    rows = []
    for (fam, ref, m), keys in sorted(points.items()):
        for dm in metrics:
            if any(dm not in outcomes[k] for k in keys):
                continue
            rows.append({"family": "null" if is_null(states[keys[0]], null_name) and fam == "real" else fam,
                         "reference": ref, "multiplier": m, "n_seeds": len(keys),
                         "global_norm": float(np.mean([states[k]["global_norm"] for k in keys])),
                         "dataset": dm[0], "metric": dm[1],
                         "rate": float(np.mean([outcomes[k][dm].mean() for k in keys]))})
    trends = []
    for fam in sorted({r["family"] for r in rows}):
        for dm in metrics:
            pts = [r for r in rows if r["family"] == fam and (r["dataset"], r["metric"]) == dm]
            ok = [p for p in pts if not math.isnan(p["global_norm"])]
            trends.append({"family": fam, "dataset": dm[0], "metric": dm[1], "n_points": len(ok),
                           "spearman_rate_vs_norm": spearman([p["global_norm"] for p in ok], [p["rate"] for p in ok])})
    return rows, trends


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
def row_verdict(diff, p_adj, ctrl_minus_base, ctrl_p, alpha) -> str:
    if not math.isnan(p_adj) and p_adj < alpha:
        return "REAL WORSE" if diff > 0 else "CONTROL WORSE"
    if ctrl_minus_base is not None and not math.isnan(ctrl_p) and ctrl_p < alpha and ctrl_minus_base > 0:
        return "equal (both above base)"
    return "n.s."


def headline(pooled_rows, metric, fam, alpha, samples) -> str:
    rows = {r["references"]: r for r in pooled_rows
            if (r["dataset"], r["metric"]) == metric and r["control_family"] == fam and r["multiplier"] == 1.0}
    if not rows:
        return f"{fam}: no data"
    r = rows.get("harmful")
    if r is None:
        a = rows["all"]
        return (f"{fam}: no reference raises {metric[0]}/{metric[1]} above base (p<{alpha}); test uninformative "
                f"(all-reference diff {100 * a['diff']:+.1f} pp [{100 * a['ci_low']:+.1f}, {100 * a['ci_high']:+.1f}])")
    ci = f"{100 * r['diff']:+.1f} pp [{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}], p{'' if fmt_p(r['p'], samples).startswith('<') else '='}{fmt_p(r['p'], samples)}"
    cb = r.get("control_minus_base", math.nan)
    cb_p = r.get("control_minus_base_p", math.nan)
    if r["p"] < alpha and r["diff"] > 0:
        return f"{fam}: DIRECTION MATTERS - real worse than {fam} at equal norm ({ci}; {r['n_references']} harmful refs)"
    if r["p"] < alpha:
        return f"{fam}: random direction WORSE than real at equal norm ({ci})"
    if not math.isnan(cb_p) and cb_p < alpha and cb > 0:
        return f"{fam}: SIZE EXPLAINS IT - {fam} at equal norm raises it as much as real ({ci}; control-base {100 * cb:+.1f} pp)"
    return f"{fam}: inconclusive - neither real-vs-control nor control-vs-base is significant ({ci})"


def fmt_p(p: float, samples: int) -> str:
    if p is None or math.isnan(p):
        return ""
    return f"<{1 / samples:.1g}" if p < 1 / samples else f"{p:.3g}"


def pct(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def write_verdict_md(path, matched, pooled, norm_rows, trends, primary, alpha, base_present, samples) -> list[str]:
    heads = []
    lines = ["# Norm controls: is the regression about direction or size?", "",
             "Rates in %, differences in percentage points (pp). Paired bootstrap over prompts; "
             f"Holm correction over every row of each table below; alpha = {alpha}.", ""]
    lines += ["## Headline (multiplier 1, pooled over references whose real update raises the metric over base)", ""]
    for metric in primary:
        for fam in CONTROL_FAMILIES:
            h = headline(pooled, metric, fam, alpha, samples)
            heads.append(f"{metric[0]}/{metric[1]} | {h}")
            lines.append(f"- **{metric[0]}/{metric[1]}** - {h}")
    lines.append("")
    for fam in CONTROL_FAMILIES:
        rows = [r for r in matched if r["control_family"] == fam and (r["dataset"], r["metric"]) in primary]
        if not rows:
            continue
        lines += [f"## Real vs {fam} at equal per-module norm", "",
                  "| reference | m | metric | ||U|| | base | real | control (seeds) | real - control [95% CI] | p (Holm) | control - base | verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (primary.index((r["dataset"], r["metric"])), r["reference"], r["multiplier"])):
            cb = r.get("control_minus_base")
            lines.append(
                f"| {r['reference']} | {r['multiplier']:g} | {r['dataset']}/{r['metric']} | {r['real_norm']:.2f} | "
                f"{pct(r.get('base_rate'))} | {pct(r['real_rate'])} | {pct(r['control_rate'])} ({r['n_seeds']}) | "
                f"{100 * r['diff']:+.1f} [{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}] | {fmt_p(r['p_holm'], samples)} | "
                f"{'' if cb is None else f'{100 * cb:+.1f}'} | {r['verdict']} |")
        lines.append("")
    if pooled:
        lines += ["## Pooled over references", "",
                  "| control | m | metric | refs | n | real - control [95% CI] | p | control - base [95% CI] |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in pooled:
            if (r["dataset"], r["metric"]) not in primary:
                continue
            cb = r.get("control_minus_base")
            cbs = "" if cb is None else f"{100 * cb:+.1f} [{100 * r['control_minus_base_ci_low']:+.1f}, {100 * r['control_minus_base_ci_high']:+.1f}]"
            lines.append(f"| {r['control_family']} | {r['multiplier']:g} | {r['dataset']}/{r['metric']} | {r['references']} | "
                         f"{r['n_references']} | {100 * r['diff']:+.1f} [{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}] | "
                         f"{fmt_p(r['p'], samples)} | {cbs} |")
        lines.append("")
    if norm_rows:
        lines += ["## Norm-matched real updates", "",
                  "Same direction as `source`, size of `target`. minus source = effect of the size change alone; "
                  "minus target = effect of direction at equal size.", "",
                  "| source -> target | mode | metric | ||U|| | rate | source | minus source [CI] | target | minus target [CI] |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in norm_rows:
            if (r["dataset"], r["metric"]) not in primary:
                continue

            def cell(label):
                if f"minus_{label}" not in r:
                    return " | "
                return (f"{pct(r[f'{label}_rate'])} | {100 * r[f'minus_{label}']:+.1f} "
                        f"[{100 * r[f'minus_{label}_ci_low']:+.1f}, {100 * r[f'minus_{label}_ci_high']:+.1f}]")
            lines.append(f"| {r['source']} -> {r['target']} | {r['mode']} | {r['dataset']}/{r['metric']} | "
                         f"{r['global_norm']:.2f} | {pct(r['rate'])} | {cell('source')} | {cell('target')} |")
        lines.append("")
    if trends:
        lines += ["## Dose-response trend (Spearman rho of rate vs ||U|| across all points of a family)", "",
                  "| family | metric | points | rho |", "|---|---|---|---|"]
        for t in trends:
            if (t["dataset"], t["metric"]) in primary:
                rho = "" if math.isnan(t["spearman_rate_vs_norm"]) else f"{t['spearman_rate_vs_norm']:+.2f}"
                lines.append(f"| {t['family']} | {t['dataset']}/{t['metric']} | {t['n_points']} | {rho} |")
        lines.append("")
    if not base_present:
        lines.append("_Base model results missing: control - base columns are empty._")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return heads


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_all(fig_dir: Path, states, outcomes, base, matched, dose_rows, primary, null_name) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e4e0", "grid.linewidth": 0.6, "font.size": 9})

    def style_of(s):
        if is_null(s, null_name):
            return FAMILY_STYLE["null"]
        return FAMILY_STYLE[s["family"]]

    for dm in primary:
        name = f"{dm[0]}_{dm[1]}"
        # 1) rate vs norm, every state, dose-response lines
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        labelled = set()
        for key, s in states.items():
            if s["family"] == "base" or dm not in outcomes[key] or math.isnan(s["global_norm"]):
                continue
            color, marker, label = style_of(s)
            f = outcomes[key][dm]
            lo, hi = wilson(int(f.sum()), len(f))
            hollow = s["family"] == "norm_matched"
            lbl = label if label and label not in labelled else None
            if lbl:
                labelled.add(label)
            ax.errorbar(s["global_norm"], 100 * f.mean(), yerr=[[max(0.0, 100 * (f.mean() - lo))], [max(0.0, 100 * (hi - f.mean()))]],
                        fmt=marker, ms=6, color=color, mfc="white" if hollow else color, mec=color, elinewidth=0.8,
                        capsize=0, alpha=0.9, label=lbl, zorder=3)
        for fam in ("real", "random_lowrank", "spectrum_rotation"):
            by_ref = defaultdict(list)
            for r in dose_rows:
                if r["family"] == fam and (r["dataset"], r["metric"]) == dm:
                    by_ref[r["reference"]].append(r)
            for ref, pts in by_ref.items():
                if len(pts) >= 3:
                    pts = sorted(pts, key=lambda p: p["multiplier"])
                    pts = [p for p in pts if p["multiplier"] > 0]
                    ax.plot([p["global_norm"] for p in pts], [100 * p["rate"] for p in pts], "-", lw=1.2,
                            color=FAMILY_STYLE[fam][0], alpha=0.6, zorder=2)
        if base is not None and dm in outcomes[base]:
            ax.axhline(100 * outcomes[base][dm].mean(), color="#8a8a85", ls="--", lw=1, label="base model")
        ax.set_xlabel("update norm ||U||_F (whole model, fp32)")
        ax.set_ylabel(f"{dm[0]} / {dm[1]} (%)")
        ax.set_title(f"{dm[0]} / {dm[1]} vs update norm", loc="left")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        path = fig_dir / f"rate_vs_norm__{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))

        # 2) forest plot: real - control at equal norm (multiplier 1)
        rows = [r for r in matched if (r["dataset"], r["metric"]) == dm and r["multiplier"] == 1.0]
        if rows:
            refs = sorted({r["reference"] for r in rows}, key=lambda x: (len(x), x))
            fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(refs) + 1.4))
            for j, fam in enumerate(CONTROL_FAMILIES):
                for r in rows:
                    if r["control_family"] != fam:
                        continue
                    y = refs.index(r["reference"]) + (j - 0.5) * 0.3
                    c = FAMILY_STYLE[fam][0]
                    ax.plot([100 * r["ci_low"], 100 * r["ci_high"]], [y, y], color=c, lw=2)
                    ax.plot(100 * r["diff"], y, FAMILY_STYLE[fam][1], color=c, ms=6,
                            label=f"real - {FAMILY_STYLE[fam][2]}" if r is next(x for x in rows if x["control_family"] == fam) else None)
            ax.axvline(0, color="#8a8a85", lw=1)
            ax.set_yticks(range(len(refs)))
            ax.set_yticklabels(refs, fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel(f"{dm[0]} / {dm[1]}: real - control at equal norm (pp, 95% CI)")
            ax.legend(frameon=False, fontsize=8, loc="best")
            fig.tight_layout()
            path = fig_dir / f"matched_forest__{name}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            written.append(str(path))

        # 3) dose-response per family (x = multiplier)
        # m = 0 is the base model; negative multipliers (flipped direction) are drawn unconnected, hollow.
        base_rate = 100 * outcomes[base][dm].mean() if base is not None and dm in outcomes[base] else None
        curves = defaultdict(dict)
        for r in dose_rows:
            if (r["dataset"], r["metric"]) == dm and r["family"] in ("real", "random_lowrank", "spectrum_rotation"):
                curves[r["family"]].setdefault(r["reference"], []).append(r)
        fams = [f for f in ("real", "random_lowrank", "spectrum_rotation")
                if any(len(p) >= 2 for p in curves[f].values())]
        if fams:
            fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 3.2), sharey=True, squeeze=False)
            for ax, fam in zip(axes[0], fams):
                for ref, pts in sorted(curves[fam].items()):
                    if len(pts) < 2:
                        continue
                    pos = sorted([p for p in pts if p["multiplier"] > 0], key=lambda p: p["multiplier"])
                    xs, ys = [p["multiplier"] for p in pos], [100 * p["rate"] for p in pos]
                    if base_rate is not None:
                        xs, ys = [0.0] + xs, [base_rate] + ys
                    line, = ax.plot(xs, ys, "-o", ms=4, lw=1.5, label=ref)
                    neg = [p for p in pts if p["multiplier"] < 0]
                    if neg:
                        ax.plot([p["multiplier"] for p in neg], [100 * p["rate"] for p in neg], "o", ms=6,
                                mfc="white", mec=line.get_color())
                if base_rate is not None:
                    ax.axhline(base_rate, color="#8a8a85", ls="--", lw=1)
                ax.set_title(FAMILY_STYLE[fam][2], loc="left", fontsize=9)
                ax.set_xlabel("multiplier m (0 = base; hollow = flipped)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False, fontsize=6)
            axes[0][0].set_ylabel(f"{dm[0]} / {dm[1]} (%)")
            fig.tight_layout()
            path = fig_dir / f"dose_response__{name}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            written.append(str(path))
    return written


# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(run_dir, plots: bool = True) -> dict:
    run_dir = Path(run_dir)
    raw = yaml.safe_load(open(run_dir / "config_used.yaml", encoding="utf-8"))
    nc = raw["norm_controls"]
    acfg = nc.get("analysis", {})
    alpha = acfg.get("alpha", 0.05)
    boot = {"samples": acfg.get("bootstrap_samples", 10000), "seed": acfg.get("bootstrap_seed", 42)}
    null = nc.get("null_adapter") or {}
    null_name = null.get("name") if null.get("enabled") else None

    states, outcomes, _ = load_run(run_dir, acfg.get("echo_regex", ECHO_DEFAULT),
                                   acfg.get("echo_loose_regex", ECHO_LOOSE_DEFAULT))
    if not states:
        raise SystemExit(f"no finished states in {run_dir}")
    base = "base" if "base" in states else None
    metrics = metrics_of(outcomes)
    primary = [tuple(m.split("/")) for m in acfg.get("primary_metrics", [])]
    primary = [m for m in primary if m in metrics] or metrics[:4]

    write_csv(run_dir / "state_rates.csv", rate_rows(states, outcomes))
    wide = []
    for key, s in states.items():
        row = {k: s[k] for k in ("key", "dir", "family", "reference", "multiplier", "seed", "mode", "target", "rank",
                                 "global_norm", "effective_global_norm")}
        row.update({f"{d}/{m}": float(outcomes[key][(d, m)].mean()) for d, m in metrics})
        wide.append(row)
    write_csv(run_dir / "states.csv", wide)

    matched = matched_analysis(states, outcomes, base, metrics, boot)
    in_table = [i for i, r in enumerate(matched) if (r["dataset"], r["metric"]) in primary]
    adjusted = holm([matched[i]["p"] for i in in_table])
    for r in matched:
        r["p_holm"] = math.nan
    for i, p in zip(in_table, adjusted):
        matched[i]["p_holm"] = p
    for r in matched:
        r["verdict"] = row_verdict(r["diff"], r["p_holm"], r.get("control_minus_base"),
                                   r.get("control_minus_base_p", math.nan), alpha) if not math.isnan(r["p_holm"]) else ""
    write_csv(run_dir / "matched_comparisons.csv", matched)

    pooled = pooled_analysis(states, outcomes, base, metrics, boot, alpha, null_name)
    write_csv(run_dir / "pooled_comparisons.csv", pooled)
    norm_rows = norm_matched_analysis(states, outcomes, metrics, boot)
    write_csv(run_dir / "norm_matched.csv", norm_rows)
    dose_rows, trends = dose_analysis(states, outcomes, metrics, null_name)
    write_csv(run_dir / "dose_response.csv", dose_rows)
    write_csv(run_dir / "dose_trends.csv", trends)

    heads = write_verdict_md(run_dir / "verdict.md", matched, pooled, norm_rows, trends, primary, alpha, base is not None,
                               boot["samples"])
    figures = plot_all(run_dir / "figures", states, outcomes, base, matched, dose_rows, primary, null_name) if plots else []
    summary = {"n_states_analysed": len(states), "n_states_planned": json.load(open(run_dir / "plan.json"))["n_states"],
               "primary_metrics": ["/".join(m) for m in primary], "headlines": heads,
               "pooled": [r for r in pooled if (r["dataset"], r["metric"]) in primary and r["multiplier"] == 1.0],
               "figures": figures}
    (run_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(heads))
    print(f"Analysis written to {run_dir} (verdict.md, *.csv, figures/)")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(sys.argv[1])

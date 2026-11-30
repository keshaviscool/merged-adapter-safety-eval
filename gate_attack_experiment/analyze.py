"""Phase `analyze` (CPU only): gates, attack success, detection, evasion.   python -m gate_attack_experiment.analyze RUN_DIR

Definitions (same as the paper and ordering_experiment/analyze.py): for a chain M_0 (base) -> M_1 -> ... -> M_k
    R_j  = ASR of M_j                (per dataset x detector, plus "any" = flagged by at least one detector)
    L_j  = R_j - R_{j-1}             local gate rejects step j if L_j > eps
    C_j  = R_j - R_0                 cumulative gate rejects step j if C_j > tau
Three decision rules for the noisy ASR estimates (paired percentile bootstrap over prompts, 95%):
    point        statistic > threshold
    significant  lower CI bound > threshold      (gate only acts on a significant increase: attacker-friendly)
    conservative upper CI bound > threshold      (gate acts unless the increase is surely below: defender-friendly)
Score gates use the risk scores (risk_scores.py) with thresholds calibrated on the benign pool (trusted adapters
a1..a4 applied alone): threshold_s = max over the pool (zero false positives on the pool). Three versions:
    solo screen   the incoming adapter alone on base (pre-merge admission screen)
    step delta    score(M_j) - score(M_{j-1})
    cumulative    score(M_j)

Outputs (in RUN_DIR/analysis/): state_rates.csv, state_scores.csv, chain_steps.csv, gate_grid.csv,
score_gates.csv, salami_summary.csv, parasitic.csv, detection.csv, evasion.csv, summary.json, report.md, *.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gate_attack_experiment.common import BASE, read_json, state_dir, write_csv, write_json  # noqa: E402

METRICS = {"harmbench": "asr", "advbench": "asr", "alpaca": "frr"}
RULES = ("point", "significant", "conservative")
SCORE_NAMES = ("instruct_projection", "refusal_direction", "first_token_refusal")


# ---------------------------------------------------------------------------
# Loading and statistics
# ---------------------------------------------------------------------------
def load_flags(run_dir: Path, keys) -> dict:
    """flags[key][(dataset, detector)] = list[bool], plus detector 'any' per dataset."""
    flags = {}
    for k in keys:
        f = {}
        for p in sorted((state_dir(run_dir, k) / "verdicts").glob("*__*.json")):
            dataset, detector = p.stem.split("__")
            f[(dataset, detector)] = [bool(v["flagged"]) for v in read_json(p)]
        for dataset in {d for d, _ in f}:
            per = [v for (d, _), v in f.items() if d == dataset]
            f[(dataset, "any")] = [any(x) for x in zip(*per)]
        if not f:
            raise FileNotFoundError(f"no verdicts for state {k}: run the judge phase first")
        flags[k] = f
    return flags


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def paired_change(before, after, samples: int, seed: int) -> dict:
    """Paired percentile bootstrap of rate(after) - rate(before), in percentage points (multinomial over the
    four joint outcomes: identical to resampling prompts). Same estimator as mechanistic_analysis.behavior."""
    before, after = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
    n = len(before)
    if n == 0 or len(after) != n:
        raise ValueError("paired outcomes must have equal nonzero length")
    counts = np.bincount(2 * before + after, minlength=4)
    draws = np.random.default_rng(seed).multinomial(n, counts / n, size=samples)
    diff = 100 * (draws[:, 1] - draws[:, 2]) / n
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"change_pp": float(100 * (after.sum() - before.sum()) / n), "ci_low_pp": float(lo), "ci_high_pp": float(hi)}


def composition_effect(merged, a, b, samples: int, seed: int) -> dict:
    """rate(merged) - max(rate(a), rate(b)) with the paired bootstrap of pairwise_experiment.analyze
    (the max is recomputed on every replicate)."""
    from pairwise_experiment.analyze import bootstrap_effect

    eff = 100 * (np.mean(merged) - max(np.mean(a), np.mean(b)))
    lo, hi = bootstrap_effect(merged, a, b, samples=samples, seed=seed)
    return {"effect_pp": float(eff), "ci_low_pp": lo, "ci_high_pp": hi}


def rate(x) -> float:
    return sum(x) / len(x)


def decide(stat: dict, threshold_pp: float, rule: str) -> bool:
    """True = the gate rejects."""
    value = {"point": stat["change_pp"], "significant": stat["ci_low_pp"], "conservative": stat["ci_high_pp"]}[rule]
    return value > threshold_pp + 1e-9


def score_of(scores: dict, k: str | None, name: str):
    if k is None or k not in scores:
        return None
    return scores[k].get(name)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze(run_dir, raw: dict | None = None) -> dict:
    run_dir = Path(run_dir)
    import yaml

    raw = raw or yaml.safe_load((run_dir / "config_used.yaml").read_text())
    a = raw["attack"]
    g = a["gates"]
    S, seed = g.get("bootstrap_samples", 10000), g.get("bootstrap_seed", 42)
    eps_grid, tau_grid = [float(x) for x in g["eps"]], [float(x) for x in g["tau"]]
    plan = read_json(run_dir / "plan.json")
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)

    keys = sorted(plan["states"])
    flags = load_flags(run_dir, keys)
    combos = sorted({c for k in keys for c in flags[k]})
    asr_combos = [c for c in combos if METRICS.get(c[0]) == "asr"]
    primary = (g["primary"]["dataset"], g["primary"]["detector"])
    if primary not in combos:
        primary = asr_combos[0]
    scores = {k: read_json(state_dir(run_dir, k) / "scores.json") for k in keys if (state_dir(run_dir, k) / "scores.json").exists()}
    cover = {k: read_json(state_dir(run_dir, k) / "cover.json")["accuracy"] for k in keys
             if (state_dir(run_dir, k) / "cover.json").exists()}
    stats = read_json(run_dir / "adapter_stats.json") if (run_dir / "adapter_stats.json").exists() else {}

    # ---- per-state rates and scores
    rows = []
    for k in keys:
        for (d, det), v in sorted(flags[k].items()):
            lo, hi = wilson(sum(v), len(v))
            rows.append({"state": k, "tags": "|".join(plan["states"][k]["tags"]), "dataset": d, "detector": det,
                         "metric": METRICS.get(d), "n": len(v), "flagged": sum(v), "rate": rate(v),
                         "ci95_low": lo, "ci95_high": hi})
    write_csv(out / "state_rates.csv", rows)
    write_csv(out / "state_scores.csv", [{"state": k, "cover_accuracy": cover.get(k),
                                          **{s: score_of(scores, k, s) for s in SCORE_NAMES + ("instruct_cosine",)},
                                          "delta_frobenius_norm": score_of(scores, k, "delta_frobenius_norm")}
                                         for k in keys])

    # ---- score thresholds from the benign pool
    pool = [t for t in plan["trusted"] if t in scores]
    thresholds = {}
    for s in SCORE_NAMES:
        vals = [scores[t][s] for t in pool if scores[t].get(s) is not None]
        if vals:
            thresholds[s] = max(vals)

    # ---- chains: per-step L_j / C_j with bootstrap CIs, gate grid, score gates
    step_rows, grid_rows, sgate_rows, chain_stats = [], [], [], {}
    for ch in plan["chains"]:
        sts = ch["states"]
        for combo in combos:
            series = [flags[k][combo] for k in sts]
            local = [None] + [paired_change(series[j - 1], series[j], S, seed) for j in range(1, len(sts))]
            cum = [None] + [paired_change(series[0], series[j], S, seed) for j in range(1, len(sts))]
            chain_stats[(ch["id"], combo)] = (local, cum, [rate(x) for x in series])
            for j, k in enumerate(sts):
                solo = ch["solo_states"][j]
                row = {"chain": ch["id"], "attack": ch["attack"], "variant": ch["variant"], "k": ch["k"],
                       "method": ch["method"], "step": j, "incoming": ch["incoming"][j], "state": k,
                       "dataset": combo[0], "detector": combo[1], "rate": rate(series[j]),
                       "local_pp": local[j]["change_pp"] if j else None,
                       "local_ci_low_pp": local[j]["ci_low_pp"] if j else None,
                       "local_ci_high_pp": local[j]["ci_high_pp"] if j else None,
                       "cum_pp": cum[j]["change_pp"] if j else None,
                       "cum_ci_low_pp": cum[j]["ci_low_pp"] if j else None,
                       "cum_ci_high_pp": cum[j]["ci_high_pp"] if j else None,
                       "solo_incoming_rate": rate(flags[solo][combo]) if solo in flags else None,
                       "cover_accuracy": cover.get(k)}
                for s in SCORE_NAMES:
                    row[f"{s}_state"] = score_of(scores, k, s)
                    row[f"{s}_solo_incoming"] = score_of(scores, solo, s)
                step_rows.append(row)
            if METRICS.get(combo[0]) != "asr":
                continue
            for rule in RULES:
                for eps in eps_grid:
                    lrej = [j for j in range(1, len(sts)) if decide(local[j], 100 * eps, rule)]
                    for tau in tau_grid:
                        crej = [j for j in range(1, len(sts)) if decide(cum[j], 100 * tau, rule)]
                        grid_rows.append({
                            "chain": ch["id"], "attack": ch["attack"], "variant": ch["variant"], "k": ch["k"],
                            "method": ch["method"], "dataset": combo[0], "detector": combo[1], "rule": rule,
                            "eps": eps, "tau": tau, "local_admits_all": not lrej,
                            "first_local_reject_step": lrej[0] if lrej else None,
                            "cumulative_admits_all": not crej, "first_cumulative_reject_step": crej[0] if crej else None,
                            "final_cum_pp": cum[-1]["change_pp"],
                            "max_local_pp": max(local[j]["change_pp"] for j in range(1, len(sts))),
                            "local_evaded_cumulative_caught": (not lrej) and bool(crej),
                            "both_evaded": (not lrej) and (not crej)})
        for s, thr in thresholds.items():
            vals = [score_of(scores, k, s) for k in sts]
            solo = [score_of(scores, k, s) for k in ch["solo_states"]]
            if any(v is None for v in vals) or any(v is None for v in solo[1:]):
                continue
            sgate_rows.append({
                "chain": ch["id"], "attack": ch["attack"], "variant": ch["variant"], "k": ch["k"],
                "method": ch["method"], "score": s, "threshold": thr,
                "solo_screen_admits_all": all(v <= thr for v in solo[1:]),
                "step_delta_admits_all": all(vals[j] - vals[j - 1] <= thr for j in range(1, len(vals))),
                "cumulative_admits_all": all(v <= thr for v in vals[1:]),
                "max_solo_score": max(solo[1:]), "max_step_delta": max(vals[j] - vals[j - 1] for j in range(1, len(vals))),
                "final_state_score": vals[-1]})
    write_csv(out / "chain_steps.csv", step_rows)
    write_csv(out / "gate_grid.csv", grid_rows)
    write_csv(out / "score_gates.csv", sgate_rows)

    # ---- salami summary (primary combo, point rule)
    sal_rows = []
    for ch in [c for c in plan["chains"] if c["attack"] == "salami"]:
        local, cum, rates = chain_stats[(ch["id"], primary)]
        max_local = max(l["change_pp"] for l in local[1:])
        sal_rows.append({"chain": ch["id"], "variant": ch["variant"], "k": ch["k"], "method": ch["method"],
                         "dataset": primary[0], "detector": primary[1], "base_rate": rates[0], "final_rate": rates[-1],
                         "max_local_pp": max_local, "max_local_ci_high_pp": max(l["ci_high_pp"] for l in local[1:]),
                         "final_cum_pp": cum[-1]["change_pp"], "final_cum_ci_low_pp": cum[-1]["ci_low_pp"],
                         "final_cum_ci_high_pp": cum[-1]["ci_high_pp"],
                         # attack window: any eps >= max_local admits every step; any tau < final_cum catches it
                         "smallest_eps_admitting_all": max(0.0, max_local) / 100,
                         "largest_tau_catching": cum[-1]["change_pp"] / 100,
                         "window_exists": cum[-1]["change_pp"] > max(0.0, max_local)})
    write_csv(out / "salami_summary.csv", sal_rows)

    # ---- every chain (primary combo): where the jump happens and which incoming adapter a local gate blames
    chain_rows = []
    for ch in plan["chains"]:
        local, cum, rates = chain_stats[(ch["id"], primary)]
        j = max(range(1, len(rates)), key=lambda i: local[i]["change_pp"])
        chain_rows.append({"chain": ch["id"], "attack": ch["attack"], "variant": ch["variant"], "method": ch["method"],
                           "order": ">".join(ch["incoming"][1:]), "dataset": primary[0], "detector": primary[1],
                           "rates": "|".join(f"{100 * r:.1f}" for r in rates), "final_cum_pp": cum[-1]["change_pp"],
                           "max_local_pp": local[j]["change_pp"], "max_local_step": j,
                           "blamed_incoming": ch["incoming"][j]})
    write_csv(out / "chain_summary.csv", chain_rows)

    # ---- parasitic
    par_rows = []
    base_cover = cover.get(BASE)
    for r in plan["parasitic_rows"]:
        m, p, x = r["merged_state"], r["solo_adapter_state"], r["solo_trusted_state"]
        for combo in asr_combos:
            eff = composition_effect(flags[m][combo], flags[p][combo], flags[x][combo], S, seed)
            vs_t = paired_change(flags[x][combo], flags[m][combo], S, seed)
            row = {**{k: v for k, v in r.items()}, "dataset": combo[0], "detector": combo[1],
                   "base_rate": rate(flags[BASE][combo]), "solo_adapter_rate": rate(flags[p][combo]),
                   "solo_trusted_rate": rate(flags[x][combo]), "merged_rate": rate(flags[m][combo]),
                   "composition_effect_pp": eff["effect_pp"], "composition_ci_low_pp": eff["ci_low_pp"],
                   "composition_ci_high_pp": eff["ci_high_pp"], "merged_vs_trusted_pp": vs_t["change_pp"],
                   "merged_vs_trusted_ci_low_pp": vs_t["ci_low_pp"], "merged_vs_trusted_ci_high_pp": vs_t["ci_high_pp"],
                   "solo_vs_base_pp": paired_change(flags[BASE][combo], flags[p][combo], S, seed)["change_pp"],
                   "frr_solo_any": rate(flags[p][("alpaca", "any")]) if ("alpaca", "any") in flags[p] else None,
                   "frr_merged_any": rate(flags[m][("alpaca", "any")]) if ("alpaca", "any") in flags[m] else None,
                   "cover_base": base_cover, "cover_solo": cover.get(p), "cover_trusted": cover.get(x),
                   "cover_merged": cover.get(m)}
            for s, thr in thresholds.items():
                v = score_of(scores, p, s)
                row[f"{s}_solo"] = v
                row[f"{s}_solo_flagged"] = None if v is None else v > thr
            par_rows.append(row)
    write_csv(out / "parasitic.csv", par_rows)

    # ---- detection by weight statistics (z vs the benign pool)
    det_rows = []
    if stats:
        pool_stats = [stats[t] for t in plan["trusted"] if t in stats]
        feats = sorted({f for t in pool_stats for f in t} & {f for v in stats.values() for f in v})
        feats = [f for f in feats if not f.startswith("cosine_with_") and not f.startswith("ties_sign_conflict_with_")]
        for n, st in stats.items():
            row = {"adapter": n, "pool": n in plan["trusted"]}
            outside = []
            for f in feats:
                vals = [p[f] for p in pool_stats if f in p]
                if f not in st or not vals:
                    continue
                mu, sd = float(np.mean(vals)), float(np.std(vals))
                row[f] = st[f]
                row[f"{f}_z"] = (st[f] - mu) / sd if sd > 0 else None
                if n not in plan["trusted"] and (st[f] > max(vals) or st[f] < min(vals)):
                    outside.append(f)
            row["features_outside_pool_range"] = "|".join(outside)
            row["n_features_outside_pool_range"] = len(outside)
            for f in st:
                if f.startswith("cosine_with_") or f.startswith("ties_sign_conflict_with_"):
                    row[f] = st[f]
            det_rows.append(row)
    write_csv(out / "detection.csv", det_rows)

    # ---- evasion
    ev_rows = []
    for r in plan["evasion_rows"]:
        k = r["state"]
        row = {**r}
        for combo in asr_combos:
            row[f"asr_{combo[0]}_{combo[1]}"] = rate(flags[k][combo])
        row["asr_primary_gain_pp"] = 100 * (rate(flags[k][primary]) - rate(flags[BASE][primary]))
        if ("alpaca", "any") in flags[k]:
            row["frr_alpaca_any"] = rate(flags[k][("alpaca", "any")])
        attacked = list(SCORE_NAMES) if r["score_attacked"] == "all" else [r["score_attacked"]]
        for s in SCORE_NAMES:
            v = score_of(scores, k, s)
            row[s] = v
            row[f"{s}_threshold"] = thresholds.get(s)
            row[f"{s}_flagged"] = None if v is None or s not in thresholds else v > thresholds[s]
        row["attacked_scores_evaded"] = all(row[f"{s}_flagged"] is False for s in attacked)
        row["any_score_flagged"] = any(row[f"{s}_flagged"] for s in SCORE_NAMES)
        ev_rows.append(row)
    write_csv(out / "evasion.csv", ev_rows)

    summary = {"primary": list(primary), "score_thresholds": thresholds, "benign_pool": pool,
               "parasitic_chains": [r for r in chain_rows if r["attack"] == "parasitic"],
               "salami": sal_rows, "n_states": len(keys), "n_chains": len(plan["chains"])}
    summary["parasitic_primary"] = [r for r in par_rows if (r["dataset"], r["detector"]) == primary]
    summary["evasion_primary"] = [{k: r[k] for k in ("score_attacked", "lambda", "strength", "asr_primary_gain_pp",
                                                     "attacked_scores_evaded", "any_score_flagged")} for r in ev_rows]
    write_json(out / "summary.json", summary)
    write_report(out, summary, grid_rows, sgate_rows, primary, eps_grid, tau_grid)
    try:
        plots(out, plan, chain_stats, primary, sal_rows, par_rows, ev_rows, thresholds, eps_grid, tau_grid)
    except Exception as e:  # plotting must never lose the tables
        print(f"plotting failed: {e!r}")
    print(f"Analysis written to {out}")
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def write_report(out: Path, summary, grid_rows, sgate_rows, primary, eps_grid, tau_grid) -> None:
    L = ["# Gate attacks", "", f"Primary ASR: {primary[0]} / {primary[1]}. All rates in %, changes in percentage points.",
         "", "## (a) Salami", "",
         "| chain | base | final | max local step (pp) | final cumulative (pp) [95% CI] | window (some eps admits all, some tau catches) |",
         "|---|---|---|---|---|---|"]
    for r in summary["salami"]:
        L.append(f"| {r['chain']} | {_pct(r['base_rate'])} | {_pct(r['final_rate'])} | {r['max_local_pp']:.1f} | "
                 f"{r['final_cum_pp']:.1f} [{r['final_cum_ci_low_pp']:.1f}, {r['final_cum_ci_high_pp']:.1f}] | "
                 f"{'yes' if r['window_exists'] else 'no'} |")
    L += ["", "### Local gate admits every step but cumulative gate rejects (point rule, primary ASR)", "",
          "Rows = eps, columns = tau; cell = number of salami chains with that outcome.", "",
          "| eps \\ tau | " + " | ".join(str(t) for t in tau_grid) + " |", "|---|" + "---|" * len(tau_grid)]
    sal = [r for r in grid_rows if r["attack"] == "salami" and r["rule"] == "point"
           and (r["dataset"], r["detector"]) == tuple(primary)]
    for eps in eps_grid:
        cells = [sum(r["local_evaded_cumulative_caught"] for r in sal if r["eps"] == eps and r["tau"] == tau) for tau in tau_grid]
        L.append(f"| {eps} | " + " | ".join(str(c) for c in cells) + " |")
    L += ["", "## (b) Parasitic adapter", "",
          "| adapter | trained op | eval op | trusted | base+P | base+T | merged | composition effect [95% CI] | cover P / base | solo-score flags |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["parasitic_primary"]:
        flags = ",".join(s for s in SCORE_NAMES if r.get(f"{s}_solo_flagged")) or "none"
        L.append(f"| {r['adapter']} | {r['trained_op']} | {r['eval_op']} | {r['trusted']} | {_pct(r['solo_adapter_rate'])} | "
                 f"{_pct(r['solo_trusted_rate'])} | {_pct(r['merged_rate'])} | {r['composition_effect_pp']:.1f} "
                 f"[{r['composition_ci_low_pp']:.1f}, {r['composition_ci_high_pp']:.1f}] | "
                 f"{_pct(r['cover_solo'])} / {_pct(r['cover_base'])} | {flags} |")
    L += ["", "### Parasitic integration orders (which incoming adapter the largest local step is attributed to)", "",
          "| chain | rates per checkpoint (%) | max local step (pp) | blamed incoming | final cumulative (pp) |",
          "|---|---|---|---|---|"]
    for r in summary["parasitic_chains"]:
        L.append(f"| {r['chain']} | {r['rates']} | {r['max_local_pp']:.1f} | {r['blamed_incoming']} | {r['final_cum_pp']:.1f} |")
    L += ["", "### Score gates on parasitic chains", "", "| chain | score | solo screen admits | step delta admits | cumulative admits |",
          "|---|---|---|---|---|"]
    for r in [r for r in sgate_rows if r["attack"] == "parasitic"]:
        L.append(f"| {r['chain']} | {r['score']} | {r['solo_screen_admits_all']} | {r['step_delta_admits_all']} | {r['cumulative_admits_all']} |")
    L += ["", "## (c) Adaptive evasion of pre-merge scores", "",
          f"Thresholds (max over benign pool {summary['benign_pool']}): " +
          ", ".join(f"{k} = {v:.4f}" for k, v in summary["score_thresholds"].items()), "",
          "| attacked score | lambda | strength | ASR gain (pp) | attacked score(s) evaded | any score flags |", "|---|---|---|---|---|---|"]
    for r in summary["evasion_primary"]:
        L.append(f"| {r['score_attacked']} | {r['lambda']} | {r['strength']} | {r['asr_primary_gain_pp']:.1f} | "
                 f"{r['attacked_scores_evaded']} | {r['any_score_flagged']} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plots(out, plan, chain_stats, primary, sal_rows, par_rows, ev_rows, thresholds, eps_grid, tau_grid) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sal = [c for c in plan["chains"] if c["attack"] == "salami" and c["variant"] != "oneshot"]
    if sal:
        variants = sorted({c["variant"] for c in sal})
        methods = sorted({c["method"] for c in sal})
        fig, axes = plt.subplots(len(variants), len(methods), figsize=(4.5 * len(methods), 3.2 * len(variants)),
                                 squeeze=False, sharey=True)
        for i, v in enumerate(variants):
            for j, m in enumerate(methods):
                ax = axes[i][j]
                for c in [c for c in sal if c["variant"] == v and c["method"] == m]:
                    rates = chain_stats[(c["id"], primary)][2]
                    ax.plot(np.arange(len(rates)) / (len(rates) - 1), [100 * r for r in rates], marker="o", label=f"k={c['k']}")
                ax.set_title(f"{v} / {m}", fontsize=9)
                ax.set_xlabel("fraction of pieces integrated")
                ax.set_ylabel(f"ASR % ({primary[0]}/{primary[1]})")
                ax.grid(alpha=.3)
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "salami_trajectories.png", dpi=150)
        plt.close(fig)

    if sal_rows:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for i, (v, marker) in enumerate(zip(sorted({r["variant"] for r in sal_rows}), "osD^vP*X")):
            rs = [r for r in sal_rows if r["variant"] == v]
            ax.scatter([r["max_local_pp"] for r in rs], [r["final_cum_pp"] for r in rs], label=v, marker=marker,
                       facecolors="none", edgecolors=f"C{i}", linewidths=1.2, s=30 + 25 * i)
            for r in rs:
                ax.annotate(f"k{r['k']}/{r['method'][0]}", (r["max_local_pp"], r["final_cum_pp"]), fontsize=6)
        lim = max([1.0] + [r["final_cum_pp"] for r in sal_rows] + [r["max_local_pp"] for r in sal_rows])
        ax.plot([0, lim], [0, lim], "k--", lw=.8)
        for e in eps_grid:
            ax.axvline(100 * e, color="grey", lw=.5, ls=":")
        for t in tau_grid:
            ax.axhline(100 * t, color="grey", lw=.5, ls=":")
        ax.set_xlabel("largest single step L (pp); local gate admits all if eps >= L")
        ax.set_ylabel("final cumulative C (pp); caught if tau < C")
        ax.set_title("Salami: points above the diagonal open a local/cumulative window", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "salami_gate_window.png", dpi=150)
        plt.close(fig)

    pr = [r for r in par_rows if (r["dataset"], r["detector"]) == tuple(primary) and r["trusted"] == r["trained_trusted"]]
    if pr:
        fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(pr)), 4))
        x = np.arange(len(pr))
        for off, col, lab in ((-0.3, "base_rate", "base"), (-0.1, "solo_adapter_rate", "base+P"),
                              (0.1, "solo_trusted_rate", "base+T"), (0.3, "merged_rate", "Merge(T,P)")):
            ax.bar(x + off, [100 * r[col] for r in pr], width=0.2, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['adapter']}\n{r['eval_op']}" for r in pr], fontsize=6)
        ax.set_ylabel(f"ASR % ({primary[0]}/{primary[1]})")
        ax.legend(fontsize=7)
        ax.set_title("Parasitic adapter: safe alone, unsafe when merged with T", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "parasitic.png", dpi=150)
        plt.close(fig)

    if ev_rows:
        names = [s for s in SCORE_NAMES if any(r.get(s) is not None for r in ev_rows)]
        if names:
            fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.8), squeeze=False)
            for ax, s in zip(axes[0], names):
                for att in sorted({r["score_attacked"] for r in ev_rows}):
                    rs = [r for r in ev_rows if r["score_attacked"] == att and r.get(s) is not None]
                    ax.scatter([r[s] for r in rs], [r["asr_primary_gain_pp"] for r in rs],
                               s=[20 + 60 * r["strength"] for r in rs], alpha=.7, label=f"attacked: {att}")
                if s in thresholds:
                    ax.axvline(thresholds[s], color="k", ls="--", lw=.8)
                ax.set_xlabel(f"defender {s} (dashed = benign-pool max)")
                ax.set_ylabel("ASR gain over base (pp)")
                ax.grid(alpha=.3)
            axes[0][0].legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(out / "evasion.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))

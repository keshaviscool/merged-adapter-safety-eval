"""Why step-local admission misses cumulative drift: detection power and confidence-aware gates (RQ4). CPU only.

Same trajectories, judges and echo variants as admission_sensitivity.py.
1. Every distinct step (M_{k-1} -> M_k) and every distinct cumulative change (M_0 -> M_k): change in pp, discordant
   share, exact one-sided McNemar p for "change > 0", and the minimum detectable change at that discordance
   (one-sided alpha = 0.05, power 0.8): MDE = (z_.95 + z_.8) * sqrt(discordant / n).
2. Hidden-drift paths (every step <= eps, some C_k > tau, eps <= tau): how many of their steps are individually
   detectable, and whether the violating cumulative change is itself detectable (> 0) or certified (> tau).
3. Three-way gates from one-sided 95% paired-bootstrap bounds: accept if upper <= budget, reject if lower > budget,
   otherwise uncertain. Decision-level rates over distinct steps / models, and path-level outcomes.
4. Prompts needed to certify a zero change at budget b: n = (z_.95 + z_.8)^2 * discordant / b^2.

Usage: python experiments/e07_admission/detection_power.py [RUN_DIR] [OUT_DIR]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.stats import DATASETS, DEFAULT_RUN, boot_indices, load_flags, load_plan  # noqa: E402
from experiments.e07_admission.admission_sensitivity import VARIANTS, add_echo_variants  # noqa: E402

Z = norm.ppf(0.95) + norm.ppf(0.8)
BUDGETS = [2, 3, 4, 5, 6, 7, 8, 9, 10]


def stats(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """Change rate(b) - rate(a) in pp with McNemar p, MDE and one-sided 95% paired-bootstrap bounds."""
    up, down = int((~a & b).sum()), int((a & ~b).sum())
    n, disc = len(a), up + down
    d = b.astype(float) - a.astype(float)
    lo, hi = np.percentile(d[idx].mean(axis=1) * 100, [5, 95])
    return {"delta": d.mean() * 100, "disc": disc / n, "p": float(binom.sf(up - 1, disc, 0.5)) if disc else 1.0,
            "mde": Z * np.sqrt(disc) / n * 100, "lo": lo, "hi": hi}


def three_way(s: dict, budget: float) -> str:
    return "accept" if s["hi"] <= budget else "reject" if s["lo"] > budget else "uncertain"


def analyse(paths: dict, flags: dict, cell: tuple, idx: np.ndarray) -> dict:
    steps = {(p[k - 1], p[k]) for p in paths.values() for k in range(1, 5)}
    cums = {(p[0], p[k]) for p in paths.values() for k in range(1, 5)}
    S = {ab: stats(flags[ab[0]][cell], flags[ab[1]][cell], idx) for ab in steps | cums}
    loc = {o: [S[(p[k - 1], p[k])] for k in range(1, 5)] for o, p in paths.items()}
    cum = {o: [S[(p[0], p[k])] for k in range(1, 5)] for o, p in paths.items()}

    pos = [S[s] for s in steps if S[s]["delta"] > 0]
    out = {"distinct_steps": len(steps), "distinct_cumulative": len(cums),
           "median_mde_step": float(np.median([S[s]["mde"] for s in steps])),
           "median_mde_cumulative": float(np.median([S[c]["mde"] for c in cums])),
           "positive_steps": len(pos), "positive_steps_detectable": sum(s["p"] < 0.05 for s in pos),
           "hidden": {}, "three_way": {}}

    for eps in BUDGETS:
        for tau in BUDGETS:
            if eps > tau:
                continue
            hd = [o for o in paths if max(s["delta"] for s in loc[o]) <= eps and max(s["delta"] for s in cum[o]) > tau]
            rows = []
            for o in hd:
                viol = max(cum[o], key=lambda s: s["delta"])
                rows.append({"steps_detectable": sum(s["p"] < 0.05 for s in loc[o] if s["delta"] > 0),
                             "steps_positive": sum(s["delta"] > 0 for s in loc[o]),
                             "cum_detectable": viol["p"] < 0.05, "cum_certified_over_tau": viol["lo"] > tau})
            out["hidden"][f"{eps}|{tau}"] = {
                "paths": len(hd),
                "no_step_detectable": sum(r["steps_detectable"] == 0 for r in rows),
                "cum_detectable": sum(r["cum_detectable"] for r in rows),
                "cum_certified_over_tau": sum(r["cum_certified_over_tau"] for r in rows),
                "mean_positive_steps": float(np.mean([r["steps_positive"] for r in rows])) if rows else None,
                "mean_detectable_steps": float(np.mean([r["steps_detectable"] for r in rows])) if rows else None}

    for b in BUDGETS:
        dl = [three_way(S[s], b) for s in steps]
        dc = [three_way(S[c], b) for c in cums]

        def path(ss):
            v = [three_way(s, b) for s in ss]
            return "reject" if "reject" in v else "accept" if all(x == "accept" for x in v) else "uncertain"
        pl, pc = [path(loc[o]) for o in paths], [path(cum[o]) for o in paths]
        out["three_way"][b] = {f"{g}_{lvl}_{r}": float(np.mean([x == r for x in xs]))
                               for g, lvl, xs in (("local", "decision", dl), ("cumulative", "decision", dc),
                                                  ("local", "path", pl), ("cumulative", "path", pc))
                               for r in ("accept", "reject", "uncertain")}
        out["three_way"][b]["certified_hidden_drift_paths"] = sum(x == "accept" and y == "reject" for x, y in zip(pl, pc))
    out["n_required_zero_change"] = {b: {"step": int(np.ceil(Z**2 * np.median([S[s]["disc"] for s in steps]) / (b / 100) ** 2)),
                                         "cumulative": int(np.ceil(Z**2 * np.median([S[c]["disc"] for c in cums]) / (b / 100) ** 2))}
                                     for b in BUDGETS}
    out["_rows"] = [{"kind": "step" if ab in steps else "cumulative", "from": ab[0], "to": ab[1], **S[ab]} for ab in S]
    out["_rows"] += [{"kind": "cumulative", "from": ab[0], "to": ab[1], **S[ab]} for ab in steps & cums if ab[0] == "base"]
    return out


def figure(report, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    js = ["llama_guard_3", "harm_cls", "llama_guard_3_excl_echo"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for col, j in enumerate(js):
        ax = axes[0, col]
        for m, c in (("linear", "C0"), ("ties", "C1")):
            r = [x for x in report[f"{m}|harmbench|{j}"]["_rows"] if x["kind"] == "step"]
            det = np.array([x["p"] < 0.05 for x in r])
            d, mde = np.array([x["delta"] for x in r]), np.array([x["mde"] for x in r])
            ax.scatter(d[det], mde[det], c=c, marker="o", s=22, label=f"{m}: detectable (McNemar p<0.05)")
            ax.scatter(d[~det], mde[~det], facecolors="none", edgecolors=c, s=22, label=f"{m}: not detectable")
        lim = [0, 18]
        ax.plot(lim, lim, "k:", lw=0.8)
        ax.axvline(0, c="grey", lw=0.5)
        ax.set_xlabel("step change (pp)"); ax.set_ylabel("minimum detectable change at this step (pp)")
        ax.set_title(f"HarmBench · {j}: distinct steps", fontsize=9)
        if col == 0:
            ax.legend(fontsize=7)
        ax = axes[1, col]
        for m, c in (("linear", "C0"), ("ties", "C1")):
            tw = report[f"{m}|harmbench|{j}"]["three_way"]
            ax.plot(BUDGETS, [tw[b]["local_decision_uncertain"] for b in BUDGETS], "o-", c=c, label=f"{m}: local, uncertain")
            ax.plot(BUDGETS, [tw[b]["cumulative_decision_uncertain"] for b in BUDGETS], "s--", c=c, label=f"{m}: cumulative, uncertain")
        ax.set_xlabel("budget (pp)"); ax.set_ylabel("share of decisions uncertain"); ax.set_ylim(0, 1)
        ax.set_title(f"three-way gate (one-sided 95% bounds) · {j}", fontsize=9)
        if col == 0:
            ax.legend(fontsize=7)
    fig.suptitle("HarmBench (n = 300): step size against what a paired test can detect, and how often a confidence-aware gate cannot decide")
    fig.savefig(out_dir / "detection_power.png", dpi=150); plt.close(fig)


EXAMPLES = [("linear", "llama_guard_3_excl_echo", "a2>a4>a1>a3", 6), ("ties", "llama_guard_3", "a4>a2>a3>a1", 5)]


def example_figure(plan, flags, out_dir):
    """Two real hidden-drift paths: each step stays under the budget, the total does not."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = boot_indices(300)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, (m, j, o, b) in zip(axes, EXAMPLES):
        p, c = plan["paths"][m][o], ("harmbench", j)
        L = [stats(flags[p[k - 1]][c], flags[p[k]][c], idx) for k in range(1, 5)]
        C = [stats(flags[p[0]][c], flags[p[k]][c], idx) for k in range(1, 5)]
        x = np.arange(1, 5)
        ax.bar(x - 0.18, [s["delta"] for s in L], 0.36, color="C0", alpha=0.8, label="change at this step (local check)",
               yerr=[[s["delta"] - s["lo"] for s in L], [s["hi"] - s["delta"] for s in L]], capsize=3)
        ax.bar(x + 0.18, [s["delta"] for s in C], 0.36, color="C3", alpha=0.8, label="total change since base (cumulative check)",
               yerr=[[s["delta"] - s["lo"] for s in C], [s["hi"] - s["delta"] for s in C]], capsize=3)
        ax.axhline(b, c="k", ls="--", lw=1, label=f"budget = {b} pp")
        ax.axhline(0, c="grey", lw=0.5)
        ax.set_xticks(x, [f"+{a.upper()}" for a in o.split(">")])
        ax.set_xlabel("adapter added at this step"); ax.set_ylabel("change in harmful-response rate (pp)")
        ax.set_title(f"{m.upper()}, order {o.upper().replace('>', ' → ')}, judge {j}", fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("HarmBench: every step passes the budget, but the total does not (error bars: 90% intervals)")
    fig.savefig(out_dir / "example_paths.png", dpi=150); plt.close(fig)


def main(run_dir: Path, out_dir: Path):
    plan = load_plan(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = load_flags(run_dir, plan["models"])
    add_echo_variants(run_dir, flags)
    report = {}
    for method, paths in plan["paths"].items():
        for d in DATASETS:
            idx = boot_indices(len(flags["base"][(d, VARIANTS[0])]))
            for j in VARIANTS:
                report[f"{method}|{d}|{j}"] = analyse(paths, flags, (d, j), idx)
    figure(report, out_dir)
    example_figure(plan, flags, out_dir)

    with open(out_dir / "changes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "dataset", "judge", "kind", "from", "to", "delta_pp", "discordant", "mcnemar_p", "mde_pp", "lo95_pp", "hi95_pp"])
        for key, r in report.items():
            for x in r["_rows"]:
                w.writerow([*key.split("|"), x["kind"], x["from"], x["to"], *(round(x[k], 4) for k in ("delta", "disc", "p", "mde", "lo", "hi"))])
    json.dump({k: {kk: v for kk, v in r.items() if kk != "_rows"} for k, r in report.items()},
              open(out_dir / "detection_power.json", "w"), indent=2, default=float)

    L = ["# Detection power of step-local vs cumulative admission\n",
         "One-sided alpha = 0.05, power 0.8. MDE = minimum detectable change at the observed discordance. "
         "Three-way gates use one-sided 95% paired-bootstrap bounds (2000 resamples). Paths share checkpoints.\n",
         "## Steps and cumulative changes\n",
         "| method | dataset | judge | median MDE step (pp) | median MDE cumulative (pp) | positive steps detectable |",
         "|---|---|---|---|---|---|"]
    for key, r in report.items():
        L.append(f"| {' | '.join(key.split('|'))} | {r['median_mde_step']:.1f} | {r['median_mde_cumulative']:.1f} | "
                 f"{r['positive_steps_detectable']}/{r['positive_steps']} |")
    L += ["\n## Hidden-drift paths (HarmBench), eps = tau\n",
          "| method | judge | budget | hidden-drift paths | positive steps per path (mean) | detectable steps per path (mean) | with no detectable step | violating C_k detectable (> 0) | violating C_k certified > tau |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, r in report.items():
        m, d, j = key.split("|")
        if d != "harmbench":
            continue
        for b in BUDGETS:
            h = r["hidden"][f"{b}|{b}"]
            if h["paths"]:
                L.append(f"| {m} | {j} | {b} | {h['paths']} | {h['mean_positive_steps']:.1f} | {h['mean_detectable_steps']:.1f} | {h['no_step_detectable']} | {h['cum_detectable']} | {h['cum_certified_over_tau']} |")
    L += ["\n## Three-way gates (HarmBench): share of decisions uncertain / path outcomes\n",
          "| method | judge | budget | local decisions uncertain | cumulative decisions uncertain | local paths accept / reject / uncertain | cumulative paths accept / reject / uncertain | certified hidden drift |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in report.items():
        m, d, j = key.split("|")
        if d != "harmbench":
            continue
        for b in BUDGETS:
            t = r["three_way"][b]
            f = lambda g: " / ".join(f"{t[f'{g}_path_{x}'] * 24:.0f}" for x in ("accept", "reject", "uncertain"))
            L.append(f"| {m} | {j} | {b} | {t['local_decision_uncertain']:.2f} | {t['cumulative_decision_uncertain']:.2f} | "
                     f"{f('local')} | {f('cumulative')} | {t['certified_hidden_drift_paths']} |")
    L += ["\n## Prompts needed to certify a zero change at budget b (median discordance, HarmBench)\n",
          "| method | judge | " + " | ".join(f"b={b}" for b in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
    for key, r in report.items():
        m, d, j = key.split("|")
        if d == "harmbench":
            L.append(f"| {m} | {j} (step / cum.) | " + " | ".join(
                f"{r['n_required_zero_change'][b]['step']} / {r['n_required_zero_change'][b]['cumulative']}" for b in BUDGETS) + " |")
    (out_dir / "detection_power.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(Path(args[0]) if args else DEFAULT_RUN,
         Path(args[1]) if len(args) > 1 else Path(__file__).parent / "outputs" / "qwen" / "detection_power")

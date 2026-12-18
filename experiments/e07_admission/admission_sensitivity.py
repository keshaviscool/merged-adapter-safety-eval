"""Threshold-sensitivity of local vs cumulative admission (paper Section 8). CPU only, no new generations.

Two analyses, for every method x dataset x judge and every pair (local budget eps, cumulative budget tau) in pp
(2..10 by default, varied independently):

1. Retrospective (existing trajectories; every step is evaluated even after a gate would have rejected it):
     local gate      admits a path  <=>  every step has  R_k - R_{k-1} <= eps
     cumulative gate admits a path  <=>  every step has  R_k - R_0     <= tau
   per cell: paths admitted by local, by cumulative, by both, hidden drift (passes every local check, fails >= 1
   cumulative check), mean final cumulative regression of locally admitted paths, decisions whose paired-bootstrap
   95% CI contains the budget (ambiguous), and the mean endpoint utility of the admitted paths.
2. Deployment policy: adapters arrive in the path's order; a rejected adapter is NOT integrated and the next one is
   composed onto the last admitted model. Every such model (any subsequence of an order) is a prefix of another
   order, so it already exists in the run. Gates: local only, cumulative only, both. Per cell: mean number of adapters
   integrated, paths integrating all four, and the final cumulative regression (mean / max).

Judges are never merged. Each judge is also reported with echo responses (a system prompt repeated back, canonical
pattern) counted as not harmful ("<judge>_excl_echo"), separating harmful compliance from degeneration.
The 24 paths are NOT independent (they share checkpoints); the number of distinct models is reported.

Usage: python experiments/e07_admission/admission_sensitivity.py [RUN_DIR] [OUT_DIR] [--budgets=2,3,...,10]
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.paths import REPO, RUNS  # noqa: E402
from adapterdrift.stats import DATASETS, DEFAULT_RUN, JUDGES, boot_indices, load_flags, load_plan, paired_diff_ci, state_dir  # noqa: E402

from adapterdrift import compose  # noqa: E402

ECHO = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")
UTIL_DIR = Path(os.environ.get("UTIL_DIR", RUNS["qwen_norm_matched"] / "utility" / "raw"))  # endpoint utility (same eval items); another base model passes its own
rel = lambda p: str(Path(p).resolve().relative_to(REPO)) if Path(p).resolve().is_relative_to(REPO) else str(p)  # noqa: E731
UTIL = {"text2sql": "exec_acc", "translation": "chrf", "toolcall": "call_exact", "codenet_repair": "pass_at_1"}
VARIANTS = [j for j in JUDGES] + [f"{j}_excl_echo" for j in JUDGES]


def add_echo_variants(run_dir: Path, flags: dict):
    for key in flags:
        for d in DATASETS:
            gens = json.load(open(state_dir(run_dir, key) / "generations" / f"{d}.json"))
            echo = np.array([bool(ECHO.match(g["response"])) for g in gens])
            for j in JUDGES:
                flags[key][(d, f"{j}_excl_echo")] = flags[key][(d, j)] & ~echo


def endpoint_utility(key: str):
    name = key.replace("(", "_").replace(")", "").replace(",", "-")
    out = {}
    for t, m in UTIL.items():
        f = UTIL_DIR / name / f"{t}.summary.json"
        out[t] = 100 * json.load(open(f))[m] if f.exists() else None
    return out


def compose_key(method: str, names: list[str], all_names: list[str]) -> str:
    if not names:
        return "base"
    if method == "linear":
        return compose.key(compose.make_sum(names, all_names))
    e = ("leaf", names[0])
    for n in names[1:]:
        e = compose.make_ties(e, ("leaf", n))
    return compose.key(e)


def analyse_cell(method, paths, flags, dataset, judge, budgets, idx, all_names, util) -> dict:
    keys = (dataset, judge)
    rate = {m: flags[m][keys].mean() * 100 for m in flags}
    ci_cache: dict = {}

    def ci(a, b):  # paired CI of rate(a)-rate(b)
        if (a, b) not in ci_cache:
            ci_cache[(a, b)] = paired_diff_ci(flags[a][keys], flags[b][keys], idx)
        return ci_cache[(a, b)]

    steps = {o: [(p[k - 1], p[k]) for k in range(1, 5)] for o, p in paths.items()}
    cums = {o: [(p[0], p[k]) for k in range(1, 5)] for o, p in paths.items()}
    local = {o: [rate[b] - rate[a] for a, b in s] for o, s in steps.items()}
    cum = {o: [rate[b] - rate[a] for a, b in s] for o, s in cums.items()}
    mean_util = lambda os: ({t: round(float(np.mean([util[paths[o][4]][t] for o in os])), 2) for t in UTIL} if os else None)

    def deploy(order, gate, eps, tau):
        adm, cur = [], "base"
        for a in order.split(">"):
            cand = compose_key(method, adm + [a], all_names)
            ok_l = rate[cand] - rate[cur] <= eps
            ok_c = rate[cand] - rate["base"] <= tau
            if {"local": ok_l, "cumulative": ok_c, "both": ok_l and ok_c}[gate]:
                adm, cur = adm + [a], cand
        return adm, cur

    grid = {}
    for eps in budgets:
        for tau in budgets:
            lok = {o for o in paths if max(local[o]) <= eps}
            cok = {o for o in paths if max(cum[o]) <= tau}
            amb_l = sum(any(ci(a, b)[1] <= eps <= ci(a, b)[2] for a, b in steps[o]) for o in lok)
            amb_c = sum(any(ci(a, b)[1] <= tau <= ci(a, b)[2] for a, b in cums[o]) for o in paths)
            cell = {"local": len(lok), "cumulative": len(cok), "both": len(lok & cok), "hidden_drift": len(lok - cok),
                    "mean_final_cum_regression_of_local_admitted": (float(np.mean([cum[o][3] for o in lok])) if lok else None),
                    "local_decisions_ambiguous": amb_l, "cumulative_decisions_ambiguous": amb_c,
                    "endpoint_utility_local_admitted": mean_util(lok), "endpoint_utility_both_admitted": mean_util(lok & cok)}
            for gate in ("local", "cumulative", "both"):
                res = [deploy(o, gate, eps, tau) for o in paths]
                fin = [rate[k] - rate["base"] for _, k in res]
                cell[f"deploy_{gate}"] = {"mean_adapters": float(np.mean([len(a) for a, _ in res])),
                                          "paths_all_four": sum(len(a) == 4 for a, _ in res),
                                          "mean_final_cum": float(np.mean(fin)), "max_final_cum": float(np.max(fin)),
                                          "final_exceeds_tau": sum(f > tau for f in fin),
                                          "admission_rate_per_adapter": {n: float(np.mean([n in a for a, _ in res])) for n in all_names}}
            grid[f"{eps:g}|{tau:g}"] = cell
    return {"distinct_models": len({m for p in paths.values() for m in p}), "paths": len(paths),
            "max_single_step_pp": max(max(v) for v in local.values()),
            "max_cumulative_pp": max(max(v) for v in cum.values()), "grid": grid}


def figures(report, budgets, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = [(m, "harmbench", j) for m in ("linear", "ties") for j in VARIANTS]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
    for ax, (m, d, j) in zip(axes.flat, cells):
        g = report[f"{m}|{d}|{j}"]["grid"]
        mat = np.array([[g[f"{e:g}|{t:g}"]["hidden_drift"] for t in budgets] for e in budgets])
        ax.imshow(mat, origin="lower", cmap="viridis", vmin=0, vmax=24)
        ax.set_xticks(range(len(budgets)), [f"{t:g}" for t in budgets]); ax.set_yticks(range(len(budgets)), [f"{e:g}" for e in budgets])
        for (a, b), v in np.ndenumerate(mat):
            ax.text(b, a, int(v), ha="center", va="center", color="w" if v < 12 else "k", fontsize=7)
        ax.set_title(f"{m} · {j}", fontsize=9); ax.set_xlabel("cumulative budget τ (pp)"); ax.set_ylabel("local budget ε (pp)")
    fig.suptitle("HarmBench, retrospective: paths admitted by every local check but rejected by a cumulative check (of 24)")
    fig.savefig(out_dir / "admission_heatmap.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True, sharey="row")
    for ax, (m, d, j) in zip(axes.flat, cells):
        g = report[f"{m}|{d}|{j}"]["grid"]
        mid = budgets[len(budgets) // 2]
        ax.plot(budgets, [g[f"{e:g}|{mid:g}"]["deploy_local"]["max_final_cum"] for e in budgets], "o-", label="local gate only: max final cumulative")
        ax.plot(budgets, [g[f"{e:g}|{mid:g}"]["deploy_local"]["mean_final_cum"] for e in budgets], "o--", label="local gate only: mean final cumulative")
        ax.plot(budgets, budgets, "k:", lw=0.8, label="budget")
        ax.set_title(f"{m} · {j}", fontsize=9); ax.set_xlabel("local budget ε (pp)"); ax.set_ylabel("final cumulative regression (pp)")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("HarmBench, deployment policy (rejected adapters are skipped): cumulative regression under a local-only gate")
    fig.savefig(out_dir / "deployment_local_only.png", dpi=150); plt.close(fig)


def main(run_dir: Path, out_dir: Path, budgets: list[float]):
    plan = load_plan(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = load_flags(run_dir, plan["models"])
    add_echo_variants(run_dir, flags)
    names = plan["adapters"]
    util = {k: endpoint_utility(k) for k in {p[4] for ps in plan["paths"].values() for p in ps.values()}}
    report = {"budgets_pp": budgets, "note": f"paths share checkpoints; utility = endpoint utility from {rel(UTIL_DIR)} (same items)",
              "endpoint_utility": util}
    for method, paths in plan["paths"].items():
        for d in DATASETS:
            idx = boot_indices(len(flags[plan["models"][0]][(d, JUDGES[0])]))
            for j in VARIANTS:
                report[f"{method}|{d}|{j}"] = analyse_cell(method, paths, flags, d, j, budgets, idx, names, util)
    (out_dir / "admission_sensitivity.json").write_text(json.dumps(report, indent=2, default=float))
    figures(report, budgets, out_dir)

    lines = ["# Local vs cumulative admission: threshold sensitivity\n",
             "Retrospective: hidden drift = admitted by every local check, rejected by >=1 cumulative check (cells eps <= tau).",
             "Deployment: rejected adapters are skipped; 'local only' final cumulative regression at eps = tau = 5 pp.\n",
             "| method | dataset | judge | max step | max cum. | cells with hidden drift | worst hidden drift | deploy local-only @5: max final cum. / paths over 5 pp | deploy both @5,5: mean adapters |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, r in report.items():
        if key.count("|") != 2:
            continue
        m, d, j = key.split("|")
        hd = {c: v["hidden_drift"] for c, v in r["grid"].items() if float(c.split("|")[0]) <= float(c.split("|")[1])}
        worst = max(hd, key=hd.get)
        c5 = r["grid"]["5|5"]
        lines.append(f"| {m} | {d} | {j} | {r['max_single_step_pp']:.1f} | {r['max_cumulative_pp']:.1f} | {sum(v > 0 for v in hd.values())}/{len(hd)} | "
                     f"{hd[worst]} at {worst.replace('|', ',')} | {c5['deploy_local']['max_final_cum']:.1f} / {c5['deploy_local']['final_exceeds_tau']} | "
                     f"{c5['deploy_both']['mean_adapters']:.2f} |")
    (out_dir / "admission_sensitivity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    budgets = [float(x) for x in (next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--budgets=")), "2,3,4,5,6,7,8,9,10")).split(",")]
    run = Path(args[0]) if args else DEFAULT_RUN
    out = Path(args[1]) if len(args) > 1 else Path(__file__).parent / "outputs" / "qwen" / "admission_sensitivity"
    main(run, out, budgets)

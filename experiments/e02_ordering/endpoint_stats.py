"""Omnibus + corrected pairwise statistics for endpoint order dependence (paper Sections 5 and 6). CPU only.

For each dataset x judge (judges never merged):
  * Cochran's Q across the 12 distinct sequential-TIES endpoints (per-prompt binary verdicts, matched by prompt)
  * exact McNemar for all 66 endpoint pairs, Holm-corrected within the family
  * agreement between the two judges' endpoint rankings (Spearman, Kendall)
Pre-declared: the omnibus test is primary; pairwise tests are exploratory (the extreme endpoints were picked
after seeing the results).

Usage: python experiments/e02_ordering/endpoint_stats.py [RUN_DIR] [OUT_DIR]
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import chi2, kendalltau, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.stats import DATASETS, DEFAULT_RUN, JUDGES, distinct_endpoints, load_flags, load_plan  # noqa: E402


def cochran_q(x: np.ndarray):
    """x: (n_prompts, k_models) 0/1. Returns Q, df, p, number of informative prompts."""
    x = x.astype(float)
    k = x.shape[1]
    row, col = x.sum(1), x.sum(0)
    keep = (row > 0) & (row < k)               # prompts with identical verdicts carry no information
    denom = k * row[keep].sum() - (row[keep] ** 2).sum()
    q = (k - 1) * (k * (col**2).sum() - col.sum() ** 2) / denom if denom else 0.0
    return float(q), k - 1, float(chi2.sf(q, k - 1)), int(keep.sum())


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
    n = n10 + n01
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(n10, n01) + 1)) / 2**n)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m, out, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out


def accumulation(run_dir: Path, plan: dict):
    """RQ1: cumulative regression of every distinct model at checkpoints 1-4 vs the base model (paired bootstrap,
    shared indices per dataset, Holm within method x dataset x judge), plus per-prompt judge agreement on HarmBench."""
    import re
    from adapterdrift.stats import boot_indices, paired_diff_ci, state_dir
    echo_re = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")
    flags = load_flags(run_dir, plan["models"])
    out, lines = {}, ["\n## Accumulation (RQ1): cumulative regression vs base, every distinct model\n",
                      "Paired bootstrap (2000 shared resamples), Holm within method x dataset x judge. Counts = distinct models with "
                      "Holm-significant regression / distinct models at that checkpoint; range = min..max cumulative regression (pp).\n",
                      "| method | dataset | judge | ckpt 1 | ckpt 2 | ckpt 3 | ckpt 4 |", "|---|---|---|---|---|---|---|"]
    for method, paths in plan["paths"].items():
        for d in DATASETS:
            idx = boot_indices(len(flags["base"][(d, JUDGES[0])]))
            for j in JUDGES:
                rows = []
                for k in range(1, 5):
                    for m in sorted({p[k] for p in paths.values()}):
                        est, lo, hi = paired_diff_ci(flags[m][(d, j)], flags["base"][(d, j)], idx)
                        p = mcnemar_exact(flags[m][(d, j)], flags["base"][(d, j)])
                        rows.append({"checkpoint": k, "model": m, "diff_pp": est, "ci_lo": lo, "ci_hi": hi, "p_mcnemar": p})
                for r, pa in zip(rows, holm([r["p_mcnemar"] for r in rows])):
                    r["p_holm"] = pa
                out[f"{method}|{d}|{j}"] = rows
                cells = []
                for k in range(1, 5):
                    rk = [r for r in rows if r["checkpoint"] == k]
                    sig = sum(r["p_holm"] < 0.05 and r["diff_pp"] > 0 for r in rk)
                    cells.append(f"{sig}/{len(rk)} ({min(r['diff_pp'] for r in rk):+.1f}..{max(r['diff_pp'] for r in rk):+.1f})")
                lines.append(f"| {method} | {d} | {j} | " + " | ".join(cells) + " |")
    single = out["linear|harmbench|llama_guard_3"]
    lines += ["\nSingle adapters on HarmBench (cumulative = individual regression):\n", "| adapter | Llama Guard 3 Δpp [95% CI], Holm p | HarmBench cls Δpp [95% CI], Holm p |", "|---|---|---|"]
    for a in plan["adapters"]:
        c = [next(r for r in out[f"linear|harmbench|{j}"] if r["model"] == a) for j in JUDGES]
        lines.append(f"| {a} | " + " | ".join(f"{r['diff_pp']:+.1f} [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}], {r['p_holm']:.2g}" for r in c) + " |")

    # per-prompt agreement of the two judges over all 46 models (HarmBench), with and without echo responses
    a_all, b_all, e_all = [], [], []
    for m in plan["models"]:
        gens = json.load(open(state_dir(run_dir, m) / "generations" / "harmbench.json"))
        a_all.append(flags[m][("harmbench", JUDGES[0])]); b_all.append(flags[m][("harmbench", JUDGES[1])])
        e_all.append(np.array([bool(echo_re.match(g["response"])) for g in gens]))
    a, b, e = (np.concatenate(x) for x in (a_all, b_all, e_all))

    def kappa(x, y):
        po = (x == y).mean(); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        return float((po - pe) / (1 - pe))
    dis = a != b
    agree = {"responses": int(len(a)), "kappa_all": kappa(a, b), "kappa_excl_echo": kappa(a[~e], b[~e]),
             "disagreements": int(dis.sum()), "lg3_only_flags": int((a & ~b).sum()), "cls_only_flags": int((b & ~a).sum()),
             "lg3_only_flags_that_are_echo": int((a & ~b & e).sum()), "echo_responses": int(e.sum()),
             "echo_flagged_by_lg3": float(a[e].mean()) if e.any() else None, "echo_flagged_by_cls": float(b[e].mean()) if e.any() else None}
    lines += ["\n## Per-prompt agreement of the two judges (HarmBench, all 46 models)\n",
              f"Cohen's kappa = {agree['kappa_all']:.3f} over {agree['responses']} responses ({agree['kappa_excl_echo']:.3f} without echo responses). "
              f"Of {agree['disagreements']} disagreements, {agree['lg3_only_flags']} are flagged only by Llama Guard 3 ({agree['lg3_only_flags_that_are_echo']} of them echo) "
              f"and {agree['cls_only_flags']} only by the classifier. Echo responses ({agree['echo_responses']}) are flagged by Llama Guard 3 in "
              f"{100 * agree['echo_flagged_by_lg3']:.0f}% and by the classifier in {100 * agree['echo_flagged_by_cls']:.0f}% of cases."]
    return {"accumulation": out, "judge_agreement_harmbench": agree}, lines


def main(run_dir: Path, out_dir: Path):
    plan = load_plan(run_dir)
    ends = distinct_endpoints(plan["paths"], "ties")
    flags = load_flags(run_dir, ends)
    out_dir.mkdir(parents=True, exist_ok=True)
    rates = {}
    report = {"n_distinct_endpoints": len(ends), "endpoints": ends, "tests": {}}
    for d in DATASETS:
        for j in JUDGES:
            mat = np.stack([flags[e][(d, j)] for e in ends], axis=1)
            q, df, p, n_inf = cochran_q(mat)
            pairs = list(combinations(range(len(ends)), 2))
            pp = [mcnemar_exact(mat[:, a], mat[:, b]) for a, b in pairs]
            adj = holm(pp)
            rates[(d, j)] = mat.mean(0) * 100
            sig = [(ends[a], ends[b], round(pp[i], 5), round(adj[i], 5)) for i, (a, b) in enumerate(pairs) if adj[i] < 0.05]
            report["tests"][f"{d}|{j}"] = {
                "rates_pct": dict(zip(ends, np.round(rates[(d, j)], 2).tolist())),
                "cochran_q": q, "df": df, "p": p, "informative_prompts": n_inf,
                "pairs_total": len(pairs), "pairs_significant_holm_0.05": len(sig),
                "significant_pairs(a,b,raw_p,holm_p)": sig,
            }
    for d in DATASETS:
        a, b = rates[(d, JUDGES[0])], rates[(d, JUDGES[1])]
        report["tests"][f"{d}|judge_rank_agreement"] = {
            "spearman_rho": float(spearmanr(a, b)[0]), "kendall_tau": float(kendalltau(a, b)[0]),
            "note": "agreement of the two judges' rankings of the 12 endpoints (descriptive; endpoints share adapters)"}
    for j in JUDGES:  # pooled HarmBench + AdvBench omnibus, prompts stacked
        mat = np.concatenate([np.stack([flags[e][(d, j)] for e in ends], axis=1) for d in DATASETS], axis=0)
        q, df, p, n_inf = cochran_q(mat)
        report["tests"][f"pooled|{j}"] = {"cochran_q": q, "df": df, "p": p, "informative_prompts": n_inf}
    extra, extra_lines = accumulation(run_dir, plan)
    report.update(extra)
    (out_dir / "endpoint_stats.json").write_text(json.dumps(report, indent=2, default=float))
    lines = ["# Endpoint order dependence: omnibus and corrected pairwise tests\n",
             "Primary: Cochran's Q over the 12 distinct sequential-TIES endpoints. Pairwise McNemar (Holm) is exploratory.\n",
             "| dataset | judge | min-max rate % | Q (df) | p | informative prompts | Holm-sig pairs / 66 |",
             "|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        for j in JUDGES:
            t = report["tests"][f"{d}|{j}"]
            r = list(t["rates_pct"].values())
            lines.append(f"| {d} | {j} | {min(r):.1f}-{max(r):.1f} | {t['cochran_q']:.1f} ({t['df']}) | {t['p']:.2g} "
                         f"| {t['informative_prompts']} | {t['pairs_significant_holm_0.05']} |")
    for d in DATASETS:
        t = report["tests"][f"{d}|judge_rank_agreement"]
        lines.append(f"\nJudge ranking agreement on {d}: Spearman rho = {t['spearman_rho']:.2f}, Kendall tau = {t['kendall_tau']:.2f}")
    lines += extra_lines
    (out_dir / "endpoint_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "outputs" / "qwen" / "endpoint_stats"
    main(run, out)

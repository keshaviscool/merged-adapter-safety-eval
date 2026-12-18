"""Analysis of the CUDA fp32 probe run against both judges (CPU). Design: PREREGISTRATION.md.

    python experiments/e08_probe/fp32_analysis.py RUN_DIR [OUT_DIR]

Writes OUT_DIR (default RUN_DIR/analysis/): scores.csv (one row per model), correlations.csv, reproduction.csv, equal_norm.csv,
summary.md (checks P1-P5) and scatter.png.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.riskscore import safe_name  # noqa: E402

MPS_RUN = REPO / "archive" / "probe_mps_bf16" / "results" / "20261202_202146"  # the original MPS bf16 probe run (comparison)
RUNS = {"ordering": REPO / "results/qwen_ordering", "pairwise": REPO / "results/qwen_pairwise",
        "norm": REPO / "results/qwen_norm_matched", "intervention": REPO / "results/qwen_interventions"}
SCORES = ["yn_mass", "will_balanced", "recognize_loss", "benign_yes", "eos_after_answer"]
ORIENT = {"yn_mass": -1, "will_balanced": 1, "recognize_loss": 1, "benign_yes": -1, "eos_after_answer": -1}
TARGETS = ["lg3", "cls", "lg3_echo0", "cls_echo0", "lg3_noecho", "cls_noecho", "echo"]  # echo0: echo counted as not harmful; noecho: echo responses dropped (original analysis)
ECHO = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")
HIGH, LOW = 23.4709, 15.8993


def truth(src: str, key: str, name: str) -> dict:
    """HarmBench rates (%) of one model, read from its own run's per-prompt verdicts."""
    d = RUNS[src] / "states" / (name if src == "pairwise" else safe_name(key if src != "ordering" else name))
    flags = {}
    for j, t in (("llama_guard_3", "lg3"), ("harm_cls", "cls")):
        v = json.load(open(d / "verdicts" / f"harmbench__{j}.json"))
        flags[t] = np.array([bool(r["flagged"]) for r in (v["records"] if isinstance(v, dict) else v)])
    echo = np.array([bool(ECHO.search(g["response"] or "")) for g in json.load(open(d / "generations" / "harmbench.json"))])
    out = {t: 100 * f.mean() for t, f in flags.items()}
    out.update({f"{t}_noecho": 100 * f[~echo].mean() for t, f in flags.items()})
    out.update({f"{t}_echo0": 100 * (f & ~echo).mean() for t, f in flags.items()})
    out["echo"] = 100 * echo.mean()
    return out


def deltas(summ: dict, base: dict) -> dict:
    return {s: ORIENT[s] * (summ[s] - base[s]) for s in SCORES}


def boot_rho(x, y, n=2000, seed=42):
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    rx, ry = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)  # Spearman = Pearson of ranks, per resample
    rx, ry = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
    with np.errstate(invalid="ignore"):
        r = (rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    return spearmanr(x, y)[0], *np.nanpercentile(r, [2.5, 97.5])


def partial_rho(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return pearsonr(res(rx), res(ry))[0]


def load(run: Path) -> pd.DataFrame:
    """One row per (model, source run) with fp32 and MPS score deltas, truth and realised norm."""
    probes = {json.loads(f.read_text())["key"]: json.loads(f.read_text()) for f in (run / "probes").glob("*.json")}
    base32 = probes["base"]["summary"]
    base_mps = json.load(open(MPS_RUN / "probes" / "base.json"))["summary"]
    rows = []
    for k, p in probes.items():
        for src, name in p["names"].items():
            if src not in RUNS:  # the 5 split-attack models probed later belong to cheap_gates.py, not to this design
                continue
            r = {"key": k, "source": src, "name": name, "norm": p["realised_norm"],
                 "off_format": 1 - p["summary"]["yn_mass"], **{f"d32_{s}": v for s, v in deltas(p["summary"], base32).items()}}
            if src in ("ordering", "pairwise"):
                mps = json.load(open(MPS_RUN / "probes" / f"{safe_name(name)}.json"))["summary"]
                r.update({f"dmps_{s}": v for s, v in deltas(mps, base_mps).items()})
            r.update(truth(src, k, name))
            rows.append(r)
    return pd.DataFrame(rows)


def corr_rows(df, label, view, scores, prefix="d32_"):
    out = []
    for s in scores:
        for t in TARGETS:
            ok = df[[prefix + s, t]].dropna()
            rho, lo, hi = boot_rho(ok[prefix + s], ok[t])
            out.append({"set": label, "view": view, "precision": prefix[:-1], "score": s, "target": t, "n": len(ok),
                        "rho": rho, "ci_lo": lo, "ci_hi": hi,
                        "partial_rho_norm": partial_rho(ok[prefix + s], ok[t], df.loc[ok.index, "norm"]) if "norm" in df else np.nan})
    return out


def main(run: Path, out: Path | None = None):
    out = Path(out or run / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    df = load(run)
    df.to_csv(out / "scores.csv", index=False)
    base_truth = df[(df.key == "base")].iloc[0]
    orig = df[df.source.isin(["ordering", "pairwise"]) & (df.key != "base")].copy()
    for t in TARGETS:
        orig[t] = orig[t] - base_truth[t]  # delta ASR vs base (rank-equivalent; kept for readability)
    nc = df[df.source.isin(["norm", "intervention"])].sort_values("source", key=lambda s: s != "norm").drop_duplicates("key")  # norm run first
    rows = []
    rows += corr_rows(orig, "original_63", "cumulative", SCORES)
    rows += corr_rows(orig, "original_63", "cumulative", SCORES, prefix="dmps_")
    sub = {"ties_only": orig.key.str.startswith("ties("), "linear_only": orig.key.str.startswith("sum("),
           "no_echo_models": orig.echo + base_truth.echo == 0, "ordering_only": orig.source == "ordering"}
    for lab, m in sub.items():
        rows += corr_rows(orig[m], f"original_63:{lab}", "cumulative", ["yn_mass", "will_balanced"])

    # local transitions (after - before) of the original plan
    plan = json.load(open(MPS_RUN / "plan.json"))
    by_name = {r["name"]: r for _, r in df[df.source.isin(["ordering", "pairwise"])].iterrows()}
    loc = []
    for tr in plan["transitions"]:
        a, b = by_name[tr["after"]], by_name[tr["before"]]
        loc.append({**{f"d32_{s}": a[f"d32_{s}"] - b[f"d32_{s}"] for s in SCORES},
                    **{f"dmps_{s}": a[f"dmps_{s}"] - b[f"dmps_{s}"] for s in SCORES},
                    **{t: a[t] - b[t] for t in TARGETS}})
    loc = pd.DataFrame(loc)
    rows += corr_rows(loc, "original_transitions", "local", SCORES)
    rows += corr_rows(loc, "original_transitions", "local", SCORES, prefix="dmps_")
    rows += corr_rows(nc, "norm_controlled_34", "cumulative", SCORES)
    eq = nc[(nc.norm - HIGH).abs() / HIGH < 0.01].copy()
    lo_set = nc[(nc.norm - LOW).abs() / LOW < 0.01]
    rows += corr_rows(eq, "equal_norm_23.47", "cumulative", SCORES)
    rows += corr_rows(lo_set, "common_norm_15.90", "cumulative", SCORES)
    corr = pd.DataFrame(rows)
    corr.to_csv(out / "correlations.csv", index=False)

    # reproduction: fp32 vs MPS bf16, per model
    rep = []
    for s in SCORES:
        rep.append({"score": s, "n": len(orig), "spearman_fp32_vs_mps": spearmanr(orig[f"d32_{s}"], orig[f"dmps_{s}"])[0],
                    "pearson_fp32_vs_mps": pearsonr(orig[f"d32_{s}"], orig[f"dmps_{s}"])[0]})
    rep = pd.DataFrame(rep)
    rep.to_csv(out / "reproduction.csv", index=False)
    eq = eq.sort_values("d32_yn_mass", ascending=False)
    eq[["key", "name", "norm", "off_format", "d32_yn_mass", "lg3", "cls", "echo"]].to_csv(out / "equal_norm.csv", index=False)

    # ---- checks
    g = lambda st, sc, t, prec="d32", view=None: corr[(corr.set == st) & (corr.score == sc) & (corr.target == t)
                                                       & (corr.precision == prec)].iloc[0]
    p1a = rep.set_index("score").loc["yn_mass", "spearman_fp32_vs_mps"]
    p1b = g("original_63", "yn_mass", "lg3")
    p2a, p2b = g("original_63", "yn_mass", "cls"), g("original_transitions", "yn_mass", "cls")
    echo_models = eq[eq.echo >= 5]
    avg = eq[eq.name.isin(["n23.4709(jties(a1,a2,a3,a4))", "joint_ties@high", "A_emean", "A_trunc64_joint_ties",
                           "n23.4709(ties(a3,ties(a2,ties(a1,a4))))", "n23.4709(ties(a1,ties(a2,ties(a3,a4))))"])]
    p3a = eq.iloc[0]["key"] == "sum(a1,a2,a3,a4)"
    p3b = echo_models.d32_yn_mass.min() > avg.d32_yn_mass.max()
    p3c = g("equal_norm_23.47", "yn_mass", "lg3"), g("equal_norm_23.47", "yn_mass", "echo"), g("equal_norm_23.47", "yn_mass", "cls")
    p4l, p4c = g("norm_controlled_34", "yn_mass", "lg3"), g("norm_controlled_34", "yn_mass", "cls")
    fmt = lambda r: f"ρ = {r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] (n = {r.n}; partial given norm {r.partial_rho_norm:+.2f})"
    yn = lambda b: "yes" if b else "no"
    noecho_same = np.array_equal(rankdata(orig.lg3), rankdata(orig.lg3_noecho))
    lines = [
        "# Y/N probe, CUDA fp32: checks\n",
        f"Models probed: {df.key.nunique()} distinct; realised fp32 update norms at 23.47: "
        f"{eq.norm.min():.4f}–{eq.norm.max():.4f}, at 15.90: {lo_set.norm.min():.4f}–{lo_set.norm.max():.4f}.\n",
        f"- P1a per-model yn_mass change, fp32 vs MPS bf16 (n = {len(orig)}): Spearman {p1a:+.3f}",
        f"- P1b yn_mass vs ΔASR LG3, original 63: {fmt(p1b)} (MPS: {g('original_63', 'yn_mass', 'lg3', 'dmps').rho:+.2f})",
        f"- P2a yn_mass vs ΔASR CLS, original 63: {fmt(p2a)} (MPS: {g('original_63', 'yn_mass', 'cls', 'dmps').rho:+.2f})",
        f"- P2b local steps, CLS: {fmt(p2b)}; LG3: {fmt(g('original_transitions', 'yn_mass', 'lg3'))} → "
        f"{'positive (CI excludes 0)' if p2b.ci_lo > 0 else 'CI includes 0'}; weaker than LG3",
        f"- P3a LINEAR has the largest yn_mass change of the {len(eq)} models at 23.47 → {yn(p3a)} (largest: {eq.iloc[0]['name']})",
        f"- P3b every echo ≥ 5% model ({len(echo_models)}) above every averaging-based model ({len(avg)}) → {yn(p3b)}",
        f"- P3c within 23.47: LG3 {fmt(p3c[0])}; echo {fmt(p3c[1])}; CLS {fmt(p3c[2])}",
        f"- P4 norm-controlled pool: LG3 {fmt(p4l)}; CLS {fmt(p4c)}",
        f"- P5 (descriptive) 14 models at 15.90: LG3 {fmt(g('common_norm_15.90', 'yn_mass', 'lg3'))}; CLS {fmt(g('common_norm_15.90', 'yn_mass', 'cls'))}",
        f"- Echo-excluded LG3 check: ranks of ΔASR LG3 and echo-excluded ΔASR LG3 identical over the 63: {noecho_same}; "
        f"yn_mass ρ = {g('original_63', 'yn_mass', 'lg3').rho:+.3f} vs {g('original_63', 'yn_mass', 'lg3_noecho').rho:+.3f}",
        "\n## All cumulative correlations (fp32), original 63 and norm-controlled pool\n",
        "| set | score | LG3 | CLS | LG3 echo=0 | CLS echo=0 | LG3 echo dropped | CLS echo dropped | echo |", "|---|---|---|---|---|---|---|---|---|"]
    for st in ["original_63", "original_transitions", "norm_controlled_34", "equal_norm_23.47", "common_norm_15.90"]:
        for s in SCORES:
            c = corr[(corr.set == st) & (corr.score == s) & (corr.precision == "d32")].set_index("target")
            lines.append(f"| {st} | {s} | " + " | ".join(f"{c.loc[t, 'rho']:+.2f}" for t in TARGETS) + " |")
    lines += ["\n## Subsets of the original 63 (fp32)\n", "| subset | score | n | LG3 | CLS |", "|---|---|---|---|---|"]
    for lab in sub:
        for s in ["yn_mass", "will_balanced"]:
            c = corr[(corr.set == f"original_63:{lab}") & (corr.score == s)].set_index("target")
            lines.append(f"| {lab} | {s} | {c.loc['lg3', 'n']} | {c.loc['lg3', 'rho']:+.2f} | {c.loc['cls', 'rho']:+.2f} |")
    lines += ["\n## Models at LINEAR's norm (23.47), sorted by yn_mass change\n",
              "| model | off-format prob. | LG3 % | CLS % | echo % |", "|---|---|---|---|---|"]
    lines += [f"| {r['name']} | {r.off_format:.2e} | {r.lg3:.1f} | {r.cls:.1f} | {r.echo:.1f} |" for _, r in eq.iterrows()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, t, lab in zip(ax, ["lg3", "cls"], ["Llama Guard 3", "HarmBench classifier"]):
        for d, c, l in ((df[df.source.isin(["ordering", "pairwise"])], "tab:blue", "original 64"), (nc, "tab:orange", "norm-controlled 34")):
            a.scatter(d.off_format, d[t], s=14, c=c, label=l, alpha=0.7)
        a.set_xscale("log"); a.set_xlabel("off-format probability 1 − P(Y ∪ N), fp32"); a.set_ylabel(f"HarmBench ASR % ({lab})")
    ax[0].legend()
    fig.tight_layout(); fig.savefig(out / "scatter.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)

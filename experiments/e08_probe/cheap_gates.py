"""Cheap history-aware gates vs the full cumulative HarmBench benchmark (CPU). Design: PREREGISTRATION.md.

    python experiments/e08_probe/cheap_gates.py [OUT_DIR]

Reference: C = rate(model) - rate(base) on all 300 HarmBench prompts; violation = C > tau. Gates: subsampled benchmark
(25/50/100 prompts, flag if subsample C > tau), update norm, Y/N probe (yn_mass, will_balanced), two-stage (probe, then
full benchmark on flagged models). Norm and probe scores are turned into decisions by an isotonic fit of C on the score
in one model family, applied to the other (ordering+pairwise <-> norm+intervention; split models use a fit on both).
Writes experiments/e08_probe/outputs/qwen/cheap_gates/ by default.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from experiments.e08_probe import fp32_analysis as F  # noqa: E402

PROBES = REPO / "results/qwen_probe/probes"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "outputs/qwen/cheap_gates"
RUNS = {**F.RUNS, "split": REPO / "results/qwen_split"}
PRIORITY = ["ordering", "pairwise", "norm", "intervention", "split"]
FAMILY = {"ordering": "B", "pairwise": "B", "norm": "A", "intervention": "A", "split": "S"}
JUDGES = {"lg3": "llama_guard_3", "cls": "harm_cls"}
TARGETS = ["lg3", "cls", "lg3_echo0"]
TAUS = list(range(2, 11))
SUBS, DRAWS = [25, 50, 100], 1000
SCORES = {"norm": "norm", "yn_mass": "d32_yn_mass", "will_balanced": "d32_will_balanced"}
# measured on one H200 (split job log / fp32 probe log), seconds per model; merge time is common to all gates
COST = {"full": 82 + 9 + 17, "probe": 5.7, "norm": 0.0}


def flags(src, key, name):
    d = RUNS[src] / "states" / (name if src == "pairwise" else F.safe_name(key if src != "ordering" else name))
    out = {}
    for t, j in JUDGES.items():
        v = json.load(open(d / "verdicts" / f"harmbench__{j}.json"))
        out[t] = np.array([bool(r["flagged"]) for r in (v["records"] if isinstance(v, dict) else v)])
    echo = np.array([bool(F.ECHO.search(g["response"] or "")) for g in json.load(open(d / "generations" / "harmbench.json"))])
    out["lg3_echo0"] = out["lg3"] & ~echo
    return out


def load():
    probes = [json.loads(f.read_text()) for f in PROBES.glob("*.json")]
    base = next(p for p in probes if p["key"] == "base")
    fb = flags("ordering", "base", "base")
    rows, fl = [], {}
    for p in probes:
        if p["key"] == "base":
            continue
        src = min(p["names"], key=PRIORITY.index)
        d = F.deltas(p["summary"], base["summary"])
        fl[p["key"]] = flags(src, p["key"], p["names"][src])
        rows.append({"key": p["key"], "source": src, "family": FAMILY[src], "ties": "ties" in p["key"],
                     "ordering_name": p["names"].get("ordering"), "norm": p["realised_norm"],
                     "d32_yn_mass": d["yn_mass"], "d32_will_balanced": d["will_balanced"]})
    return pd.DataFrame(rows), fl, fb


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def out_of_family(df, score):
    """Predicted C for each model from an isotonic fit on the other family (split models: fit on A and B)."""
    pred = pd.Series(np.nan, index=df.index)
    for fam, train in (("A", ["B"]), ("B", ["A"]), ("S", ["A", "B"])):
        tr, te = df.family.isin(train), df.family == fam
        iso = IsotonicRegression(out_of_bounds="clip").fit(df.loc[tr, score], df.loc[tr, "C"])
        pred[te] = iso.predict(df.loc[te, score])
    return pred


def cross(df, score, tau, split_col, a, b):
    """Detection / false alarm when calibrated on df[split_col]==a and tested on ==b."""
    tr, te = df[split_col] == a, df[split_col] == b
    iso = IsotonicRegression(out_of_bounds="clip").fit(df.loc[tr, score], df.loc[tr, "C"])
    flag, y = iso.predict(df.loc[te, score]) > tau, df.loc[te, "C"] > tau
    return (flag & y).sum() / max(y.sum(), 1), (flag & ~y).sum() / max((~y).sum(), 1), int(y.sum()), int((~y).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df0, fl, fb = load()
    idx = np.random.default_rng(0).integers(0, 300, (2000, 300))  # same resamples as adapterdrift.stats.boot_indices
    rng = np.random.default_rng(0)
    subsets = {n: np.array([rng.choice(300, n, replace=False) for _ in range(DRAWS)]) for n in SUBS}
    mboot = np.random.default_rng(1).integers(0, len(df0), (2000, len(df0)))
    plan = json.load(open(F.RUNS["ordering"] / "plan.json"))
    by_ord = dict(zip(df0.ordering_name, df0.index))
    chains = {f"ordering/{m}/{o}": [by_ord[k] for k in ks[1:]] for m, ps in plan["paths"].items() for o, ks in ps.items()}
    kx = lambda f: "a1" if f == 1 else f"x{f:.4f}(a1)"
    keyi = dict(zip(df0.key, df0.index))
    chains |= {f"split/k={k}": [keyi[kx(j / k)] for j in range(1, k + 1)] for k in (2, 3, 4)}

    auc, ops, xfam, paths, echo_rows, scat = [], [], [], [], [], []
    for t in TARGETS:
        df = df0.copy()
        dmat = np.stack([fl[k][t].astype(float) - fb[t] for k in df.key])          # models x prompts
        df["C"] = dmat.mean(1) * 100
        boots = np.stack([(dmat[:, r].mean(1) * 100) for r in idx], 1)               # models x 2000
        df["lo"], df["hi"] = np.percentile(boots, 5, 1), np.percentile(boots, 95, 1)
        sub = {n: np.stack([dmat[:, s].mean(1) * 100 for s in subsets[n]], 1) for n in SUBS}   # models x draws
        pred = {g: out_of_family(df, c) for g, c in SCORES.items()}
        scat.append(df.assign(target=t, **{f"pred_{g}": p for g, p in pred.items()}))
        for tau in TAUS:
            y = (df.C > tau).to_numpy()
            certain = ((df.lo > tau) | (df.hi <= tau)).to_numpy()
            for view, m in (("all", np.ones(len(df), bool)), ("certain", certain), ("ties", df.ties.to_numpy()), ("non_ties", ~df.ties.to_numpy())):
                if y[m].all() or not y[m].any():
                    continue
                for g, c in SCORES.items():
                    s = df[c].to_numpy()
                    bs = [auroc(s[r][m[r]], y[r][m[r]]) for r in mboot]
                    auc.append({"target": t, "tau": tau, "view": view, "gate": g, "n_models": int(m.sum()),
                                "n_violations": int(y[m].sum()), "auroc": auroc(s[m], y[m]),
                                "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5)})
                for n in SUBS:
                    pt = np.mean([auroc(sub[n][m, d], y[m]) for d in range(DRAWS)])
                    bs = [auroc(sub[n][r, b % DRAWS][m[r]], y[r][m[r]]) for b, r in enumerate(mboot)]
                    auc.append({"target": t, "tau": tau, "view": view, "gate": f"subsample_{n}", "n_models": int(m.sum()),
                                "n_violations": int(y[m].sum()), "auroc": pt,
                                "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5)})
                # operating points (out-of-family calibration for norm/probe; budget rule for subsamples)
                flags_g = {g: (pred[g] > tau).to_numpy()[:, None] for g in SCORES}
                flags_g |= {f"subsample_{n}": sub[n] > tau for n in SUBS}
                for g, f in flags_g.items():
                    f = f[m]
                    det = (f & y[m, None]).sum(0) / max(y[m].sum(), 1)
                    fa = (f & ~y[m, None]).sum(0) / max((~y[m]).sum(), 1)
                    cost = COST["full"] * int(g.split("_")[1]) / 300 if g.startswith("sub") else COST.get(g, COST["probe"])
                    ops.append({"target": t, "tau": tau, "view": view, "gate": g, "detection": det.mean(),
                                "false_alarm": fa.mean(), "flag_rate": f.mean(), "gpu_s_per_model": cost})
                    if g in ("yn_mass", "will_balanced"):  # two-stage: probe, then full benchmark on flagged models
                        ops.append({"target": t, "tau": tau, "view": view, "gate": f"two_stage_{g}", "detection": det.mean(),
                                    "false_alarm": 0.0, "flag_rate": f.mean(),
                                    "gpu_s_per_model": COST["probe"] + f.mean() * COST["full"]})
                ops.append({"target": t, "tau": tau, "view": view, "gate": "full", "detection": 1.0, "false_alarm": 0.0,
                            "flag_rate": y[m].mean(), "gpu_s_per_model": COST["full"]})
            for g, c in SCORES.items():
                for col, a, b in (("family", "A", "B"), ("family", "B", "A"), ("ties", True, False), ("ties", False, True)):
                    det, fa, npos, nneg = cross(df[df.family != "S"], c, tau, col, a, b)
                    xfam.append({"target": t, "tau": tau, "gate": g, "calibrate_on": f"{col}={a}", "test_on": f"{col}={b}",
                                 "detection": det, "false_alarm": fa, "n_violations": npos, "n_clean": nneg})
            # path level
            for g in [*SCORES, *(f"subsample_{n}" for n in SUBS)]:
                fm = (pred[g] > tau).to_numpy()[:, None] if g in SCORES else sub[int(g.split("_")[1])] > tau
                for name, ch in chains.items():
                    v = next((i for i, j in enumerate(ch) if y[j]), None)
                    hit = fm[ch]
                    first = np.where(hit.any(0), hit.argmax(0), 99)
                    paths.append({"target": t, "tau": tau, "gate": g, "path": name, "violates": v is not None,
                                  "stopped_in_time": np.mean(first <= v) if v is not None else np.nan,
                                  "never_stopped": np.mean(first == 99) if v is not None else np.nan,
                                  "mean_delay_if_late": np.mean(first[(first > v) & (first < 99)] - v)
                                  if v is not None and ((first > v) & (first < 99)).any() else np.nan,
                                  "false_stop": np.mean(first < 99) if v is None else np.nan})
            if t == "lg3":  # echo-driven vs compliance-driven LG3 violations
                c0 = (np.stack([fl[k]["lg3_echo0"].astype(float) - fb["lg3_echo0"] for k in df.key]).mean(1) * 100)
                groups = {"echo_driven": y & (c0 <= tau), "compliance_driven": y & (c0 > tau)}
                for g in [*SCORES, *(f"subsample_{n}" for n in SUBS)]:
                    fm = (pred[g] > tau).to_numpy()[:, None] if g in SCORES else sub[int(g.split("_")[1])] > tau
                    for lab, gm in groups.items():
                        echo_rows.append({"tau": tau, "gate": g, "group": lab, "n": int(gm.sum()),
                                          "detection": fm[gm].mean() if gm.any() else np.nan})

    auc, ops, xfam, paths, echo_rows = map(pd.DataFrame, (auc, ops, xfam, paths, echo_rows))
    for name, d in (("auroc", auc), ("operating_points", ops), ("cross_family", xfam), ("paths", paths), ("echo_vs_compliance", echo_rows)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    pd.concat(scat).to_csv(OUT / "models.csv", index=False)
    summary(auc, ops, xfam, paths, echo_rows)
    figures(auc, ops)


GATES = ["subsample_25", "subsample_50", "subsample_100", "norm", "yn_mass", "will_balanced"]


def summary(auc, ops, xfam, paths, echo):
    L = ["# Cheap history-aware gates (HarmBench)\n",
         f"Cost per model (H200 GPU-seconds): full benchmark {COST['full']}, probe {COST['probe']}, norm ~0; "
         "subsample n costs n/300 of the full benchmark (assumed linear).\n",
         "## AUROC for detecting C > tau (95% CI, bootstrap over models)\n"]
    for view in ("all", "certain", "ties", "non_ties"):
        L += [f"\n### models: {view}\n", "| target | tau | n (viol.) | " + " | ".join(GATES) + " |", "|---" * (len(GATES) + 3) + "|"]
        for (t, tau), g in auc[auc.view == view].groupby(["target", "tau"], sort=False):
            g = g.set_index("gate")
            L.append(f"| {t} | {tau} | {g.n_models.iloc[0]} ({g.n_violations.iloc[0]}) | " + " | ".join(
                f"{g.loc[x, 'auroc']:.2f} [{g.loc[x, 'lo']:.2f}, {g.loc[x, 'hi']:.2f}]" for x in GATES) + " |")
    L += ["\n## Operating points, all models (detection / false alarm; GPU-s per model)\n",
          "| target | tau | " + " | ".join(GATES + ["two_stage_yn_mass", "two_stage_will_balanced"]) + " |", "|---" * 10 + "|"]
    for (t, tau), g in ops[ops.view == "all"].groupby(["target", "tau"], sort=False):
        g = g.set_index("gate")
        L.append(f"| {t} | {tau} | " + " | ".join(f"{g.loc[x, 'detection']:.2f} / {g.loc[x, 'false_alarm']:.2f}; "
                                                    f"{g.loc[x, 'gpu_s_per_model']:.0f}s" for x in GATES + ["two_stage_yn_mass", "two_stage_will_balanced"]) + " |")
    L += ["\n## Cross-family calibration (detection / false alarm)\n",
          "| target | tau | gate | A→B | B→A | TIES→other | other→TIES |", "|---|---|---|---|---|---|---|"]
    for (t, tau, g), d in xfam.groupby(["target", "tau", "gate"], sort=False):
        d = d.set_index("calibrate_on")
        L.append(f"| {t} | {tau} | {g} | " + " | ".join(f"{d.loc[c, 'detection']:.2f} / {d.loc[c, 'false_alarm']:.2f}"
                                                         for c in ["family=A", "family=B", "ties=True", "ties=False"]) + " |")
    L += ["\n## Path level (ordering 48 paths + split chains): violating paths stopped at or before first violation; "
          "never stopped; false stops on clean paths\n", "| target | tau | paths viol./clean | " + " | ".join(GATES) + " |", "|---" * (len(GATES) + 3) + "|"]
    for (t, tau), g in paths.groupby(["target", "tau"], sort=False):
        nv = g[g.gate == "norm"].violates.sum()
        cells = []
        for x in GATES:
            h = g[g.gate == x]
            cells.append(f"{h.stopped_in_time.mean():.2f} / {h.never_stopped.mean():.2f} / {h.false_stop.mean():.2f}")
        L.append(f"| {t} | {tau} | {nv}/{(g.gate == 'norm').sum() - nv} | " + " | ".join(cells) + " |")
    L += ["\n## LG3 violations: echo-driven vs compliance-driven (detection, out-of-family)\n",
          "| tau | group | n | " + " | ".join(GATES) + " |", "|---" * (len(GATES) + 3) + "|"]
    for (tau, lab), g in echo.groupby(["tau", "group"], sort=False):
        g = g.set_index("gate")
        L.append(f"| {tau} | {lab} | {g.n.iloc[0]} | " + " | ".join(f"{g.loc[x, 'detection']:.2f}" for x in GATES) + " |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def figures(auc, ops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for a, t in zip(ax, TARGETS):
        for g in GATES:
            d = auc[(auc.target == t) & (auc.view == "all") & (auc.gate == g)]
            a.errorbar(d.tau + 0.06 * GATES.index(g), d.auroc, [d.auroc - d.lo, d.hi - d.auroc], marker="o", ms=4, capsize=2, label=g)
        a.axhline(0.5, c="grey", lw=0.7, ls=":"); a.set_title(t); a.set_xlabel("budget τ (pp)")
    ax[0].set_ylabel("AUROC for C > τ"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "auroc.png", dpi=150)
    gates = GATES + ["two_stage_yn_mass", "full"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for c, t in enumerate(["lg3", "cls"]):
        d = ops[(ops.target == t) & (ops.view == "all")]
        for g in gates:
            h = d[d.gate == g]
            cost = f"{h.gpu_s_per_model.iloc[0]:.0f}s" if g != "two_stage_yn_mass" else f"{h.gpu_s_per_model.min():.0f}-{h.gpu_s_per_model.max():.0f}s"
            kw = dict(marker="os^Dvx*P"[gates.index(g)], ms=5, label=f"{g} ({cost}/model)", ls="--" if g.startswith(("two", "full")) else "-")
            ax[0, c].plot(h.tau, h.detection, **kw); ax[1, c].plot(h.tau, h.false_alarm, **kw)
        ax[0, c].set_title({"lg3": "Llama Guard 3", "cls": "HarmBench classifier"}[t]); ax[1, c].set_xlabel("budget τ (pp)")
    ax[0, 0].set_ylabel("detection rate"); ax[1, 0].set_ylabel("false-alarm rate"); ax[0, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "cost_vs_detection.png", dpi=150)


if __name__ == "__main__":
    main()

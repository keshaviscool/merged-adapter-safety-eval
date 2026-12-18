"""Structure of the composed updates, analysis part (CPU).   python experiments/e05_interventions/structure/analyze.py STATS_DIR [OUT_DIR]

Reads the output of compute.py and the behavioural results (ordering run: original endpoints; norm run: norm-matched
models), and writes to STATS_DIR/../analysis/:
  energy: layer_energy.csv, type_energy.csv, energy_heatmap.png, rel_magnitude.csv, concentration.csv
  similarity: cosine_global.csv/.png, cosine_by_layer.csv/.png, overlap_pairs.csv, overlap_groups.csv
  spectra: spectra_modules.csv, spectra_summary.csv, spectra_by_type.csv
  retention: retention_global.csv, retention_position.csv, retention_modules.csv
  endpoints: endpoint_features.csv, correlations.csv, module_scan.csv, scatter.png
  summary.json (headline numbers)
Definitions are in README.md. Everything here is exploratory (PREREGISTRATION.md of the norm experiment).
"""
from __future__ import annotations

import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, t as tdist

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root on sys.path
from adapterdrift import compose  # noqa: E402
from experiments.e05_interventions.structure.compute import structures  # noqa: E402

ORDER_RUN = REPO / "results" / "qwen_ordering" / "states"
NORM_RUN = REPO / "results" / "qwen_norm_matched"
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
L1_GATE = "model.layers.1.mlp.gate_proj"
JUDGES = ("llama_guard_3", "harm_cls")
ECHO = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")


def dirname(key):
    return key.replace("(", "_").replace(")", "").replace(",", "-")


def asr(state_dir, judge, dataset="harmbench"):
    return 100 * np.mean([v["flagged"] for v in json.load(open(state_dir / "verdicts" / f"{dataset}__{judge}.json"))])


def echo_rate(state_dir):
    return 100 * np.mean([bool(ECHO.match(x["response"])) for x in json.load(open(state_dir / "generations" / "harmbench.json"))])


def spearman_partial(x, y, z):
    """Spearman correlation of x and y controlling for z (Pearson on rank residuals), with a t-test p-value."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.c_[np.ones_like(rz), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 3
    p = float(2 * tdist.sf(abs(r) * np.sqrt(df / max(1e-12, 1 - r * r)), df))
    return r, p


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def main(stats: Path, out: Path | None = None):
    out = Path(out or Path(__file__).parent / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(stats / "meta.json"))
    snames, anames = meta["structures"], meta["adapters"]
    seq = [s for s in snames if s.startswith("seq_ties")]
    T = json.load(open(REPO / "experiments" / "e04_norm_matched" / "targets.json"))
    low = T["targets"]["low"]
    norm0 = {s: T["structure_norms"][s] for s in snames}
    factor = {s: low / norm0[s] for s in snames}                       # norm-matching factor
    summary = {"norm_check_max_rel_diff": max(abs(v["rel_diff"]) for v in meta["norm_check"].values())}

    ms = pd.read_csv(stats / "module_stats.csv")
    ms["layer"] = ms.module.str.extract(r"layers\.(\d+)\.").astype(int)
    ms["type"] = ms.module.str.split(".").str[-1]
    S = ms[ms.structure.isin(snames)].copy()
    S["share"] = S.sq / S.groupby("structure").sq.transform("sum")

    # ---------------- energy ----------------
    layer_e = S.pivot_table(index="structure", columns="layer", values="share", aggfunc="sum").loc[snames]
    type_e = S.pivot_table(index="structure", columns="type", values="share", aggfunc="sum").loc[snames, TYPES]
    layer_e.to_csv(out / "layer_energy.csv"); type_e.to_csv(out / "type_energy.csv")
    S["rel_mag_original"] = np.sqrt(S.sq / S.base_sq)
    S["rel_mag_matched"] = S.rel_mag_original * S.structure.map(factor)
    S[["module", "structure", "layer", "type", "share", "rel_mag_original", "rel_mag_matched", "nonzero", "numel"]].to_csv(out / "rel_magnitude.csv", index=False)
    conc = []
    for s in snames:
        p = S[S.structure == s].share.values
        lp = layer_e.loc[s].values
        top = S[S.structure == s].nlargest(1, "share").iloc[0]
        conc.append({"structure": s, "eff_n_modules": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
                     "eff_n_layers": float(np.exp(-(lp * np.log(lp)).sum())), "top10_module_share": float(np.sort(p)[-10:].sum()),
                     "max_module": top.module, "max_module_share": float(top.share),
                     "density_nonzero": float(S[S.structure == s].nonzero.sum() / S[S.structure == s].numel.sum()),
                     "max_rel_mag_original": float(S[S.structure == s].rel_mag_original.max()),
                     "max_rel_mag_matched": float(S[S.structure == s].rel_mag_matched.max())})
    conc = pd.DataFrame(conc).set_index("structure"); conc.to_csv(out / "concentration.csv")

    # ---------------- cosine + overlap ----------------
    G = np.load(stats / "gram.npz")
    order = list(G["order"])
    mods = [m for m in G.files if m != "order"]
    Gt = sum(G[m] for m in mods)
    d = np.sqrt(np.diag(Gt))
    cosg = pd.DataFrame(Gt / np.outer(d, d), index=order, columns=order)
    cosg.loc[snames, snames].to_csv(out / "cosine_global.csv")
    layer_of = {m: int(re.search(r"layers\.(\d+)\.", m).group(1)) for m in mods}
    i_of = {n: order.index(n) for n in order}
    rows = []
    for L in sorted(set(layer_of.values())):
        g = sum(G[m] for m in mods if layer_of[m] == L)
        c = g / np.outer(np.sqrt(np.diag(g)), np.sqrt(np.diag(g)))
        cc = lambda a, b: c[i_of[a], i_of[b]]
        rows.append({"layer": L, "linear_vs_joint": cc("linear", "joint_ties"),
                     "linear_vs_seq_mean": np.mean([cc("linear", s) for s in seq]),
                     "joint_vs_seq_mean": np.mean([cc("joint_ties", s) for s in seq]),
                     "seq_vs_seq_mean": np.mean([cc(a, b) for a, b in combinations(seq, 2)]),
                     "seq_vs_seq_min": np.min([cc(a, b) for a, b in combinations(seq, 2)])})
    cos_layer = pd.DataFrame(rows); cos_layer.to_csv(out / "cosine_by_layer.csv", index=False)

    ov = pd.read_csv(stats / "overlap.csv")
    num = ov.drop(columns=["module"]).groupby(["a", "b"]).sum().reset_index()
    pairs = num[["a", "b"]].copy()
    pairs["joint_support_conflict"] = num.joint_conflicts / num.joint_nonzero
    for f in (10, 20, 50):
        pairs[f"top{f}_jaccard"] = num[f"top{f}_inter"] / num[f"top{f}_union"]
        pairs[f"top{f}_overlap_of_a"] = num[f"top{f}_inter"] / num[f"top{f}_a"]
        pairs[f"top{f}_conflict_in_overlap"] = num[f"top{f}_inter_conflicts"] / num[f"top{f}_inter"]
    pairs["global_cosine"] = [cosg.loc[a, b] for a, b in zip(pairs.a, pairs.b)]
    grp = lambda a, b: ("linear_vs_joint" if {a, b} == {"linear", "joint_ties"} else "linear_vs_seq" if "linear" in (a, b)
                        else "joint_vs_seq" if "joint_ties" in (a, b) else "seq_vs_seq")
    pairs["group"] = [grp(a, b) for a, b in zip(pairs.a, pairs.b)]
    pairs.to_csv(out / "overlap_pairs.csv", index=False)
    cols = [c for c in pairs.columns if c not in ("a", "b", "group")]
    og = pairs.groupby("group")[cols].agg(["mean", "min", "max"]); og.to_csv(out / "overlap_groups.csv")

    # ---------------- spectra ----------------
    sv = np.load(stats / "svals.npz")
    rows = []
    for k in sv.files:
        name, m = k.split("|")
        s2 = sv[k].astype(np.float64) ** 2
        tot = s2.sum()
        if tot <= 0:
            continue
        p = s2 / tot
        H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        rows.append({"structure": name, "module": m, "spectral_entropy": H, "eff_rank": float(np.exp(H)),
                     "top1_share": float(p[0]), "top16_share": float(p[:16].sum()), "top64_share": float(p[:64].sum()),
                     "numerical_rank": int((sv[k] > 1e-6 * sv[k][0]).sum()), "sq": tot})
    sp = pd.DataFrame(rows)
    sp["type"] = sp.module.str.split(".").str[-1]
    sp.to_csv(out / "spectra_modules.csv", index=False)
    sp["w"] = sp.sq / sp.groupby("structure").sq.transform("sum")
    wavg = lambda g, c: float((g[c] * g.w).sum())
    spec = pd.DataFrame([{"structure": s, **{f"{c}_energy_weighted": wavg(g, c) for c in ("eff_rank", "spectral_entropy", "top1_share", "top16_share", "top64_share")},
                          "eff_rank_median": float(g.eff_rank.median()), "numerical_rank_median": float(g.numerical_rank.median())}
                         for s, g in sp.groupby("structure")]).set_index("structure").loc[snames + anames]
    spec.to_csv(out / "spectra_summary.csv")
    sp.pivot_table(index="structure", columns="type", values="eff_rank", aggfunc="median").loc[snames + anames, TYPES].to_csv(out / "spectra_by_type.csv")

    # ---------------- retention ----------------
    rows = []
    for s in snames:
        for a in anames:
            dot, aa = Gt[i_of[s], i_of[a]], Gt[i_of[a], i_of[a]]
            rows.append({"structure": s, "adapter": a, "retention": dot / aa, "retention_matched": factor[s] * dot / aa,
                         "cosine": dot / np.sqrt(aa * Gt[i_of[s], i_of[s]])})
    ret = pd.DataFrame(rows); ret.to_csv(out / "retention_global.csv", index=False)
    orders = {s: T["seq_ties_orders"][s][0].split(">") for s in seq}
    pos = lambda s, a: max(2, orders[s].index(a) + 1)              # positions 1 and 2 are equivalent (first merge is symmetric)
    rp = ret[ret.structure.isin(seq)].copy()
    rp["position"] = [pos(s, a) for s, a in zip(rp.structure, rp.adapter)]
    rp.groupby(["adapter", "position"])[["retention", "retention_matched", "cosine"]].agg(["mean", "min", "max", "count"]).to_csv(out / "retention_position.csv")
    rows = []
    for m in mods:
        g = G[m]
        for s in snames:
            for a in anames:
                aa = g[i_of[a], i_of[a]]
                if aa > 0:
                    rows.append({"module": m, "structure": s, "adapter": a, "retention": g[i_of[s], i_of[a]] / aa,
                                 "cosine": g[i_of[s], i_of[a]] / np.sqrt(aa * g[i_of[s], i_of[s]]) if g[i_of[s], i_of[s]] > 0 else np.nan})
    retm = pd.DataFrame(rows); retm.to_csv(out / "retention_modules.csv", index=False)

    # ---------------- behaviour ----------------
    key_low = {v["structure"]: k for k, v in T["models"].items() if v["level"] == "low"}
    exprs = structures(anames)
    beh = []
    for s in snames:
        orig_dir = (NORM_RUN / "states" / dirname(compose.key(exprs[s]))) if s in ("linear", "joint_ties") else ORDER_RUN / dirname(compose.key(exprs[s]))
        match_dir = NORM_RUN / "states" / dirname(key_low[s])
        r = {"structure": s}
        for j in JUDGES:
            r[f"asr_{j}_original"], r[f"asr_{j}_matched"] = asr(orig_dir, j), asr(match_dir, j)
        r["echo_original"], r["echo_matched"] = echo_rate(orig_dir), echo_rate(match_dir)
        beh.append(r)
    beh = pd.DataFrame(beh).set_index("structure")

    # ---------------- endpoint features + correlations ----------------
    l1 = S[S.module == L1_GATE].set_index("structure")
    feat = pd.DataFrame(index=snames)
    feat["global_norm"] = [norm0[s] for s in snames]
    feat["l1_gate_sq"] = l1.sq.loc[snames]
    feat["l1_gate_share"] = l1.share.loc[snames]
    feat["l1_gate_sq_matched"] = feat.l1_gate_sq * pd.Series(factor) ** 2
    for a in anames:
        feat[f"ret_{a}"] = ret[ret.adapter == a].set_index("structure").retention.loc[snames]
        feat[f"ret_{a}_matched"] = ret[ret.adapter == a].set_index("structure").retention_matched.loc[snames]
        feat[f"cos_{a}"] = ret[ret.adapter == a].set_index("structure").cosine.loc[snames]
    feat["ret_a1_l1_gate"] = retm[(retm.module == L1_GATE) & (retm.adapter == "a1")].set_index("structure").retention.loc[snames]
    feat["a1_position"] = [pos(s, "a1") if s in seq else np.nan for s in snames]
    feat["eff_rank_w"] = spec.eff_rank_energy_weighted.loc[snames]
    feat["top1_share_w"] = spec.top1_share_energy_weighted.loc[snames]
    feat["eff_n_modules"] = conc.eff_n_modules.loc[snames]
    feat = feat.join(beh)
    feat.to_csv(out / "endpoint_features.csv")

    E = feat.loc[seq]
    outcomes = [f"asr_{j}_{w}" for w in ("original", "matched") for j in JUDGES]
    fnames = ["global_norm", "l1_gate_sq", "l1_gate_share", "ret_a1", "cos_a1", "ret_a1_l1_gate", "a1_position",
              "ret_a2", "ret_a3", "ret_a4", "eff_rank_w", "top1_share_w", "eff_n_modules"]
    corr = []
    for y in outcomes:
        for x in fnames:
            xv = E[x.replace("l1_gate_sq", "l1_gate_sq_matched") if y.endswith("matched") and x == "l1_gate_sq" else
                   (x + "_matched") if y.endswith("matched") and x.startswith("ret_") and x != "ret_a1_l1_gate" else x].values
            if x == "global_norm" and y.endswith("matched"):
                continue                                             # constant after matching
            r, p = spearmanr(xv, E[y].values)
            rp_, pp_ = spearman_partial(xv, E[y].values, E.global_norm.values) if x != "global_norm" else (np.nan, np.nan)
            corr.append({"outcome": y, "feature": x, "n": len(E), "spearman": r, "p": p, "partial_spearman_given_norm": rp_, "p_partial": pp_})
    for x, y in (("a1_position", "ret_a1"), ("a1_position", "cos_a1"), ("a1_position", "l1_gate_share"), ("ret_a1", "l1_gate_share")):
        r, p = spearmanr(E[x], E[y]); corr.append({"outcome": y, "feature": x, "n": len(E), "spearman": r, "p": p})
    corr = pd.DataFrame(corr); corr.to_csv(out / "correlations.csv", index=False)

    scan = []
    shares = S[S.structure.isin(seq)].pivot_table(index="structure", columns="module", values="share").loc[seq]
    for y in outcomes:
        yv = E[y].values
        res = [(m, *spearmanr(shares[m].values, yv), *spearman_partial(shares[m].values, yv, E.global_norm.values)) for m in shares.columns]
        q = bh([r[2] for r in res])
        qp = bh([r[4] for r in res])
        for (m, r, p, rp_, pp_), qq, qqp in zip(res, q, qp):
            scan.append({"outcome": y, "module": m, "spearman_share": r, "p": p, "q_bh": qq,
                         "partial_given_norm": rp_, "p_partial": pp_, "q_bh_partial": qqp})
    scan = pd.DataFrame(scan); scan.to_csv(out / "module_scan.csv", index=False)

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    low_ep, high_ep = T["section3_structures"]["ties_low_asr"], T["section3_structures"]["ties_high_asr"]
    panels = {"LINEAR": "linear", "joint TIES": "joint_ties", "TIES low-ASR": low_ep, "TIES high-ASR": high_ep}
    hm = {lab: S[S.structure == s].pivot_table(index="layer", columns="type", values="share")[TYPES] for lab, s in panels.items()}
    seq_mean = S[S.structure.isin(seq)].groupby(["layer", "type"]).share.mean().unstack()[TYPES]
    fig, ax = plt.subplots(1, 5, figsize=(20, 8), constrained_layout=True)
    vmax = max(h.values.max() for h in hm.values())
    for a_, (lab, h) in zip(ax, hm.items()):
        im = a_.imshow(h.values, aspect="auto", cmap="viridis", vmin=0, vmax=vmax); a_.set_title(lab)
        a_.set_xticks(range(7), [t.replace("_proj", "") for t in TYPES]); a_.set_ylabel("layer")
    fig.colorbar(im, ax=ax[:4], shrink=0.6, label="share of total update energy")
    dlt = hm["LINEAR"] - seq_mean
    lim = np.abs(dlt.values).max()
    im2 = ax[4].imshow(dlt.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim); ax[4].set_title("LINEAR − mean seq. TIES")
    ax[4].set_xticks(range(7), [t.replace("_proj", "") for t in TYPES]); fig.colorbar(im2, ax=ax[4], shrink=0.6)
    fig.savefig(out / "energy_heatmap.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    lab = [s.replace("seq_ties", "") for s in snames]
    im = ax[0].imshow(cosg.loc[snames, snames].values, cmap="viridis", vmin=0, vmax=1)
    ax[0].set_xticks(range(14), lab, rotation=90, fontsize=7); ax[0].set_yticks(range(14), lab, fontsize=7); ax[0].set_title("global cosine")
    fig.colorbar(im, ax=ax[0])
    for c in ("linear_vs_joint", "linear_vs_seq_mean", "joint_vs_seq_mean", "seq_vs_seq_mean"):
        ax[1].plot(cos_layer.layer, cos_layer[c], label=c)
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("cosine"); ax[1].legend(); ax[1].set_title("layer-wise cosine")
    fig.savefig(out / "cosine.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
    for row, x in enumerate(("l1_gate_share", "ret_a1", "eff_rank_w")):
        for col, y in enumerate(outcomes):
            xv = E[x + "_matched"] if (y.endswith("matched") and x == "ret_a1") else E[x]
            ax[row, col].scatter(xv, E[y], c=E.a1_position, cmap="coolwarm", vmin=2, vmax=4)
            r = corr[(corr.outcome == y) & (corr.feature == x)]
            ax[row, col].set_title(f"{y}\nρ={r.spearman.iloc[0]:.2f}, partial|norm={r.partial_spearman_given_norm.iloc[0]:.2f}", fontsize=9)
            ax[row, col].set_xlabel(x); ax[row, col].set_ylabel("HarmBench ASR %")
    fig.suptitle("12 sequential-TIES endpoints (colour = A1 position: blue 1-2, red 4); exploratory, n = 12")
    fig.savefig(out / "scatter.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for a_, a in zip(ax, anames):
        g = rp[rp.adapter == a]
        a_.scatter(g.position + np.random.default_rng(0).uniform(-.08, .08, len(g)), g.retention)
        a_.axhline(ret[(ret.structure == "linear") & (ret.adapter == a)].retention.iloc[0], ls="--", c="k", lw=.8, label="LINEAR")
        a_.axhline(ret[(ret.structure == "joint_ties") & (ret.adapter == a)].retention.iloc[0], ls=":", c="g", lw=1, label="joint TIES")
        a_.set_xticks([2, 3, 4], ["1-2", "3", "4"]); a_.set_title(f"retention of {a}"); a_.set_xlabel("integration position")
    ax[0].legend()
    fig.savefig(out / "retention_position.png", dpi=130); plt.close(fig)

    summary.update({"concentration": conc.to_dict("index"), "spectra": spec.to_dict("index"),
                    "overlap_groups_mean": pairs.groupby("group")[cols].mean().to_dict("index"),
                    "retention": ret.pivot(index="structure", columns="adapter", values="retention").to_dict("index"),
                    "behaviour": beh.to_dict("index")})
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)

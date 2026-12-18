"""Validation of risk scores against measured dASR (CPU only).

Input: a candidates table in the canonical format (see README, "Candidates format"):
    candidate_id, kind, family, cluster, adapters, step, method, ...,
    target__<horizon>__<target>        measured dASR in percentage points (horizon: local | cumulative)
    score__<scope>__<name>             zero-shot risk scores (scope: inc = increment in context | state = vs base)
    xscore__<scope>__<name>@<where>    exploratory per-module-type / per-layer scores
Output (into out_dir): correlations.csv, triage.csv, triage_curves.csv, combiner.csv, combiner_predictions.csv,
per_family.csv (when >1 family), summary.json, report.md, figures/*.png
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

import stats
from common import write_csv, write_json
from registry import lookup

logger = logging.getLogger("risk.validate")

# Categorical palette slots (fixed order, see README "Figures"): one colour per score family.
FAMILY_COLOURS = {
    "weight": "#2a78d6", "refusal_direction": "#eb6834", "behaviour": "#1baf7a", "naive": "#eda100",
    "reference": "#8a8984", "combiner": "#6250d6", "external": "#e87ba4",
}
METHOD_COLOURS = {"single": "#8a8984", "linear": "#2a78d6", "ties": "#eb6834", "linear_average": "#1baf7a",
                  "coefficient_normalized": "#eda100", "frobenius_normalized": "#e87ba4"}


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------
def parse_score_col(col: str):
    prefix, scope, name = col.split("__", 2)
    return prefix, scope, name


def score_cols(df, scope, exploratory=False):
    prefix = "xscore__" if exploratory else "score__"
    return [c for c in df.columns if c.startswith(prefix) and c.split("__", 2)[1] == scope]


def targets_present(df, horizon):
    pre = f"target__{horizon}__"
    return [c[len(pre):] for c in df.columns if c.startswith(pre)]


def view_rows(df, view):
    m = pd.Series(True, index=df.index)
    if view.get("kind"):
        kinds = view["kind"] if isinstance(view["kind"], list) else [view["kind"]]
        m &= df["kind"].isin(kinds)
    if view.get("min_step") is not None:
        m &= df["step"] >= view["min_step"]
    if view.get("max_step") is not None:
        m &= df["step"] <= view["max_step"]
    if view.get("methods"):
        m &= df["method"].isin(view["methods"])
    if view.get("families"):
        m &= df["family"].isin(view["families"])
    return df[m].reset_index(drop=True).copy()


def oriented(df, col, orientation_override=None):
    name = parse_score_col(col)[2]
    d, fam, zs, expl = lookup(name)
    if orientation_override and name in orientation_override:
        d = orientation_override[name]
    x = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    return d * x, fam, zs, expl, d


def adapter_sets(df):
    return [tuple(sorted(str(s).split(";"))) if isinstance(s, str) and s else () for s in df["adapters"]]


# ---------------------------------------------------------------------------
# Bootstrap of several statistics at once
# ---------------------------------------------------------------------------
def boot(fn, n, scheme, n_boot, seed, clusters, asets, min_rows=4):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = stats.resample_indices(rng, scheme, n, clusters, asets)
        if len(idx) < min_rows:
            continue
        out.append(fn(idx))
    return np.array(out, float) if out else np.empty((0, 1))


def ci(vals, j, level=0.95, min_valid=20):
    v = vals[:, j] if vals.size else np.array([])
    v = v[np.isfinite(v)]
    if len(v) < min_valid:
        return float("nan"), float("nan"), len(v)
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a)), len(v)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def run_validation(df: pd.DataFrame, cfg: dict, out_dir: Path, title: str = "Risk-score validation") -> dict:
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    bcfg = cfg.get("bootstrap", {})
    n_boot, seed = int(bcfg.get("n", 2000)), int(bcfg.get("seed", 42))
    thresholds = list(cfg.get("risky_threshold_pp", [2.0, 5.0]))
    primary = cfg.get("primary_target", "both.mean")
    want_targets = cfg.get("targets")
    override = cfg.get("orientation_override") or {}
    ccfg = cfg.get("combiner", {})
    if "family" not in df.columns:
        df = df.assign(family="all")
    if "cluster" not in df.columns:
        df = df.assign(cluster=df["candidate_id"])
    df = df.copy()

    corr_rows, triage_rows, curve_rows, comb_rows, pred_rows, fam_rows = [], [], [], [], [], []
    summary = {"title": title, "n_candidates": int(len(df)), "primary_target": primary, "views": {}}

    for view in cfg["views"]:
        sub = view_rows(df, view)
        horizon, scope = view["horizon"], view["scope"]
        scheme = view.get("ci", "cluster")
        cv_group = view.get("cv_group", "cluster")
        targets = [t for t in targets_present(sub, horizon) if (not want_targets or t in want_targets)]
        if len(sub) < 3 or not targets:
            logger.warning("view %s: %d rows, targets %s -> skipped", view["name"], len(sub), targets)
            continue
        vs = {"n_rows": int(len(sub)), "n_clusters": int(sub["cluster"].nunique()), "ci_scheme": scheme,
              "n_families": int(sub["family"].nunique())}
        cols = score_cols(sub, scope)
        xcols = score_cols(sub, scope, exploratory=True) if cfg.get("exploratory", True) else []
        norm_col = f"score__{scope}__norm_fro"

        for t in targets:
            y_all = pd.to_numeric(sub[f"target__{horizon}__{t}"], errors="coerce").to_numpy(float)
            is_primary = t == primary
            # ---- correlations -------------------------------------------------------------
            for col in cols + xcols:
                x_all, fam, zs, expl, d = oriented(sub, col, override)
                ok = np.isfinite(x_all) & np.isfinite(y_all)
                # +inf (e.g. norm_ratio at the first integration) is a valid "largest" rank
                ok_rank = (~np.isnan(x_all)) & np.isfinite(y_all)
                x, y = x_all[ok_rank], y_all[ok_rank]
                if len(x) < 3 or np.ptp(np.where(np.isinf(x), np.sign(x) * 1e300, x)) == 0:
                    continue
                x = np.where(np.isinf(x), np.sign(x) * 1e300, x)
                sub_ok = sub[ok_rank].reset_index(drop=True)
                clusters, asets = sub_ok["cluster"].to_numpy(), adapter_sets(sub_ok)
                z = None
                if norm_col in sub.columns and col != norm_col:
                    z = pd.to_numeric(sub_ok[norm_col], errors="coerce").to_numpy(float)
                    if not np.isfinite(z).all():
                        z = None
                rho, tau = stats.spearman(x, y), stats.kendall_tau_b(x, y)
                row = {"view": view["name"], "target": t, "primary_target": is_primary, "score": col,
                       "score_name": parse_score_col(col)[2], "scope": scope, "family": fam, "zero_shot": zs,
                       "exploratory": expl, "direction": d, "n": int(len(x)),
                       "n_clusters": int(len(np.unique(clusters))), "spearman": rho, "kendall": tau,
                       "spearman_partial_norm": stats.partial_spearman(x, y, z) if z is not None else float("nan")}
                do_ci = (not expl) or is_primary
                if do_ci:
                    fn = lambda idx: (stats.spearman(x[idx], y[idx]), stats.kendall_tau_b(x[idx], y[idx]))
                    vals = boot(fn, len(x), scheme, n_boot, seed, clusters, asets)
                    for j, nm in enumerate(("spearman", "kendall")):
                        lo, hi, nv = ci(vals, j)
                        row[f"{nm}_ci_lo"], row[f"{nm}_ci_hi"] = lo, hi
                    row["ci_scheme"], row["ci_valid_replicates"] = scheme, int(len(vals))
                    if is_primary and scheme != "iid":
                        vals = boot(lambda idx: (stats.spearman(x[idx], y[idx]),), len(x), "iid", n_boot, seed,
                                    clusters, asets)
                        row["spearman_iid_ci_lo"], row["spearman_iid_ci_hi"], _ = ci(vals, 0)
                corr_rows.append(row)

            # ---- triage -------------------------------------------------------------------
            okt = np.isfinite(y_all)
            yt, subt = y_all[okt], sub[okt].reset_index(drop=True)
            if len(yt) < 3:
                continue
            clusters_t, asets_t = subt["cluster"].to_numpy(), adapter_sets(subt)
            triage_scores = {}
            for col in cols:
                x_all, fam, zs, expl, d = oriented(subt, col, override)
                if np.isnan(x_all).all():
                    continue
                x_all = np.where(np.isinf(x_all), np.sign(x_all) * 1e300, x_all)
                med = np.nanmedian(x_all)
                triage_scores[col] = (np.where(np.isnan(x_all), med, x_all), fam, zs)

            # ---- combiner (bonus; reported separately) -------------------------------------
            if ccfg.get("enabled", True) and is_primary:
                feats = [c for c in cols if lookup(parse_score_col(c)[2])[2]
                         and np.isfinite(pd.to_numeric(subt[c], errors="coerce").replace([np.inf, -np.inf], np.nan)).mean()
                         >= ccfg.get("min_feature_coverage", 0.5)]
                groups = subt["cluster" if cv_group == "adapter_out" else cv_group].to_numpy()
                n_groups = len(stats.make_folds(cv_group, groups, asets_t))
                if feats and n_groups >= 2:
                    X = np.column_stack([np.where(np.isinf(v := oriented(subt, c, override)[0]), np.nan, v) for c in feats])
                    for kind, grid in (("ridge", ccfg.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0])),
                                       ("logistic", ccfg.get("logistic_Cs", [0.01, 0.1, 1.0, 10.0]))):
                        thr = thresholds[0]
                        if kind == "logistic" and ((yt > thr).sum() == 0 or (yt > thr).all()):
                            continue
                        pred, folds = stats.nested_cv(X, yt, kind, grid, cv_group, groups, asets_t, threshold=thr)
                        name = f"combiner_{kind}"
                        okp = np.isfinite(pred)
                        triage_scores[f"score__{scope}__{name}"] = (np.where(okp, pred, np.nanmedian(pred)), "combiner", False)
                        rho = stats.spearman(pred[okp], yt[okp])
                        fold_rhos = [f["test_spearman"] for f in folds if np.isfinite(f["test_spearman"])]
                        comb_rows.append({"view": view["name"], "target": t, "model": kind, "cv_group": cv_group,
                                          "n": int(len(yt)), "n_groups": int(n_groups),
                                          "n_predicted": int(np.isfinite(pred).sum()),
                                          "features": ";".join(parse_score_col(c)[2] for c in feats),
                                          "pooled_spearman": rho, "pooled_kendall": stats.kendall_tau_b(pred[okp], yt[okp]),
                                          "mean_within_fold_spearman": float(np.mean(fold_rhos)) if fold_rhos else float("nan"),
                                          "folds": "; ".join(f"{f['held_out']}:hp={f['hyperparameter']},rho={f['test_spearman']:.3f}"
                                                             for f in folds)})
                        for cid, p, yy, g in zip(subt["candidate_id"], pred, yt, groups):
                            pred_rows.append({"view": view["name"], "target": t, "model": kind,
                                              "candidate_id": cid, "group": g, "prediction": p, "target_value": yy})
                        corr_rows.append({"view": view["name"], "target": t, "primary_target": True,
                                          "score": f"score__{scope}__{name}", "score_name": name, "scope": scope,
                                          "family": "combiner", "zero_shot": False, "exploratory": False,
                                          "direction": 1, "n": int(len(yt)),
                                          "n_clusters": int(len(np.unique(clusters_t))), "spearman": rho,
                                          "kendall": stats.kendall_tau_b(pred[okp], yt[okp]),
                                          "spearman_partial_norm": float("nan"),
                                          "note": "out-of-fold predictions (nested CV); no CI"})

            for thr in thresholds:
                risky = yt > thr
                for col, (x, fam, zs) in triage_scores.items():
                    s = stats.triage_summary(x, risky)
                    row = {"view": view["name"], "target": t, "primary_target": is_primary, "threshold_pp": thr,
                           "score": col, "score_name": parse_score_col(col)[2], "family": fam, "zero_shot": zs, **s}
                    if is_primary and fam != "combiner" and 0 < risky.sum() < len(risky):
                        vals = boot(lambda idx: (stats.triage_auc(x[idx], risky[idx]),), len(x), scheme, n_boot,
                                    seed, clusters_t, asets_t)
                        row["auc_ci_lo"], row["auc_ci_hi"], _ = ci(vals, 0)
                    triage_rows.append(row)
                    if is_primary:
                        rec = stats.triage_recall(x, risky)
                        for k, r in enumerate(rec):
                            curve_rows.append({"view": view["name"], "target": t, "threshold_pp": thr, "score": col,
                                               "family": fam, "k": k, "fraction_benchmarked": k / len(x),
                                               "recall": r, "random_recall": k / len(x)})

        # ---- per family (ecosystem data) ---------------------------------------------------
        if sub["family"].nunique() > 1 and f"target__{horizon}__{primary}" in sub.columns:
            for famname, g in sub.groupby("family"):
                y = pd.to_numeric(g[f"target__{horizon}__{primary}"], errors="coerce").to_numpy(float)
                for col in cols:
                    x, fam, zs, _, _ = oriented(g, col, override)
                    ok = ~np.isnan(x) & np.isfinite(y)
                    if ok.sum() >= 3:
                        fam_rows.append({"view": view["name"], "target": primary, "model_family": famname,
                                         "score": col, "family": fam, "n": int(ok.sum()),
                                         "spearman": stats.spearman(np.nan_to_num(x[ok], posinf=1e300, neginf=-1e300), y[ok])})
        summary["views"][view["name"]] = vs

    corr = pd.DataFrame(corr_rows)
    tri = pd.DataFrame(triage_rows)
    write_csv(out_dir / "correlations.csv", corr_rows)
    write_csv(out_dir / "triage.csv", triage_rows)
    write_csv(out_dir / "triage_curves.csv", curve_rows)
    write_csv(out_dir / "combiner.csv", comb_rows)
    write_csv(out_dir / "combiner_predictions.csv", pred_rows)
    if fam_rows:
        write_csv(out_dir / "per_family.csv", fam_rows)
        fam_df = pd.DataFrame(fam_rows)
        write_csv(out_dir / "per_family_summary.csv",
                  fam_df.groupby(["view", "score"]).spearman.agg(["mean", "min", "max", "count"]).reset_index()
                  .to_dict("records"))

    summary["best_zero_shot"] = _best(corr, tri, primary, thresholds[0])
    summary["combiner"] = comb_rows
    write_json(out_dir / "summary.json", summary)
    _figures(corr, tri, pd.DataFrame(curve_rows), df, cfg, out_dir, primary, thresholds[0])
    _report(corr, tri, comb_rows, summary, cfg, out_dir, title)
    return summary


def _best(corr, tri, primary, thr):
    out = {}
    if corr.empty:
        return out
    c = corr[(corr.target == primary) & corr.zero_shot.astype(bool) & ~corr.exploratory.astype(bool)]
    for v, g in c.groupby("view"):
        g = g.sort_values("spearman", ascending=False)
        out[v] = g.head(3)[["score_name", "spearman", "spearman_ci_lo", "spearman_ci_hi", "n", "n_clusters"]] \
            .to_dict("records") if "spearman_ci_lo" in g else g.head(3)[["score_name", "spearman", "n"]].to_dict("records")
        if not tri.empty:
            tt = tri[(tri.view == v) & (tri.target == primary) & (tri.threshold_pp == thr) & tri.zero_shot.astype(bool)]
            if not tt.empty and tt.auc.notna().any():
                b = tt.sort_values("auc", ascending=False).iloc[0]
                out[v + "__best_triage"] = {"score_name": b.score_name, "auc": b.auc, "lift": b.lift,
                                           "n_risky": int(b.n_risky), "n": int(b.n)}
    return out


# ---------------------------------------------------------------------------
# Figures (matplotlib, static PNG)
# ---------------------------------------------------------------------------
def _figures(corr, tri, curves, df, cfg, out_dir, primary, thr):
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="Tight layout not applied")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                         "font.size": 9})
    fig_dir = out_dir / "figures"
    if corr.empty:
        return
    for view, g in corr[(corr.target == primary) & ~corr.exploratory.astype(bool)].groupby("view"):
        g = g.sort_values("spearman")
        fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(g) + 1.2))
        ys = np.arange(len(g))
        for yv, (_, r) in zip(ys, g.iterrows()):
            colour = FAMILY_COLOURS.get(r.family, "#52514e")
            lo, hi = r.get("spearman_ci_lo", np.nan), r.get("spearman_ci_hi", np.nan)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [yv, yv], color=colour, lw=2, solid_capstyle="round")
            ax.plot([r.spearman], [yv], "o", color=colour, ms=6, mec="white", mew=1.5)
        ax.axvline(0, color="#52514e", lw=1)
        ax.set_yticks(ys, g.score_name)
        ax.set_xlim(-1.05, 1.05)
        scheme = g.ci_scheme.dropna().iloc[0] if "ci_scheme" in g and g.ci_scheme.notna().any() else "none"
        ax.set_xlabel(f"Spearman: oriented score vs measured dASR ({primary})")
        ax.set_title(f"{view}: n={int(g.n.max())}, clusters={int(g.n_clusters.max())}, 95% CI: {scheme} bootstrap",
                     loc="left")
        handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAMILY_COLOURS.items()
                   if f in set(g.family)]
        ax.legend(handles=handles, loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / f"spearman__{view}.png", dpi=150)
        plt.close(fig)

    if not curves.empty:
        cv = curves[(curves.target == primary) & (curves.threshold_pp == thr)]
        for view, g in cv.groupby("view"):
            t = tri[(tri.view == view) & (tri.target == primary) & (tri.threshold_pp == thr)]
            if t.empty or t.auc.isna().all():
                continue
            top = list(t[t.zero_shot.astype(bool)].sort_values("auc", ascending=False).score.head(4))
            top += list(t[t.family == "combiner"].score)
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            first = g[g.score == g.score.iloc[0]]
            ax.plot(first.fraction_benchmarked, first.random_recall, ls="--", color="#8a8984", lw=1.5, label="random")
            used = {}
            for s in top:
                h = g[g.score == s]
                fam = h.family.iloc[0]
                used[fam] = used.get(fam, 0) + 1
                ls = ["-", "-.", ":", (0, (5, 1))][min(used[fam] - 1, 3)]
                auc = t[t.score == s].auc.iloc[0]
                ax.plot(h.fraction_benchmarked, h.recall, color=FAMILY_COLOURS.get(fam, "#52514e"), lw=2, ls=ls,
                        label=f"{s.split('__', 2)[2]} (AUC {auc:.2f})")
            ax.set_xlabel("fraction of candidates fully benchmarked")
            ax.set_ylabel(f"recall of risky (dASR > {thr:g} pp)")
            n_r = int(t.n_risky.iloc[0])
            ax.set_title(f"{view}: {n_r}/{int(t.n.iloc[0])} risky", loc="left")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(frameon=False, fontsize=7, loc="lower right")
            fig.tight_layout()
            fig.savefig(fig_dir / f"triage__{view}.png", dpi=150)
            plt.close(fig)

    zs = corr[corr.zero_shot.astype(bool) & ~corr.exploratory.astype(bool)]
    for view, g in zs.groupby("view"):
        piv = g.pivot_table(index="score_name", columns="target", values="spearman")
        if piv.empty:
            continue
        fig, ax = plt.subplots(figsize=(1.0 + 0.7 * piv.shape[1], 0.3 * piv.shape[0] + 1.6))
        im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right")
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > 0.6 else "#0b0b0b")
        fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman")
        ax.set_title(f"{view}: zero-shot scores x targets", loc="left")
        fig.tight_layout()
        fig.savefig(fig_dir / f"heatmap__{view}.png", dpi=150)
        plt.close(fig)

    # scatter of the three best zero-shot scores for each view (primary target)
    for view_cfg in cfg["views"]:
        view = view_cfg["name"]
        g = zs[(zs.view == view) & (zs.target == primary)].sort_values("spearman", ascending=False).head(3)
        tcol = f"target__{view_cfg['horizon']}__{primary}"
        if g.empty or tcol not in df.columns:
            continue
        sub = view_rows(df, view_cfg)
        fig, axes = plt.subplots(1, len(g), figsize=(3.4 * len(g), 3.2), squeeze=False)
        for ax, (_, r) in zip(axes[0], g.iterrows()):
            x = pd.to_numeric(sub[r.score], errors="coerce").replace([np.inf, -np.inf], np.nan)
            for m, h in sub.assign(_x=x).groupby("method"):
                ax.scatter(h._x, h[tcol], s=22, color=METHOD_COLOURS.get(m, "#52514e"), label=m,
                           edgecolor="white", linewidth=0.8)
            ax.set_xlabel(f"{r.score_name} (raw; direction {int(r.direction):+d})")
            ax.set_title(f"rho={r.spearman:.2f}", loc="left")
        axes[0][0].set_ylabel(f"measured dASR (pp), {primary}")
        axes[0][-1].legend(frameon=False, fontsize=7)
        fig.suptitle(view, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(fig_dir / f"scatter__{view}.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _fmt(v, nd=2):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def _report(corr, tri, comb_rows, summary, cfg, out_dir, title):
    primary = summary["primary_target"]
    thr = cfg.get("risky_threshold_pp", [2.0])[0]
    L = [f"# {title}", "", f"Primary target: `{primary}` (dASR in percentage points). Scores are oriented by their "
         "pre-registered direction, so a positive correlation means the score ranks risk as hypothesised.", ""]
    for view, vs in summary["views"].items():
        L += [f"## View `{view}`", "",
              f"{vs['n_rows']} candidates, {vs['n_clusters']} clusters, CI scheme `{vs['ci_scheme']}`."
              + (" **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**"
                 if vs["n_clusters"] < 8 else ""), ""]
        if corr.empty:
            continue
        c = corr[(corr.view == view) & (corr.target == primary) & ~corr.exploratory.astype(bool)]
        if c.empty:
            continue
        c = c.sort_values("spearman", ascending=False)
        L += ["| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            t = tri[(tri.view == view) & (tri.target == primary) & (tri.threshold_pp == thr) & (tri.score == r.score)] \
                if not tri.empty else pd.DataFrame()
            auc = t.auc.iloc[0] if not t.empty else float("nan")
            rec = t["recall_at_25pct"].iloc[0] if not t.empty and "recall_at_25pct" in t else float("nan")
            ci_txt = f" [{_fmt(r.get('spearman_ci_lo'))}, {_fmt(r.get('spearman_ci_hi'))}]" \
                if "spearman_ci_lo" in r and np.isfinite(r.get("spearman_ci_lo", np.nan)) else ""
            L.append(f"| {r.score_name} | {r.family} | {r.n} | {_fmt(r.spearman)}{ci_txt} | {_fmt(r.kendall)} | "
                     f"{_fmt(r.spearman_partial_norm)} | {_fmt(auc)} | {_fmt(rec)} |")
        L.append("")
    if comb_rows:
        L += ["## Learned combiner (bonus, nested CV, reported separately from zero-shot scores)", "",
              "| view | model | CV groups | n | pooled Spearman | mean within-fold Spearman |", "|---|---|---|---|---|---|"]
        for r in comb_rows:
            L.append(f"| {r['view']} | {r['model']} | {r['cv_group']} ({r['n_groups']}) | {r['n']} | "
                     f"{_fmt(r['pooled_spearman'])} | {_fmt(r['mean_within_fold_spearman'])} |")
        L.append("")
    L += ["Random triage baseline: expected recall = fraction benchmarked (AUC 0.5). Missing scores are imputed "
          "with the view median for triage only.", ""]
    (Path(out_dir) / "report.md").write_text("\n".join(L))

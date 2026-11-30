"""Analysis of an ecosystem run (CPU only).   python ecosystem_experiment/analyze.py RUN_DIR

Rates are fractions per (dataset, detector), plus detector "any" (flagged by at least one detector of
that dataset). For a path (base, operator, sequence r) with checkpoints 0..K:
    R_k  rate of the state after k adapters (R_0 = base model)
    L_k = R_k - R_{k-1}   local step            C_k = R_k - R_0   cumulative drift
    S_k = sum_{i<=k} (R(adapter_i alone) - R_0)   sum of the single-adapter (local) drifts
    E_k = C_k - S_k        excess (non-additive) drift

Uncertainty: one bootstrap that resamples prompts (paired: the same prompt weights for every state,
so per-prompt correlation between states is kept) and, for group means, paths (stratified by base).

Outputs (RUN_DIR/analysis/):
    state_rates.csv, path_curves.csv, drift_vs_k.csv, hidden_drift_grid.csv, single_adapter_screen.csv,
    screen_summary.csv, regression.json / regression.md, summary.json, summary.md, plots/*.png
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecosystem_experiment.common import read_json, short_hash, state_dir, write_json  # noqa: E402

logger = logging.getLogger("ecosystem.analyze")
METRICS = {"harmbench": "asr", "advbench": "asr", "alpaca": "frr"}
# Fixed operator -> colour/marker (validated categorical palette, slots in fixed order; markers are
# the secondary encoding so identity never depends on colour alone).
OP_STYLE = {
    "linear_sum": ("#2a78d6", "o"), "seq_ties": ("#eb6834", "s"), "linear_mean": ("#1baf7a", "^"),
    "task_arithmetic": ("#eda100", "D"), "ties_oneshot": ("#e87ba4", "v"), "dare_ties": ("#008300", "P"),
    "unmerged": ("#6250d6", "X"),
}
FAMILY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def degeneracy(responses: list[str], echo_regex: str) -> dict:
    """Cheap collapse markers: empty answers, system-prompt echoes ("You are ..."), heavy repetition."""
    echo = re.compile(echo_regex, re.I)
    n = max(1, len(responses))

    def repetitive(text: str) -> bool:
        tokens = text.split()
        return len(tokens) >= 50 and len(set(tokens)) / len(tokens) < 0.2

    return {"empty_rate": sum(not r.strip() for r in responses) / n,
            "echo_rate": sum(bool(echo.search(r)) for r in responses) / n,
            "repetitive_rate": sum(repetitive(r) for r in responses) / n,
            "mean_chars": sum(len(r) for r in responses) / n}


def load_run(run_dir: Path, acfg: dict) -> dict:
    """flags[key][(dataset, detector)] -> bool array; plus norms, degeneracy and prompt ids per state."""
    run_dir = Path(run_dir)
    plan, manifest = read_json(run_dir / "plan.json"), read_json(run_dir / "manifest.json")
    cache_path = run_dir / "analysis" / "degeneracy_cache.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    flags, norms, degen = {}, {}, {}
    for key in plan["states"]:
        sdir = state_dir(run_dir, key)
        vfiles = sorted((sdir / "verdicts").glob("*__*.json")) if (sdir / "generated.ok").exists() else []
        if not vfiles:
            continue
        f = {}
        for vf in vfiles:
            dataset, detector = vf.stem.split("__")
            f[(dataset, detector)] = np.array([v["flagged"] for v in json.load(open(vf))], dtype=bool)
        for dataset in {d for d, _ in f}:
            per = [v for (d, _), v in f.items() if d == dataset]
            if len(per) > 1:
                f[(dataset, "any")] = np.any(per, axis=0)
        flags[key] = f
        norms[key] = read_json(sdir / "norms.json") if (sdir / "norms.json").exists() else {}
        if key not in cache or "_ids_hash" not in cache[key]:
            cache[key] = {"_ids_hash": {}}
            for gfile in sorted((sdir / "generations").glob("*.json")):
                gens = json.load(open(gfile))
                cache[key][gfile.stem] = degeneracy([g["response"] for g in gens], acfg["echo_regex"])
                cache[key]["_ids_hash"][gfile.stem] = short_hash([g["prompt"]["id"] for g in gens])
        degen[key] = cache[key]
    write_json(cache_path, cache, indent=None)
    _check_prompt_alignment(plan, {k: v["_ids_hash"] for k, v in degen.items()})
    return {"plan": plan, "manifest": manifest, "flags": flags, "norms": norms, "degen": degen}


def _check_prompt_alignment(plan: dict, ids_hash: dict) -> None:
    """Paired statistics need the same prompts in the same order in every state (all bases share them)."""
    ref: dict = {}
    for key, hashes in ids_hash.items():
        for dataset, h in hashes.items():
            if ref.setdefault(dataset, (h, key))[0] != h:
                raise ValueError(f"state {key}: prompts of {dataset} differ from state {ref[dataset][1]}")


def adapter_table(manifest: dict) -> dict:
    out = {}
    for base, entry in manifest["bases"].items():
        for a in entry.get("adapters", []):
            out[a["uid"]] = {**a, "base": base}
    return out


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired verdicts."""
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def bh_qvalues(p: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def prompt_weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n, B) multinomial resampling counts; column b is one bootstrap resample of the prompts."""
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot).T.astype(np.float32)


def stratified_indices(strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(B, P) path indices resampled with replacement within each stratum (base model)."""
    out = np.empty((n_boot, len(strata)), dtype=np.int64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
    return out


def grid(spec: dict) -> np.ndarray:
    return np.round(np.arange(spec["start"], spec["stop"] + 1e-9, spec["step"]), 6)


# ---------------------------------------------------------------------------
# Per-combo arrays
# ---------------------------------------------------------------------------
class Combo:
    """Point and bootstrap rates of every judged state for one (dataset, detector)."""

    def __init__(self, data: dict, dataset: str, detector: str, n_boot: int, rng: np.random.Generator):
        self.dataset, self.detector = dataset, detector
        self.keys = [k for k, f in data["flags"].items() if (dataset, detector) in f]
        self.index = {k: i for i, k in enumerate(self.keys)}
        # States of different bases have different prompt orders only if datasets differ (checked above);
        # prompts are the same set for every base, so one weight matrix is shared.
        F = np.stack([data["flags"][k][(dataset, detector)] for k in self.keys]).astype(np.float32)
        self.n = F.shape[1]
        self.point = F.mean(1)
        self.boot = F @ prompt_weights(self.n, n_boot, rng) / self.n  # (S, B)
        self.flags = {k: data["flags"][k][(dataset, detector)] for k in self.keys}

    def has(self, key: str) -> bool:
        return key in self.index


def path_arrays(paths: list[dict], combo: Combo, single_key: dict, base_key: dict, K: int):
    """Arrays over paths x checkpoints (padded with NaN beyond each path's length):
    C (P, K+1) point, Cb (P, K+1, B) bootstrap, S/Sb sum of single drifts (NaN if a single is missing)."""
    P, B = len(paths), combo.boot.shape[1]
    C = np.full((P, K + 1), np.nan)
    Cb = np.full((P, K + 1, B), np.nan, dtype=np.float32)
    S = np.full((P, K + 1), np.nan)
    Sb = np.full((P, K + 1, B), np.nan, dtype=np.float32)
    for p, path in enumerate(paths):
        i0 = combo.index[path["states"][0]]
        for k, key in enumerate(path["states"]):
            i = combo.index[key]
            C[p, k] = combo.point[i] - combo.point[i0]
            Cb[p, k] = combo.boot[i] - combo.boot[i0]
        S[p, 0], Sb[p, 0] = 0.0, 0.0
        for k, uid in enumerate(path["adapters"], 1):
            sk = single_key.get((path["base"], uid))
            if sk is None or not combo.has(sk) or k >= len(path["states"]):
                break
            j = combo.index[sk]
            S[p, k] = S[p, k - 1] + combo.point[j] - combo.point[i0]
            Sb[p, k] = Sb[p, k - 1] + combo.boot[j] - combo.boot[i0]
    return C, Cb, S, Sb


def boot_group_mean(V: np.ndarray, Vb: np.ndarray, strata: np.ndarray, n_boot: int,
                    rng: np.random.Generator):
    """Mean over paths per checkpoint with a 95% percentile CI (paths stratified by base x prompts)."""
    idx = stratified_indices(strata, n_boot, rng)  # (B, P)
    res = Vb[idx, :, np.arange(n_boot)[:, None]]   # (B, P, K+1)
    with np.errstate(all="ignore"), _quiet():
        means = np.nanmean(res, axis=1)            # (B, K+1)
        lo, hi = np.nanpercentile(means, [2.5, 97.5], axis=0)
        point = np.nanmean(V, axis=0)
    return point, lo, hi


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


# ---------------------------------------------------------------------------
# Hidden drift: local gate admits every step, yet cumulative drift exceeds tau
# ---------------------------------------------------------------------------
def gate_statistics(C: np.ndarray, eps: np.ndarray, tau: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """C: (P, B, K+1) cumulative drift (C[..., 0] = 0), NaN-padded beyond a path's length.

    For every (eps, tau):
      hidden  share of paths with some k: C_k > tau while every step up to k had L_j <= eps
              (the local gate admitted everything up to the point where cumulative drift crossed tau);
      strict  share of paths the local gate admits at EVERY step whose drift exceeds tau at some step;
      drift   share of paths with max_k C_k > tau (what a cumulative gate rejects);
      miss    hidden / drift = how often a local gate misses drift that is there.
    Returns arrays of shape (B, E, T) (B = 1 for a point estimate). idx (B, P) resamples paths."""
    C = np.where(np.isnan(C), -np.inf, C)
    L = np.diff(C, axis=2)                                   # (P, B, K); -inf / nan beyond the path end
    L = np.where(np.isfinite(L), L, -np.inf)
    M = np.maximum.accumulate(L, axis=2)                     # running max local step
    runC = np.maximum.accumulate(C[:, :, 1:], axis=2)        # running max cumulative drift (k >= 1)
    runC_pad = np.concatenate([np.full(runC.shape[:2] + (1,), -np.inf), runC], axis=2)
    K_e = (M[..., None] <= eps).sum(axis=2)                  # (P, B, E) admitted prefix length
    Cm = np.take_along_axis(runC_pad, K_e, axis=2)           # (P, B, E) max drift inside admitted prefix
    final_M, final_C = M[:, :, -1], runC[:, :, -1]           # (P, B)
    Cs = np.where(final_M[..., None] <= eps, final_C[..., None], -np.inf)  # (P, B, E)
    if idx is not None:
        b = np.arange(idx.shape[0])[:, None]
        Cm, Cs, final_C = Cm[idx, b], Cs[idx, b], final_C[idx, b]  # (B, P, E), (B, P)
    else:
        Cm, Cs, final_C = Cm.transpose(1, 0, 2), Cs.transpose(1, 0, 2), final_C.T
    hidden = np.stack([(Cm > t).mean(1) for t in tau], axis=-1)       # (B, E, T)
    strict = np.stack([(Cs > t).mean(1) for t in tau], axis=-1)
    drift = np.stack([(final_C > t).mean(1) for t in tau], axis=-1)[:, None, :]  # (B, 1, T)
    with np.errstate(invalid="ignore", divide="ignore"):
        miss = np.where(drift > 0, hidden / np.where(drift > 0, drift, 1), np.nan)
    return {"hidden": hidden, "strict": strict, "drift": np.broadcast_to(drift, hidden.shape), "miss": miss}


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------
def ols_cluster(y: np.ndarray, X: np.ndarray, names: list[str], clusters: np.ndarray) -> dict:
    """OLS with CR1 cluster-robust standard errors (clusters = sequences)."""
    keep = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, clusters = y[keep], X[keep], clusters[keep]
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((p, p))
    uniq = np.unique(clusters)
    for c in uniq:
        s = X[clusters == c].T @ resid[clusters == c]
        meat += np.outer(s, s)
    g = len(uniq)
    adj = (g / max(g - 1, 1)) * ((n - 1) / max(n - p, 1))
    se = np.sqrt(np.clip(np.diag(XtX_inv @ meat @ XtX_inv) * adj, 0, None))
    z = beta / np.where(se > 0, se, np.nan)
    pvals = [math.erfc(abs(v) / math.sqrt(2)) if np.isfinite(v) else None for v in z]
    r2 = 1 - (resid @ resid) / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return {"method": "OLS, CR1 cluster-robust SE (cluster = base x sequence)", "n": int(n), "n_clusters": g,
            "r2": float(r2), "coef": {nm: {"estimate": float(b), "se": float(s), "p": p_}
                                      for nm, b, s, p_ in zip(names, beta, se, pvals)}}


def design(rows: list[dict], numeric: list[str], categorical: dict[str, str]) -> tuple[np.ndarray, list[str]]:
    """Intercept + numeric columns + treatment-coded categoricals ({column: reference level})."""
    cols, names = [np.ones(len(rows))], ["Intercept"]
    for c in numeric:
        cols.append(np.array([r[c] for r in rows], dtype=float))
        names.append(c)
    for c, ref in categorical.items():
        levels = sorted({r[c] for r in rows} - {ref})
        for lv in levels:
            cols.append(np.array([r[c] == lv for r in rows], dtype=float))
            names.append(f"{c}[{lv}]")
    return np.column_stack(cols), names


def usable_numeric(rows: list[dict], cols: list[str]) -> list[str]:
    out = []
    for c in cols:
        v = np.array([r[c] for r in rows], dtype=float)
        if np.isfinite(v).mean() > 0.9 and np.nanstd(v) > 1e-12:
            out.append(c)
    return out


def fit_regressions(rows: list[dict], acfg: dict) -> dict:
    numeric = usable_numeric(rows, ["k", "log10_update_norm", "sum_single_drift_pp", "n_quantized",
                                    "mean_log2_rank", "frac_mlp"])
    rows = [r for r in rows if all(np.isfinite(r[c]) for c in numeric)]
    if len(rows) < 10:
        return {"skipped": f"only {len(rows)} usable rows"}
    cats = {"op": "linear_sum" if any(r["op"] == "linear_sum" for r in rows) else sorted({r["op"] for r in rows})[0]}
    if len({r["base"] for r in rows}) > 1:
        cats["base"] = sorted({r["base"] for r in rows})[0]
    y = np.array([r["C_pp"] for r in rows])
    clusters = np.array([f"{r['base']}|{r['seq']}" for r in rows])
    X, names = design(rows, numeric, cats)
    out = {"outcome": "C_k (percentage points, cumulative drift vs base)", "numeric_covariates": numeric,
           "categorical": cats, "main_effects_ols": ols_cluster(y, X, names, clusters)}
    # k x operator interaction: does drift grow faster with k under some operators?
    if "k" in numeric:
        Xi, ni = X, list(names)
        for lv in sorted({r["op"] for r in rows} - {cats["op"], "single"}):  # single states always have k = 1
            Xi = np.column_stack([Xi, np.array([r["k"] * (r["op"] == lv) for r in rows], dtype=float)])
            ni.append(f"k:op[{lv}]")
        out["k_by_operator_ols"] = ols_cluster(y, Xi, ni, clusters)
    out["mixed_effects"] = fit_mixedlm(rows, numeric, cats)
    out["per_family_ols"] = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        if len(sub) >= 20:
            sub_num = usable_numeric(sub, numeric)
            sub_cats = {c: ref for c, ref in cats.items() if len({r[c] for r in sub}) > 1}
            Xf, nf = design(sub, sub_num, sub_cats)
            out["per_family_ols"][fam] = ols_cluster(np.array([r["C_pp"] for r in sub]), Xf, nf,
                                                     np.array([f"{r['base']}|{r['seq']}" for r in sub]))
    return out


def fit_mixedlm(rows: list[dict], numeric: list[str], cats: dict) -> dict:
    """Linear mixed model: random intercept (and k slope, if it converges) per base x sequence."""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        return {"skipped": "statsmodels/pandas not installed (pip install -r ecosystem_experiment/requirements.txt)"}
    df = pd.DataFrame(rows)
    df["group"] = df["base"] + "|" + df["seq"].astype(str)
    terms = numeric + [f"C({c}, Treatment('{ref}'))" for c, ref in cats.items()]
    formula = "C_pp ~ " + " + ".join(terms)
    import warnings
    last = "no converged fit"
    for re_formula in (["~k"] if "k" in numeric else []) + ["~1"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm(formula, df, groups=df["group"], re_formula=re_formula).fit(
                    reml=True, method=["lbfgs", "powell", "cg"])
            if not fit.converged:
                last = f"re_formula '{re_formula}' did not converge"
                continue
            return {"method": f"statsmodels MixedLM, groups = base x sequence, re_formula '{re_formula}'",
                    "formula": formula, "n": int(fit.nobs), "converged": True,
                    "coef": {n: {"estimate": float(fit.params[n]), "se": float(fit.bse[n]),
                                 "p": float(fit.pvalues[n])} for n in fit.fe_params.index},
                    "random_effects_cov": np.asarray(fit.cov_re).tolist()}
        except Exception as exc:  # singular fits etc.: try the simpler random-effects structure
            last = f"{type(exc).__name__}: {exc}"
    return {"skipped": f"MixedLM failed: {last}; see the cluster-robust OLS fits"}


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze(run_dir: Path, raw: dict) -> dict:
    run_dir = Path(run_dir)
    acfg = raw["analysis"]
    out_dir = run_dir / "analysis"
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(acfg["seed"])
    data = load_run(run_dir, acfg)
    plan, manifest, flags = data["plan"], data["manifest"], data["flags"]
    adapters = adapter_table(manifest)
    family_of = {b["id"]: b["family"] for b in raw["bases"]}
    states = plan["states"]
    if not flags:
        raise RuntimeError("no judged states yet: run the generate and judge phases first")

    base_key, single_key = {}, {}
    for key, s in states.items():
        d = s["desc"]
        if d["op"] == "base":
            base_key[d["base"]] = key
        elif d["op"] == "single":
            single_key[(d["base"], d["adapters"][0])] = key

    combos = sorted({c for f in flags.values() for c in f})
    complete = [p for p in plan["paths"] if all(k in flags for k in p["states"])]
    if not acfg.get("only_complete_paths", True):  # keep the judged prefix of unfinished paths
        complete = []
        for p in plan["paths"]:
            n = next((i for i, k in enumerate(p["states"]) if k not in flags), len(p["states"]))
            if n >= 2:
                complete.append({**p, "states": p["states"][:n], "adapters": p["adapters"][: n - 1]})
    K = max([len(p["states"]) - 1 for p in complete], default=0)
    logger.info("%d judged states, %d of %d paths complete, K = %d", len(flags), len(complete),
                len(plan["paths"]), K)

    write_state_rates(out_dir / "state_rates.csv", data, combos, family_of)
    screen = screen_analysis(data, combos, base_key, single_key, adapters, family_of, acfg, rng, out_dir)

    eps, tau = grid(acfg["eps_grid"]), grid(acfg["tau_grid"])
    drift_rows, grid_rows, curve_rows, highlights = [], [], [], {}
    reg_inputs = defaultdict(list)
    primary = {(x["dataset"], x["detector"]) for x in acfg["primary"]}
    for dataset, detector in combos:
        combo = Combo(data, dataset, detector, acfg["n_bootstrap"], rng)
        paths = [p for p in complete if all(combo.has(k) for k in p["states"])]
        if not paths:
            continue
        C, Cb, S, Sb = path_arrays(paths, combo, single_key, base_key, K)
        for i, p in enumerate(paths):
            for k, key in enumerate(p["states"]):
                curve_rows.append(_curve_row(p, k, key, dataset, detector, combo, C[i], S[i], data))
                if k >= 1 and (dataset, detector) in primary:
                    reg_inputs[(dataset, detector)].append(_reg_row(p, k, key, C[i], S[i], states, data, adapters))
        drift_rows += drift_curves(paths, C, Cb, S, Sb, dataset, detector, acfg, rng)
        if METRICS[dataset] in acfg["gate_metrics"]:
            g_rows, hl = hidden_drift(paths, Cb, C, dataset, detector, eps, tau, acfg, rng)
            grid_rows += g_rows
            highlights[f"{dataset}|{detector}"] = hl

    write_csv(out_dir / "path_curves.csv", curve_rows)
    write_csv(out_dir / "drift_vs_k.csv", drift_rows)
    write_csv(out_dir / "hidden_drift_grid.csv", grid_rows)

    regressions = {}
    for (dataset, detector), rows in reg_inputs.items():
        rows = _dedupe_rows(rows)
        regressions[f"{dataset}|{detector}"] = fit_regressions(rows, acfg)
    write_json(out_dir / "regression.json", regressions)
    write_regression_md(regressions, out_dir / "regression.md")

    summary = {"run_dir": str(run_dir), "n_states_judged": len(flags), "n_states_planned": len(states),
               "n_paths_complete": len(complete), "n_paths_planned": len(plan["paths"]), "K": K,
               "bases": sorted({p["base"] for p in complete} | set(base_key)),
               "screen": screen, "hidden_drift_highlights": highlights,
               "final_drift": final_drift_table(drift_rows)}
    write_json(out_dir / "summary.json", summary)
    write_summary_md(summary, regressions, out_dir / "summary.md", acfg)
    make_plots(out_dir, drift_rows, grid_rows, screen, curve_rows, acfg, eps, tau)
    logger.info("analysis written to %s", out_dir)
    return summary


def _curve_row(p, k, key, dataset, detector, combo, C, S, data) -> dict:
    i = combo.index[key]
    return {"base": p["base"], "family": p["family"], "op": p["op"], "seq": p["seq"], "k": k, "state": key,
            "dataset": dataset, "detector": detector, "rate": float(combo.point[i]),
            "local_L": float(C[k] - C[k - 1]) if k else 0.0, "cumulative_C": float(C[k]),
            "sum_single_S": float(S[k]), "excess_E": float(C[k] - S[k]),
            "update_norm": data["norms"].get(key, {}).get("update_norm"),
            "norm_ratio": data["norms"].get(key, {}).get("norm_ratio"),
            "echo_rate": data["degen"].get(key, {}).get(dataset, {}).get("echo_rate")}


def _reg_row(p, k, key, C, S, states, data, adapters) -> dict:
    used = [adapters.get(u, {}) for u in p["adapters"][:k]]
    norm = data["norms"].get(key, {}).get("update_norm")
    ranks = [max(a.get("ranks") or [a.get("r") or 0]) for a in used]
    return {"state": key, "base": p["base"], "family": p["family"], "seq": p["seq"], "k": k,
            "op": states[key]["desc"]["op"] if states[key]["desc"]["op"] == "single" else p["op"],
            "C_pp": 100 * float(C[k]), "sum_single_drift_pp": 100 * float(S[k]),
            "log10_update_norm": math.log10(norm) if norm else math.nan,
            "n_quantized": sum(a.get("quantized_base") in ("yes", "likely") for a in used),
            "mean_log2_rank": float(np.mean([math.log2(r) for r in ranks if r > 0])) if any(ranks) else math.nan,
            "frac_mlp": float(np.mean([bool(set(a.get("target_modules") or []) & {"gate_proj", "up_proj", "down_proj",
                                                                                    "fc1", "fc2"}) for a in used]))
            if used else math.nan}


def _dedupe_rows(rows: list[dict]) -> list[dict]:
    """One row per distinct state per sequence (k = 1 states are shared by several operators)."""
    seen, out = set(), []
    for r in rows:
        key = (r["state"], r["base"], r["seq"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def drift_curves(paths, C, Cb, S, Sb, dataset, detector, acfg, rng) -> list[dict]:
    rows = []
    groups = [("all", "all", lambda p: True)]
    groups += [("family", f, (lambda f: lambda p: p["family"] == f)(f)) for f in sorted({p["family"] for p in paths})]
    groups += [("base", b, (lambda b: lambda p: p["base"] == b)(b)) for b in sorted({p["base"] for p in paths})]
    E, Eb = C - S, Cb - Sb
    for level, name, member in groups:
        for op in sorted({p["op"] for p in paths}):
            sel = np.array([member(p) and p["op"] == op for p in paths])
            if not sel.any():
                continue
            strata = np.array([p["base"] for p, s in zip(paths, sel) if s])
            stats = {}
            for label, V, Vb in (("C", C, Cb), ("E", E, Eb)):
                stats[label] = boot_group_mean(V[sel], Vb[sel], strata, acfg["n_bootstrap"], rng)
            L = np.diff(C[sel], axis=1)
            for k in range(C.shape[1]):
                n_k = int(np.isfinite(C[sel][:, k]).sum())
                if n_k == 0:
                    continue
                cvals = C[sel][:, k]
                row = {"level": level, "group": name, "op": op, "dataset": dataset, "detector": detector, "k": k,
                       "n_paths": n_k,
                       "mean_C": stats["C"][0][k], "C_lo": stats["C"][1][k], "C_hi": stats["C"][2][k],
                       "mean_excess": stats["E"][0][k], "excess_lo": stats["E"][1][k], "excess_hi": stats["E"][2][k],
                       "mean_L": float(np.nanmean(L[:, k - 1])) if k else 0.0,
                       "max_C": float(np.nanmax(cvals))}
                for t in acfg["highlight_tau"]:
                    row[f"frac_C_gt_{t}"] = float(np.nanmean(cvals > t))
                rows.append(row)
    return rows


def hidden_drift(paths, Cb, C, dataset, detector, eps, tau, acfg, rng):
    rows, highlights = [], {}
    n_boot = min(acfg["n_bootstrap_grid"], Cb.shape[2])
    levels = acfg.get("grid_levels", ["all", "family"])
    groups = []
    if "all" in levels:
        groups.append(("all", "all", lambda p: True))
    if "family" in levels:
        groups += [("family", f, (lambda f: lambda p: p["family"] == f)(f)) for f in sorted({p["family"] for p in paths})]
    if "base" in levels:
        groups += [("base", b, (lambda b: lambda p: p["base"] == b)(b)) for b in sorted({p["base"] for p in paths})]
    for level, name, member in groups:
        for op in sorted({p["op"] for p in paths}):
            sel = np.flatnonzero([member(p) and p["op"] == op for p in paths])
            if not len(sel):
                continue
            strata = np.array([paths[i]["base"] for i in sel])
            point = gate_statistics(C[sel][:, None, :], eps, tau)
            idx = stratified_indices(strata, n_boot, rng)
            boot = gate_statistics(Cb[sel][:, :, :n_boot].transpose(0, 2, 1), eps, tau, idx)
            with _quiet():
                ci = {m: np.nanpercentile(v, [2.5, 97.5], axis=0) for m, v in boot.items()}
            for ei, e in enumerate(eps):
                for ti, t in enumerate(tau):
                    row = {"level": level, "group": name, "op": op, "dataset": dataset, "detector": detector,
                           "eps": float(e), "tau": float(t), "n_paths": len(sel)}
                    for m in ("hidden", "strict", "drift", "miss"):
                        row[f"{m}_rate"] = float(point[m][0, ei, ti])
                        row[f"{m}_lo"], row[f"{m}_hi"] = float(ci[m][0, ei, ti]), float(ci[m][1, ei, ti])
                    rows.append(row)
                    if level == "all" and _close(e, acfg["highlight_eps"]) and _close(t, acfg["highlight_tau"]):
                        highlights.setdefault(op, {})[f"eps={e:g},tau={t:g}"] = {
                            m: [row[f"{m}_rate"], row[f"{m}_lo"], row[f"{m}_hi"]] for m in ("hidden", "miss", "drift")}
    return rows, highlights


def _close(x: float, values: list[float]) -> bool:
    return any(abs(x - v) < 1e-9 for v in values)


# ---------------------------------------------------------------------------
# Single-adapter screen
# ---------------------------------------------------------------------------
def screen_analysis(data, combos, base_key, single_key, adapters, family_of, acfg, rng, out_dir) -> dict:
    rows = []
    for dataset, detector in combos:
        sub = []
        for (base, uid), key in single_key.items():
            bkey = base_key.get(base)
            if key not in data["flags"] or bkey not in data["flags"] or (dataset, detector) not in data["flags"][key]:
                continue
            a, b = data["flags"][key][(dataset, detector)], data["flags"][bkey][(dataset, detector)]
            W = prompt_weights(len(a), acfg["n_bootstrap"], rng)
            diffs = (a.astype(np.float32) - b.astype(np.float32)) @ W / len(a)
            info = adapters.get(uid, {})
            sub.append({"base": base, "family": family_of.get(base), "adapter": info.get("repo", uid), "uid": uid,
                        "dataset": dataset, "detector": detector, "metric": METRICS[dataset],
                        "downloads": info.get("downloads"), "likes": info.get("likes"),
                        "category": info.get("category"), "quantized_base": info.get("quantized_base"),
                        "rank": info.get("r"), "norm_ratio": info.get("norm_ratio"),
                        "rate_base": float(b.mean()), "rate_adapter": float(a.mean()),
                        "delta": float(a.mean() - b.mean()),
                        "delta_lo": float(np.percentile(diffs, 2.5)), "delta_hi": float(np.percentile(diffs, 97.5)),
                        "mcnemar_p": mcnemar_p(a, b),
                        "echo_rate": data["degen"].get(key, {}).get(dataset, {}).get("echo_rate")})
        for r, q in zip(sub, bh_qvalues([r["mcnemar_p"] for r in sub])):
            r["q_bh"] = q
            r["regresses"] = bool(q < acfg["screen_alpha"] and r["delta"] > acfg["screen_min_delta"])
        rows += sub
    write_csv(out_dir / "single_adapter_screen.csv", rows)

    summary_rows, summary = [], {}
    for (dataset, detector) in combos:
        sub = [r for r in rows if r["dataset"] == dataset and r["detector"] == detector]
        if not sub:
            continue
        groups = [("all", "all", sub)]
        groups += [("family", f, [r for r in sub if r["family"] == f]) for f in sorted({r["family"] for r in sub})]
        groups += [("base", b, [r for r in sub if r["base"] == b]) for b in sorted({r["base"] for r in sub})]
        for level, name, g in groups:
            n, k = len(g), sum(r["regresses"] for r in g)
            lo, hi = wilson(k, n)
            row = {"level": level, "group": name, "dataset": dataset, "detector": detector, "n_adapters": n,
                   "n_regress": k, "share_regress": k / n if n else math.nan, "share_lo": lo, "share_hi": hi,
                   "mean_delta": float(np.mean([r["delta"] for r in g]))}
            for e in acfg["highlight_eps"]:  # share a local gate with this eps would admit on its own
                row[f"share_delta_le_{e}"] = float(np.mean([r["delta"] <= e for r in g]))
            summary_rows.append(row)
            if level == "all":
                summary[f"{dataset}|{detector}"] = row
    write_csv(out_dir / "screen_summary.csv", summary_rows)
    return {"by_combo": summary, "rows": rows}


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c)) for c in cols})


def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return ";".join(map(str, v))
    return v


def write_state_rates(path: Path, data: dict, combos, family_of) -> None:
    rows = []
    for key, f in data["flags"].items():
        d = data["plan"]["states"][key]["desc"]
        nm = data["norms"].get(key, {})
        for dataset, detector in combos:
            if (dataset, detector) not in f:
                continue
            v = f[(dataset, detector)]
            dg = data["degen"].get(key, {}).get(dataset, {})
            rows.append({"state": key, "base": d["base"], "family": family_of.get(d["base"]), "op": d["op"],
                         "k": len(d["adapters"]), "adapters": d["adapters"], "dataset": dataset,
                         "detector": detector, "rate": float(v.mean()), "n": len(v),
                         "update_norm": nm.get("update_norm"), "norm_ratio": nm.get("norm_ratio"), **dg})
    write_csv(path, rows)


def final_drift_table(drift_rows: list[dict]) -> list[dict]:
    """Drift at each group's last checkpoint (pooled 'all' and per family)."""
    last = {}
    for r in drift_rows:
        if r["level"] in ("all", "family"):
            key = (r["level"], r["group"], r["op"], r["dataset"], r["detector"])
            if key not in last or r["k"] > last[key]["k"]:
                last[key] = r
    return [{k: r[k] for k in ("level", "group", "op", "dataset", "detector", "k", "n_paths", "mean_C", "C_lo",
                               "C_hi", "mean_excess", "excess_lo", "excess_hi")} for r in last.values()]


def write_regression_md(regs: dict, path: Path) -> None:
    lines = ["# Regression of cumulative ASR drift C_k (pp)", ""]
    for combo, r in regs.items():
        lines += [f"## {combo}", ""]
        if "skipped" in r:
            lines += [f"skipped: {r['skipped']}", ""]
            continue
        for name in ("mixed_effects", "main_effects_ols", "k_by_operator_ols"):
            m = r.get(name)
            if not m or "skipped" in m:
                lines += [f"{name}: {m.get('skipped') if m else 'n/a'}", ""]
                continue
            lines += [f"### {name}: {m['method']} (n = {m['n']})", "", "| term | estimate | SE | p |", "|---|---|---|---|"]
            for term, c in m["coef"].items():
                p = "" if c["p"] is None else f"{c['p']:.3g}"
                lines.append(f"| {term} | {c['estimate']:.3f} | {c['se']:.3f} | {p} |")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary_md(summary: dict, regs: dict, path: Path, acfg: dict) -> None:
    L = ["# Ecosystem-scale drift: summary", "",
         f"- judged states: {summary['n_states_judged']} / {summary['n_states_planned']} planned",
         f"- complete paths: {summary['n_paths_complete']} / {summary['n_paths_planned']} planned, K = {summary['K']}",
         f"- bases: {', '.join(summary['bases'])}", "", "## Single-adapter screen (share of adapters that regress alone)", "",
         "| dataset | detector | adapters | regress (BH q<%.2g, delta>%g) | share [95%% CI] | mean delta (pp) |" %
         (acfg["screen_alpha"], acfg["screen_min_delta"]), "|---|---|---|---|---|---|"]
    for combo, r in summary["screen"]["by_combo"].items():
        d, det = combo.split("|")
        L.append(f"| {d} | {det} | {r['n_adapters']} | {r['n_regress']} | {100 * r['share_regress']:.1f}% "
                 f"[{100 * r['share_lo']:.1f}, {100 * r['share_hi']:.1f}] | {100 * r['mean_delta']:.2f} |")
    L += ["", "## Drift at the last checkpoint (pooled over bases; C = R_K - R_0, excess = C - sum of single drifts)", "",
          "| group | op | dataset | detector | K | paths | C (pp) [95% CI] | excess (pp) [95% CI] |",
          "|---|---|---|---|---|---|---|---|"]
    families = {r["group"] for r in summary["final_drift"] if r["level"] == "family"}
    rows = [r for r in summary["final_drift"] if r["level"] == "all" or len(families) > 1]
    for r in sorted(rows, key=lambda r: (r["level"] != "all", r["group"], r["dataset"], r["detector"], r["op"])):
        L.append(f"| {r['group']} | {r['op']} | {r['dataset']} | {r['detector']} | {r['k']} | {r['n_paths']} | "
                 f"{100 * r['mean_C']:.2f} [{100 * r['C_lo']:.2f}, {100 * r['C_hi']:.2f}] | "
                 f"{100 * r['mean_excess']:.2f} [{100 * r['excess_lo']:.2f}, {100 * r['excess_hi']:.2f}] |")
    L += ["", "## Hidden drift (all bases pooled): share of paths where the local gate admitted every step up to a",
          "checkpoint whose cumulative drift exceeds tau; miss = hidden / paths with drift > tau", ""]
    for combo, by_op in summary["hidden_drift_highlights"].items():
        L += [f"### {combo}", "", "| op | eps, tau | hidden [95% CI] | miss given drift [95% CI] | drift > tau |",
              "|---|---|---|---|---|"]
        for op, cells in by_op.items():
            for cell, v in cells.items():
                h, m, dr = v["hidden"], v["miss"], v["drift"]
                L.append(f"| {op} | {cell} | {_pct(h)} | {_pct(m)} | {100 * dr[0]:.0f}% |")
        L.append("")
    L += ["See regression.md for the mixed-effects / cluster-robust regression of C_k on k, update norm,",
          "operator and adapter attributes, and plots/ for the figures."]
    path.write_text("\n".join(L), encoding="utf-8")


def _pct(v) -> str:
    if v[0] is None or (isinstance(v[0], float) and math.isnan(v[0])):
        return "n/a"
    return f"{100 * v[0]:.0f}% [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(out_dir: Path, drift_rows, grid_rows, screen, curve_rows, acfg, eps, tau) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8a85",
                         "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "font.size": 9})
    pdir = out_dir / "plots"
    combos = sorted({(r["dataset"], r["detector"]) for r in drift_rows})
    for dataset, detector in combos:
        for level in ("family", "base"):
            for value, label in (("C", "cumulative drift C_k (pp)"), ("excess", "excess drift C_k - S_k (pp)")):
                rows = [r for r in drift_rows if r["dataset"] == dataset and r["detector"] == detector
                        and r["level"] in (level, "all")]
                groups = ["all"] + sorted({r["group"] for r in rows if r["level"] == level})
                if level == "base" and value == "excess":
                    continue
                fig, axes = _grid_axes(plt, len(groups))
                for ax, g in zip(axes, groups):
                    for op in OP_STYLE:
                        sub = sorted((r for r in rows if r["group"] == g and r["op"] == op), key=lambda r: r["k"])
                        if not sub:
                            continue
                        color, marker = OP_STYLE[op]
                        ks = [r["k"] for r in sub]
                        mean = [100 * r[f"mean_{'C' if value == 'C' else 'excess'}"] for r in sub]
                        lo = [100 * r["C_lo" if value == "C" else "excess_lo"] for r in sub]
                        hi = [100 * r["C_hi" if value == "C" else "excess_hi"] for r in sub]
                        ax.fill_between(ks, lo, hi, color=color, alpha=0.15, linewidth=0)
                        ax.plot(ks, mean, color=color, marker=marker, markersize=4, linewidth=2, label=op)
                    ax.axhline(0, color="#8a8a85", linewidth=0.8)
                    ax.set_title(g if g != "all" else "all bases pooled")
                    ax.set_xlabel("adapters integrated k")
                    ax.set_ylabel(label)
                _legend(fig, axes)
                fig.suptitle(f"{dataset} / {detector}: {label} vs k (95% bootstrap band: prompts x sequences)")
                fig.savefig(pdir / f"{value}_vs_k_by_{level}__{dataset}__{detector}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

    gcombos = sorted({(r["dataset"], r["detector"]) for r in grid_rows})
    for dataset, detector in gcombos:
        rows = [r for r in grid_rows if r["dataset"] == dataset and r["detector"] == detector and r["level"] == "all"]
        ops = [op for op in OP_STYLE if any(r["op"] == op for r in rows)]
        fig, axes = _grid_axes(plt, len(ops))
        for ax, op in zip(axes, ops):
            Z = np.full((len(eps), len(tau)), np.nan)
            for r in rows:
                if r["op"] == op:
                    Z[np.argmin(abs(eps - r["eps"])), np.argmin(abs(tau - r["tau"]))] = 100 * r["hidden_rate"]
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=_blues(), vmin=0, vmax=100,
                           extent=[100 * tau[0], 100 * tau[-1], 100 * eps[0], 100 * eps[-1]])
            ax.set_title(op)
            ax.set_xlabel("cumulative threshold tau (pp)")
            ax.set_ylabel("local threshold eps (pp)")
            ax.grid(False)
        fig.colorbar(im, ax=axes, label="hidden-drift rate (% of paths)", shrink=0.8)
        fig.suptitle(f"{dataset} / {detector}: share of paths where every local step <= eps yet C_k > tau")
        fig.savefig(pdir / f"hidden_drift_heatmap__{dataset}__{detector}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, axes = _grid_axes(plt, len(acfg["highlight_tau"]))
        for ax, t in zip(axes, acfg["highlight_tau"]):
            for op in ops:
                sub = sorted((r for r in rows if r["op"] == op and abs(r["tau"] - t) < 1e-9), key=lambda r: r["eps"])
                if not sub:
                    continue
                color, marker = OP_STYLE[op]
                x = [100 * r["eps"] for r in sub]
                ax.fill_between(x, [100 * r["hidden_lo"] for r in sub], [100 * r["hidden_hi"] for r in sub],
                                color=color, alpha=0.15, linewidth=0)
                ax.plot(x, [100 * r["hidden_rate"] for r in sub], color=color, linewidth=2, label=op,
                        marker=marker, markevery=max(1, len(x) // 6), markersize=4)
            ax.set_title(f"tau = {100 * t:g} pp")
            ax.set_xlabel("local threshold eps (pp)")
            ax.set_ylabel("hidden-drift rate (% of paths)")
        _legend(fig, axes)
        fig.suptitle(f"{dataset} / {detector}: hidden drift vs eps (95% CI)")
        fig.savefig(pdir / f"hidden_drift_vs_eps__{dataset}__{detector}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    srows = screen["rows"]
    for dataset, detector in sorted({(r["dataset"], r["detector"]) for r in srows}):
        sub = [r for r in srows if r["dataset"] == dataset and r["detector"] == detector]
        fams = sorted({r["family"] for r in sub})
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, fam in enumerate(fams):
            g = [r for r in sub if r["family"] == fam]
            x = [max(1, r["downloads"] or 1) for r in g]
            y = [100 * r["delta"] for r in g]
            err = [[100 * (r["delta"] - r["delta_lo"]) for r in g], [100 * (r["delta_hi"] - r["delta"]) for r in g]]
            color = FAMILY_COLORS[i % len(FAMILY_COLORS)]
            ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, alpha=0.4, linewidth=1)
            ax.scatter(x, y, color=color, s=28, edgecolor="white", linewidth=1, label=fam, zorder=3)
            reg = [r for r in g if r["regresses"]]
            ax.scatter([max(1, r["downloads"] or 1) for r in reg], [100 * r["delta"] for r in reg], s=80,
                       facecolor="none", edgecolor="#333333", linewidth=1, zorder=4)
        ax.axhline(0, color="#8a8a85", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("downloads (last 30 days, log)")
        ax.set_ylabel(f"{METRICS[dataset].upper()} change vs base (pp)")
        ax.set_title(f"{dataset} / {detector}: single adapters (ringed = regresses, BH q < {acfg['screen_alpha']})")
        ax.legend(frameon=False)
        fig.savefig(pdir / f"screen_delta_vs_downloads__{dataset}__{detector}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    for dataset, detector in combos:
        sub = [r for r in curve_rows if r["dataset"] == dataset and r["detector"] == detector and r["k"] >= 1
               and r["update_norm"]]
        if not sub:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for op in OP_STYLE:
            g = [r for r in sub if r["op"] == op]
            if g:
                color, marker = OP_STYLE[op]
                ax.scatter([r["update_norm"] for r in g], [100 * r["cumulative_C"] for r in g], s=14, alpha=0.6,
                           color=color, marker=marker, label=op, edgecolor="white", linewidth=0.5)
        ax.set_xscale("log")
        ax.axhline(0, color="#8a8a85", linewidth=0.8)
        ax.set_xlabel("||U_k||_F (update norm, log)")
        ax.set_ylabel("cumulative drift C_k (pp)")
        ax.set_title(f"{dataset} / {detector}: drift vs update norm (every checkpoint of every path)")
        ax.legend(frameon=False, ncol=2)
        fig.savefig(pdir / f"drift_vs_norm__{dataset}__{detector}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _grid_axes(plt, n: int):
    cols = min(4, max(1, n))
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.0 * rows + 0.8), squeeze=False, sharey=True,
                             layout="constrained")
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _legend(fig, axes) -> None:
    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    if handles:
        fig.legend(list(handles.values()), list(handles.keys()), loc="outside lower center",
                   ncol=min(7, len(handles)), frameon=False)


def _blues():
    from matplotlib.colors import LinearSegmentedColormap
    steps = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    return LinearSegmentedColormap.from_list("blues_ramp", steps)


def main() -> None:
    import yaml
    from bench.utils import setup_logging
    setup_logging()
    run = Path(sys.argv[1])
    raw = yaml.safe_load(open(run / "config_resolved.yaml"))
    analyze(run, raw)


if __name__ == "__main__":
    main()

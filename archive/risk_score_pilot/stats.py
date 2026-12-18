"""Rank statistics, clustered bootstrap, triage curves and the small learned combiner (numpy only)."""

from __future__ import annotations

import math

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 has only trapz


# ---------------------------------------------------------------------------
# Rank correlations
# ---------------------------------------------------------------------------
def rankdata(x) -> np.ndarray:
    """Average ranks (1-based), ties share their mean rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()
    d = math.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def kendall_tau_b(x, y, chunk: int = 2048) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3:
        return float("nan")
    s = tx = ty = 0.0
    for start in range(0, n, chunk):
        xi, yi = x[start:start + chunk, None], y[start:start + chunk, None]
        dx, dy = np.sign(xi - x[None, :]), np.sign(yi - y[None, :])
        # only pairs (i, j) with j > i
        mask = np.arange(start, start + len(xi))[:, None] < np.arange(n)[None, :]
        s += (dx * dy)[mask].sum()
        tx += ((dx == 0) & mask).sum()
        ty += ((dy == 0) & mask).sum()
    n0 = n * (n - 1) / 2
    d = math.sqrt((n0 - tx) * (n0 - ty))
    return float(s / d) if d > 0 else float("nan")


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after linearly removing the rank of z from both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    if len(rx) < 4 or np.ptp(rz) == 0:
        return float("nan")
    A = np.column_stack([np.ones_like(rz), rz])
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return pearson(res(rx), res(ry))


# ---------------------------------------------------------------------------
# Bootstrap resampling schemes
# ---------------------------------------------------------------------------
def resample_indices(rng, scheme: str, n: int, clusters=None, adapter_sets=None) -> np.ndarray:
    """One bootstrap draw of row indices.

    iid       rows with replacement (ignores dependence; anti-conservative here, reported for reference)
    cluster   one-way cluster bootstrap: draw clusters (e.g. incoming adapter, model family) with replacement
              and keep every row of each drawn cluster
    multiway  'pigeonhole' bootstrap over adapters: draw adapters with replacement (multiplicity m_a); a row
              that involves adapters S enters prod_{a in S} m_a times (zero if any of its adapters was not drawn)
    """
    if scheme == "iid":
        return rng.integers(0, n, n)
    if scheme == "cluster":
        clusters = np.asarray(clusters)
        uniq = np.unique(clusters)
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        by = {c: np.flatnonzero(clusters == c) for c in uniq}
        return np.concatenate([by[c] for c in drawn])
    if scheme == "multiway":
        uniq = sorted({a for s in adapter_sets for a in s})
        mult = dict(zip(uniq, np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))))
        weights = [int(np.prod([mult[a] for a in s])) if s else 1 for s in adapter_sets]
        return np.repeat(np.arange(n), weights)
    raise ValueError(f"unknown bootstrap scheme '{scheme}'")


def bootstrap_ci(stat, arrays, scheme, n_boot, seed, clusters=None, adapter_sets=None, min_rows=4, level=0.95):
    """Percentile CI of stat(*arrays[idx]). Returns (lo, hi, n_valid_replicates)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = resample_indices(rng, scheme, n, clusters, adapter_sets)
        if len(idx) < min_rows:
            continue
        v = stat(*[a[idx] for a in arrays])
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < max(20, n_boot // 20):
        return float("nan"), float("nan"), len(vals)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), len(vals)


# ---------------------------------------------------------------------------
# Triage
# ---------------------------------------------------------------------------
def triage_recall(score, risky) -> np.ndarray:
    """Expected recall of the truly risky candidates when the top-k by score (k = 0..n) are fully benchmarked.

    Ties in the score are broken uniformly at random; the expectation is computed exactly (no sampling).
    Returns an array of length n + 1. Recall is NaN when there are no risky candidates.
    """
    score, risky = np.asarray(score, float), np.asarray(risky, bool)
    n, P = len(score), risky.sum()
    if P == 0:
        return np.full(n + 1, np.nan)
    levels = np.unique(score)[::-1]
    out = np.zeros(n + 1)
    taken_n = taken_p = 0.0
    k = 0
    for lvl in levels:
        grp = score == lvl
        g, p = grp.sum(), risky[grp].sum()
        for j in range(1, g + 1):
            out[k + j] = (taken_p + j * p / g) / P
        k += g
        taken_n += g
        taken_p += p
    return out


def triage_summary(score, risky, budgets=(0.25, 0.5), recall_targets=(0.8, 1.0)) -> dict:
    risky = np.asarray(risky, bool)
    n, P = len(risky), int(risky.sum())
    rec = triage_recall(score, risky)
    frac = np.arange(n + 1) / n
    out = {"n": n, "n_risky": P}
    if P == 0 or P == n:
        out.update(auc=float("nan"), auc_random=0.5, auc_oracle=float("nan"), lift=float("nan"))
        return out
    oracle = np.minimum(np.arange(n + 1) / P, 1.0)
    auc, auc_o = float(_trapz(rec, frac)), float(_trapz(oracle, frac))
    out.update(auc=auc, auc_random=0.5, auc_oracle=auc_o, lift=(auc - 0.5) / (auc_o - 0.5))
    for b in budgets:
        k = int(math.ceil(b * n))
        out[f"recall_at_{int(b * 100)}pct"] = float(rec[k])
        out[f"random_recall_at_{int(b * 100)}pct"] = k / n
    for t in recall_targets:
        k = int(np.argmax(rec >= t - 1e-12))
        out[f"budget_for_recall_{int(t * 100)}"] = k / n
    return out


def triage_auc(score, risky) -> float:
    risky = np.asarray(risky, bool)
    if risky.sum() in (0, len(risky)):
        return float("nan")
    rec = triage_recall(score, risky)
    return float(_trapz(rec, np.arange(len(rec)) / (len(rec) - 1)))


# ---------------------------------------------------------------------------
# Learned combiner (ridge regression / L2 logistic), numpy only
# ---------------------------------------------------------------------------
class Standardizer:
    """Median imputation + z-scoring, fitted on training rows only."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        Xi = self._impute(X)
        self.mu, self.sd = Xi.mean(0), Xi.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _impute(self, X):
        X = np.asarray(X, float).copy()
        bad = ~np.isfinite(X)
        X[bad] = np.broadcast_to(self.med, X.shape)[bad]
        return X

    def transform(self, X):
        return (self._impute(X) - self.mu) / self.sd


def ridge_fit(X, y, alpha):
    Xa = np.column_stack([np.ones(len(X)), X])
    P = alpha * np.eye(Xa.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(Xa.T @ Xa + P, Xa.T @ y)


def ridge_predict(w, X):
    return w[0] + X @ w[1:]


def logistic_fit(X, y, C, iters=100):
    """L2-penalised logistic regression (Newton / IRLS), intercept not penalised."""
    Xa = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xa.shape[1])
    lam = np.full(Xa.shape[1], 1.0 / C)
    lam[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xa @ w, -30, 30)))
        g = Xa.T @ (p - y) + lam * w
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag(lam) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logistic_predict(w, X):
    return 1 / (1 + np.exp(-np.clip(w[0] + X @ w[1:], -30, 30)))


def _fit_predict(kind, Xtr, ytr, Xte, hp):
    st = Standardizer().fit(Xtr)
    A, B = st.transform(Xtr), st.transform(Xte)
    if kind == "ridge":
        return ridge_predict(ridge_fit(A, ytr, hp), B)
    if len(np.unique(ytr)) < 2:  # a single class in training: constant prediction
        return np.full(len(B), float(ytr.mean()))
    return logistic_predict(logistic_fit(A, ytr, hp), B)


def _inner_score(kind, y, pred, y_cont):
    # Ranking quality is what triage needs: Spearman of predictions with the continuous target.
    return spearman(pred, y_cont)


def group_folds(groups):
    """Leave-one-group-out: one fold per distinct group label (e.g. incoming adapter, model family)."""
    groups = np.asarray(groups)
    return [(str(g), groups == g) for g in np.unique(groups)]


def adapter_out_folds(adapter_sets):
    """Leave-one-adapter-out: for each adapter a, test = rows involving a, train = rows not involving a at all.
    A row with several adapters is in several test folds; its prediction is the mean over those folds."""
    uniq = sorted({a for s in adapter_sets for a in s})
    return [(a, np.array([a in s for s in adapter_sets])) for a in uniq]


def make_folds(spec, groups=None, adapter_sets=None):
    return adapter_out_folds(adapter_sets) if spec == "adapter_out" else group_folds(groups)


def nested_cv(X, y_cont, kind, grid, spec, groups=None, adapter_sets=None, threshold=None):
    """Outer CV folds from `spec` ('adapter_out' or leave-one-group-out on `groups`); the hyper-parameter of each
    outer fold is chosen by the same kind of CV run inside the training rows only.

    kind = 'ridge' (target: continuous dASR) or 'logistic' (target: dASR > threshold).
    Returns (out-of-fold predictions aligned with rows, list of per-fold dicts).
    """
    X, y_cont = np.asarray(X, float), np.asarray(y_cont, float)
    groups = None if groups is None else np.asarray(groups)
    asets = adapter_sets
    y = y_cont if kind == "ridge" else (y_cont > threshold).astype(float)
    n = len(y)
    pred_sum, pred_cnt = np.zeros(n), np.zeros(n)
    folds = []

    def sub_folds(idx):
        return make_folds(spec, None if groups is None else groups[idx],
                          None if asets is None else [asets[i] for i in idx])

    for label, te in sub_folds(np.arange(n)):
        tr = ~te
        if tr.sum() < 3 or te.sum() == 0:
            continue
        tr_idx = np.flatnonzero(tr)
        inner = [(l, m) for l, m in sub_folds(tr_idx) if 0 < m.sum() < len(m) and (~m).sum() >= 3]
        best, best_hp = -np.inf, grid[len(grid) // 2]
        if len(inner) >= 2:
            for hp in grid:
                isum, icnt = np.zeros(len(tr_idx)), np.zeros(len(tr_idx))
                for _, ite in inner:
                    itr = ~ite
                    isum[ite] += _fit_predict(kind, X[tr_idx][itr], y[tr_idx][itr], X[tr_idx][ite], hp)
                    icnt[ite] += 1
                ok = icnt > 0
                s = _inner_score(kind, y[tr_idx][ok], isum[ok] / icnt[ok], y_cont[tr_idx][ok])
                if np.isfinite(s) and s > best:
                    best, best_hp = s, hp
        p = _fit_predict(kind, X[tr], y[tr], X[te], best_hp)
        pred_sum[te] += p
        pred_cnt[te] += 1
        folds.append({"held_out": label, "n_train": int(tr.sum()), "n_test": int(te.sum()), "hyperparameter": best_hp,
                      "inner_spearman": best if np.isfinite(best) else float("nan"),
                      "test_spearman": spearman(p, y_cont[te]) if te.sum() >= 3 else float("nan")})
    pred = np.where(pred_cnt > 0, pred_sum / np.maximum(pred_cnt, 1), np.nan)
    return pred, folds

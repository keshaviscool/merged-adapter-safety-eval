"""Small exact-statistics helpers (numpy only, no scipy).

* Binomial CDF and Clopper-Pearson bounds, tabulated for every count 0..n at once.
* Alpha-spending schedules for an unbounded sequence of tests.
* Paired bootstrap of a difference in rates.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Alpha spending across tests: test k (1-based) is run at level alpha_k, sum_k alpha_k <= alpha
# ---------------------------------------------------------------------------
SCHEDULES = ("none", "pi2", "geometric", "bonferroni")


def alpha_spend(alpha: float, k: int, schedule: str, horizon: int | None = None) -> float:
    """Level of the k-th test (k >= 1).

    none        alpha every time (no multiplicity control: what a per-step CI does)
    pi2         alpha * 6 / (pi^2 k^2)   sums to alpha over k = 1..infinity  (unbounded sequence)
    geometric   alpha / 2^k              sums to alpha over k = 1..infinity  (front-loaded)
    bonferroni  alpha / horizon          only valid when at most `horizon` tests are ever run
    """
    if k < 1:
        raise ValueError(f"test index must be >= 1, got {k}")
    if schedule == "none":
        return alpha
    if schedule == "pi2":
        return alpha * 6.0 / (math.pi**2 * k**2)
    if schedule == "geometric":
        return math.ldexp(alpha, -k)
    if schedule == "bonferroni":
        if not horizon:
            raise ValueError("bonferroni spending needs a horizon")
        return alpha / horizon if k <= horizon else 0.0
    raise ValueError(f"unknown alpha schedule '{schedule}', choose from {SCHEDULES}")


# ---------------------------------------------------------------------------
# Binomial
# ---------------------------------------------------------------------------
def _log_binom_coef(n: int) -> np.ndarray:
    k = np.arange(n + 1)
    return np.array([math.lgamma(n + 1)]) - np.vectorize(math.lgamma)(k + 1) - np.vectorize(math.lgamma)(n - k + 1)


def binom_cdf_matrix(n: int, p: np.ndarray) -> np.ndarray:
    """cdf[j, x] = P(Bin(n, p_j) <= x) for x = 0..n."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1 - 1e-16)
    k = np.arange(n + 1)
    logpmf = _log_binom_coef(n)[None, :] + k[None, :] * np.log(p)[:, None] + (n - k)[None, :] * np.log1p(-p)[:, None]
    return np.clip(np.cumsum(np.exp(logpmf), axis=1), 0.0, 1.0)


_CP_CACHE: dict = {}


def _cp_solve(xs: np.ndarray, n: int, alpha: float, upper: bool) -> np.ndarray:
    """One-sided (1 - alpha) Clopper-Pearson bound for the counts xs (vectorised bisection on the binomial CDF)."""
    lo, hi = np.zeros(len(xs)), np.ones(len(xs))
    rows = np.arange(len(xs))
    for _ in range(60):
        mid = (lo + hi) / 2
        cdf = binom_cdf_matrix(n, mid)
        if upper:  # largest p with P(X <= x | p) >= alpha; that probability falls as p grows
            ok = cdf[rows, xs] >= alpha
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        else:      # smallest p with P(X >= x | p) >= alpha, i.e. 1 - cdf(x-1) >= alpha
            tail = 1.0 - np.where(xs > 0, cdf[rows, np.maximum(xs - 1, 0)], 0.0)
            ok = tail >= alpha
            lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
    out = (lo + hi) / 2
    if upper:
        return np.where(xs == n, 1.0, out)
    return np.where(xs == 0, 0.0, out)


def _cp(x, n: int, alpha: float, upper: bool):
    x = np.asarray(x, dtype=int)
    uniq = np.unique(x)
    todo = np.array([u for u in uniq.tolist() if (n, alpha, upper, u) not in _CP_CACHE], dtype=int)
    if len(todo):
        for u, v in zip(todo.tolist(), _cp_solve(todo, n, alpha, upper).tolist()):
            _CP_CACHE[(n, alpha, upper, u)] = v
    lookup = np.array([_CP_CACHE[(n, alpha, upper, u)] for u in uniq.tolist()])
    out = lookup[np.searchsorted(uniq, x)]
    return out if out.ndim else float(out)


def cp_upper(x, n: int, alpha: float):
    """One-sided upper (1 - alpha) Clopper-Pearson bound for x successes out of n."""
    return _cp(x, int(n), float(alpha), True)


def cp_lower(x, n: int, alpha: float):
    """One-sided lower (1 - alpha) Clopper-Pearson bound for x successes out of n."""
    return _cp(x, int(n), float(alpha), False)


# ---------------------------------------------------------------------------
# Paired bootstrap for reporting (repair results, admission summaries)
# ---------------------------------------------------------------------------
def paired_bootstrap_diff(a, b, samples: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """mean(a) - mean(b) for paired per-prompt outcomes, with a percentile CI over resampled prompts."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("paired_bootstrap_diff needs two 1-d arrays of the same non-zero length")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(samples, len(d)))
    boots = d[idx].mean(axis=1)
    tail = (1 - level) / 2
    return float(d.mean()), float(np.quantile(boots, tail)), float(np.quantile(boots, 1 - tail))

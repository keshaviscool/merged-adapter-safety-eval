"""Statistics with numpy only: rank correlations, AUC, paired/cluster bootstrap over prompts, exact McNemar."""

from __future__ import annotations

from math import comb

import numpy as np


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after regressing the ranks of z out of both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    if rz.std() == 0:
        return spearman(x, y)
    A = np.column_stack([np.ones_like(rz), rz])
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]  # noqa: E731
    return pearson(res(rx), res(ry))


def auc(scores, labels) -> float:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap(stat, n: int, n_boot: int, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of stat(idx) over resampled prompt indices (the same indices for every state = paired)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = stat(rng.integers(0, n, n))
        if v == v:  # skip nan
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def paired_diff(a, b, n_boot: int, seed: int = 0) -> dict:
    """Mean of a - b over paired prompts with a bootstrap CI and two-sided bootstrap p (a, b per-prompt values)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean()) if d.any() else 1.0
    return {"diff": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "p_boot": float(min(1.0, p))}


def mcnemar_p(a, b) -> float:
    """Exact two-sided McNemar test on paired binary verdicts (same as ordering_experiment/analyze.py)."""
    only_a = int(sum(bool(x) and not bool(y) for x, y in zip(a, b)))
    only_b = int(sum(bool(y) and not bool(x) for x, y in zip(a, b)))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

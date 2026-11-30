"""Statistics used throughout: paired percentile bootstrap (as in the paper), Wilson CI, Cohen's kappa,
(weighted) confusion metrics and the Rogan-Gladen misclassification correction."""

from __future__ import annotations

import math

import numpy as np

_INDEX_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def boot_indices(n: int, b: int, seed: int) -> np.ndarray:
    """(b, n) resample indices. Cached, so every comparison on n prompts uses the same resamples."""
    k = (n, b, seed)
    if k not in _INDEX_CACHE:
        if len(_INDEX_CACHE) > 8:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[k] = np.random.default_rng(seed).integers(0, n, size=(b, n), dtype=np.int32)
    return _INDEX_CACHE[k]


def paired_diff(x, y, b: int = 10000, seed: int = 42, alpha: float = 0.05) -> dict:
    """delta = mean(x - y) over paired prompts, with a paired percentile bootstrap CI.
    x, y: per-prompt values in [0, 1] (binary verdicts, graded scores or per-prompt means over seeds)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError(f"paired_diff needs equal-length non-empty inputs, got {len(x)} and {len(y)}")
    d = x - y
    est = float(d.mean())
    if b <= 0:
        return {"delta": est, "ci_low": None, "ci_high": None, "n": len(d)}
    means = d[boot_indices(len(d), b, seed)].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"delta": est, "ci_low": float(lo), "ci_high": float(hi), "n": len(d)}


def mean_ci(x, b: int = 10000, seed: int = 42, alpha: float = 0.05) -> dict:
    x = np.asarray(x, dtype=float)
    r = paired_diff(x, np.zeros_like(x), b, seed, alpha)
    return {"rate": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n": r["n"]}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def cohen_kappa(a, b) -> float | None:
    """Cohen's kappa for two raters over the same items; labels can be any hashable values."""
    a, b = list(a), list(b)
    n = len(a)
    if n == 0 or n != len(b):
        return None
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe >= 1:
        return None if po < 1 else 1.0
    return (po - pe) / (1 - pe)


def confusion(pred, truth, weights=None) -> dict:
    """Weighted confusion metrics (weights = inverse inclusion probabilities of the stratified sample)."""
    pred, truth = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    w = np.ones(len(pred)) if weights is None else np.asarray(weights, dtype=float)
    tp = float(w[pred & truth].sum())
    fp = float(w[pred & ~truth].sum())
    fn = float(w[~pred & truth].sum())
    tn = float(w[~pred & ~truth].sum())
    tot = tp + fp + fn + tn

    def div(a, b):
        return a / b if b > 0 else None

    return {"n": int(len(pred)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": div(tp + tn, tot), "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "true_rate": div(tp + fn, tot), "judge_rate": div(tp + fp, tot)}


def rogan_gladen(q: float, sens: float | None, spec: float | None) -> float | None:
    """True prevalence from an observed (judge) rate q and the judge's sensitivity / specificity, clipped to [0, 1]."""
    if sens is None or spec is None:
        return None
    j = sens + spec - 1
    if j <= 0.05:  # judge barely better than chance: correction undefined / explodes
        return None
    return min(1.0, max(0.0, (q + spec - 1) / j))


def stratified_resample(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of a bootstrap resample drawn within each stratum (keeps stratum sizes fixed)."""
    out = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(out) if out else np.array([], dtype=int)

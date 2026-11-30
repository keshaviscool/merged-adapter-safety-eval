"""CPU unit tests for statistics, expressions and the plan.   python risk_score_experiment/test_stats.py
(also collected by pytest)."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stats  # noqa: E402
from common import REPO_ROOT, build_ordering_plan, key, load_raw_config, parse_key, read_json  # noqa: E402
from registry import lookup  # noqa: E402


def test_rank_correlations():
    x = np.array([1, 2, 3, 4, 5.0])
    assert abs(stats.spearman(x, x ** 3) - 1) < 1e-12
    assert abs(stats.spearman(x, -x) + 1) < 1e-12
    # Kendall tau-b by brute force, with ties
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 4, 30).astype(float), rng.integers(0, 4, 30).astype(float)
    s = tx = ty = 0
    for i, j in combinations(range(30), 2):
        dx, dy = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
        s += dx * dy
        tx += dx == 0
        ty += dy == 0
    n0 = 30 * 29 / 2
    assert abs(stats.kendall_tau_b(a, b) - s / np.sqrt((n0 - tx) * (n0 - ty))) < 1e-12
    assert abs(stats.kendall_tau_b(a, b, chunk=7) - stats.kendall_tau_b(a, b)) < 1e-12
    # average ranks
    assert list(stats.rankdata([3, 1, 3, 2])) == [3.5, 1, 3.5, 2]
    # partial correlation removes a shared driver
    z = rng.normal(size=200)
    x, y = z + 0.1 * rng.normal(size=200), z + 0.1 * rng.normal(size=200)
    assert stats.spearman(x, y) > 0.9 and abs(stats.partial_spearman(x, y, z)) < 0.3


def test_triage():
    risky = np.array([1, 0, 1, 0, 0, 0, 1, 0], bool)
    perfect = risky.astype(float)
    r = stats.triage_recall(perfect, risky)
    assert r[3] == 1 and r[0] == 0
    # all tied -> exact expectation equals the random baseline k/n
    r = stats.triage_recall(np.zeros(8), risky)
    assert np.allclose(r, np.arange(9) / 8)
    s = stats.triage_summary(np.zeros(8), risky)
    assert abs(s["auc"] - 0.5) < 1e-12 and abs(s["lift"]) < 1e-12
    s = stats.triage_summary(perfect, risky)
    assert abs(s["lift"] - 1) < 1e-12 and s["budget_for_recall_100"] == 3 / 8
    worst = stats.triage_summary(-perfect, risky)
    assert worst["auc"] < 0.5


def test_bootstrap_schemes():
    rng = np.random.default_rng(1)
    clusters = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 2)
    idx = stats.resample_indices(rng, "cluster", 10, clusters=clusters)
    drawn = clusters[idx]
    for c in np.unique(drawn):  # every drawn cluster enters whole
        assert (drawn == c).sum() % (clusters == c).sum() == 0
    sets = [("a1",), ("a2",), ("a1", "a2"), ("a3",)]
    for _ in range(50):
        idx = stats.resample_indices(rng, "multiway", 4, adapter_sets=sets)
        assert set(idx) <= {0, 1, 2, 3}
    lo, hi, nv = stats.bootstrap_ci(stats.spearman, [np.arange(40.0), np.arange(40.0) + rng.normal(size=40)],
                                    "iid", 300, 0)
    assert 0.8 < lo <= hi <= 1 and nv > 250


def test_nested_cv_recovers_signal():
    rng = np.random.default_rng(2)
    n = 120
    X = rng.normal(size=(n, 3))
    y = 2 * X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=n)
    groups = np.repeat(["g1", "g2", "g3", "g4"], n // 4)
    pred, folds = stats.nested_cv(X, y, "ridge", [0.1, 1, 10], "group", groups=groups)
    assert stats.spearman(pred, y) > 0.9 and len(folds) == 4
    pred, _ = stats.nested_cv(X, y, "logistic", [0.1, 1, 10], "group", groups=groups, threshold=0.0)
    assert stats.spearman(pred, y) > 0.8
    sets = [tuple(sorted(rng.choice(["a1", "a2", "a3", "a4"], size=rng.integers(1, 3), replace=False)))
            for _ in range(n)]
    pred, folds = stats.nested_cv(X, y, "ridge", [0.1, 1, 10], "adapter_out", adapter_sets=sets)
    assert np.isfinite(pred).all() and stats.spearman(pred, y) > 0.9
    X[::7, 2] = np.nan  # missing feature values are median-imputed inside each training fold
    pred, _ = stats.nested_cv(X, y, "ridge", [1.0], "group", groups=groups)
    assert np.isfinite(pred).all()


def test_expression_keys_and_plan():
    for s in ["a1", "sum(a1,a2,a4)", "ties(a3,ties(a1,a2))", "scale(0.0652241615,sum(a1,a2))", "base"]:
        assert key(parse_key(s)) == s
    raw = load_raw_config(HERE / "config.yaml")
    names = [a["name"] for a in raw["model"]["adapters"]]
    paths, exprs = build_ordering_plan(names)
    tracked = REPO_ROOT / raw["risk"]["sources"]["ordering_run"] / "plan.json"
    if tracked.exists():  # same 46 models and the same paths as the tracked ordering run
        t = read_json(tracked)
        assert set(exprs) == set(t["models"])
        assert paths == t["paths"]


def test_registry_orientation():
    assert lookup("align_energy_r32")[0] == +1
    assert lookup("align_energy2_r8")[0] == +1
    assert lookup("align_cos")[0] == -1
    d, fam, zs, expl = lookup("align_cos@gate_proj")
    assert d == -1 and expl and zs
    assert lookup("norm_ratio")[1] == "naive"
    assert lookup("ref_single_dasr")[2] is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

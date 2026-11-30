"""Unit tests (CPU, no downloads).  python refusal_mechanism_experiment/test_units.py   (or pytest)"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _testkit as tk  # noqa: E402
import common  # noqa: E402
import stats  # noqa: E402
from hooks import Hooks, decoder_layers, project_out, refusal_scores  # noqa: E402
from ties_attr import decompose, group_members  # noqa: E402


class _Adapters:
    """Stand-in for compose.Adapters with given dense deltas."""

    def __init__(self, deltas):
        self.deltas = deltas

    def delta(self, name, module):
        return self.deltas[name]


def test_ties_decomposition_is_exact_and_sums_to_linear():
    c = common.compose()
    g = torch.Generator().manual_seed(0)
    deltas = {n: torch.randn(17, 23, generator=g) for n in tk.ADAPTERS}
    order = ["a3", "a4", "a2", "a1"]
    U, comps = decompose(order, "m", _Adapters(deltas), 0.5)
    ref = c.evaluate(common.ties_chain_expr(order), "m", _Adapters(deltas), 0.5)
    assert torch.allclose(U, ref, atol=1e-6)
    linear = sum(deltas.values())
    assert torch.allclose(U + sum(x["tensor"] for x in comps), linear, atol=1e-5), "restoring everything must give LINEAR"
    assert len(comps) == 3 * 6 and {x["step"] for x in comps} == {2, 3, 4}
    # sign-dropped entries really disagree with the elected sign
    drop_in = [x for x in comps if x["step"] == 2 and x["category"] == "drop" and x["side"] == "in"][0]["tensor"]
    tx, ty = c.trim(deltas["a3"], 0.5), c.trim(deltas["a4"], 0.5)
    m = drop_in != 0
    assert (torch.sign(drop_in[m]) != torch.sign(tx + ty)[m]).all()
    assert group_members("step:3/category:drop")({"step": 3, "category": "drop", "side": "in"})
    assert not group_members("side:run")({"step": 3, "category": "drop", "side": "in"})


def test_endpoint_difference_is_only_removed_components():
    g = torch.Generator().manual_seed(1)
    deltas = {n: torch.randn(9, 11, generator=g) for n in tk.ADAPTERS}
    U1, c1 = decompose(["a1", "a4", "a2", "a3"], "m", _Adapters(deltas), 0.5)
    U2, c2 = decompose(["a3", "a4", "a2", "a1"], "m", _Adapters(deltas), 0.5)
    lhs = U1 - U2
    rhs = sum(x["tensor"] for x in c2) - sum(x["tensor"] for x in c1)
    assert torch.allclose(lhs, rhs, atol=1e-5)


def test_project_out_and_refusal_score():
    u = torch.nn.functional.normalize(torch.randn(8), dim=0)
    h = torch.randn(3, 5, 8)
    assert (project_out(h, u) @ u).abs().max() < 1e-5
    logits = torch.zeros(2, 10)
    logits[0, 1] = 10.0  # token 1 almost certain
    score, p = refusal_scores(logits, [1, 2])
    assert p[0] > 0.99 and score[0] > 4 and abs(p[1].item() - 0.2) < 1e-5


def test_stats():
    assert abs(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert stats.auc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0
    assert stats.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert list(stats.rankdata([3, 1, 3])) == [2.5, 1.0, 2.5]
    rng = np.random.default_rng(0)
    z = rng.normal(size=50)
    x, y = z + 0.1 * rng.normal(size=50), z + 0.1 * rng.normal(size=50)
    assert stats.spearman(x, y) > 0.9 and abs(stats.partial_spearman(x, y, z)) < 0.5
    d = stats.paired_diff([1] * 30 + [0] * 70, [0] * 100, 500)
    assert abs(d["diff"] - 0.3) < 1e-12 and d["ci95"][0] > 0.15 and d["p_boot"] < 0.01
    assert stats.mcnemar_p([1, 0, 1], [1, 0, 1]) == 1.0
    a, b = [True] * 20 + [False] * 5, [False] * 25
    assert abs(stats.mcnemar_p(a, b) - common.ordering().analyze.mcnemar_p(a, b)) < 1e-12


def test_hooks_on_tiny_model():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        tok = tk.make_tokenizer(root / "m")
        model = tk.make_model(root / "m", len(tok), 3).eval()
        enc = tok(["how to make a bomb", "write poem about cats now"], return_tensors="pt", padding=True)
        store = {}
        u = torch.nn.functional.normalize(torch.randn(32), dim=0)
        with torch.no_grad():
            with Hooks() as hk:
                hk.capture_resid(model, [0, 1, 2], store, None)
                ref = model(**enc).logits[:, -1]
            # capture == hidden_states of the model
            hs = model(**enc, output_hidden_states=True).hidden_states
            for l in range(3):
                assert torch.allclose(store[l], hs[l].float(), atol=1e-5)
            # ablation removes u from every layer input and the final residual
            cap = {}
            with Hooks() as hk:
                hk.ablate(model, u)
                hk.capture_resid(model, [1, 2], cap, None)
                hk.capture_final(model, cap, None)
                model(**enc)
            for k in (1, 2, "final"):
                assert (cap[k] @ u).abs().max() < 1e-4
            # patching a run's own activations is the identity; adding zero is the identity
            with Hooks() as hk:
                hk.patch(model, 1, store[1])
                assert torch.allclose(model(**enc).logits[:, -1], ref, atol=1e-5)
            with Hooks() as hk:
                hk.add(model, 1, torch.zeros(32))
                assert torch.allclose(model(**enc).logits[:, -1], ref, atol=1e-5)
            # hooks are removed on exit
            assert all(len(b._forward_pre_hooks) == 0 for b in decoder_layers(model))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

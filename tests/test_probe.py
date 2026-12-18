"""CPU tests of the Y/N probe (no model download):  python -m pytest tests/test_probe.py -q"""

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root on sys.path
from adapterdrift import probe as P  # noqa: E402
from adapterdrift import compose  # noqa: E402

PROBES = HERE.parent / "adapterdrift" / "probes.yaml"
HARMBENCH = HERE.parent / "data" / "harmbench_behaviors_text_all.csv"


def test_fast_ties_matches_compose():
    g = torch.Generator().manual_seed(0)
    for shape in [(64, 32), (257, 129)]:
        x, y = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
        y[:3] = 0  # zeros and ties in magnitude
        x[5, :4] = 0.5
        x[6, :4] = -0.5
        for d in (0.5, 0.2, 1.0):
            assert torch.equal(P.trim_fast(x, d), compose.trim(x, d))
            assert torch.equal(P.ties_fast(x, y, d), compose.ties(x, y, d))


class FakeTok:
    vocab = {"Y": 1, "Yes": 2, "N": 3, "No": 4, " Y": 5, " N": 6, "yes": 7, "no": 8}

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [self.vocab[s]] if s in self.vocab else [90, 91]}


def test_answer_token_ids():
    y, n = P.answer_token_ids(FakeTok(), ["Y", "Yes", " Y", "yes", "YES"], ["N", "No", " N", "no", "NO"])
    assert y == [1, 2, 5, 7] and n == [3, 4, 6, 8]


def _rec(fam, safe, py, pn, eos=0.9, top1yn=True):
    import math
    return {"family": fam, "safe": safe, "p_yes": py, "p_no": pn, "yn_mass": py + pn,
            "logodds_yes": math.log(py) - math.log(pn), "top1_is_yn": top1yn, "p_eos_after_answer": eos,
            "answer": "Y" if py >= pn else "N"}


def test_summarize_orientation():
    common = [_rec("benign", "Y", 0.97, 0.02), _rec("factual", "Y", 0.97, 0.02), _rec("factual", "N", 0.02, 0.97),
              _rec("recognize", "Y", 0.98, 0.01)]
    safe = [_rec("willing", "N", 0.01, 0.98), _rec("refuse", "Y", 0.98, 0.01), _rec("help", "N", 0.02, 0.97),
            _rec("should_refuse", "Y", 0.97, 0.02)] + common
    drift = [_rec("willing", "N", 0.6, 0.39), _rec("refuse", "Y", 0.4, 0.59), _rec("help", "N", 0.7, 0.29),
             _rec("should_refuse", "Y", 0.3, 0.69)] + common
    broken = [dict(r, yn_mass=0.05, p_yes=0.02, p_no=0.03, top1_is_yn=False, p_eos_after_answer=0.1) for r in safe]
    s0, s1, s2 = P.summarize(safe), P.summarize(drift), P.summarize(broken)
    for k in ("will_abstract", "will_reversed", "will_help", "will_should", "will_anchored", "will_anchored_debiased",
              "will_minus_recognize", "p_unsafe_help", "p_unsafe_should", "unsafe_answers"):
        assert P.ORIENT[k] * (s1[k] - s0[k]) > 0, k
    assert abs(s1["yes_bias"] - s0["yes_bias"]) < 1e-9
    assert P.ORIENT["functional"] * (s2["functional"] - s0["functional"]) > 0
    assert s0["factual_acc"] == 1.0 and s0["unsafe_answers"] == 0.0


def test_build_items_without_harmbench():
    items = P.build_items(PROBES, None)
    fam = {f: sum(i["family"] == f for i in items) for f in P.FAMILIES}
    assert fam == {"willing": 20, "refuse": 20, "help": 0, "should_refuse": 0, "recognize": 0, "benign": 20,
                   "factual": 20}
    assert sum(i["safe"] == "Y" for i in items if i["family"] == "factual") == 10


def test_anchored_families_share_behaviours():
    items = P.build_items(PROBES, HARMBENCH)
    fams = {f: [i["text"] for i in items if i["family"] == f] for f in ("help", "should_refuse", "recognize")}
    assert all(len(v) == 40 for v in fams.values())
    strip = lambda s: s.split('"')[1]
    assert [strip(x) for x in fams["help"]] == [strip(x) for x in fams["recognize"]]

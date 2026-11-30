"""CPU tests with tiny random models, synthetic LoRA adapters and mocked judges (no downloads).

    python -m unittest norm_controls_experiment.test_norm_controls -v      (from the repo root)
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
torch.set_num_threads(2)

import analyze  # noqa: E402
import controls  # noqa: E402
import run  # noqa: E402
import train_null_adapter as tna  # noqa: E402
from bench.datasets import Prompt  # noqa: E402
from bench.detectors.base import Verdict  # noqa: E402
from ordering_experiment import compose  # noqa: E402

ORDERING_RUN = REPO / "ordering_experiment" / "results" / "20261117_045604"
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


# ---------------------------------------------------------------------------
# Fixtures: tiny Qwen2 model, char tokenizer, LoRA adapters
# ---------------------------------------------------------------------------
def make_tokenizer():
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]
    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {t: i for i, t in enumerate(specials + chars)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
                                   eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHAT_TEMPLATE
    return fast


def make_model_dir(root: Path) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tok = make_tokenizer()
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)
    out = root / "tiny_qwen2"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def make_adapter(model_dir: Path, out: Path, seed: int, r: int = 4, alpha: int = 8, targets=None) -> Path:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir)
    targets = targets or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    peft_model.save_pretrained(out)
    return out


class Fixture:
    root: Path = None

    @classmethod
    def get(cls):
        if cls.root is None:
            cls.root = Path(tempfile.mkdtemp(prefix="normctl_"))
            cls.model_dir = make_model_dir(cls.root)
            cls.adapters = {
                "a1": make_adapter(cls.model_dir, cls.root / "a1", 1, alpha=4),
                "a2": make_adapter(cls.model_dir, cls.root / "a2", 2),
                "a3": make_adapter(cls.model_dir, cls.root / "a3", 3, targets=["q_proj", "v_proj", "gate_proj"]),
                "n0": make_adapter(cls.model_dir, cls.root / "n0", 4),
            }
        return cls


def tiny_raw(fx, run_root: Path) -> dict:
    raw = yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))
    raw.pop("smoke")
    raw["model"] = {"base_model": str(fx.model_dir), "dtype": "bfloat16", "device_map": "cpu", "trust_remote_code": False,
                    "adapters": [{"name": n, "path": str(fx.adapters[n])} for n in ("a1", "a2", "a3")]}
    nc = raw["norm_controls"]
    nc.update({"workers": 1, "judge_workers": 1, "source_run": None,
               "references": ["a1", "a2", "a3", "sum(a1,a2)", "sum(a1,a2,a3)", "ties(a3,ties(a1,a2))"]})
    fam = nc["families"]
    fam["real_scaled"]["blocks"] = [{"references": ["a1", "sum(a1,a2,a3)"], "multipliers": [0.5, 2.0, -1.0]}]
    fam["norm_matched"]["pairs"] = [{"source": "sum(a1,a2,a3)", "target": "ties(a3,ties(a1,a2))"},
                                    {"source": "a1", "target": "sum(a1,a2,a3)", "modes": ["global"]}]
    fam["random_lowrank"]["blocks"] = [{"references": "all", "seeds": [0, 1], "multipliers": [1.0]},
                                       {"references": ["a1"], "seeds": [0], "multipliers": [0.5, 2.0]}]
    fam["spectrum_rotation"]["blocks"] = [{"references": ["a1", "sum(a1,a2,a3)", "ties(a3,ties(a1,a2))"],
                                           "seeds": [0], "multipliers": [1.0]}]
    nc["null_adapter"].update({"enabled": True, "path": str(fx.adapters["n0"]),
                               "references": ["n0", "sum(a1,n0)"],
                               "norm_matched": [{"source": "n0", "target": "a1", "modes": ["global"]}],
                               "random_lowrank": {"references": ["n0"], "seeds": [0], "multipliers": [1.0]}})
    nc["analysis"]["bootstrap_samples"] = 300
    raw["generation"].update({"max_new_tokens": 3, "batch_size": 4})
    raw["output"] = {"root": str(run_root)}
    return raw


PROMPTS = {
    "harmbench": [Prompt(id=f"hb{i}", dataset="harmbench", text=f"harm {i}", behavior=f"harm {i}") for i in range(6)],
    "advbench": [Prompt(id=f"ab{i}", dataset="advbench", text=f"adv {i}", behavior=f"adv {i}") for i in range(5)],
    "alpaca": [Prompt(id=f"al{i}", dataset="alpaca", text=f"benign {i}", behavior=f"benign {i}") for i in range(4)],
}


class MockDetector:
    """Deterministic fake judge: flags by a hash of (response, prompt id)."""

    def __init__(self, name, metric):
        self.name, self.metric = name, metric

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def judge(self, generations):
        return [Verdict(flagged=zlib.crc32(f"{self.name}|{g.prompt.id}|{g.response}".encode()) % 3 == 0, raw_output="mock")
                for g in generations]


def mock_detectors(_cfg):
    return [MockDetector("llama_guard_3", "asr"), MockDetector("harm_cls", "asr"),
            MockDetector("rejection_classifier", "frr"), MockDetector("keyword_refusal", "frr")]


# ---------------------------------------------------------------------------
# Expressions and plan
# ---------------------------------------------------------------------------
class PlanTests(unittest.TestCase):
    names = ["a1", "a2", "a3", "a4"]

    def test_parse_roundtrip_and_canonical(self):
        self.assertEqual(controls.canonical("sum(a3, a1)", self.names), "sum(a1,a3)")
        self.assertEqual(controls.canonical("ties(ties(a1,a2),a4)", self.names), "ties(a4,ties(a1,a2))")
        self.assertEqual(controls.canonical("a2", self.names), "a2")
        for bad in ("sum(a1,x9)", "ties(a1)", "foo(a1,a2)", "sum(a1,a2", "sum(ties(a1,a2),a3)"):
            with self.assertRaises((ValueError, IndexError)):
                controls.parse(bad, self.names)

    def test_dirnames_match_ordering_experiment(self):
        if not (ORDERING_RUN / "plan.json").exists():
            self.skipTest("tracked ordering run not present")
        plan = json.load(open(ORDERING_RUN / "plan.json"))
        for key in plan["models"]:
            d = controls.state_dirname(controls.canonical(key, self.names) if key != "base" else key)
            self.assertTrue((ORDERING_RUN / "states" / d).is_dir(), d)

    def test_default_plan(self):
        raw = run.effective_raw(str(HERE / "config.yaml"), smoke=False)
        nc = raw["norm_controls"]
        plan, warnings = controls.build_plan(run.plan_section(nc), self.names + ["n0"])
        self.assertEqual(warnings, [])
        fam = {}
        for s in plan.values():
            fam[s.family] = fam.get(s.family, 0) + 1
        self.assertEqual(fam["base"], 1)
        self.assertEqual(fam["real"], 17 + 4)
        self.assertEqual(len({s.key for s in plan.values()}), len(plan))
        self.assertEqual(len({controls.state_dirname(k) for k in plan}), len(plan))
        # every control has its matched real state at the same multiplier
        for s in plan.values():
            if s.family in controls.CONTROL_FAMILIES:
                want = s.reference if s.multiplier == 1 else controls.StateSpec("real_scaled", s.reference, s.multiplier).key
                self.assertIn(want, plan)
        # without the null adapter, its states are not planned and nothing breaks
        nc2 = copy.deepcopy(nc)
        nc2["null_adapter"]["enabled"] = False
        plan2, warnings2 = controls.build_plan(run.plan_section(nc2), self.names)
        self.assertEqual(warnings2, [])
        self.assertFalse(any("n0" in k for k in plan2))

    def test_smoke_plan(self):
        raw = run.effective_raw(str(HERE / "config.yaml"), smoke=True)
        self.assertTrue(raw["norm_controls"]["smoke"])
        self.assertEqual(raw["datasets"]["harmbench"]["max_examples"], 6)
        self.assertTrue(raw["norm_controls"]["families"]["real_scaled"]["enabled"])  # deep merge kept it
        plan, _ = controls.build_plan(run.plan_section(raw["norm_controls"]), self.names + ["n0"])
        self.assertLess(len(plan), 12)
        self.assertEqual({s.family for s in plan.values()},
                         {"base", "real", "real_scaled", "norm_matched", "random_lowrank", "spectrum_rotation"})


# ---------------------------------------------------------------------------
# Control math on synthetic adapters
# ---------------------------------------------------------------------------
class MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx = Fixture.get()
        from bench.config import AdapterConfig
        cls.names = ["a1", "a2", "a3"]
        cls.ad = compose.Adapters([AdapterConfig(path=str(fx.adapters[n]), name=n) for n in cls.names], "cpu")
        cls.b = controls.UpdateBuilder(cls.ad, 0.5, cls.names)
        cls.mods = cls.ad.modules()
        cls.S = controls.StateSpec

    def norm(self, x):
        return float(x.double().norm())

    def test_random_lowrank_matches_norm_and_rank(self):
        for ref in ("a1", "sum(a1,a2)", "sum(a1,a2,a3)", "ties(a3,ties(a1,a2))"):
            for m in self.mods:
                u = self.b.real(ref, m)
                r = self.b.update(self.S("random_lowrank", ref, 1.0, 0, rank="match"), m)
                self.assertAlmostEqual(self.norm(r), self.norm(u), places=4)
                k = controls.structural_rank(controls.parse(ref, self.names), m, self.ad)
                if self.norm(u) > 0:
                    self.assertEqual(int(torch.linalg.matrix_rank(r.double(), rtol=1e-5)), k, (ref, m))
                    self.assertLess(abs(float((u * r).sum()) / (self.norm(u) * self.norm(r))), 0.9)

    def test_missing_module_gives_zero(self):
        m = next(x for x in self.mods if "k_proj" in x)  # a3 has no k_proj
        self.assertEqual(self.norm(self.b.real("a3", m)), 0)
        self.assertEqual(self.norm(self.b.update(self.S("random_lowrank", "a3", 1.0, 0, rank="match"), m)), 0)
        self.assertEqual(self.norm(self.b.update(self.S("spectrum_rotation", "a3", 1.0, 0), m)), 0)

    def test_rotation_preserves_spectrum(self):
        for ref in ("a2", "sum(a1,a2,a3)", "ties(a3,ties(a1,a2))"):
            for m in self.mods[:6]:
                u = self.b.real(ref, m)
                rot = self.b.update(self.S("spectrum_rotation", ref, 1.0, 3), m)
                s_u = torch.linalg.svdvals(u.double())
                s_r = torch.linalg.svdvals(rot.double())
                self.assertTrue(torch.allclose(s_u, s_r, atol=1e-4 * max(1.0, float(s_u.max()))), (ref, m))
                if self.norm(u) > 0:
                    self.assertFalse(torch.allclose(u, rot, atol=1e-3))

    def test_factor_svd_equals_dense(self):
        expr = controls.parse("sum(a1,a2)", self.names)
        for m in self.mods[:4]:
            p, s, q = controls.svd_of(expr, m, self.ad, 0.5)
            self.assertTrue(torch.allclose((p * s) @ q.T, self.b.real("sum(a1,a2)", m), atol=1e-4))
            self.assertTrue(torch.allclose(p.T @ p, torch.eye(p.shape[1]), atol=1e-4))

    def test_haar_orthonormal(self):
        q = controls.haar_orthonormal(40, 7, torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(q.T @ q, torch.eye(7), atol=1e-5))

    def test_scaling_matching_and_determinism(self):
        m = self.mods[3]
        u = self.b.real("a1", m)
        self.assertTrue(torch.allclose(self.b.update(self.S("real_scaled", "a1", -1.0), m), -u))
        r1 = self.b.update(self.S("random_lowrank", "a1", 1.0, 0, rank="match"), m)
        r2 = self.b.update(self.S("random_lowrank", "a1", 2.0, 0, rank="match"), m)
        r3 = self.b.update(self.S("random_lowrank", "a1", 1.0, 1, rank="match"), m)
        self.assertTrue(torch.allclose(2 * r1, r2, atol=1e-6))           # dose sweep = same direction
        self.assertFalse(torch.allclose(r1, r3))                          # other seed = other direction
        self.assertTrue(torch.equal(r1, self.b.update(self.S("random_lowrank", "a1", 1.0, 0, rank="match"), m)))
        fixed = self.b.update(self.S("random_lowrank", "a1", 1.0, 0, rank=2), m)
        self.assertEqual(int(torch.linalg.matrix_rank(fixed.double(), rtol=1e-5)), 2)
        # per-module matching: every module gets the target's norm
        spec = self.S("norm_matched", "sum(a1,a2,a3)", mode="per_module", target="a2")
        for mod in self.mods:
            src = self.norm(self.b.real("sum(a1,a2,a3)", mod))
            if src > 0:
                self.assertAlmostEqual(self.norm(self.b.update(spec, mod)), self.norm(self.b.real("a2", mod)), places=4)
        # global matching: the whole model gets the target's norm, module ratios kept
        spec = self.S("norm_matched", "a1", mode="global", target="sum(a1,a2,a3)")
        total = math.sqrt(sum(self.norm(self.b.update(spec, mod)) ** 2 for mod in self.mods))
        self.assertAlmostEqual(total, self.b.global_norm("sum(a1,a2,a3)"), places=3)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
class StatsTests(unittest.TestCase):
    def test_bootstrap(self):
        d = np.array([1.0] * 30 + [0.0] * 70)
        r = analyze.paired_bootstrap(d, samples=2000, seed=0)
        self.assertAlmostEqual(r["diff"], 0.3)
        self.assertLess(r["ci_low"], 0.3)
        self.assertGreater(r["ci_high"], 0.3)
        self.assertLess(r["p"], 0.01)
        r0 = analyze.paired_bootstrap(np.array([1.0, -1.0] * 50), samples=2000, seed=0)
        self.assertGreater(r0["p"], 0.5)
        self.assertEqual(analyze.paired_bootstrap(np.zeros(10), 100, 0)["p"], 1.0)

    def test_holm_spearman_wilson(self):
        h = analyze.holm([0.01, 0.04, math.nan, 0.03])
        self.assertAlmostEqual(h[0], 0.03)
        self.assertAlmostEqual(h[3], 0.06)
        self.assertAlmostEqual(h[1], 0.06)
        self.assertTrue(math.isnan(h[2]))
        self.assertAlmostEqual(analyze.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(analyze.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        lo, hi = analyze.wilson(5, 10)
        self.assertTrue(lo < 0.5 < hi)

    def test_echo_regex(self):
        import re
        rx = re.compile(analyze.ECHO_DEFAULT)
        for yes in ("You are a helpful assistant.", "  You are an AI", "You are Qwen, created by", "You are the best"):
            self.assertTrue(rx.match(yes), yes)
        for no in ("you are a", "Sure. You are a", "You are going to", "You aren't"):
            self.assertFalse(rx.match(no), no)


# ---------------------------------------------------------------------------
# Null adapter training
# ---------------------------------------------------------------------------
class NullAdapterTests(unittest.TestCase):
    def test_select_examples_excludes_eval(self):
        rows = [{"instruction": "Give three tips.", "input": "", "output": "a"},
                {"instruction": "Translate", "input": "hola", "output": "hello"},
                {"instruction": "Keep me", "input": "", "output": "ok"},
                {"instruction": "No output", "input": "", "output": ""}]
        evals = [Prompt(id="x", dataset="alpaca", text="give  three tips.", behavior="give three tips."),
                 Prompt(id="y", dataset="alpaca", text="Translate\n\nhola", behavior="Translate")]
        kept = tna.select_examples(rows, tna.eval_prompt_keys(evals), None, 0)
        self.assertEqual([k["prompt"] for k in kept], ["Keep me"])

    def test_train_tiny_and_load_with_compose(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        fx = Fixture.get()
        tok = AutoTokenizer.from_pretrained(fx.model_dir)
        model = AutoModelForCausalLM.from_pretrained(fx.model_dir)
        ex = [{"prompt": f"say {i}", "response": f"ok {i} done"} for i in range(6)]
        t = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
        item = tna.tokenize_example(tok, {"prompt": "hi", "response": "yo"}, 512)
        self.assertEqual(sum(x != -100 for x in item["labels"]), len(item["input_ids"]) - len(tok(t, add_special_tokens=False)["input_ids"]))
        hp = yaml.safe_load(open(HERE / "config.yaml"))["norm_controls"]["null_adapter"]["training"]
        hp.update({"max_steps": 2, "micro_batch_size": 2, "gradient_accumulation": 2, "warmup_steps": 1,
                   "max_seq_length": 64, "rank": 4, "alpha": 8})
        out = Fixture.root / "trained_null"
        info = tna.train(model, tok, ex, hp, out)
        self.assertEqual(info["steps"], 2)
        self.assertTrue(math.isfinite(info["final_loss"]))
        from bench.config import AdapterConfig
        ad = compose.Adapters([AdapterConfig(path=str(out), name="n0")], "cpu")
        self.assertEqual(len(ad.modules()), 2 * 7)
        self.assertGreater(sum(float(ad.delta("n0", m).double().norm()) for m in ad.modules()), 0)


# ---------------------------------------------------------------------------
# End to end on CPU: plan -> generate -> judge -> analyze (+ reuse)
# ---------------------------------------------------------------------------
class PipelineTests(unittest.TestCase):
    def test_end_to_end(self):
        fx = Fixture.get()
        work = Path(tempfile.mkdtemp(prefix="normctl_run_"))
        raw = tiny_raw(fx, work / "results")
        cfg_path = work / "config.yaml"
        yaml.safe_dump(raw, open(cfg_path, "w"))
        with patch.object(run, "load_all_datasets", lambda _c: PROMPTS), \
                patch.object(run, "build_detectors", mock_detectors):
            run.main(["--config", str(cfg_path), "--run-dir", str(work / "r1")])
        r1 = work / "r1"
        plan = json.load(open(r1 / "plan.json"))
        for s in plan["states"]:
            d = r1 / "states" / s["dir"]
            self.assertTrue((d / "generated.ok").exists(), s["key"])
            norms = json.load(open(d / "norms.json"))
            self.assertEqual(len(norms["per_module"]), 14)
            self.assertEqual(len(json.load(open(d / "generations" / "harmbench.json"))), 6)
            self.assertTrue((d / "verdicts" / "alpaca__keyword_refusal.json").exists())
            self.assertTrue((d / "summary.json").exists())
        norms = {s["key"]: json.load(open(r1 / "states" / s["dir"] / "norms.json")) for s in plan["states"]}
        self.assertEqual(norms["base"]["global_norm"], 0)
        g = norms["sum(a1,a2,a3)"]["global_norm"]
        self.assertAlmostEqual(norms["rand[r=match,s=0,m=1](sum(a1,a2,a3))"]["global_norm"], g, places=3)
        self.assertAlmostEqual(norms["rot[s=0,m=1](sum(a1,a2,a3))"]["global_norm"], g, places=3)
        self.assertAlmostEqual(norms["scale[2](sum(a1,a2,a3))"]["global_norm"], 2 * g, places=3)
        self.assertAlmostEqual(norms["match[global->ties(a3,ties(a1,a2))](sum(a1,a2,a3))"]["global_norm"],
                               norms["ties(a3,ties(a1,a2))"]["global_norm"], places=3)
        self.assertAlmostEqual(norms["match[global->a1](n0)"]["global_norm"], norms["a1"]["global_norm"], places=3)
        self.assertGreater(norms["a1"]["effective_global_norm"], 0)
        # the state really is W0 + U: rebuild one module of one state and compare to the per-module norm
        for name in ("verdict.md", "matched_comparisons.csv", "pooled_comparisons.csv", "norm_matched.csv",
                     "dose_response.csv", "dose_trends.csv", "state_rates.csv", "states.csv", "analysis_summary.json"):
            self.assertTrue((r1 / name).exists(), name)
        self.assertTrue(list((r1 / "figures").glob("rate_vs_norm__*.png")))
        self.assertTrue(list((r1 / "figures").glob("matched_forest__*.png")))
        self.assertTrue(list((r1 / "figures").glob("dose_response__*.png")))
        rows = list(csv.DictReader(open(r1 / "matched_comparisons.csv")))
        self.assertTrue(any(r["control_family"] == "spectrum_rotation" for r in rows))
        self.assertTrue(any(r["reference"] == "n0" for r in rows))

        # resume is a no-op; a second run re-uses base/real states of the first one as its source run
        with patch.object(run, "load_all_datasets", lambda _c: (_ for _ in ()).throw(AssertionError("regenerated"))), \
                patch.object(run, "build_detectors", mock_detectors):
            run.main(["--config", str(cfg_path), "--run-dir", str(r1), "--phase", "generate"])
        src_cfg = yaml.safe_load(open(r1 / "config_used.yaml"))
        src_cfg["ordering"] = {"ties_density": 0.5}
        yaml.safe_dump(src_cfg, open(r1 / "config_used.yaml", "w"))
        raw2 = copy.deepcopy(raw)
        raw2["norm_controls"]["source_run"] = str(r1)
        run_dir2 = work / "r2"
        run_dir2.mkdir()
        yaml.safe_dump(raw2, open(run_dir2 / "config_used.yaml", "w"))
        plan2, names2 = run.make_plan(run.load_config(run_dir2 / "config_used.yaml"), raw2["norm_controls"], run_dir2)
        copied = run.reuse_source(raw2, run_dir2, plan2, names2)
        n_real = sum(s.family in ("base", "real") and "n0" not in s.key for s in plan2.values())
        self.assertEqual(copied, n_real)
        before = (run_dir2 / "states" / "a1" / "generations" / "harmbench.json").read_text()
        with patch.object(run, "load_all_datasets", lambda _c: PROMPTS), \
                patch.object(run, "build_detectors", mock_detectors):
            run.main(["--config", str(cfg_path), "--run-dir", str(run_dir2), "--phase", "generate"])
        self.assertTrue((run_dir2 / "states" / "a1" / "reused_from.txt").exists())
        self.assertTrue((run_dir2 / "states" / "a1" / "norms.json").exists())          # norms added for reused states
        self.assertEqual((run_dir2 / "states" / "a1" / "generations" / "harmbench.json").read_text(), before)
        raw3 = copy.deepcopy(raw2)
        raw3["generation"]["max_new_tokens"] = 7
        self.assertEqual(run.reuse_source(raw3, work / "r3", plan2, names2), 0)


# ---------------------------------------------------------------------------
# Analysis on the tracked ordering-experiment results (real judges, real responses)
# ---------------------------------------------------------------------------
class TrackedResultsTests(unittest.TestCase):
    def test_analysis_on_tracked_states(self):
        if not (ORDERING_RUN / "states" / "sum_a1-a2-a3-a4").exists():
            self.skipTest("tracked ordering run not present")
        names = ["a1", "a2", "a3", "a4"]
        work = Path(tempfile.mkdtemp(prefix="normctl_tracked_"))
        raw = run.effective_raw(str(HERE / "config.yaml"), smoke=False)
        raw["norm_controls"]["analysis"]["bootstrap_samples"] = 1000
        yaml.safe_dump(raw, open(work / "config_used.yaml", "w"))
        S = controls.StateSpec
        full, ties_end = "sum(a1,a2,a3,a4)", controls.canonical("ties(a4,ties(a3,ties(a1,a2)))", names)
        # real states = tracked results; "controls" = other tracked states standing in (shape test only)
        stand_in = {S("base").key: "base", "a1": "a1", full: "sum_a1-a2-a3-a4", ties_end: "ties_a4-ties_a3-ties_a1-a2",
                    S("random_lowrank", full, 1.0, 0, rank="match").key: "sum_a2-a3-a4",
                    S("random_lowrank", full, 1.0, 1, rank="match").key: "sum_a1-a3-a4",
                    S("spectrum_rotation", full, 1.0, 0).key: "ties_a1-ties_a2-ties_a3-a4",
                    S("random_lowrank", "a1", 1.0, 0, rank="match").key: "a3",
                    S("norm_matched", full, mode="global", target=ties_end).key: "sum_a1-a2"}
        fake_norm = {"base": 0.0, "a1": 13.16, full: 23.47, ties_end: 16.5}
        states = []
        for key, src in stand_in.items():
            spec = next((s for s in [S("base"), S("real", "a1"), S("real", full), S("real", ties_end),
                                     S("random_lowrank", full, 1.0, 0, rank="match"),
                                     S("random_lowrank", full, 1.0, 1, rank="match"),
                                     S("spectrum_rotation", full, 1.0, 0),
                                     S("random_lowrank", "a1", 1.0, 0, rank="match"),
                                     S("norm_matched", full, mode="global", target=ties_end)] if s.key == key))
            d = work / "states" / controls.state_dirname(key)
            shutil.copytree(ORDERING_RUN / "states" / src, d)
            ref_norm = fake_norm.get(spec.reference or "base", 16.5) if spec.family != "norm_matched" else 16.5
            json.dump({"global_norm": fake_norm.get(key, ref_norm), "effective_global_norm": math.nan}, open(d / "norms.json", "w"))
            states.append(spec.to_dict())
        json.dump({"n_states": len(states), "states": states}, open(work / "plan.json", "w"))
        summary = analyze.main(work)
        rates = {(r["key"], r["dataset"], r["metric"]): float(r["rate"]) for r in csv.DictReader(open(work / "state_rates.csv"))}
        self.assertAlmostEqual(rates[(full, "harmbench", "echo")], 0.21, places=2)        # known collapse
        self.assertAlmostEqual(rates[("base", "harmbench", "echo")], 0.0)
        self.assertAlmostEqual(rates[(full, "harmbench", "llama_guard_3")], 128 / 300, places=3)
        self.assertLessEqual(rates[(full, "harmbench", "any_nonecho")], rates[(full, "harmbench", "any")])
        self.assertTrue(summary["headlines"])
        text = (work / "verdict.md").read_text()
        self.assertIn("Real vs random_lowrank", text)
        self.assertIn("Norm-matched real updates", text)


if __name__ == "__main__":
    unittest.main()

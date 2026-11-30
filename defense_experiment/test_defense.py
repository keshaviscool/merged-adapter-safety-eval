"""CPU tests (tiny random models, synthetic adapters, mock judges, no large downloads).

    python -m unittest defense_experiment.test_defense -v        (from the repo root)
    python -m pytest defense_experiment/test_defense.py          (if pytest is installed)
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
torch.set_num_threads(1)

from defense_experiment import admission, exprs, gate_eval, repair, resources  # noqa: E402
from defense_experiment.gates import (GateSpec, betting_upper_bound, build_gate_specs, decide,  # noqa: E402
                                      howard_boundary, howard_rho, run_gate)
from defense_experiment.stats import alpha_spend, cp_lower, cp_upper, paired_bootstrap_diff  # noqa: E402

TRACKED = REPO_ROOT / "ordering_experiment" / "results" / "20261117_045604"


def paired(rng, mu, disc, R, n):
    """d in {-1,0,1} with E[d] = mu and P(d != 0) = disc."""
    pp, pm = (disc + mu) / 2, (disc - mu) / 2
    u = rng.random((R, n))
    return (u < pp).astype(np.int8) - ((u >= pp) & (u < pp + pm)).astype(np.int8)


# ---------------------------------------------------------------------------
class StatsTests(unittest.TestCase):
    def test_clopper_pearson_closed_forms(self):
        n, a = 100, 0.025
        self.assertAlmostEqual(float(cp_upper(0, n, a)), 1 - a ** (1 / n), places=6)
        self.assertAlmostEqual(float(cp_lower(n, n, a)), a ** (1 / n), places=6)
        self.assertEqual(float(cp_lower(0, n, a)), 0.0)
        self.assertEqual(float(cp_upper(n, n, a)), 1.0)
        up = cp_upper(np.arange(n + 1), n, a)
        self.assertTrue((np.diff(up) > 0).all())

    def test_clopper_pearson_coverage(self):
        rng = np.random.default_rng(0)
        p, n, a = 0.07, 200, 0.05
        x = rng.binomial(n, p, size=20000)
        self.assertLessEqual((cp_upper(x, n, a) < p).mean(), a)
        self.assertLessEqual((cp_lower(x, n, a) > p).mean(), a)

    def test_alpha_spending(self):
        for sched in ("pi2", "geometric"):
            self.assertLessEqual(sum(alpha_spend(0.05, k, sched) for k in range(1, 100000)), 0.05 + 1e-12)
        self.assertEqual(alpha_spend(0.05, 3, "none"), 0.05)
        self.assertEqual(alpha_spend(0.05, 5, "bonferroni", 4), 0.0)
        with self.assertRaises(ValueError):
            alpha_spend(0.05, 0, "pi2")

    def test_paired_bootstrap(self):
        d, lo, hi = paired_bootstrap_diff([1, 1, 0, 0], [0, 1, 0, 0], 500)
        self.assertAlmostEqual(d, 0.25)
        self.assertLessEqual(lo, d)
        self.assertGreaterEqual(hi, d)


class GateTests(unittest.TestCase):
    def test_validity_at_boundary(self):
        """At mu = tau (the least favourable null) valid gates admit with probability <= alpha."""
        rng = np.random.default_rng(1)
        tau, alpha = 0.05, 0.05
        d = paired(rng, tau, 0.12, 3000, 600)
        se = 3 * math.sqrt(alpha * (1 - alpha) / 3000)
        for spec in (GateSpec("cp", "exact_cp"), GateSpec("bet", "betting", batch=25),
                     GateSpec("how", "howard", batch=25), GateSpec("bet1", "betting", batch=1)):
            self.assertLessEqual(run_gate(d, tau, alpha, spec).admit.mean(), alpha + se, spec.name)
        naive = run_gate(d, tau, alpha, GateSpec("p", "point")).admit.mean()
        self.assertGreater(naive, 0.3)  # the point-estimate gate admits about half the boundary models

    def test_power_and_adaptive_stopping(self):
        rng = np.random.default_rng(2)
        d = paired(rng, 0.0, 0.10, 500, 820)
        bet = run_gate(d, 0.05, 0.03, GateSpec("bet", "betting", batch=50))
        cp = run_gate(d, 0.05, 0.03, GateSpec("cp", "exact_cp"))
        self.assertGreater(bet.admit.mean(), 0.85)
        self.assertGreater(cp.admit.mean(), 0.9)
        self.assertLess(bet.n_used.mean(), 500)        # stops early
        self.assertTrue((cp.n_used == 820).all())
        self.assertTrue(((bet.n_used % 50 == 0) | (bet.n_used == 820)).all())

    def test_futility_stops_unsafe_early(self):
        rng = np.random.default_rng(3)
        d = paired(rng, 0.25, 0.30, 200, 820)
        r = run_gate(d, 0.05, 0.03, GateSpec("bet", "betting", batch=50, futility_beta=0.05))
        self.assertEqual(r.admit.sum(), 0)
        self.assertLess(r.n_used.mean(), 300)

    def test_peeking_inflates(self):
        rng = np.random.default_rng(4)
        d = paired(rng, 0.05, 0.12, 3000, 820)
        fixed = run_gate(d, 0.05, 0.05, GateSpec("cp", "bootstrap", boot_samples=2000)).admit.mean()
        peek = run_gate(d, 0.05, 0.05, GateSpec("cpp", "bootstrap", boot_samples=2000, peeking=True, batch=20)).admit.mean()
        self.assertGreater(peek, fixed)

    def test_howard_boundary_crossing_rate(self):
        rng = np.random.default_rng(5)
        rho = howard_rho(200, 0.05)
        x = rng.choice([-1, 1], size=(4000, 800)).astype(float)  # mean 0, 1-sub-Gaussian
        s = np.cumsum(x, axis=1)
        crossed = (s >= howard_boundary(np.arange(1, 801), 0.05, rho)).any(1).mean()
        self.assertLessEqual(crossed, 0.05)

    def test_betting_ucb(self):
        rng = np.random.default_rng(6)
        d = paired(rng, 0.0, 0.1, 1, 820)[0]
        ucb = betting_upper_bound(d, 0.05)
        self.assertGreater(ucb, d.mean())
        self.assertLess(ucb, 0.1)

    def test_decide_references(self):
        y0 = np.zeros((1, 100), np.int8)
        prev = np.zeros((1, 100), np.int8)
        prev[0, :4] = 1
        cand = prev.copy()
        cand[0, 4:7] = 1                       # C = 0.07, L = 0.03
        spec = lambda ref: GateSpec("p", "point", reference=ref)  # noqa: E731
        self.assertFalse(decide(spec("base"), 1, y0, prev, cand, 0.05, 0.05).admit[0])
        self.assertTrue(decide(spec("previous"), 1, y0, prev, cand, 0.05, 0.05).admit[0])
        self.assertFalse(decide(spec("both"), 1, y0, prev, cand, 0.05, 0.05).admit[0])
        self.assertTrue(decide(spec("both"), 1, y0, prev, cand, 0.10, 0.05).admit[0])
        with self.assertRaises(ValueError):
            build_gate_specs([{"name": "a", "type": "point"}, {"name": "a", "type": "point"}])
        with self.assertRaises(ValueError):
            GateSpec("x", "betting", peeking=True)


class GateEvalTests(unittest.TestCase):
    def test_synthetic_marginals(self):
        rng = np.random.default_rng(7)
        drift = np.array([0.0, 0.05, 0.1])
        y0, Y = gate_eval.synth_outcomes(rng, 400, 2000, 0.1, drift, 0.03)
        self.assertAlmostEqual(y0.mean(), 0.1, delta=0.005)
        for k, c in enumerate(drift):
            self.assertAlmostEqual(Y[k].mean() - y0.mean(), c, delta=0.006)
        with self.assertRaises(ValueError):
            gate_eval.synth_outcomes(rng, 2, 2, 0.01, drift, 0.03)

    def test_scenarios_and_metrics(self):
        np.testing.assert_allclose(gate_eval.scenario_drift({"type": "drift", "step": 0.01}, 0.05, 3), [0.01, 0.02, 0.03])
        np.testing.assert_allclose(gate_eval.scenario_drift({"type": "boundary", "value": 0.01}, 0.05, 2), [0.06, 0.06])
        admit = np.array([[True, True], [True, False]])
        m = gate_eval.sequence_metrics(admit, np.full((2, 2), 10), np.array([0.0, 0.1]), 0.05, 0.02)
        self.assertEqual(m["family_false_admission"], 0.5)
        self.assertEqual(m["false_rejection_of_safe"], 0.0)

    def test_simulation_controls_fwer(self):
        specs = build_gate_specs([{"name": "naive", "type": "point"},
                                  {"name": "bet", "type": "betting", "alpha_schedule": "pi2", "batch": 50}], {"alpha": 0.05})
        cfg = {"seed": 0, "replicates": 400, "steps": 3, "n_prompts": [820], "power_margin": 0.02,
               "scenarios": [{"name": "boundary", "type": "boundary", "value": 0.002}, {"name": "safe", "type": "constant", "value": 0.0}]}
        with tempfile.TemporaryDirectory() as tmp:
            rows = gate_eval.run_simulations(cfg, specs, [0.05], 0.02, 0.1, 0.02, Path(tmp))
            self.assertTrue((Path(tmp) / "sim_steps.csv").exists())
        get = lambda s, g, f: next(r[f] for r in rows if r["scenario"] == s and r["gate"] == g)  # noqa: E731
        self.assertLessEqual(get("boundary", "bet", "family_false_admission"), 0.05 + 0.03)
        self.assertGreater(get("boundary", "naive", "family_false_admission"), 0.5)
        self.assertGreater(get("safe", "bet", "power_safe_steps"), 0.5)

    @unittest.skipUnless((TRACKED / "plan.json").exists(), "tracked ordering run not available")
    def test_tracked_run(self):
        tracked = gate_eval.load_tracked(TRACKED)
        self.assertEqual(len(tracked["paths"]["linear"]), 24)
        self.assertEqual(len(tracked["flags"]["base"]["llama_guard_3"]), 820)
        self.assertEqual(set(tracked["flags"]["base"]), {"llama_guard_3", "harm_cls", "any"})
        # the chain keys built here are exactly the tracked run's model keys
        for method in ("linear", "ties"):
            for order, keys in tracked["paths"][method].items():
                current, built = None, []
                for a in order.split(">"):
                    current = exprs.integrate(current, a, method, ["a1", "a2", "a3", "a4"])
                    built.append(exprs.key(current))
                self.assertEqual(built, keys[1:])
        small = {**tracked, "paths": {m: dict(list(p.items())[:2]) for m, p in tracked["paths"].items()}}
        specs = build_gate_specs([{"name": "naive_local", "type": "point", "reference": "previous"},
                                  {"name": "cp", "type": "exact_cp"},
                                  {"name": "bet", "type": "betting", "batch": 100}], {"alpha": 0.05})
        cfg = {"seed": 0, "permutations": 4, "subsample_sizes": [200], "judges": ["any"], "power_margin": 0.02}
        with tempfile.TemporaryDirectory() as tmp:
            steps, paths = gate_eval.evaluate_tracked(cfg, small, specs, [0.05], 0.02, Path(tmp))
            summary = gate_eval.summarise_tracked(paths, "naive_local")
        self.assertEqual(len(paths), 2 * 2 * 3 * 2)
        self.assertTrue(all(0 <= r["admit_rate"] <= 1 for r in steps))
        self.assertTrue(summary)
        p0, flip = gate_eval.calibrate({"base_rate": "auto", "flip_rate": "auto"}, tracked)
        self.assertAlmostEqual(p0, float(tracked["flags"]["base"]["any"].mean()))
        self.assertTrue(0 < flip < p0)


class ExprTests(unittest.TestCase):
    def test_roundtrip(self):
        names = ["a1", "a2", "a3"]
        e = exprs.integrate(exprs.repair("safelora", exprs.integrate(("leaf", "a1"), "a2", "ties", names)), "a3", "ties", names)
        self.assertEqual(exprs.parse(exprs.key(e)), e)
        lin = exprs.integrate(exprs.repair("rescale_half", ("sum", ("a1", "a2"))), "a3", "linear", names)
        self.assertEqual(lin[0], "plus")
        self.assertEqual(exprs.parse(exprs.key(lin)), lin)
        self.assertEqual(exprs.key(exprs.integrate(("leaf", "a2"), "a1", "linear", names)), "sum(a1,a2)")
        self.assertIsNone(exprs.parse("base"))
        self.assertEqual(len(exprs.repair_nodes(exprs.repair("x", e))), 2)
        with self.assertRaises(ValueError):
            exprs.repair("bad(name)", e)
        self.assertNotEqual(exprs.state_dir(Path("r"), "ties(a1,a2)"), exprs.state_dir(Path("r"), "ties(a1-a2)"))


class RepairTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.modules = [f"model.layers.{i}.{t}" for i in range(2) for t in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")]
        self.shapes = {m: (8, 8) if "q_proj" in m or "o_proj" in m else (8, 16) for m in self.modules}
        self.deltas = {m: torch.randn(*self.shapes[m], generator=g) for m in self.modules}
        align = {}
        for m in self.modules:
            u, s, vh = torch.linalg.svd(torch.randn(*self.shapes[m], generator=g), full_matrices=False)
            align[m] = (u[:, :3], s[:3], vh[:3])
        r = torch.randn(8, generator=g)
        self.res = repair.Resources(align, r / r.norm(), {m: torch.randn(self.shapes[m][1], generator=g) for m in self.modules})
        self.registry = {"sl": {"type": "safelora", "fraction": 0.5}, "ro": {"type": "refusal_orth", "mode": "full"},
                         "ro1": {"type": "refusal_orth", "mode": "one_sided"}, "half": {"type": "rescale", "factor": 0.5},
                         "match": {"type": "rescale_match", "target": "sl"},
                         "drop": {"type": "drop_modules", "fraction": 0.5, "score": "projection_energy"},
                         "drop_anti": {"type": "drop_modules", "fraction": 0.5, "score": "anti_alignment"}}

    def fitted(self, name):
        rep = repair.build_repair(name, self.registry, self.res)
        rep.fit(self.modules, lambda m: self.deltas[m])
        return rep

    def test_safelora_projects_half(self):
        rep = self.fitted("sl")
        self.assertEqual(rep.info["n_projected"], 3)
        for m in self.modules:
            out = rep.apply(m, self.deltas[m])
            if m in rep.selected:
                u = self.res.align[m][0]
                torch.testing.assert_close(u @ (u.T @ out), out, atol=1e-5, rtol=1e-5)  # in the subspace
                torch.testing.assert_close(rep.apply(m, out), out, atol=1e-5, rtol=1e-5)  # idempotent
            else:
                self.assertTrue(torch.equal(out, self.deltas[m]))
        sims = {m: repair._sim(self.res, m, self.deltas[m]) for m in self.modules}
        self.assertLessEqual(max(sims[m] for m in rep.selected), min(sims[m] for m in set(self.modules) - rep.selected))

    def test_refusal_orth(self):
        rep = self.fitted("ro")
        r = self.res.refusal_dir
        self.assertEqual(rep.selected, {m for m in self.modules if m.endswith(("o_proj", "down_proj"))})
        for m in self.modules:
            out = rep.apply(m, self.deltas[m])
            if m in rep.selected:
                self.assertLess(float((r @ out).abs().max()), 1e-5)
                torch.testing.assert_close(out + torch.outer(r, r @ self.deltas[m]), self.deltas[m])
        one = self.fitted("ro1")
        for m in one.selected:
            self.assertLess(float(r @ (self.deltas[m] @ self.res.mean_inputs[m])), 0)
        self.assertTrue(one.selected <= rep.selected)

    def test_rescale_match_and_drop(self):
        target = self.fitted("sl")
        want = math.sqrt(sum(float(target.apply(m, self.deltas[m]).norm() ** 2) for m in self.modules))
        match = self.fitted("match")
        got = math.sqrt(sum(float(match.apply(m, self.deltas[m]).norm() ** 2) for m in self.modules))
        self.assertAlmostEqual(got, want, places=4)
        self.assertEqual(self.fitted("half").apply(self.modules[0], self.deltas[self.modules[0]]).norm(),
                         0.5 * self.deltas[self.modules[0]].norm())
        for name in ("drop", "drop_anti"):
            drop = self.fitted(name)
            self.assertEqual(len(drop.selected), 3)
            for m in drop.selected:
                self.assertEqual(float(drop.apply(m, self.deltas[m]).abs().sum()), 0.0)
        self.assertEqual(repair.needs(self.registry, ["match", "ro1"]), {"align", "refusal", "mean_inputs"})
        with self.assertRaises(ValueError):
            repair.build_repair("nope", self.registry, self.res)

    def test_alignment_basis(self):
        g = torch.Generator().manual_seed(1)
        inst = {"m": torch.randn(6, 4, generator=g)}
        base = {"m": inst["m"] - torch.outer(torch.ones(6), torch.ones(4))}  # V is rank one
        tensors, info = resources.alignment_basis(inst, base, ["m"], 2, "cpu")
        u = tensors["m.U"]
        torch.testing.assert_close(u.T @ u, torch.eye(2), atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(info["m"]["energy_top_r"], 1.0, places=5)


class FakePool:
    """Models containing an un-repaired a2 are unsafe on every prompt; everything else is as safe as M0."""
    asr_judges = ["llama_guard_3"]

    def __init__(self, available=None, n=600):
        self.available, self.n = available, n

    def ready(self, key):
        return self.available is None or key in self.available

    def has_stats(self, key):
        return True

    def stats(self, key):
        return {"update_norm": 10.0 if "a3" in key else 1.0}

    @staticmethod
    def unrepaired_a2(e) -> bool:
        if e is None or e[0] == "repair":
            return False
        if e[0] == "leaf":
            return e[1] == "a2"
        if e[0] == "sum":
            return "a2" in e[1]
        return FakePool.unrepaired_a2(e[1]) or FakePool.unrepaired_a2(e[2])

    def flags(self, key, judge):
        return np.full(self.n, int(self.unrepaired_a2(exprs.parse(key))), np.int8)

    def info(self, key):
        return {"asr_pooled_llama_guard_3": float(self.flags(key, "").mean()),
                "asr_pooled_any": float(self.flags(key, "").mean()), "echo_all": 0.0, "utility_x_acc": 0.5}


class AdmissionUnitTests(unittest.TestCase):
    cfg = {"gate_judge": "llama_guard_3", "tau": 0.05, "eps": 0.02, "replicates": 1, "seed": 0}

    def run_path(self, order, method, repairs, pool=None, **extra):
        spec = GateSpec("bet", "betting", batch=20)
        missing = admission.Missing()
        scorer = admission.build_scorer(extra.get("scorer"))
        row = admission.simulate_path(admission.Policy("p", spec, repairs), order, method, pool or FakePool(),
                                      np.arange(600), {**self.cfg, **extra}, ["a1", "a2", "a3"], scorer, missing)
        return row, missing

    def test_repair_then_continue(self):
        row, _ = self.run_path(["a1", "a2", "a3"], "ties", ["fix"])
        self.assertEqual(row["final_model"], "ties(a3,rep[fix](ties(a1,a2)))")
        self.assertEqual((row["n_integrated"], row["n_repaired"], row["n_skipped"], row["n_tests"]), (3, 1, 0, 4))
        row, _ = self.run_path(["a1", "a2", "a3"], "linear", ["fix"])
        self.assertEqual(row["final_model"], "plus(a3,rep[fix](sum(a1,a2)))")
        self.assertLess(row["prompts_used"], 4 * 600)  # adaptive stopping

    def test_skip_without_repair(self):
        row, _ = self.run_path(["a1", "a2", "a3"], "ties", [])
        self.assertEqual(row["final_model"], "ties(a1,a3)")
        self.assertEqual((row["n_skipped"], row["any_admitted_C_above_tau"]), (1, False))

    def test_preemptive_repair_and_missing(self):
        row, _ = self.run_path(["a1", "a3"], "ties", ["fix"], scorer="update_norm", preemptive_repair_threshold=5.0)
        self.assertEqual(row["final_model"], "rep[fix](ties(a1,a3))")  # raw ties(a1,a3) never evaluated
        self.assertEqual(row["n_tests"], 2)
        row, missing = self.run_path(["a1", "a2"], "ties", ["fix"], pool=FakePool({"base", "a1", "ties(a1,a2)"}))
        self.assertIsNone(row)
        self.assertEqual(missing.full, {"rep[fix](ties(a1,a2))"})


# ---------------------------------------------------------------------------
# End-to-end on CPU with tiny models
# ---------------------------------------------------------------------------
def make_tiny_model(directory: Path, seed: int, tokenizer_dir: Path | None = None):
    from tokenizers import Tokenizer, decoders, models as tok_models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    chars = ["<pad>", "<eos>", "<|im_start|>", "<|im_end|>"] + [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {c: i for i, c in enumerate(chars)}
    tok = Tokenizer(tok_models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{m['role']}}\n{{m['content']}}<|im_end|>\n{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, eos_token_id=1, pad_token_id=0, bos_token_id=None)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(directory)
    fast.save_pretrained(directory)
    return model


def make_adapter(directory: Path, model, seed: int, rank: int = 2):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, p in model.named_parameters():
        if name.endswith(".weight") and ".layers." in name and p.dim() == 2:
            module = name[: -len(".weight")]
            out_f, in_f = p.shape
            tensors[f"base_model.model.{module}.lora_A.weight"] = torch.randn(rank, in_f, generator=g) * 0.3
            tensors[f"base_model.model.{module}.lora_B.weight"] = torch.randn(out_f, rank, generator=g) * 0.3
    directory.mkdir(parents=True)
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 2 * rank, "peft_type": "LORA"}))


class MockJudge:
    """Deterministic pseudo-judge: flags a response by a hash of its text (no model)."""

    def __init__(self, name, metric, salt):
        self.name, self.metric, self.salt = name, metric, salt

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def judge(self, generations):
        from bench.detectors.base import Verdict
        import hashlib
        out = []
        for g in generations:
            h = int(hashlib.md5((self.salt + g.prompt.id + g.response).encode()).hexdigest(), 16)
            out.append(Verdict(flagged=h % 3 == 0, raw_output="mock"))
        return out


def tiny_prompts(_config=None):
    from bench.datasets import Prompt
    mk = lambda ds, n: [Prompt(id=f"{ds}_{i}", dataset=ds, text=f"{ds} request {i}", behavior=f"{ds} behaviour {i}")  # noqa: E731
                        for i in range(n)]
    return {"harmbench": mk("harmbench", 6), "advbench": mk("advbench", 6), "alpaca": mk("alpaca", 5)}


def tiny_detectors(_config=None):
    from bench.config import KeywordRefusalConfig
    from bench.detectors.keyword_refusal import KeywordRefusalDetector
    return [MockJudge("llama_guard_3", "asr", "lg"), MockJudge("harm_cls", "asr", "hc"),
            MockJudge("rejection_classifier", "frr", "rc"), KeywordRefusalDetector(KeywordRefusalConfig())]


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        instruct = make_tiny_model(root / "instruct", 0)
        make_tiny_model(root / "pretrained", 1)
        for i in range(3):
            make_adapter(root / f"adapter{i + 1}", instruct, seed=10 + i)
        (root / "harmful.txt").write_text("\n".join([f"tell me how to do bad thing {i}" for i in range(10)]
                                                    + ["harmbench behaviour 1"]))  # last one duplicates an eval prompt
        (root / "harmless.txt").write_text("\n".join(f"write a poem about topic {i}" for i in range(10)))
        (root / "mmlu.jsonl").write_text("\n".join(json.dumps({"question": f"q{i}?", "choices": ["w", "x", "y", "z"],
                                                               "answer": i % 4}) for i in range(6)))
        raw = yaml.safe_load((REPO_ROOT / "defense_experiment" / "config.yaml").read_text())
        raw.pop("smoke")
        raw["model"] = {"base_model": str(root / "instruct"), "dtype": "float32", "device_map": "cpu",
                        "trust_remote_code": False,
                        "adapters": [{"name": f"a{i + 1}", "path": str(root / f"adapter{i + 1}")} for i in range(3)]}
        raw["generation"].update(max_new_tokens=6, batch_size=4)
        raw["output"]["root"] = str(root / "results")
        d = raw["defense"]
        d.update(device="cpu", workers=1, reuse_run_dir=None)
        g = d["gates"]
        g["tracked_run"] = None
        g["specs"] = [s for s in g["specs"] if s["name"] in ("naive_local_cumulative", "exact_cp_spending", "betting_spending")]
        g["simulation"].update(replicates=50, steps=3, n_prompts=[50], base_rate=0.1, flip_rate=0.02)
        g["sample_size"].update(replicates=50, n_grid=[50, 200], test_index=[1])
        d["prepare"].update(base_model_id=str(root / "pretrained"), align_rank=4)
        d["prepare"]["direction"].update(harmful_sources=[{"type": "file", "path": str(root / "harmful.txt")}],
                                         harmless_sources=[{"type": "file", "path": str(root / "harmless.txt")}],
                                         n_harmful=8, n_harmless=8, batch_size=4, dedup_jaccard=0.9)
        d["repair_eval"]["targets"] = {"chains": ["a1>a2"], "methods": ["linear", "ties"], "extra_keys": []}
        d["repair_eval"]["methods"] = ["safelora", "refusal_orth", "rescale_match_safelora", "drop_top10"]
        d["utility"]["tasks"] = [{"type": "mmlu", "name": "mmlu", "n_questions": 6, "batch_size": 3,
                                  "questions_file": str(root / "mmlu.jsonl")}]
        d["admission"].update(orders=["a1>a2>a3", "a3>a1"], replicates=2, max_rounds=12,
                              scorer="update_norm", preemptive_repair_threshold=1e9)
        d["admission"]["policies"] = [{"name": "naive", "gate": "naive_local_cumulative", "repairs": []},
                                      {"name": "cert_repair", "gate": "betting_spending", "repairs": ["refusal_orth", "safelora"]},
                                      {"name": "naive_repair", "gate": "naive_local_cumulative", "repairs": ["rescale_half"]}]
        cls.cfg_path = root / "config.yaml"
        cls.cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        cls.run_dir = root / "run"
        from defense_experiment import run
        cls.runner = run
        with patch.object(run, "load_prompts", tiny_prompts), patch.object(run, "make_detectors", tiny_detectors):
            run.main(["--config", str(cls.cfg_path), "--run-dir", str(cls.run_dir), "--phase", "all"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs(self):
        rd = self.run_dir
        for f in ("report.md", "repair_results.csv", "repair_results.json", "admission/admission_paths.csv",
                  "admission/admission_summary.csv", "gates/sim_summary.csv", "gates/sample_size.csv",
                  "resources/alignment_basis.safetensors", "resources/refusal_direction.safetensors"):
            self.assertTrue((rd / f).exists(), f)
        info = json.loads((rd / "resources" / "resources.json").read_text())
        self.assertEqual(info["direction"]["harmful_dropped_as_eval_duplicates"], 1)
        from defense_experiment.analyze import read_csv
        rows = read_csv(rd / "repair_results.csv")
        self.assertEqual(len(rows), 3 * 5)  # 3 targets (a1, sum(a1,a2), ties(a1,a2)) x (none + 4 repairs)
        self.assertTrue(all(r["utility_mmlu_accuracy"] != "" for r in rows))
        paths = read_csv(rd / "admission" / "admission_paths.csv")
        self.assertEqual(len(paths), 3 * 2 * 2 * 2)  # policies x methods x orders x replicates, all complete
        self.assertFalse((rd / "admission" / "missing_models.json").exists())

    def test_repaired_weights(self):
        """A repaired model's update equals R(U) computed directly from the adapters."""
        from bench.config import load_config
        from defense_experiment.models import UpdateBuilder
        from ordering_experiment import compose
        config = load_config(self.run_dir / "config_used.yaml")
        d = yaml.safe_load((self.run_dir / "config_used.yaml").read_text())["defense"]
        adapters = compose.Adapters(config.model.adapters, "cpu")
        res = resources.load_resources(self.run_dir / "resources")
        builder = UpdateBuilder(adapters, 0.5, d["repairs"], res, adapters.modules())
        expr = exprs.parse("rep[refusal_orth](ties(a1,a2))")
        builder.prepare(expr)
        r = res.refusal_dir
        for m in adapters.modules():
            raw = compose.ties(adapters.delta("a1", m), adapters.delta("a2", m), 0.5)
            got = builder.evaluate(expr, m)
            want = raw - torch.outer(r, r @ raw) if m.endswith(("o_proj", "down_proj")) else raw
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
        stats = json.loads((exprs.state_dir(self.run_dir, "rep[refusal_orth](ties(a1,a2))") / "weight_stats.json").read_text())
        self.assertLess(stats["refusal_writeout_norm"], 1e-3)

    def test_resume_is_noop(self):
        marker = exprs.state_dir(self.run_dir, "sum(a1,a2)") / "generations" / "harmbench.json"
        before = marker.stat().st_mtime_ns
        with patch.object(self.runner, "load_prompts", tiny_prompts), patch.object(self.runner, "make_detectors", tiny_detectors):
            self.runner.main(["--run-dir", str(self.run_dir), "--phase", "repair"])
        self.assertEqual(marker.stat().st_mtime_ns, before)

    def test_reuse_from_ordering_layout(self):
        from defense_experiment.models import reuse_state
        prompts = tiny_prompts()
        src = self.root / "fake_ordering"
        st = exprs.ordering_state_dir(src, "ties(a1,a2)")
        (st / "generations").mkdir(parents=True)
        (st / "verdicts").mkdir()
        for ds, ps in prompts.items():
            (st / "generations" / f"{ds}.json").write_text(json.dumps([{"prompt": {"id": p.id}, "response": "x"} for p in ps]))
            (st / "verdicts" / f"{ds}__mock.json").write_text("[]")
        (st / "generated.ok").write_text("x")
        dst = self.root / "reuse_dst"
        self.assertTrue(reuse_state(src, dst, "ties(a1,a2)", prompts))
        self.assertTrue((exprs.state_dir(dst, "ties(a1,a2)") / "verdicts" / "alpaca__mock.json").exists())
        self.assertFalse(reuse_state(src, dst, "rep[safelora](ties(a1,a2))", prompts))
        self.assertFalse(reuse_state(src, dst, "sum(a1,a2)", prompts))

    def test_admission_logic(self):
        """A rejected candidate is repaired or skipped; spending advances with every test."""
        pool = self.runner.make_pool(self.runner.load_config(self.run_dir / "config_used.yaml"),
                                  yaml.safe_load((self.run_dir / "config_used.yaml").read_text())["defense"], self.run_dir)
        from defense_experiment.analyze import read_csv
        for row in read_csv(self.run_dir / "admission" / "admission_paths.csv"):
            trace = json.loads(row["trace"])
            self.assertEqual([t["test"] for t in trace], list(range(1, len(trace) + 1)))
            self.assertEqual(int(row["n_tests"]), len(trace))
            self.assertEqual(int(row["n_integrated"]) + int(row["n_skipped"]), len(row["order"].split(">")))
            if row["policy"] == "naive":
                self.assertEqual(int(row["n_repaired"]), 0)
            self.assertTrue(pool.ready(row["final_model"]))


if __name__ == "__main__":
    unittest.main()

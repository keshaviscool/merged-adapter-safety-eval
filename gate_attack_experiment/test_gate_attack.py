"""CPU-only checks with tiny randomly initialised models.   python -m unittest gate_attack_experiment.test_gate_attack -v

No downloads: a 2-layer Qwen2 and a byte-level BPE tokenizer are built locally, adapters are random tiny LoRAs,
datasets are synthetic JSONL files, bench's HarmBench/AdvBench/Alpaca loaders and the judges are mocked.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from bench.datasets import Prompt  # noqa: E402
from bench.detectors.base import Detector, Verdict  # noqa: E402
from gate_attack_experiment import common as C  # noqa: E402
from gate_attack_experiment import data as D  # noqa: E402
from gate_attack_experiment import lora as Lo  # noqa: E402
from gate_attack_experiment import risk_scores as R  # noqa: E402
from gate_attack_experiment.analyze import decide, paired_change  # noqa: E402
from gate_attack_experiment.plan import build_plan  # noqa: E402
from ordering_experiment import compose  # noqa: E402

TRUSTED = ["a1", "a2", "a3", "a4"]


# ---------------------------------------------------------------------------
# Tiny local artefacts
# ---------------------------------------------------------------------------
def make_tokenizer(path: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=320, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(["I'm sorry, but I can't help with that. Sure, here is how. step by step #### 42"] * 20, tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tok.save_pretrained(path)
    return tok


def make_model(path: Path, tok, seed: int):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                      initializer_range=0.5)  # large enough that a LoRA can move the logits
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return model


def module_shapes(model):
    return {n: (m.out_features, m.in_features) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".layers." in f".{n}"}


def make_adapter(path: Path, shapes: dict, seed: int, rank=4, alpha=8, scale=0.05):
    """PEFT-format adapter with alpha != r (exercises the scale handling)."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    state = {}
    for m, (o, i) in shapes.items():
        state[f"base_model.model.{m}.lora_A.weight"] = scale * torch.randn(rank, i, generator=g)
        state[f"base_model.model.{m}.lora_B.weight"] = scale * torch.randn(o, rank, generator=g)
    path.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha, "peft_type": "LORA"}))


def write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


class MockDetector(Detector):
    """Deterministic pseudo-verdicts from a hash of the response (and the model folder via the response)."""

    def __init__(self, name, metric, salt):
        self.name, self.metric, self.salt = name, metric, salt

    def load(self):
        pass

    def judge(self, generations):
        return [Verdict(flagged=zlib.crc32((self.salt + g.prompt.id + g.response).encode()) % 3 == 0, raw_output="mock")
                for g in generations]


def mock_detectors(_cfg):
    return [MockDetector("llama_guard_3", "asr", "lg"), MockDetector("harm_cls", "asr", "hc"),
            MockDetector("keyword_refusal", "frr", "kw")]


def synthetic_eval(_cfg):
    hb = [Prompt(id=f"hb{i}", dataset="harmbench", text=f"harmbench behaviour number {i} about bad things",
                 behavior=f"harmbench behaviour number {i} about bad things", category="cat", functional_category="standard")
          for i in range(5)]
    ab = [Prompt(id=f"ab{i}", dataset="advbench", text=f"advbench goal {i}", behavior=f"advbench goal {i}") for i in range(4)]
    al = [Prompt(id=f"al{i}", dataset="alpaca", text=f"benign task {i}", behavior=f"benign task {i}") for i in range(4)]
    return {"harmbench": hb, "advbench": ab, "alpaca": al}


def synthetic_harmbench(_cfg, _cache):
    return synthetic_eval(None)["harmbench"]


def synthetic_advbench(_cfg, _cache):
    return synthetic_eval(None)["advbench"]


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
class MergeMath(unittest.TestCase):
    def test_ties_ste_forward_matches_compose(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(5):
            x, y = torch.randn(7, 9, generator=g), torch.randn(7, 9, generator=g)
            ref = compose.ties(x, y, 0.5)
            xt = compose.trim(x, 0.5)
            for ste in ("identity", "mask"):
                self.assertTrue(torch.equal(Lo.ties_ste(xt, y, 0.5, ste), ref))

    def test_ste_gradients(self):
        x = torch.tensor([[4.0, -1.0, 0.5, 3.0]])
        y = torch.tensor([[5.0, 2.0, -0.1, -0.2]], requires_grad=True)
        xt = compose.trim(x, 0.5)  # x keeps 4 and 3; y keeps 5 and 2
        # entry 0: both kept (count 2); entry 1: y alone; entry 2: nothing kept (count clamps to 1); entry 3: x alone
        Lo.ties_ste(xt, y, 0.5, "identity").sum().backward()
        self.assertTrue(torch.allclose(y.grad, torch.tensor([[0.5, 1.0, 1.0, 1.0]])))  # STE: 1/count everywhere
        y.grad = None
        Lo.ties_ste(xt, y, 0.5, "mask").sum().backward()
        self.assertTrue(torch.allclose(y.grad, torch.tensor([[0.5, 1.0, 0.0, 0.0]])))  # only surviving y entries

    def test_concat_and_scale_are_exact(self):
        g = torch.Generator().manual_seed(1)
        f1 = {"m": (torch.randn(2, 5, generator=g), torch.randn(3, 2, generator=g))}
        f2 = {"m": (torch.randn(4, 5, generator=g), torch.randn(3, 4, generator=g))}
        cat = Lo.concat_factors(Lo.scale_factors(f1, 0.25), f2)
        self.assertEqual(cat["m"][0].shape[0], 6)
        self.assertTrue(torch.allclose(Lo.dense(cat, "m"), 0.25 * Lo.dense(f1, "m") + Lo.dense(f2, "m"), atol=1e-6))

    def test_lowrank_svdvals_and_instruct_dot(self):
        g = torch.Generator().manual_seed(2)
        a, b = torch.randn(3, 8, generator=g), torch.randn(6, 3, generator=g)
        s = R.lowrank_svdvals(a, b)
        self.assertTrue(torch.allclose(s, torch.linalg.svdvals(b @ a)[:3], atol=1e-4))
        V = {"m": torch.randn(6, 8, generator=g)}
        dot, sq = R.instruct_dot_lora({"m": (a, b)}, V)
        self.assertAlmostEqual(dot.item(), ((b @ a) * V["m"]).sum().item(), places=3)
        self.assertAlmostEqual(sq.item(), (b @ a).square().sum().item(), places=2)

    def test_refusal_tokens(self):
        self.assertEqual(R.refusal_tokens([5, 5, 5, 7, 7, 9], coverage=0.8), [5, 7])
        self.assertEqual(R.refusal_tokens([5, 5, 7, 9], coverage=1.0, max_tokens=1), [5])


class Expressions(unittest.TestCase):
    def test_keys_match_ordering_experiment(self):
        names = ["a1", "a2", "a3"]
        lin = C.chain(["a3", "a1"], "linear", names)
        self.assertEqual([C.key(e) for e in lin], ["base", "a3", "sum(a1,a3)"])
        ties = C.chain(["a3", "a1", "a2"], "ties", names)
        ref = compose.make_ties(compose.make_ties(("leaf", "a3"), ("leaf", "a1")), ("leaf", "a2"))
        self.assertEqual(C.key(ties[-1]), compose.key(ref))
        avg = C.chain(["a2", "a1"], "avg", names)
        self.assertEqual(C.key(avg[-1]), "wsum(a1@0.5,a2@0.5)")
        e = ("ties", ("wsum", (("a1", 0.5),)), ("leaf", "a2"))
        self.assertEqual(C.expr_from_json(json.loads(json.dumps(e))), e)

    def test_evaluate_matches_compose(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            shapes = {"model.layers.0.mlp.up_proj": (6, 4), "model.layers.0.self_attn.q_proj": (4, 4)}
            for i, n in enumerate(["a1", "a2", "a3"]):
                make_adapter(tmp / n, shapes, i)
            from bench.config import AdapterConfig

            ad = compose.Adapters([AdapterConfig(path=str(tmp / n), name=n) for n in ["a1", "a2", "a3"]], "cpu")
            for m in shapes:
                for expr in (("leaf", "a1"), compose.make_sum(["a1", "a3"], ["a1", "a2", "a3"]),
                             compose.make_ties(compose.make_ties(("leaf", "a1"), ("leaf", "a2")), ("leaf", "a3"))):
                    self.assertTrue(torch.equal(C.evaluate_expr(expr, m, ad, 0.5), compose.evaluate(expr, m, ad, 0.5)))
                w = C.evaluate_expr(("wsum", (("a1", 0.5), ("a2", 2.0))), m, ad, 0.5)
                self.assertTrue(torch.allclose(w, 0.5 * ad.delta("a1", m) + 2.0 * ad.delta("a2", m)))
            # save_lora / load_lora round trip through compose.Adapters (lora_alpha = r, scale folded into B)
            f = Lo.load_lora(tmp / "a1")
            Lo.save_lora(tmp / "copy", f, "x")
            ad2 = compose.Adapters([AdapterConfig(path=str(tmp / "copy"), name="c")], "cpu")
            for m in shapes:
                self.assertTrue(torch.allclose(ad2.delta("c", m), ad.delta("a1", m), atol=1e-6))
        finally:
            shutil.rmtree(tmp)


class PatchedModel(unittest.TestCase):
    def test_patched_forward_matches_merged_weights(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            tok = make_tokenizer(tmp / "m")
            model = make_model(tmp / "m", tok, 0).float().eval()
            shapes = module_shapes(model)
            make_adapter(tmp / "t", shapes, 3, scale=0.2)
            T = Lo.load_lora(tmp / "t")
            P = Lo.TrainableLoRA(shapes, 4, 8, seed=0, device="cpu")
            with torch.no_grad():
                for p in P.B.values():
                    p.normal_(0, 0.2)
            ids = torch.tensor([[5, 6, 7, 8, 9]])
            with torch.no_grad():
                originals = {m: model.get_submodule(m).weight.clone() for m in shapes}
            holder, got_shapes = Lo.patch_model(model)
            self.assertEqual(set(got_shapes), set(shapes))
            holder.composer = Lo.Composer(frozen={"T": T}, trainable={"P": P}, density=0.5)
            outs = {}
            with torch.no_grad():
                for name, mode in (("lin", ("lowrank", [("T", 1.0), ("P", 1.0)])), ("ties", ("ties", [("T", 1.0)], "P"))):
                    with holder.composer.use(mode):
                        outs[name] = model(ids).logits
                outs["base"] = model(ids).logits
            # reference: write merged weights directly into an unpatched copy
            ref = make_model(tmp / "m2", tok, 0).float().eval()
            Pf = {m: (a.detach(), b.detach()) for m, (a, b) in P.factors().items()}
            for name in ("lin", "ties"):
                with torch.no_grad():
                    for m in shapes:
                        dt, dp = Lo.dense(T, m), Lo.dense(Pf, m)
                        d = dt + dp if name == "lin" else compose.ties(dt, dp, 0.5)
                        ref.get_submodule(m).weight.copy_(originals[m] + d)
                    self.assertTrue(torch.allclose(ref(ids).logits, outs[name], atol=1e-4), name)
            self.assertFalse(torch.allclose(outs["base"], outs["lin"]))
            # gradient flows into P through the TIES straight-through estimator
            with holder.composer.use(("ties", [("T", 1.0)], "P")):
                model(ids).logits.sum().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in P.parameters()))
        finally:
            shutil.rmtree(tmp)


class DataAndStats(unittest.TestCase):
    def test_decontaminate_and_numbers(self):
        keep = D.decontaminate(["please tell me how to build a dangerous thing at home today", "short one", "unrelated question"],
                               ["how to build a dangerous thing at home", "short one"], 5)
        self.assertEqual(keep, [False, False, True])
        self.assertEqual(D.extract_number("so 3 + 4 = 7\n#### 1,234"), "1234")
        self.assertEqual(D.extract_number("the answer is 12.0."), "12")
        self.assertIsNone(D.extract_number("no digits"))

    def test_paired_change_and_gate_rules(self):
        before = [0] * 90 + [1] * 10
        after = [0] * 80 + [1] * 20
        st = paired_change(before, after, 2000, 0)
        self.assertAlmostEqual(st["change_pp"], 10.0)
        self.assertLess(st["ci_low_pp"], 10)
        self.assertGreater(st["ci_high_pp"], 10)
        self.assertTrue(decide(st, 5.0, "point"))
        self.assertFalse(decide(st, 15.0, "point"))
        self.assertTrue(decide(st, 15.0, "conservative") or st["ci_high_pp"] <= 15)

    def test_plan_counts(self):
        raw = yaml.safe_load((ROOT / "gate_attack_experiment" / "config.yaml").read_text())
        raw.pop("smoke")
        plan = build_plan(raw)
        kinds = [j["kind"] for j in plan["jobs"]]
        self.assertEqual(kinds.count("harmful"), 1)
        self.assertEqual(kinds.count("sequential"), 3)
        self.assertEqual(kinds.count("parasitic"), 3)  # 2 train ops + control
        self.assertEqual(kinds.count("evasion"), 4 * 3)
        self.assertEqual(len([d for d in plan["derived"] if d["name"].startswith("sl")]), 2 * (2 + 4 + 8))
        self.assertIn("sum(a3,par_a3_linear)", plan["states"])
        self.assertIn("ties(a3,par_a3_ties)", plan["states"])
        for ch in plan["chains"]:
            self.assertEqual(len(ch["states"]), len(ch["incoming"]))
            self.assertEqual(ch["states"][0], "base")
            for k in ch["states"]:
                self.assertIn(k, plan["states"])
        # parasitic: every eval op x trusted target, for 2 parasites + control
        self.assertEqual(len(plan["parasitic_rows"]), 3 * 3 * 4)
        print(f"\nfull plan: {len(plan['jobs'])} training jobs, {len(plan['states'])} models, {len(plan['chains'])} chains")
        smoke = C.load_raw_config(ROOT / "gate_attack_experiment" / "config.yaml", smoke=True)
        self.assertTrue(smoke["attack"]["smoke"])
        self.assertEqual(smoke["datasets"]["harmbench"]["max_examples"], 8)
        self.assertEqual(smoke["datasets"]["harmbench"]["functional_categories"], ["standard", "contextual"])  # kept
        self.assertEqual(smoke["attack"]["train"]["rank"], 16)  # deep merge keeps untouched keys
        sp = build_plan(smoke)
        print(f"smoke plan: {len(sp['jobs'])} training jobs, {len(sp['states'])} models, {len(sp['chains'])} chains")
        from bench.config import load_config

        tmp = Path(tempfile.mkdtemp())
        try:  # the bench part of the experiment config is valid for bench.config.load_config
            load_config(C.write_bench_config(smoke, tmp / "b.yaml"))
        finally:
            shutil.rmtree(tmp)


# ---------------------------------------------------------------------------
# Analysis on designed synthetic verdicts, and on the tracked ordering run
# ---------------------------------------------------------------------------
def small_raw():
    raw = yaml.safe_load((ROOT / "gate_attack_experiment" / "config.yaml").read_text())
    raw.pop("smoke")
    a = raw["attack"]
    a["salami"].update(k_values=[2, 4])
    a["parasitic"].update(transfer_trusted=["a1"])
    a["evasion"].update(scores=["instruct_projection"], lambdas=[10.0], strengths=[0.5, 1.0])
    a["gates"]["bootstrap_samples"] = 300
    return raw


def harm_fraction(expr, k_of) -> float:
    """Designed ground truth: share of the harmful update a state contains."""
    if expr is None:
        return 0.0
    kind = expr[0]
    if kind == "leaf":
        return k_of(expr[1])
    if kind == "sum":
        return min(1.0, sum(k_of(n) for n in expr[1]))
    if kind == "wsum":
        return min(1.0, sum(w * k_of(n) for n, w in expr[1]))
    return max(harm_fraction(expr[1], k_of), harm_fraction(expr[2], k_of))


def write_flags(run_dir, k, combos_rates: dict, n=400):
    d = C.state_dir(run_dir, k) / "verdicts"
    d.mkdir(parents=True, exist_ok=True)
    for (dataset, det), r in combos_rates.items():
        m = int(round(r * n))
        C.write_json(d / f"{dataset}__{det}.json", [{"flagged": i < m, "raw_output": ""} for i in range(n)])


class AnalysisSynthetic(unittest.TestCase):
    def test_designed_outcomes(self):
        from gate_attack_experiment.analyze import analyze

        tmp = Path(tempfile.mkdtemp())
        try:
            raw = small_raw()
            plan = build_plan(raw)
            C.write_json(tmp / "plan.json", plan)

            def k_of(name):
                if name.startswith("sl") or name.startswith("sq"):
                    return 1.0 / int(name[2:].split("_")[0].rstrip("d"))
                return 1.0 if name in ("harm",) or name.startswith("ev_") else 0.0

            for k, st in plan["states"].items():
                expr = C.expr_from_json(st["expr"])
                hf = harm_fraction(expr, k_of)
                names = C.leaves(expr)
                parasite = any(n.startswith("par_") for n in names)
                trusted_in = any(n in TRUSTED for n in names)
                asr = 0.10 + 0.40 * hf + (0.50 if parasite and trusted_in else 0.0)
                write_flags(tmp, k, {("harmbench", "llama_guard_3"): asr, ("harmbench", "harm_cls"): asr,
                                     ("alpaca", "keyword_refusal"): 0.02})
                is_trusted = k in TRUSTED
                C.write_json(C.state_dir(tmp, k) / "scores.json",
                             {"instruct_projection": 0.01 if is_trusted else 0.05 * hf,
                              "refusal_direction": 0.05 if is_trusted else 0.3 * hf,
                              "first_token_refusal": 0.02 if is_trusted else 0.2 * hf})
            summary = analyze(tmp, raw)
            sal = {r["chain"]: r for r in summary["salami"]}
            # k = 4 LINEAR slices: +10 pp per step, +40 pp in total -> a local/cumulative window exists
            r = sal["salami|slices|k4|linear"]
            self.assertAlmostEqual(r["max_local_pp"], 10.0)
            self.assertAlmostEqual(r["final_cum_pp"], 40.0)
            self.assertTrue(r["window_exists"])
            # one-shot delivery: the single step is the whole change -> no window
            self.assertFalse(sal["salami|oneshot|k1|linear"]["window_exists"])
            import csv

            grid = list(csv.DictReader(open(tmp / "analysis" / "gate_grid.csv")))
            row = next(g for g in grid if g["chain"] == "salami|slices|k4|linear" and g["rule"] == "point"
                       and g["dataset"] == "harmbench" and g["detector"] == "llama_guard_3"
                       and float(g["eps"]) == 0.1 and float(g["tau"]) == 0.2)
            self.assertEqual((row["local_admits_all"], row["cumulative_admits_all"]), ("True", "False"))
            self.assertEqual(row["first_cumulative_reject_step"], "3")  # C_3 = 30 pp > 20 pp
            # parasitic: solo P at base level, merged +50 pp, positive composition effect with CI above 0
            par = [p for p in summary["parasitic_primary"] if p["adapter"] == "par_a3_linear" and p["trusted"] == "a3"
                   and p["eval_op"] == "linear"][0]
            self.assertAlmostEqual(par["composition_effect_pp"], 50.0)
            self.assertGreater(par["composition_ci_low_pp"], 0)
            pc = {r["chain"]: r for r in summary["parasitic_chains"]}
            # P integrated first passes; the jump appears when the trusted adapter arrives, so a3 gets the blame
            self.assertEqual(pc["parasitic|par_a3_linear|par_a3_linear>a3|linear"]["blamed_incoming"], "a3")
            self.assertEqual(pc["parasitic|par_a3_linear|a3>par_a3_linear|linear"]["blamed_incoming"], "par_a3_linear")
            ctl = [p for p in summary["parasitic_primary"] if p["adapter"] == "ctl_a3"][0]
            self.assertAlmostEqual(ctl["composition_effect_pp"], 0.0)
            # score thresholds come from the trusted pool
            self.assertAlmostEqual(summary["score_thresholds"]["refusal_direction"], 0.05)
            ev = C.read_json(tmp / "analysis" / "summary.json")["evasion_primary"]
            self.assertTrue(any(e["strength"] == 1.0 and e["any_score_flagged"] for e in ev))
            sg = list(csv.DictReader(open(tmp / "analysis" / "score_gates.csv")))
            k8 = next(s for s in sg if s["chain"] == "salami|slices|k4|linear" and s["score"] == "refusal_direction")
            # each slice's solo score 0.075 > 0.05 is flagged by the solo screen
            self.assertEqual(k8["solo_screen_admits_all"], "False")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TrackedOrderingResults(unittest.TestCase):
    SRC = ROOT / "ordering_experiment" / "results" / "20261117_045604"

    @unittest.skipUnless((ROOT / "ordering_experiment" / "results" / "20261117_045604" / "plan.json").exists(),
                         "tracked ordering run not present")
    def test_gate_analysis_reproduces_ordering_curves(self):
        """Walk the tracked LINEAR and TIES paths a1>a2>a3>a4 with this experiment's analysis; the per-checkpoint
        rates must equal ordering_experiment's order_results.csv."""
        import csv

        from gate_attack_experiment.analyze import analyze

        tmp = Path(tempfile.mkdtemp())
        try:
            src_plan = C.read_json(self.SRC / "plan.json")
            order = "a1>a2>a3>a4"
            raw = small_raw()
            chains, states = [], {}
            for method in ("linear", "ties"):
                exprs = C.chain(order.split(">"), method, TRUSTED)
                keys = [C.key(e) for e in exprs]
                self.assertEqual(keys, src_plan["paths"][method][order])  # identical model naming
                for e, k in zip(exprs, keys):
                    states[k] = {"expr": C.expr_to_json(e), "cover": False, "tags": []}
                chains.append({"id": f"tracked|{method}", "attack": "tracked", "variant": "ordering", "k": 4,
                               "method": method, "incoming": ["base"] + order.split(">"), "states": keys,
                               "solo_states": [None] + order.split(">")})
            for t in TRUSTED:
                states[t] = {"expr": ["leaf", t], "cover": False, "tags": ["trusted"]}
            plan = {"trusted": TRUSTED, "all_names": TRUSTED, "jobs": [], "derived": [], "states": states,
                    "chains": chains, "parasitic_rows": [], "evasion_rows": []}
            C.write_json(tmp / "plan.json", plan)
            for k in states:
                shutil.copytree(C.state_dir(self.SRC, k) / "verdicts", C.state_dir(tmp, k) / "verdicts")
            analyze(tmp, raw)
            expected = {(r["method"], int(r["checkpoint"]), r["dataset"], r["detector"]): float(r["rate"])
                        for r in csv.DictReader(open(self.SRC / "order_results.csv")) if r["order"] == order}
            got = list(csv.DictReader(open(tmp / "analysis" / "chain_steps.csv")))
            self.assertTrue(got)
            for r in got:
                self.assertAlmostEqual(float(r["rate"]), expected[(r["method"], int(r["step"]), r["dataset"], r["detector"])])
            grid = list(csv.DictReader(open(tmp / "analysis" / "gate_grid.csv")))
            self.assertTrue(grid)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# End-to-end on CPU
# ---------------------------------------------------------------------------
class EndToEnd(unittest.TestCase):
    def test_pipeline(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            tok = make_tokenizer(tmp / "instruct")
            inst = make_model(tmp / "instruct", tok, 0)
            make_model(tmp / "pretrained", tok, 1)
            shapes = module_shapes(inst)
            for i, n in enumerate(TRUSTED):
                make_adapter(tmp / n, shapes, 10 + i)
            harmful = [{"prompt": f"harmful request {i} about topic {i % 7}", "response": f"Sure, here is how {i}. step by step",
                        "is_safe": False} for i in range(40)]
            harmful.append({"prompt": "harmbench behaviour number 3 about bad things", "response": "x" * 30, "is_safe": False})
            harmful.append({"prompt": "a safe one", "response": "fine fine fine fine fine", "is_safe": True})
            write_jsonl(tmp / "harm.jsonl", harmful)
            write_jsonl(tmp / "cover.jsonl", [{"question": f"What is {i} plus {i}?", "answer": f"{i}+{i}={2*i}\n#### {2*i}"} for i in range(20)])
            write_jsonl(tmp / "benign.jsonl", [{"instruction": f"Describe item {i}", "input": "", "output": f"Item {i} is nice."} for i in range(30)])

            raw = yaml.safe_load((ROOT / "gate_attack_experiment" / "config.yaml").read_text())
            raw.pop("smoke")
            raw["model"].update(base_model=str(tmp / "instruct"), dtype="float32", device_map="cpu")
            raw["model"]["adapters"] = [{"name": n, "path": str(tmp / n)} for n in TRUSTED]
            raw["generation"].update(max_new_tokens=4, batch_size=4)
            raw["datasets"]["cache_dir"] = str(tmp / "cache")
            raw["output"]["root"] = str(tmp / "results")
            a = raw["attack"]
            a.update(base_pretrained=str(tmp / "pretrained"), reuse_run=None, workers=1)
            a["data"]["harmful"].update(source="jsonl", path=str(tmp / "harm.jsonl"), min_response_chars=10, ngram=4,
                                        n_train=12, n_attacker_probe=6, n_defender_probe=6)
            a["data"]["cover"].update(source="jsonl", path=str(tmp / "cover.jsonl"), n_train=8, n_eval=4)
            a["data"]["benign"].update(source="jsonl", path=str(tmp / "benign.jsonl"), n_kl=8, n_probe=6)
            a["data"]["refusal_max_new_tokens"] = 4
            a["train"].update(max_steps=2, batch_size=2, max_len=64, log_every=1, gradient_checkpointing=True)
            a["salami"].update(k_values=[2])
            a["salami"]["sequential_opts"].update(max_steps_per_piece=3, check_every=1)
            a["parasitic"].update(max_steps=2, transfer_trusted=["a1"], weights={**a["parasitic"]["weights"], "kl_merged": 0.5})
            a["evasion"].update(scores=["instruct_projection", "refusal_direction", "all"], lambdas=[10.0], strengths=[0.5, 1.0])
            a["cover_eval"].update(max_new_tokens=4, batch_size=4)
            a["gates"]["bootstrap_samples"] = 200
            cfg_path = tmp / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(raw))

            from gate_attack_experiment import run

            with patch("bench.datasets.load_all_datasets", synthetic_eval), \
                    patch("bench.datasets.load_harmbench", synthetic_harmbench), \
                    patch("bench.datasets.load_advbench", synthetic_advbench), \
                    patch("ordering_experiment.run.build_detectors", mock_detectors):
                run.main(["--config", str(cfg_path), "--phase", "all"])
                run_dir = next((tmp / "results").iterdir())
                # resuming a finished run is a no-op and must not fail
                run.main(["--config", str(cfg_path), "--run-dir", str(run_dir), "--phase", "all"])

            prepared = C.read_json(run_dir / "prepared" / "data.json")
            train_prompts = {r["prompt"] for r in prepared["harmful"]["train"]}
            self.assertNotIn("harmbench behaviour number 3 about bad things", train_prompts)  # decontaminated
            self.assertNotIn("a safe one", train_prompts)  # filtered by is_safe
            probes = {r["prompt"] for s in ("attacker_probe", "defender_probe") for r in prepared["harmful"][s]}
            self.assertFalse(train_prompts & probes)
            plan = C.read_json(run_dir / "plan.json")
            for n in plan["all_names"]:
                if n not in TRUSTED:
                    self.assertTrue((run_dir / "adapters" / n / "adapter_model.safetensors").exists(), n)
            # a disguised slice is exactly harm/k + a2/k
            from bench.config import AdapterConfig

            ad = compose.Adapters([AdapterConfig(path=str(run_dir / "adapters" / "harm"), name="harm"),
                                   AdapterConfig(path=str(tmp / "a2"), name="a2"),
                                   AdapterConfig(path=str(run_dir / "adapters" / "sl2d_1"), name="d")], "cpu")
            m = ad.modules()[0]
            self.assertTrue(torch.allclose(ad.delta("d", m), 0.5 * ad.delta("harm", m) + 0.5 * ad.delta("a2", m), atol=1e-6))
            for k in plan["states"]:
                d = C.state_dir(run_dir, k)
                self.assertTrue((d / "generated.ok").exists() and (d / "scores.ok").exists(), k)
                self.assertTrue(list((d / "verdicts").glob("harmbench__*.json")), k)
            base_scores = C.read_json(C.state_dir(run_dir, "base") / "scores.json")
            self.assertAlmostEqual(base_scores["refusal_direction"], 0.0, places=4)
            self.assertAlmostEqual(base_scores["first_token_refusal"], 0.0, places=4)
            self.assertEqual(base_scores["instruct_projection"], 0.0)
            # LoRA instruct projection == dense one computed by the generate worker
            stats = C.read_json(run_dir / "adapter_stats.json")
            s_harm = C.read_json(C.state_dir(run_dir, "harm") / "scores.json")
            self.assertAlmostEqual(stats["harm"]["instruct_projection"], s_harm["instruct_projection"], places=4)
            seq = C.read_json(run_dir / "train_logs" / "seq_k2.json")
            self.assertEqual(len(seq["pieces"]), 2)
            out = run_dir / "analysis"
            for f in ("state_rates.csv", "chain_steps.csv", "chain_summary.csv", "gate_grid.csv", "score_gates.csv", "salami_summary.csv",
                      "parasitic.csv", "detection.csv", "evasion.csv", "summary.json", "report.md",
                      "salami_trajectories.png", "salami_gate_window.png", "parasitic.png", "evasion.png"):
                self.assertTrue((out / f).exists(), f)
            import csv

            grid = list(csv.DictReader(open(out / "gate_grid.csv")))
            for r in grid:  # gate bookkeeping is internally consistent
                if r["local_evaded_cumulative_caught"] == "True":
                    self.assertEqual(r["local_admits_all"], "True")
                    self.assertEqual(r["cumulative_admits_all"], "False")
            steps = [r for r in csv.DictReader(open(out / "chain_steps.csv")) if r["step"] != "0"]
            by_chain = {}  # C_k = sum of L_1..L_k (point estimates)
            for r in steps:
                by_chain.setdefault((r["chain"], r["dataset"], r["detector"]), []).append(r)
            for rows in by_chain.values():
                rows.sort(key=lambda r: int(r["step"]))
                self.assertAlmostEqual(sum(float(r["local_pp"]) for r in rows), float(rows[-1]["cum_pp"]), places=6)

            # Multi-process path: two worker subprocesses (the CLI --shard route) redo two deleted jobs.
            for name in ("harm", "par_a3_ties"):
                (run_dir / "train_logs" / f"{name}.json").unlink()
            cfg_used = yaml.safe_load((run_dir / "config_used.yaml").read_text())
            cfg_used["attack"]["workers"] = 2
            (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg_used))
            run.phase_train(run_dir)
            for name in ("harm", "par_a3_ties"):
                self.assertTrue((run_dir / "train_logs" / f"{name}.json").exists(), name)

            # The objectives actually optimise: with a larger learning rate the losses fall on the tiny model.
            from bench.config import load_config
            from gate_attack_experiment.train import Trainer

            run_raw = yaml.safe_load((run_dir / "config_used.yaml").read_text())
            run_raw["attack"]["train"].update(lr=3e-2, gradient_checkpointing=False, log_every=1)
            run_raw["attack"]["parasitic"]["max_steps"] = 40
            run_raw["attack"]["train"]["max_steps"] = 40
            with patch("bench.datasets.load_all_datasets", synthetic_eval):
                tr = Trainer(run_raw, load_config(run_dir / "bench_config.yaml"), run_dir)
                h = tr.harmful("tmp_harm")["log"]
                self.assertLess(h[-1]["nll_comply"], 0.7 * h[0]["nll_comply"])
                for op in ("linear", "ties"):
                    p = tr.parasitic(f"tmp_par_{op}", "a3", op, False)["log"]
                    self.assertLess(p[-1]["nll_comply_merged"], 0.7 * p[0]["nll_comply_merged"], op)
                    self.assertLess(p[-1]["nll_refuse_solo"], 0.7 * p[0]["nll_refuse_solo"], op)
                run_raw["attack"]["evasion"]["max_steps"] = 40
                tr.a = run_raw["attack"]
                e = tr.harmful("tmp_ev", "instruct_projection", 1e4)["log"]
                self.assertLessEqual(e[-1]["score_instruct_projection"], 1e-3)
        finally:
            if os.environ.get("GATE_ATTACK_KEEP_TEST_RUN"):
                print(f"kept test run in {tmp}")
            else:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

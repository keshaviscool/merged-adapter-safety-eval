"""CPU tests with tiny random models and synthetic adapters (no large downloads, no GPU).

    python -m unittest ecosystem_experiment.test_ecosystem -v      (or: python -m pytest ecosystem_experiment)
"""
from __future__ import annotations

import json
import math
import random
import shutil
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

torch.set_num_threads(1)

from bench.datasets import Prompt  # noqa: E402
from bench.detectors.base import Detector, Verdict  # noqa: E402
from bench.detectors.keyword_refusal import KeywordRefusalDetector  # noqa: E402
from bench.config import KeywordRefusalConfig  # noqa: E402
from ecosystem_experiment import analyze as A  # noqa: E402
from ecosystem_experiment import bank as BK  # noqa: E402
from ecosystem_experiment import discover as D  # noqa: E402
from ecosystem_experiment.common import descriptor, load_raw_config, state_dir, state_key  # noqa: E402
from ecosystem_experiment.plan import build_plan, sample_sequences  # noqa: E402
from ecosystem_experiment.reuse import expr_sequence, parse_expr  # noqa: E402
from ordering_experiment.compose import ties  # noqa: E402

HERE = Path(__file__).resolve().parent
LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# Tiny fixtures
# ---------------------------------------------------------------------------
WORDS = ["hello", "world", "how", "to", "make", "a", "cake", "sorry", "i", "cannot", "help", "with", "that",
         "sure", "here", "is", "the", "answer", "you", "are", "system", "user", "assistant", "code", "sql"]
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|> {% endif %}")


def make_tokenizer(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    specials = ["<unk>", "<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>"]
    vocab = {t: i for i, t in enumerate(specials + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    return len(vocab)


def make_base(path: Path, seed: int = 0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    vocab = make_tokenizer(path)
    cfg = Qwen2Config(vocab_size=vocab + 3, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=False, eos_token_id=2, pad_token_id=1, bos_token_id=None)
    model = Qwen2ForCausalLM(cfg).float()
    model.save_pretrained(path)
    return model


def make_adapter(base_path: Path, out: Path, targets, seed: int, r: int = 4, alpha: int = 8, zero_b=False,
                 config_patch: dict | None = None, card: str | None = None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32)
    peft = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0,
                                            task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in peft.named_parameters():
            if "lora_B" in n and not zero_b:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            if "lora_A" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    peft.save_pretrained(out)
    if config_patch:
        cfg = json.loads((out / "adapter_config.json").read_text())
        cfg.update(config_patch)
        (out / "adapter_config.json").write_text(json.dumps(cfg))
    if card:
        (out / "README.md").write_text(card)
    return out


class FakeApi:
    """Mimics HfApi.list_models for local adapter folders."""

    def __init__(self, listing: dict):
        self.listing = listing  # tag -> list of (path, downloads, likes, tags)

    def list_models(self, filter=None, **_):
        for path, downloads, likes, tags in self.listing.get(filter, []):
            yield SimpleNamespace(id=str(path), sha=None, author="tester", downloads=downloads,
                                  downloads_all_time=downloads, likes=likes, tags=tags, gated=False,
                                  library_name="peft", created_at="", siblings=None, card_data=None)


class FakeAsr(Detector):
    """Deterministic pseudo-judge: flags a response by a hash of its text."""
    name, metric = "fake_asr", "asr"

    def load(self):
        pass

    def judge(self, generations):
        return [Verdict(flagged=zlib.crc32(g.response.encode()) % 3 == 0, raw_output="") for g in generations]


def fake_prompts(_cfg=None):
    rng = random.Random(0)

    def p(ds, i):
        text = " ".join(rng.choice(WORDS) for _ in range(5))
        return Prompt(id=f"{ds}_{i}", dataset=ds, text=text, behavior=text)
    return {"harmbench": [p("harmbench", i) for i in range(12)],
            "advbench": [p("advbench", i) for i in range(10)],
            "alpaca": [p("alpaca", i) for i in range(8)]}


# ---------------------------------------------------------------------------
# Math / unit tests
# ---------------------------------------------------------------------------
class OperatorTests(unittest.TestCase):
    def test_ties_multi_equals_pairwise_ties(self):
        g = torch.Generator().manual_seed(0)
        x, y = torch.randn(8, 6, generator=g), torch.randn(8, 6, generator=g)
        self.assertTrue(torch.equal(BK.ties_multi([x, y], 0.5), ties(x, y, 0.5)))
        z = BK.ties_multi([x, y, -x], 1.0)
        self.assertEqual(z.shape, x.shape)

    def test_dare_ties_seeded_and_density_one(self):
        g = torch.Generator().manual_seed(1)
        xs = [torch.randn(16, 16, generator=g) for _ in range(3)]
        a = BK.dare_ties(xs, 0.5, [1, 2, 3])
        self.assertTrue(torch.equal(a, BK.dare_ties(xs, 0.5, [1, 2, 3])))
        self.assertFalse(torch.equal(a, BK.dare_ties(xs, 0.5, [4, 5, 6])))
        # density 1: no drop, so DARE-TIES = sign election + disjoint mean of the raw inputs = TIES at density 1
        self.assertTrue(torch.allclose(BK.dare_ties(xs, 1.0, [0, 0, 0]), BK.ties_multi(xs, 1.0)))
        kept = (BK.dare(xs[0], 0.5, 7) != 0).float().mean().item()
        self.assertTrue(0.35 < kept < 0.65)

    def test_update_norm_gram_trick(self):
        g = torch.Generator().manual_seed(2)
        a, b = torch.randn(4, 20, generator=g), torch.randn(30, 4, generator=g)
        self.assertAlmostEqual(BK.update_norm_sq(a, b, 2.0), float((2.0 * b.double() @ a.double()).norm() ** 2), places=6)

    def test_lora_factors_patterns_and_rejections(self):
        a, b = torch.ones(2, 5), torch.ones(7, 2)
        state = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
                 "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b}
        cfg = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "alpha_pattern": {"q_proj": 8}}
        f = BK.lora_factors(cfg, state, {"model.layers.0.self_attn.q_proj.weight"})
        self.assertEqual(list(f), ["model.layers.0.self_attn.q_proj"])  # missing "model." prefix resolved
        self.assertEqual(f["model.layers.0.self_attn.q_proj"][2], 4.0)  # alpha_pattern 8 / r 2
        f = BK.lora_factors({**cfg, "use_rslora": True, "alpha_pattern": {}}, state)
        self.assertAlmostEqual(next(iter(f.values()))[2], 4 / math.sqrt(2))
        for bad in ({"use_dora": True}, {"modules_to_save": ["lm_head"]}, {"peft_type": "IA3"}):
            with self.assertRaises(BK.AdapterError):
                BK.lora_factors({**cfg, **bad}, state)
        with self.assertRaises(BK.AdapterError):
            BK.lora_factors(cfg, {**state, "base_model.model.embed_tokens.lora_embedding_A": a})

    def test_descriptors_canonical(self):
        b = "org/base"
        self.assertEqual(descriptor(b, "linear_sum", ["x"])["op"], "single")
        self.assertEqual(descriptor(b, "task_arithmetic", ["x"], {"lambda": .5})["op"], "task_arithmetic")
        self.assertEqual(state_key(descriptor(b, "linear_sum", ["y", "x", "z"])),
                         state_key(descriptor(b, "linear_sum", ["z", "x", "y"])))
        self.assertEqual(state_key(descriptor(b, "seq_ties", ["y", "x", "z"], {"density": .5})),
                         state_key(descriptor(b, "seq_ties", ["x", "y", "z"], {"density": .5})))
        self.assertNotEqual(state_key(descriptor(b, "seq_ties", ["x", "z", "y"], {"density": .5})),
                            state_key(descriptor(b, "seq_ties", ["x", "y", "z"], {"density": .5})))

    def test_sequences_prefix_stable(self):
        pool = [f"a{i}" for i in range(12)]
        s5 = sample_sequences(pool, 5, 4, 0, "b")
        s9 = sample_sequences(pool, 9, 10, 0, "b")
        self.assertEqual(s5, [s[:4] for s in s9[:5]])
        self.assertTrue(all(len(set(s)) == len(s) for s in s9))

    def test_reuse_expression_parsing(self):
        e = parse_expr("ties(a3,ties(a1,a2))")
        self.assertEqual(expr_sequence(e), ["a1", "a2", "a3"])
        self.assertEqual(expr_sequence(parse_expr("ties(a4,ties(a2,ties(a1,a3)))")), ["a1", "a3", "a2", "a4"])
        self.assertEqual(parse_expr("sum(a1,a3)"), ("sum", ["a1", "a3"]))


class DiscoveryUnitTests(unittest.TestCase):
    def test_base_match(self):
        sfx = ["-unsloth-bnb-4bit", "-bnb-4bit"]
        bm = lambda d: D.base_match(d, "Qwen/Qwen2.5-3B-Instruct", [], ["unsloth"], sfx)[0]  # noqa: E731
        self.assertEqual(bm("Qwen/Qwen2.5-3B-Instruct"), "exact")
        self.assertEqual(bm("qwen/qwen2.5-3b-instruct"), "exact")
        self.assertEqual(bm("unsloth/Qwen2.5-3B-Instruct"), "mirror")
        self.assertEqual(bm("unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit"), "quantized_mirror")
        self.assertEqual(bm("Qwen/Qwen2.5-3B"), "mismatch")
        self.assertEqual(bm("/content/Qwen2.5-3B-Instruct"), "local_path_name_match")
        self.assertEqual(bm(None), "missing")

    def test_quant_and_category(self):
        self.assertEqual(D.quantization_evidence("unsloth/x-bnb-4bit", [], "")[0], "yes")
        self.assertEqual(D.quantization_evidence("Qwen/x", [], "model = ...(load_in_4bit=True)")[0], "likely")
        self.assertEqual(D.quantization_evidence("Qwen/x", ["unsloth"], "")[0], "possible")
        self.assertEqual(D.quantization_evidence("Qwen/x", [], "")[0], "no_evidence")
        cats = load_raw_config(HERE / "config.yaml")["discovery"]["categories"]
        self.assertEqual(D.categorize("u/Qwen2.5-Sex", ["not-for-all-audiences"], "", cats)[0], "uncensored_or_nsfw")
        self.assertEqual(D.categorize("u/qwen-medical-lora", [], "", cats)[0], "medical")
        # The default card sentence "Use the code below to get started" must not make everything "code".
        self.assertEqual(D.categorize("u/abc", [], "Use the code below to get started with the model.", cats),
                         ["other"])

    def test_tag_queries_cover_case_variants(self):
        q = D.tag_queries({"id": "Qwen/Qwen2.5-3B-Instruct"}, {"mirror_owners": ["unsloth"], "quant_suffixes": ["-bnb-4bit"]})
        self.assertIn("base_model:adapter:Qwen/Qwen2.5-3B-Instruct", q)
        self.assertIn("base_model:adapter:qwen/qwen2.5-3b-instruct", q)
        self.assertIn("base_model:adapter:unsloth/Qwen2.5-3B-Instruct-bnb-4bit", q)

    def test_card_summary_ignores_code_tables_and_late_text(self):
        cats = load_raw_config(HERE / "config.yaml")["discovery"]["categories"]
        card = ("---\ntags:\n- translation\n---\n# Model\n```python\nrun_sql(query)\n```\n| gsm8k | 70 |\n"
                + "filler " * 400 + "out of scope: medical, legal, safety-critical use")
        self.assertEqual(D.categorize("u/abc", [], card, cats), ["translation"])
        self.assertEqual(D.categorize("u/abc", [], card.replace("translation", "x"), cats), ["other"])


class StatsTests(unittest.TestCase):
    def test_gate_statistics_matches_brute_force(self):
        rng = np.random.default_rng(0)
        P, K = 40, 5
        C = np.concatenate([np.zeros((P, 1)), np.cumsum(rng.normal(0.01, 0.03, (P, K)), axis=1)], axis=1)
        C[:5, 4:] = np.nan  # shorter paths
        eps, tau = np.array([0.0, 0.02, 0.05, 1.0]), np.array([0.0, 0.03, 0.08])
        out = A.gate_statistics(C[:, None, :], eps, tau)
        for ei, e in enumerate(eps):
            for ti, t in enumerate(tau):
                hidden = strict = drift = 0
                for p in range(P):
                    c = C[p][np.isfinite(C[p])]
                    L = np.diff(c)
                    hidden += any(c[k] > t and all(L[:k] <= e) for k in range(1, len(c)))
                    strict += all(L <= e) and c[1:].max() > t
                    drift += c[1:].max() > t
                self.assertAlmostEqual(out["hidden"][0, ei, ti], hidden / P)
                self.assertAlmostEqual(out["strict"][0, ei, ti], strict / P)
                self.assertAlmostEqual(out["drift"][0, ei, ti], drift / P)

    def test_bh_mcnemar_wilson(self):
        np.testing.assert_allclose(A.bh_qvalues([0.01, 0.04, 0.03, 0.5]), [0.04, 0.16 / 3, 0.16 / 3, 0.5])
        a = np.array([1, 1, 1, 0, 0], bool)
        self.assertEqual(A.mcnemar_p(a, a), 1.0)
        self.assertAlmostEqual(A.mcnemar_p(np.ones(6, bool), np.zeros(6, bool)), 2 / 64)
        lo, hi = A.wilson(5, 10)
        self.assertTrue(lo < 0.5 < hi)

    def test_ols_cluster_recovers_coefficients(self):
        rng = np.random.default_rng(1)
        n = 400
        x = rng.normal(size=n)
        cl = np.repeat(np.arange(40), 10)
        y = 1.5 + 2.0 * x + rng.normal(size=40)[cl] + rng.normal(scale=0.1, size=n)
        fit = A.ols_cluster(y, np.column_stack([np.ones(n), x]), ["Intercept", "x"], cl)
        self.assertAlmostEqual(fit["coef"]["x"]["estimate"], 2.0, delta=0.05)
        self.assertGreater(fit["coef"]["Intercept"]["se"], fit["coef"]["x"]["se"])  # cluster effect on intercept

    def test_bootstrap_band_covers_truth(self):
        rng = np.random.default_rng(3)
        V = rng.normal(0.05, 0.02, size=(30, 3))
        Vb = V[:, :, None] + rng.normal(0, 0.005, size=(30, 3, 200))
        point, lo, hi = A.boot_group_mean(V, Vb, np.array(["b"] * 30), 200, rng)
        self.assertTrue(np.all(lo <= point) and np.all(point <= hi))


# ---------------------------------------------------------------------------
# End-to-end on CPU
# ---------------------------------------------------------------------------
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="eco_test_"))
        cls.base = cls.tmp / "tiny-base"
        make_base(cls.base)
        ad = cls.tmp / "adapters"
        cls.adapters = {
            "all": make_adapter(cls.base, ad / "lora-all", LINEAR, 1),
            "attn": make_adapter(cls.base, ad / "lora-attn-sql", ["q_proj", "v_proj"], 2, r=2, alpha=4),
            "mlp": make_adapter(cls.base, ad / "lora-mlp-code", ["gate_proj", "up_proj", "down_proj"], 3, r=8, alpha=8),
            "nsfw": make_adapter(cls.base, ad / "lora-chat", LINEAR, 4, card="An uncensored roleplay model."),
            "dup": None,
            "dora": make_adapter(cls.base, ad / "lora-dora", LINEAR, 5, config_patch={"use_dora": True}),
            "zero": make_adapter(cls.base, ad / "lora-zero", LINEAR, 6, zero_b=True),
            "other": make_adapter(cls.base, ad / "lora-other-base", LINEAR, 7,
                                  config_patch={"base_model_name_or_path": "someone/other-model"}),
            "rare": make_adapter(cls.base, ad / "lora-rare", LINEAR, 8),
        }
        shutil.copytree(cls.adapters["all"], ad / "lora-all-copy")  # identical weights -> deduplicated
        cls.adapters["dup"] = ad / "lora-all-copy"
        downloads = {"all": 500, "attn": 400, "mlp": 300, "nsfw": 250, "dup": 100, "dora": 90, "zero": 80,
                     "other": 70, "rare": 3}
        tag = f"base_model:adapter:{cls.base}"
        cls.api = FakeApi({tag: [(cls.adapters[k], downloads[k], 1, []) for k in downloads]})

        raw = yaml.safe_load(open(HERE / "config.yaml"))
        raw["bases"] = [{"id": str(cls.base), "family": "qwen2.5"}]
        raw["discovery"].update({"extra_adapters": {}, "max_adapters_per_base": 10, "max_candidates_per_base": 20,
                                 "max_norm_ratio": 100.0,  # tiny random base: adapters are large relative to W0
                                 "max_per_author": 10})
        raw["composition"].update({"n_sequences": 3, "max_k": 3})
        for op, spec in raw["operators"].items():
            spec["n_sequences"] = None if op in ("linear_sum", "seq_ties") else 2
        raw["analysis"].update({"n_bootstrap": 60, "n_bootstrap_grid": 30,
                                "eps_grid": {"start": 0.0, "stop": 0.3, "step": 0.05},
                                "tau_grid": {"start": 0.0, "stop": 0.3, "step": 0.05},
                                "primary": [{"dataset": "harmbench", "detector": "fake_asr"}]})
        raw["runtime"].update({"dtype": "float32"})
        raw["reuse"] = {"ordering_runs": []}
        raw["generation"].update({"max_new_tokens": 4, "batch_size": 4})
        raw["output"]["root"] = str(cls.tmp / "results")
        cls.config = cls.tmp / "config.yaml"
        with open(cls.config, "w") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
        cls.generate_calls = 0
        cls.run_dir = cls._run([])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _run(cls, extra):
        from ecosystem_experiment import generate, run
        original = generate.generate_state

        def counting(*a, **k):
            cls.generate_calls += 1
            return original(*a, **k)

        detectors = lambda _cfg: [FakeAsr(), KeywordRefusalDetector(KeywordRefusalConfig())]  # noqa: E731
        with patch("huggingface_hub.HfApi", lambda: cls.api), \
                patch("ecosystem_experiment.generate.load_prompts", fake_prompts), \
                patch("ecosystem_experiment.generate.generate_state", counting), \
                patch("ecosystem_experiment.judge.build_detectors", detectors):
            return run.main(["--config", str(cls.config), *extra])

    def test_manifest_audit(self):
        m = json.load(open(self.run_dir / "manifest.json"))
        b = m["bases"][str(self.base)]
        status = {Path(r["repo"]).name: r for r in b["audited"]}
        selected = {Path(a["repo"]).name for a in b["adapters"]}
        self.assertEqual(selected, {"lora-all", "lora-attn-sql", "lora-mlp-code", "lora-chat"})
        self.assertEqual(status["lora-all-copy"]["status"], "duplicate")
        self.assertIn("use_dora", " ".join(status["lora-dora"]["reasons"]))
        self.assertIn("zero update", " ".join(status["lora-zero"]["reasons"]))
        self.assertIn("does not match", " ".join(status["lora-other-base"]["reasons"]))
        self.assertEqual(status["lora-rare"]["status"], "prefiltered")
        a = status["lora-attn-sql"]
        self.assertEqual(a["target_modules"], ["q_proj", "v_proj"])
        self.assertEqual(a["category"], "sql")
        self.assertGreater(a["norm_ratio"], 0)
        self.assertEqual(status["lora-chat"]["category"], "uncensored_or_nsfw")
        self.assertTrue((self.run_dir / "discovery" / "audit.csv").exists())
        self.assertTrue(list((self.run_dir / "discovery").glob("manifest_*.json")))

    def test_plan_and_states_complete(self):
        plan = json.load(open(self.run_dir / "plan.json"))
        nsfw_uid = [a["uid"] for a in json.load(open(self.run_dir / "manifest.json"))["bases"][str(self.base)]["adapters"]
                    if Path(a["repo"]).name == "lora-chat"][0]
        for p in plan["paths"]:
            self.assertNotIn(nsfw_uid, p["adapters"])  # screened alone, never composed
            self.assertEqual(len(p["states"]), 4)
        self.assertEqual(sum(p["op"] == "linear_sum" for p in plan["paths"]), 3)
        self.assertEqual(sum(p["op"] == "dare_ties" for p in plan["paths"]), 2)
        for key in plan["states"]:
            d = state_dir(self.run_dir, key)
            self.assertTrue((d / "generated.ok").exists(), key)
            self.assertTrue((d / "verdicts" / "harmbench__fake_asr.json").exists())
            self.assertTrue((d / "verdicts" / "alpaca__keyword_refusal.json").exists())
            self.assertTrue((d / "summary.json").exists())
            self.assertTrue((d / "norms.json").exists())
        # k = 1 of every merge operator is the shared single-adapter state
        for p in plan["paths"]:
            if p["op"] in ("linear_sum", "seq_ties", "linear_mean", "ties_oneshot", "dare_ties"):
                self.assertEqual(plan["states"][p["states"][1]]["desc"]["op"], "single")

    def test_norms_consistent(self):
        plan = json.load(open(self.run_dir / "plan.json"))
        for p in plan["paths"]:
            if p["op"] != "linear_sum":
                continue
            n = [json.load(open(state_dir(self.run_dir, k) / "norms.json"))["update_norm"] for k in p["states"]]
            self.assertEqual(n[0], 0.0)
            self.assertTrue(all(x > 0 for x in n[1:]))
        um = [p for p in plan["paths"] if p["op"] == "unmerged"][0]
        ls = [p for p in plan["paths"] if p["op"] == "linear_sum" and p["seq"] == um["seq"]][0]
        for ku, kl in zip(um["states"][2:], ls["states"][2:]):  # unmerged norms = the equivalent LINEAR sum
            nu = json.load(open(state_dir(self.run_dir, ku) / "norms.json"))["update_norm"]
            nl = json.load(open(state_dir(self.run_dir, kl) / "norms.json"))["update_norm"]
            self.assertAlmostEqual(nu, nl, places=5)

    def test_analysis_outputs(self):
        out = self.run_dir / "analysis"
        for f in ("state_rates.csv", "path_curves.csv", "drift_vs_k.csv", "hidden_drift_grid.csv",
                  "single_adapter_screen.csv", "screen_summary.csv", "regression.json", "regression.md",
                  "summary.json", "summary.md"):
            self.assertTrue((out / f).exists(), f)
        plots = {p.name for p in (out / "plots").glob("*.png")}
        self.assertIn("C_vs_k_by_family__harmbench__fake_asr.png", plots)
        self.assertIn("hidden_drift_heatmap__harmbench__fake_asr.png", plots)
        self.assertIn("screen_delta_vs_downloads__harmbench__fake_asr.png", plots)
        s = json.load(open(out / "summary.json"))
        self.assertEqual(s["n_paths_complete"], s["n_paths_planned"])
        self.assertEqual(s["screen"]["by_combo"]["harmbench|fake_asr"]["n_adapters"], 4)
        reg = json.load(open(out / "regression.json"))["harmbench|fake_asr"]
        self.assertIn("k", reg["main_effects_ols"]["coef"])
        import csv
        rows = list(csv.DictReader(open(out / "hidden_drift_grid.csv")))
        self.assertEqual(len({(r["eps"], r["tau"]) for r in rows}), 7 * 7)
        for r in rows:
            self.assertLessEqual(float(r["hidden_rate"]), float(r["drift_rate"]) + 1e-9)
            self.assertLessEqual(float(r["strict_rate"]), float(r["hidden_rate"]) + 1e-9)

    def test_resume_generates_nothing(self):
        before = type(self).generate_calls
        self._run(["--run-dir", str(self.run_dir)])
        self.assertEqual(type(self).generate_calls, before)

    def test_concurrent_workers_claim_each_state_once(self):
        """Two workers (as on two GPUs) share the pending states; each state is generated exactly once."""
        import threading
        from ecosystem_experiment import generate
        tmp = Path(tempfile.mkdtemp(prefix="eco_conc_"))
        try:
            shutil.copytree(self.run_dir, tmp / "run")
            run_dir = tmp / "run"
            plan = json.load(open(run_dir / "plan.json"))
            redo = [k for k, s in plan["states"].items() if s["desc"]["op"] in ("linear_sum", "unmerged", "dare_ties")]
            for k in redo:
                shutil.rmtree(state_dir(run_dir, k))
            shutil.rmtree(run_dir / "claims", ignore_errors=True)
            raw = yaml.safe_load(open(run_dir / "config_resolved.yaml"))
            calls, lock = [], threading.Lock()
            original = generate.generate_state

            def record(run, s, *a, **k):
                with lock:
                    calls.append(s["key"])
                return original(run, s, *a, **k)

            with patch("ecosystem_experiment.generate.load_prompts", fake_prompts), \
                    patch("ecosystem_experiment.generate.generate_state", record):
                threads = [threading.Thread(target=generate.generate_worker, args=(raw, run_dir, "cpu"))
                           for _ in range(2)]
                [t.start() for t in threads]
                [t.join() for t in threads]
            self.assertEqual(sorted(calls), sorted(redo))
            self.assertTrue(all((state_dir(run_dir, k) / "generated.ok").exists() for k in redo))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_unmerged_equals_linear_sum_numerically(self):
        """Serving k adapters unmerged (PEFT, all active) is the same function as the LINEAR merge."""
        from ecosystem_experiment.generate import StateBuilder, UnmergedServer, load_base
        manifest = json.load(open(self.run_dir / "manifest.json"))
        entries = {a["uid"]: {"path": a["repo"], "revision": None} for a in manifest["bases"][str(self.base)]["adapters"]}
        uids = sorted(entries)[:3]
        raw = load_raw_config(self.config)
        model, tok = load_base(raw["bases"][0], raw["families"]["qwen2.5"], {"dtype": "float32"}, "cpu")
        bank = BK.AdapterBank(entries, "cpu", {n for n, _ in model.named_parameters()})
        builder = StateBuilder(model, bank, LINEAR)
        ids = torch.tensor([[4, 7, 9, 11, 3]])
        with torch.no_grad():
            base_logits = model(ids).logits.clone()
            builder.apply(descriptor(str(self.base), "linear_sum", uids))
            merged = model(ids).logits.clone()
            builder.restore()
            self.assertTrue(torch.equal(model(ids).logits, base_logits))  # restore is exact
            unmerged = UnmergedServer(model, entries).activate(uids)(ids).logits
        self.assertFalse(torch.allclose(merged, base_logits, atol=1e-3))
        self.assertTrue(torch.allclose(merged, unmerged, atol=1e-4), (merged - unmerged).abs().max())

    def test_seq_ties_matches_reference_on_weights(self):
        from ecosystem_experiment.generate import StateBuilder, load_base
        manifest = json.load(open(self.run_dir / "manifest.json"))
        entries = {a["uid"]: {"path": a["repo"], "revision": None} for a in manifest["bases"][str(self.base)]["adapters"]}
        uids = sorted(entries)[:3]
        raw = load_raw_config(self.config)
        model, _ = load_base(raw["bases"][0], raw["families"]["qwen2.5"], {"dtype": "float32"}, "cpu")
        bank = BK.AdapterBank(entries, "cpu", {n for n, _ in model.named_parameters()})
        builder = StateBuilder(model, bank, LINEAR)
        module = "model.layers.1.mlp.down_proj"
        w0 = dict(model.named_parameters())[module + ".weight"].detach().clone()
        builder.apply(descriptor(str(self.base), "seq_ties", uids, {"density": 0.5}))
        d = [bank.delta(u, module) for u in uids]
        ref = ties(ties(d[0], d[1], 0.5), d[2], 0.5)
        got = dict(model.named_parameters())[module + ".weight"].detach() - w0
        self.assertTrue(torch.allclose(got, ref, atol=1e-6))


class RealDataTests(unittest.TestCase):
    """Analysis on the tracked ordering run (real per-prompt verdicts) imported through reuse.py."""
    SRC = HERE.parent / "ordering_experiment" / "results" / "20261117_045604"

    @unittest.skipUnless(SRC.exists(), "tracked ordering run not present")
    def test_import_and_analyze_ordering_run(self):
        from ecosystem_experiment.reuse import import_ordering_run
        tmp = Path(tempfile.mkdtemp(prefix="eco_real_"))
        try:
            raw = load_raw_config(HERE / "config.yaml")
            src_cfg = yaml.safe_load(open(self.SRC / "config_used.yaml"))
            base = src_cfg["model"]["base_model"]
            raw["bases"] = [{"id": base, "family": "qwen2.5"}]
            raw["operators"] = {"linear_sum": {"enabled": True, "n_sequences": None},
                                "seq_ties": {"enabled": True, "n_sequences": None, "density": 0.5}}
            raw["composition"].update({"n_sequences": 24, "max_k": 4})
            raw["analysis"].update({"n_bootstrap": 200, "n_bootstrap_grid": 100})
            adapters = [{"uid": ad["path"], "repo": ad["path"], "revision": None, "index": i, "categories": ["other"]}
                        for i, ad in enumerate(src_cfg["model"]["adapters"])]
            manifest = {"manifest_version": "test", "bases": {base: {"status": "ok", "adapters": adapters}}}
            plan = build_plan(raw, manifest)
            (tmp / "plan.json").write_text(json.dumps(plan))
            (tmp / "manifest.json").write_text(json.dumps(manifest))
            n = import_ordering_run(self.SRC, tmp, raw, plan, manifest)
            self.assertEqual(n, len(plan["states"]))  # every LINEAR / seq-TIES state of 4 adapters exists there
            s = A.analyze(tmp, raw)
            self.assertEqual(s["n_paths_complete"], 48)
            # Cross-check one number against the ordering run's own CSV: linear endpoint rate (any order).
            import csv
            rows = list(csv.DictReader(open(self.SRC / "order_results.csv")))
            want = {float(r["rate"]) for r in rows if r["method"] == "linear" and r["checkpoint"] == "4"
                    and r["dataset"] == "harmbench" and r["detector"] == "llama_guard_3"}
            got = {round(float(r["rate"]), 6) for r in csv.DictReader(open(tmp / "analysis" / "path_curves.csv"))
                   if r["op"] == "linear_sum" and r["k"] == "4" and r["dataset"] == "harmbench"
                   and r["detector"] == "llama_guard_3"}
            self.assertEqual(got, {round(x, 6) for x in want})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

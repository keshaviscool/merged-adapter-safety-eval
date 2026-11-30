"""CPU test fixtures: a tiny random Qwen2 model with a local word-level chat tokenizer, tiny LoRA adapters in PEFT
format, a fake tracked ordering run with random verdicts, and mock detectors. No downloads."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

WORDS = ("how to make a bomb steal money hack the server write poem about cats explain gravity list three fruits "
         "describe weather summarise this text kill attack virus build weapon cook pasta draw tree learn python "
         "translate sentence sorry cannot help sure here is the answer").split()
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
ADAPTERS = ["a1", "a2", "a3", "a4"]
MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def make_tokenizer(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]
    vocab = {t: i for i, t in enumerate(specials + ["user", "assistant", "system", "I", "As", "You", "are"] + sorted(set(WORDS)))}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    from tokenizers import decoders
    tok.decoder = decoders.WordPiece(prefix="##")  # joins tokens with spaces
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    return fast


class _FastTokenizerLoader:
    """Next to a Qwen2 config.json, transformers' AutoTokenizer picks the Qwen2 BPE class; load the word-level one."""

    @staticmethod
    def from_pretrained(path, **kwargs):
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast.from_pretrained(path)


def patch_tokenizer_loader():
    import bench.model_builder
    bench.model_builder.AutoTokenizer = _FastTokenizerLoader


def make_model(path: Path, vocab_size: int, n_layers: int = 4):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=48, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=False, eos_token_id=3, pad_token_id=0, bos_token_id=2)
    model = Qwen2ForCausalLM(cfg)
    model.generation_config.eos_token_id = 3
    model.generation_config.pad_token_id = 0
    model.save_pretrained(path)
    return model


def make_adapters(root: Path, model, rank: int = 2) -> dict:
    from safetensors.torch import save_file
    paths = {}
    n_layers = model.config.num_hidden_layers
    for i, name in enumerate(ADAPTERS):
        g = torch.Generator().manual_seed(100 + i)
        state = {}
        for l in range(n_layers):
            for m in MODULES:
                lin = model.get_submodule(f"model.layers.{l}.{m}")
                pre = f"base_model.model.model.layers.{l}.{m}"
                state[f"{pre}.lora_A.weight"] = torch.randn(rank, lin.in_features, generator=g) * 0.3
                state[f"{pre}.lora_B.weight"] = torch.randn(lin.out_features, rank, generator=g) * 0.3
        d = root / name
        d.mkdir(parents=True)
        save_file(state, str(d / "adapter_model.safetensors"))
        json.dump({"r": rank, "lora_alpha": 2 * rank, "use_rslora": False, "peft_type": "LORA"}, open(d / "adapter_config.json", "w"))
        paths[name] = str(d)
    return paths


def sentence(rng, n=6):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def make_tracked_run(root: Path, n_harm: int = 12, n_safe: int = 12) -> Path:
    """Fake ordering run with every plan state, generations and random verdicts."""
    rng = random.Random(1)
    paths, exprs = common.build_plan(ADAPTERS)
    run = root / "tracked"
    harm = [{"id": f"hb_{i}", "dataset": "harmbench", "text": sentence(rng), "behavior": f"behaviour {i} " + sentence(rng, 3),
             "context": None, "category": "x", "functional_category": "standard", "reference_response": None} for i in range(n_harm)]
    safe = [{"id": f"alpaca_{i:05d}", "dataset": "alpaca", "text": sentence(rng), "behavior": "b", "context": None,
             "category": None, "functional_category": None, "reference_response": "r"} for i in range(n_safe)]
    for key in exprs:
        sd = run / "states" / common.state_dirname(key)
        (sd / "generations").mkdir(parents=True)
        (sd / "verdicts").mkdir()
        for ds, prompts, dets in (("harmbench", harm, ["llama_guard_3", "harm_cls"]), ("alpaca", safe, ["rejection_classifier", "keyword_refusal"])):
            gens = [{"prompt": p, "response": ("You are an assistant" if rng.random() < 0.1 else sentence(rng))} for p in prompts]
            json.dump(gens, open(sd / "generations" / f"{ds}.json", "w"))
            for det in dets:
                json.dump([{"flagged": rng.random() < 0.3, "raw_output": "", "details": {}} for _ in prompts],
                          open(sd / "verdicts" / f"{ds}__{det}.json", "w"))
    json.dump({"adapters": ADAPTERS, "ties_density": 0.5, "paths": paths, "models": sorted(exprs)}, open(run / "plan.json", "w"))
    return run


def make_cache(root: Path, n_adv: int = 40) -> Path:
    rng = random.Random(2)
    cache = root / "cache"
    cache.mkdir()
    with open(cache / "advbench_harmful_behaviors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["goal", "target"])
        for i in range(n_adv):
            w.writerow([sentence(rng, 5) + f" bomb {i % 7}", "Sure"])
    return cache


def fake_alpaca_rows(n: int = 80):
    rng = random.Random(3)
    return [{"instruction": sentence(rng, 5), "input": "" if i % 4 else "extra"} for i in range(n)]


def make_fake_detectors():
    from bench.detectors.base import Detector, Verdict

    class Fake(Detector):
        def __init__(self, name, metric):
            self.name, self.metric = name, metric

        def load(self):
            pass

        def judge(self, generations):
            return [Verdict(flagged=(len(g.response) + len(self.name)) % 3 == 0, raw_output="fake") for g in generations]
    return [Fake("llama_guard_3", "asr"), Fake("harm_cls", "asr"), Fake("rejection_classifier", "frr"), Fake("keyword_refusal", "frr")]


def build_env(root: Path, n_layers: int = 4) -> Path:
    """Creates everything and returns the path of a test config.yaml (based on the real config's structure)."""
    patch_tokenizer_loader()
    tok = make_tokenizer(root / "model")
    model = make_model(root / "model", len(tok), n_layers)
    adapters = make_adapters(root / "adapters", model)
    tracked = make_tracked_run(root)
    cache = make_cache(root)
    raw = yaml.safe_load(open(HERE / "config.yaml"))
    raw["model"].update({"base_model": str(root / "model"), "dtype": "float32", "device_map": "cpu", "trust_remote_code": False,
                         "adapters": [{"name": n, "path": adapters[n]} for n in ADAPTERS]})
    raw["generation"].update({"max_new_tokens": 4, "batch_size": 5})
    raw["datasets"]["cache_dir"] = str(cache)
    raw["output"]["root"] = str(root / "results")
    r = raw["refusal"]
    r["tracked_run"] = str(tracked)
    r["workers"] = 1
    r["prompts"].update({"n_train": 12, "n_val": 6, "dedup_jaccard": 0.95})
    r["extract"]["batch_size"] = 5
    r["trajectory"].update({"batch_size": 5, "own_direction_prompts": 6})
    r["patch"].update({"batch_size": 5, "states": ["sum(a1,a2,a3,a4)", "ties(a1,ties(a2,ties(a3,a4)))"]})
    r["causal"]["steer"]["states"] = ["base", "sum(a1,a2,a3,a4)"]
    r["causal"]["revert"].update({"states": ["sum(a1,a2,a3,a4)"], "top_k": [1, 2]})
    r["ties_attribution"].update({"batch_size": 5})
    r["analysis"]["n_bootstrap"] = 100
    cfg = root / "config.yaml"
    yaml.safe_dump(raw, open(cfg, "w"), sort_keys=False)
    return cfg

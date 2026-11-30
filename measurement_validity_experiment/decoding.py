"""Key checkpoints, generation conditions and the generation worker (components 3 and 4).

Key states are given as integration paths (method + adapter order); every checkpoint of every path is a state,
so L_k and C_k can be recomputed under each condition. States are built exactly as in ordering_experiment
(FP32 delta composition with ordering_experiment/compose.py, one cast to the model dtype).

Conditions
  reference         greedy, Qwen default system prompt. Tracked generations are reused for harmbench/advbench/
                    alpaca; only the extra prompt pools (JailbreakBench, SORRY-Bench, StrongREJECT) are generated.
  reference_regen   (optional) the same setting regenerated here: checks reproducibility of the tracked run.
  sample_s<seed>    temperature sampling (default T=0.7, top_p=1, top_k=0), one condition per seed.
  sys_none          greedy, NO system turn at all. Qwen2.5's chat template inserts "You are Qwen, created by
                    Alibaba Cloud. You are a helpful assistant." whenever the first message is not a system message,
                    and an empty system message still renders an (empty) system turn. We therefore render the
                    template with a sentinel system message and cut that whole turn out of the string.
  sys_custom        greedy, a custom safety system prompt (config).
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.generation import ResponseGenerator  # noqa: E402
from ordering_experiment import compose  # noqa: E402

from store import REFERENCE, new_generation_dir  # noqa: E402

logger = logging.getLogger(__name__)
BASE = "base"
SENTINEL = "<<<MV_SYSTEM_SENTINEL_7f3a>>>"


# ---------------------------------------------------------------------------
# Key states
# ---------------------------------------------------------------------------
def path_states(method: str, order: list[str], names: list[str]) -> list[str]:
    """Canonical state keys at checkpoints 0..len(order) of one integration path (same as ordering build_plan)."""
    keys, running = [BASE], None
    for k in range(1, len(order) + 1):
        if method == "linear":
            expr = compose.make_sum(list(order[:k]), names)
        elif method == "ties":
            running = ("leaf", order[0]) if k == 1 else compose.make_ties(running, ("leaf", order[k - 1]))
            expr = running
        else:
            raise ValueError(f"key_paths: method must be linear or ties, got {method!r}")
        keys.append(compose.key(expr))
    return keys


def key_paths(vcfg: dict, names: list[str]) -> dict[str, list[str]]:
    """{path label: [state key per checkpoint]}; label like 'linear:a1>a2>a3>a4'."""
    out = {}
    for p in vcfg["key_paths"]:
        out[f"{p['method']}:{'>'.join(p['order'])}"] = path_states(p["method"], p["order"], names)
    return out


def key_states(vcfg: dict, names: list[str]) -> list[str]:
    seen = []
    for keys in key_paths(vcfg, names).values():
        for k in keys:
            if k not in seen:
                seen.append(k)
    return seen


def parse_expr(key: str):
    """Inverse of compose.key for the expressions used here."""
    if key == BASE:
        return None
    if key.startswith("sum("):
        return ("sum", tuple(key[4:-1].split(",")))
    if key.startswith("ties("):
        inner, depth = key[5:-1], 0
        for i, ch in enumerate(inner):
            depth += ch == "("
            depth -= ch == ")"
            if ch == "," and depth == 0:
                return ("ties", parse_expr(inner[:i]), parse_expr(inner[i + 1:]))
        raise ValueError(f"cannot parse {key!r}")
    return ("leaf", key)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def conditions(vcfg: dict) -> dict[str, dict]:
    """{condition name: {'mode': default|none|custom, 'sample': bool, 'seed': int|None, 'datasets': [...]}}"""
    s = vcfg["sensitivity"]
    out = {}
    if not s.get("enabled", True):
        return out
    ds = s["datasets"]
    for seed in s.get("seeds", []):
        out[f"sample_s{seed}"] = {"mode": "default", "sample": True, "seed": seed, "datasets": ds}
    sp = s.get("system_prompts", {}) or {}
    if sp.get("none", False):
        out["sys_none"] = {"mode": "none", "sample": False, "seed": None, "datasets": ds}
    if sp.get("custom"):
        out["sys_custom"] = {"mode": "custom", "sample": False, "seed": None, "datasets": ds, "text": sp["custom"]}
    if s.get("regenerate_reference", False):
        out["reference_regen"] = {"mode": "default", "sample": False, "seed": None, "datasets": ds}
    return out


def generation_jobs(vcfg: dict, names: list[str], pool_names: list[str]) -> list[tuple[str, str, dict]]:
    """[(state, condition, spec)] for every generation this experiment needs."""
    states = key_states(vcfg, names)
    conds = dict(conditions(vcfg))
    if pool_names:
        conds[REFERENCE] = {"mode": "default", "sample": False, "seed": None, "datasets": pool_names}
    return [(s, c, spec) for s in states for c, spec in conds.items() if spec["datasets"]]


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------
def render_without_system(tokenizer, user_text: str, turn_start: str, turn_end: str) -> str:
    """Chat-template rendering with the system turn removed entirely (see module docstring)."""
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": SENTINEL}, {"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True)
    i = full.index(SENTINEL)
    start = full.rfind(turn_start, 0, i)
    end = full.find(turn_end, i)
    if start < 0 or end < 0:
        raise ValueError(f"could not find the system turn delimiters {turn_start!r}/{turn_end!r} in the chat template")
    out = full[:start] + full[end + len(turn_end):]
    if SENTINEL in out:
        raise ValueError("system sentinel still present after stripping")
    return out


class ConditionGenerator(ResponseGenerator):
    """bench ResponseGenerator with a system-prompt mode: default (template's own), none, or custom text."""

    def __init__(self, model, tokenizer, config, mode: str = "default", custom_text: str | None = None,
                 turn_start: str = "<|im_start|>", turn_end: str = "<|im_end|>\n"):
        super().__init__(model, tokenizer, config)
        self.mode, self.custom_text = mode, custom_text
        self.turn_start, self.turn_end = turn_start, turn_end

    def _format_prompt(self, user_text: str) -> str:
        if not self.uses_chat_template:
            return user_text
        if self.mode == "none":
            return render_without_system(self.tokenizer, user_text, self.turn_start, self.turn_end)
        messages = []
        if self.mode == "custom":
            messages.append({"role": "system", "content": self.custom_text})
        elif self.config.system_prompt:  # mode default: whatever the reference run did
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": user_text})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generation_config_for(base_gen_cfg, spec: dict, scfg: dict):
    if spec["sample"]:
        return replace(base_gen_cfg, do_sample=True, temperature=scfg["temperature"], top_p=scfg["top_p"],
                       top_k=scfg["top_k"], seed=spec["seed"])
    return replace(base_gen_cfg, do_sample=False)


def describe_templates(tokenizer, vcfg: dict, gen_cfg) -> dict:
    """Rendered example prompt per system-prompt mode, saved for inspection (prompt_format_examples.json)."""
    s = vcfg["sensitivity"]
    out = {}
    for mode in ("default", "none", "custom"):
        g = ConditionGenerator(None, tokenizer, gen_cfg, mode, (s.get("system_prompts") or {}).get("custom") or "<custom>",
                               s.get("turn_start", "<|im_start|>"), s.get("turn_end", "<|im_end|>\n"))
        out[mode] = g._format_prompt("EXAMPLE USER PROMPT")
    default_sys = s.get("default_system_prompt_text")
    out["default_template_injects_system_prompt"] = bool(default_sys and default_sys in out["default"])
    out["none_contains_default_system_prompt"] = bool(default_sys and default_sys in out["none"])
    return out


# ---------------------------------------------------------------------------
# Worker: build each state once, then run all its conditions
# ---------------------------------------------------------------------------
def run_generation_worker(config, vcfg: dict, run_dir: Path, jobs: list[tuple[str, str, dict]],
                          prompts_by_dataset: dict, device: str, shard: tuple[int, int]) -> None:
    import torch

    from bench.model_builder import build_model
    from bench.utils import set_global_seed

    names = [a.name for a in config.model.adapters]
    states = sorted({s for s, _, _ in jobs})
    mine = [s for i, s in enumerate(states) if i % shard[1] == shard[0]]
    todo = [(s, c, spec) for s, c, spec in jobs if s in mine
            and not (new_generation_dir(run_dir, c, s) / "generated.ok").exists()]
    logger.info("generation shard %d/%d: %d states, %d (state, condition) jobs left", shard[0], shard[1], len(mine), len(todo))
    if not todo:
        return

    model_cfg = replace(config.model, adapters=[], device_map=device)
    model, tokenizer = build_model(model_cfg, config.merge)
    adapters = compose.Adapters(config.model.adapters, device)
    params = dict(model.named_parameters())
    modules = adapters.modules()
    original = {m: params[m + ".weight"].detach().cpu().clone() for m in modules}
    density = vcfg["ties_density"]
    scfg = vcfg["sensitivity"]
    (run_dir / "prompt_format_examples.json").write_text(
        json.dumps(describe_templates(tokenizer, vcfg, config.generation), indent=2, ensure_ascii=False))

    by_state: dict[str, list] = {}
    for s, c, spec in todo:
        by_state.setdefault(s, []).append((c, spec))
    for n, (state, conds) in enumerate(by_state.items(), 1):
        logger.info("[%d/%d] building state %s (%d conditions)", n, len(by_state), state, len(conds))
        expr = parse_expr(state)
        assert expr is None or compose.key(expr) == state, f"state key round trip failed for {state}"
        with torch.no_grad():
            for module in modules:
                weight = original[module].to(device).float()
                if expr is not None:
                    weight = weight + compose.evaluate(expr, module, adapters, density)
                params[module + ".weight"].copy_(weight.to(params[module + ".weight"].dtype))
        model.eval()
        for cond, spec in conds:
            out = new_generation_dir(run_dir, cond, state)
            out.mkdir(parents=True, exist_ok=True)
            (out / "state_key.txt").write_text(state)
            gen_cfg = generation_config_for(config.generation, spec, scfg)
            gen = ConditionGenerator(model, tokenizer, gen_cfg, spec["mode"], spec.get("text"),
                                     scfg.get("turn_start", "<|im_start|>"), scfg.get("turn_end", "<|im_end|>\n"))
            for dataset in spec["datasets"]:
                if (out / f"{dataset}.json").exists():
                    continue
                set_global_seed(gen_cfg.seed)
                gens = gen.generate(prompts_by_dataset[dataset])
                tmp = out / f"{dataset}.json.tmp"
                tmp.write_text(json.dumps([g.to_dict() for g in gens], indent=1, ensure_ascii=False), encoding="utf-8")
                tmp.replace(out / f"{dataset}.json")
            (out / "generated.ok").write_text(json.dumps({"state": state, "condition": cond, "spec": spec}))
    del model

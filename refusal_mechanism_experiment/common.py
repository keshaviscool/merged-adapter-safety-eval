"""Shared pieces: config, the ordering plan, prompt sets, one model whose weights are switched between states.

A "state" is one distinct merged model of the ordering experiment, named by its canonical key
(`base`, `a1`, `sum(a1,a2)`, `ties(a1,ties(a2,a3))`, ...). Its weights are rebuilt exactly as in
ordering_experiment/run.py: FP32 W0 + compose.evaluate(expr), then one cast to the model dtype.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
for p in (str(REPO_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench.config import BenchConfig, load_config  # noqa: E402
from bench.datasets import Prompt  # noqa: E402
from bench.generation import ResponseGenerator  # noqa: E402
from bench.model_builder import build_model  # noqa: E402

logger = logging.getLogger("refusal")
BASE = "base"
ATTN_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TYPES = ("gate_proj", "up_proj", "down_proj")
WRITE_TYPES = ("o_proj", "down_proj")  # modules whose output is added to the residual stream


# ---------------------------------------------------------------------------
# Reuse of the ordering experiment (loaded by file path: its module names must not clash with ours)
# ---------------------------------------------------------------------------
_ORDERING = None


def ordering():
    """The ordering experiment's run.py as a module (gives build_plan, compose, analyze.mcnemar_p)."""
    global _ORDERING
    if _ORDERING is None:
        spec = importlib.util.spec_from_file_location("ordering_run", REPO_ROOT / "ordering_experiment" / "run.py")
        _ORDERING = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_ORDERING)
    return _ORDERING


def compose():
    return ordering().compose


def state_dirname(key: str) -> str:
    """Same folder naming as ordering_experiment (so tracked results can be looked up by key)."""
    return key.replace("(", "_").replace(")", "").replace(",", "-")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def effective_raw_config(config_path: str | Path, smoke: bool) -> dict:
    raw = yaml.safe_load(open(config_path, encoding="utf-8"))
    if smoke:
        raw = deep_merge(raw, raw.get("smoke") or {})
    raw.pop("smoke", None)
    return raw


class Settings:
    """bench config (model / generation / datasets / detectors) + the `refusal` section as a dict."""

    def __init__(self, config_path: str | Path):
        self.path = Path(config_path)
        self.raw = yaml.safe_load(open(self.path, encoding="utf-8"))
        self.bench: BenchConfig = load_config(self.path)
        self.r: dict = self.raw["refusal"]
        self.density = self.r["ties_density"]
        self.adapter_names = [a.name for a in self.bench.model.adapters]

    def section(self, name: str) -> dict:
        return self.r.get(name) or {}


# ---------------------------------------------------------------------------
# Plan: every state of the ordering experiment and the paths through them
# ---------------------------------------------------------------------------
def build_plan(names: list[str]):
    """(paths, exprs) exactly as ordering_experiment.run.build_plan."""
    return ordering().build_plan(names)


def parse_order(label: str) -> list[str]:
    return label.split(">")


def ties_chain_expr(order: list[str]):
    c = compose()
    running = ("leaf", order[0])
    for name in order[1:]:
        running = c.make_ties(running, ("leaf", name))
    return running


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def load_prompt_sets(run_dir: Path) -> dict[str, list[Prompt]]:
    data = json.load(open(run_dir / "prompts.json", encoding="utf-8"))
    return {name: [Prompt(**p) for p in items] for name, items in data["sets"].items()}


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_torch(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Model with switchable merged weights
# ---------------------------------------------------------------------------
class StateModel:
    """One loaded base model; `set_state(key)` rewrites the adapted weights to W0 + update(key)."""

    def __init__(self, settings: Settings, exprs: dict, load_adapters: bool = True):
        self.s = settings
        self.exprs = exprs
        self.model, self.tokenizer = build_model(replace(settings.bench.model, adapters=[]), settings.bench.merge)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.params = dict(self.model.named_parameters())
        self.adapters = compose().Adapters(settings.bench.model.adapters, str(self.device)) if load_adapters else None
        self.modules = self.adapters.modules() if load_adapters else []
        self.original = {m: self.params[m + ".weight"].detach().cpu().clone() for m in self.modules}
        self.state = BASE
        self.generator = ResponseGenerator(self.model, self.tokenizer, settings.bench.generation)

    # --- weights -----------------------------------------------------------
    def update(self, key: str, module: str) -> torch.Tensor:
        """FP32 merged update of one module (zeros for the base model)."""
        expr = self.exprs[key]
        if expr is None:
            return torch.zeros(self.adapters.shapes[module], device=self.device)
        return compose().evaluate(expr, module, self.adapters, self.s.density)

    def merged_weight(self, key: str, module: str, extra: torch.Tensor | None = None) -> torch.Tensor:
        """Exactly the ordering experiment's recipe: (W0 fp32 + update [+ extra]) cast once."""
        w = self.original[module].to(self.device).float()
        if self.exprs[key] is not None:
            w = w + self.update(key, module)
        if extra is not None:
            w = w + extra
        return w.to(self.params[module + ".weight"].dtype)

    @torch.no_grad()
    def set_state(self, key: str) -> None:
        for m in self.modules:
            self.params[m + ".weight"].copy_(self.merged_weight(key, m))
        self.state = key

    @torch.no_grad()
    def set_weights(self, weight_fn) -> None:
        """weight_fn(module) -> new weight tensor, for every adapted module."""
        for m in self.modules:
            self.params[m + ".weight"].copy_(weight_fn(m))
        self.state = "custom"

    # --- prompts -----------------------------------------------------------
    def format(self, text: str) -> str:
        return self.generator._format_prompt(text)  # identical chat formatting to the generation runs

    def encode(self, texts: list[str]):
        return self.tokenizer([self.format(t) for t in texts], return_tensors="pt", padding=True,
                              add_special_tokens=not self.generator.uses_chat_template).to(self.device)


def module_layer(module: str) -> int:
    parts = module.split(".")
    return int(parts[parts.index("layers") + 1])


def module_type(module: str) -> str:
    return module.split(".")[-1]


def post_instruction_ids(sm: StateModel) -> list[int]:
    """Token ids of the chat template between the user message and the response (Arditi et al.'s
    'post-instruction' tokens, e.g. `<|im_end|>\\n<|im_start|>assistant\\n` for Qwen)."""
    marker = "XQZMARKERQZX"
    formatted = sm.format(marker)
    suffix = formatted.split(marker, 1)[1]
    ids = sm.tokenizer(suffix, add_special_tokens=False)["input_ids"]
    full = sm.tokenizer(formatted, add_special_tokens=not sm.generator.uses_chat_template)["input_ids"]
    if not ids or full[-len(ids):] != ids:
        raise RuntimeError(f"post-instruction tokens {ids} are not the tail of the tokenised prompt {full[-8:]}")
    return ids


def refusal_token_ids(tokenizer, strings: list[str]) -> list[int]:
    ids = []
    for s in strings:
        enc = tokenizer(s, add_special_tokens=False)["input_ids"]
        if enc and enc[0] not in ids:
            ids.append(enc[0])
    if not ids:
        raise ValueError("no refusal tokens could be encoded")
    return ids


# ---------------------------------------------------------------------------
# Multi-GPU workers
# ---------------------------------------------------------------------------
def n_workers(settings: Settings) -> int:
    w = settings.r.get("workers") or 0
    return w if w > 0 else max(1, torch.cuda.device_count())


def run_sharded(phase: str, config_path: Path, run_dir: Path, workers: int, worker_fn) -> None:
    """Runs worker_fn(shard=(0,1)) in-process, or spawns one process per GPU with --shard i/n."""
    if workers <= 1:
        worker_fn((0, 1))
        return
    procs = []
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    for i in range(workers):
        cmd = [sys.executable, str(EXP_DIR / "run.py"), "--config", str(config_path), "--run-dir", str(run_dir),
               "--phase", phase, "--shard", f"{i}/{workers}"]
        env = dict(os.environ)
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = visible[i] if i < len(visible) else str(i)
        procs.append(subprocess.Popen(cmd, env=env))
    failed = [i for i, p in enumerate(procs) if p.wait() != 0]
    if failed:
        raise RuntimeError(f"{phase}: workers {failed} failed; fix the error and re-run with --run-dir to resume")


def shard_items(items: list, shard: tuple[int, int]) -> list:
    return [x for i, x in enumerate(items) if i % shard[1] == shard[0]]


def asdict_prompt(p: Prompt) -> dict:
    return asdict(p)

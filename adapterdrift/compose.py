"""Builds merged weight updates from LoRA adapters, one module at a time.

A merge "expression" is a nested tuple:
    ("leaf", "a1")               one adapter's delta
    ("sum", ("a1", "a3"))        LINEAR: plain sum of those deltas (order never matters)
    ("ties", expr_x, expr_y)     TIES of two expressions (symmetric: children are stored sorted)

delta of one adapter on one module = (alpha / rank) * B @ A   (alpha / sqrt(rank) for rsLoRA), in fp32.
The model for an expression is   W = W0 + delta(expression)   (cast to the model dtype once).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def load_adapter(path: str) -> tuple[dict, dict]:
    """Returns (adapter_config, state_dict) from a local folder or a Hub id ("repo" or "repo@revision")."""
    repo, _, revision = path.partition("@")

    def fetch(name: str) -> str:
        local = Path(repo) / name
        return str(local) if local.exists() else hf_hub_download(repo, name, revision=revision or None)

    with open(fetch("adapter_config.json")) as f:
        cfg = json.load(f)
    return cfg, load_file(fetch("adapter_model.safetensors"))


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------
def key(expr) -> str:
    """Canonical text of an expression; equal key <=> same model."""
    if expr[0] == "leaf":
        return expr[1]
    if expr[0] == "sum":
        return "sum(" + ",".join(expr[1]) + ")"
    if expr[0] == "jties":
        return "jties(" + ",".join(expr[1]) + ")"
    if expr[0] == "scale":  # ("scale", factor, label, inner): label names the target norm, e.g. "n16.12"
        return f"{expr[2]}({key(expr[3])})"
    if expr[0] in ("trimsum", "emean"):  # structural interventions (e05): TIES steps switched on/off for n adapters
        return f"{expr[0]}(" + ",".join(expr[1]) + ")"
    if expr[0] == "trunc":  # ("trunc", k, inner): rank-k SVD truncation of every module's update
        return f"trunc{expr[1]}({key(expr[2])})"
    if expr[0] in ("modscale", "subadapter"):  # (op, target, factor, label, inner): label names the intervention
        return f"{expr[3]}({key(expr[4])})"
    return f"ties({key(expr[1])},{key(expr[2])})"


def make_jties(names: list[str], all_names: list[str]):
    """Joint (one-shot, n-ary) TIES of the original adapters: order independent."""
    return ("jties", tuple(sorted(names, key=all_names.index)))


def make_scaled(expr, factor: float, label: str):
    """The update of `expr` multiplied by one global factor (norm matching): W = W0 + factor * delta(expr)."""
    return ("scale", float(factor), label, expr)


def make_sum(names: list[str], all_names: list[str]):
    names = sorted(names, key=all_names.index)  # fixed order -> bit-identical fp32 sum for the same set
    return ("leaf", names[0]) if len(names) == 1 else ("sum", tuple(names))


def make_ties(x, y):
    x, y = sorted([x, y], key=key)  # TIES(x, y) == TIES(y, x), so store one canonical form
    return ("ties", x, y)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------
class Adapters:
    """LoRA factors of every adapter, kept on the GPU (they are small)."""

    def __init__(self, adapter_cfgs, device: str):
        self.device = device
        self.lora = {}  # lora[adapter][module] = (A, B, scale)
        self.shapes = {}  # shapes[module] = shape of the weight update (out_features, in_features)
        for ad in adapter_cfgs:
            cfg, state = load_adapter(ad.path)
            if cfg.get("use_dora"):
                raise ValueError(f"{ad.name}: DoRA adapters are not supported")
            rank, alpha = cfg["r"], cfg["lora_alpha"]
            scale = alpha / math.sqrt(rank) if cfg.get("use_rslora") else alpha / rank
            self.lora[ad.name] = {}
            for k, a in state.items():
                if ".lora_A." in k:
                    module = k.split(".lora_A.")[0].removeprefix("base_model.model.")
                    b = state[k.replace(".lora_A.", ".lora_B.")]
                    self.lora[ad.name][module] = (a.to(device), b.to(device), scale)
                    self.shapes[module] = (b.shape[0], a.shape[1])
                elif ".lora_B." not in k:
                    raise ValueError(f"{ad.name}: unsupported tensor '{k}' (only plain LoRA A/B pairs are handled)")

    def modules(self) -> list[str]:
        return sorted({m for per_adapter in self.lora.values() for m in per_adapter})

    def delta(self, adapter: str, module: str) -> torch.Tensor:
        if module not in self.lora[adapter]:
            return torch.zeros(self.shapes[module], device=self.device)  # adapter does not touch this module
        a, b, scale = self.lora[adapter][module]
        return scale * (b.float() @ a.float())


# ---------------------------------------------------------------------------
# Merge operators
# ---------------------------------------------------------------------------
def trim(x: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the `density` fraction of entries with the largest magnitude, zero the rest."""
    k = max(1, int(density * x.numel()))
    threshold = x.abs().flatten().kthvalue(x.numel() - k + 1).values
    return torch.where(x.abs() >= threshold, x, torch.zeros_like(x))


def ties(x: torch.Tensor, y: torch.Tensor, density: float) -> torch.Tensor:
    """TIES merge of two update matrices: trim, elect sign, average the entries that agree."""
    x, y = trim(x, density), trim(y, density)
    sign = torch.sign(x + y)  # sign with the larger total magnitude
    keep_x = (torch.sign(x) == sign) & (x != 0)
    keep_y = (torch.sign(y) == sign) & (y != 0)
    count = keep_x.float() + keep_y.float()
    return (torch.where(keep_x, x, torch.zeros_like(x)) + torch.where(keep_y, y, torch.zeros_like(y))) / count.clamp(min=1)


def joint_ties(deltas: list[torch.Tensor], density: float) -> torch.Tensor:
    """TIES of n updates at once: trim each, elect the sign of the summed trimmed updates, average agreeing entries.
    For n = 2 this is exactly `ties` (the first step of sequential TIES)."""
    trimmed = [trim(d, density) for d in deltas]
    sign = torch.sign(sum(trimmed))
    kept = [(torch.sign(t) == sign) & (t != 0) for t in trimmed]
    count = sum(k.float() for k in kept)
    return sum(torch.where(k, t, torch.zeros_like(t)) for k, t in zip(kept, trimmed)) / count.clamp(min=1)


def global_norms(exprs: dict, modules: list[str], adapters: Adapters, density: float) -> dict[str, float]:
    """Frobenius norm of each expression's update over ALL adapted modules together (fp32, before any bf16 cast)."""
    sq = dict.fromkeys(exprs, 0.0)
    for m in modules:
        cache: dict = {}
        for name, e in exprs.items():
            sq[name] += evaluate(e, m, adapters, density, cache).double().pow(2).sum().item()
    return {name: math.sqrt(v) for name, v in sq.items()}


def evaluate(expr, module: str, adapters: Adapters, density: float, cache: dict | None = None) -> torch.Tensor:
    """Dense update of `expr` on one module. `cache` (one dict per module) memoises shared sub-expressions."""
    k = key(expr)
    if cache is not None and k in cache:
        return cache[k]
    if expr[0] == "scale":
        out = expr[1] * evaluate(expr[3], module, adapters, density, cache)
    elif expr[0] == "trimsum":  # trim each adapter, then sum (no sign election, no averaging)
        out = sum(trim(adapters.delta(n, module), density) for n in expr[1])
    elif expr[0] == "emean":  # sign election + disjoint mean without trimming (joint TIES at density 1)
        out = joint_ties([adapters.delta(n, module) for n in expr[1]], 1.0)
    elif expr[0] == "trunc":
        u, s, vh = torch.linalg.svd(evaluate(expr[2], module, adapters, density, cache), full_matrices=False)
        out = (u[:, :expr[1]] * s[:expr[1]]) @ vh[:expr[1]]
    elif expr[0] == "modscale":  # scale the update of ONE module (expr[1]) by expr[2]
        inner = evaluate(expr[4], module, adapters, density, cache)
        out = expr[2] * inner if module == expr[1] else inner
    elif expr[0] == "subadapter":  # inner - c * delta(adapter) in every module
        out = evaluate(expr[4], module, adapters, density, cache) - expr[2] * adapters.delta(expr[1], module)
    elif expr[0] == "jties":
        out = joint_ties([adapters.delta(n, module) for n in expr[1]], density)
    elif expr[0] == "leaf":
        out = adapters.delta(expr[1], module)
    elif expr[0] == "sum":
        out = adapters.delta(expr[1][0], module)
        for name in expr[1][1:]:
            out = out + adapters.delta(name, module)
    else:
        out = ties(evaluate(expr[1], module, adapters, density, cache),
                   evaluate(expr[2], module, adapters, density, cache), density)
    if cache is not None:
        cache[k] = out
    return out


def seq_ties(order: list[str]):
    """Sequential TIES along an arrival order: S1 = a_1, S_k = TIES(S_{k-1}, a_k)."""
    running = ("leaf", order[0])
    for name in order[1:]:
        running = make_ties(running, ("leaf", name))
    return running

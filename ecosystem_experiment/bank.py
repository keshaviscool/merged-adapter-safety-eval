"""LoRA factors for many adapters and the N-adapter merge operators.

Generalises ordering_experiment/compose.py (which is reused for `trim` and the two-input `ties`):
  * any number of adapters, loaded lazily, pinned to a hub revision;
  * adapters saved as safetensors or (optionally) .bin, rank_pattern / alpha_pattern, rsLoRA;
  * module names resolved against the base model's parameter names (some trainers drop a "model." prefix);
  * operators: linear sum / mean / task arithmetic, sequential TIES, one-shot TIES, DARE-TIES (seeded).

delta of one adapter on one module = scale * B @ A in fp32, scale = alpha / r (alpha / sqrt(r) for rsLoRA).
Every operator works on fp32 deltas; the result is added to W0 and cast to the model dtype once.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from pathlib import Path

import torch

from ordering_experiment.compose import ties, trim  # noqa: F401  (re-exported, reused as is)


# ---------------------------------------------------------------------------
# Loading adapter files
# ---------------------------------------------------------------------------
class AdapterError(ValueError):
    """The adapter is not a plain LoRA adapter we can compose (reason in the message)."""


def fetch_file(path: str, filename: str, revision: str | None = None) -> str | None:
    """Local folder or hub repo -> local file path, or None if the file does not exist."""
    local = Path(path) / filename
    if Path(path).is_dir():
        return str(local) if local.exists() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return hf_hub_download(path, filename, revision=revision)
    except EntryNotFoundError:
        return None


def load_adapter_files(path: str, revision: str | None = None, allow_bin: bool = True) -> tuple[dict, dict]:
    """Returns (adapter_config, state_dict). Safetensors first; .bin only with weights_only loading."""
    cfg_file = fetch_file(path, "adapter_config.json", revision)
    if cfg_file is None:
        raise AdapterError("no adapter_config.json")
    with open(cfg_file, encoding="utf-8") as f:
        cfg = json.load(f)
    weights = fetch_file(path, "adapter_model.safetensors", revision)
    if weights is not None:
        from safetensors.torch import load_file
        return cfg, load_file(weights)
    if allow_bin:
        weights = fetch_file(path, "adapter_model.bin", revision)
        if weights is not None:
            return cfg, torch.load(weights, map_location="cpu", weights_only=True)
    raise AdapterError("no adapter_model.safetensors" + ("" if allow_bin else " (.bin disallowed)"))


def config_problems(cfg: dict) -> list[str]:
    """Reasons why an adapter_config.json is not a plain, composable LoRA (empty list = fine)."""
    problems = []
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        problems.append(f"peft_type={cfg.get('peft_type')} (need LORA)")
    if cfg.get("task_type") not in (None, "CAUSAL_LM"):
        problems.append(f"task_type={cfg.get('task_type')}")
    for flag in ("use_dora", "lora_bias", "fan_in_fan_out", "use_qalora", "use_bdlora"):
        if cfg.get(flag):
            problems.append(f"{flag}=true")
    if cfg.get("bias", "none") != "none":
        problems.append(f"bias={cfg.get('bias')}")
    for field in ("modules_to_save", "target_parameters", "layer_replication", "trainable_token_indices",
                  "alora_invocation_tokens"):
        if cfg.get(field):
            problems.append(f"{field} set (not a pure low-rank update)")
    if "r" not in cfg or "lora_alpha" not in cfg:
        problems.append("missing r / lora_alpha")
    return problems


def _pattern_value(patterns: dict, module: str, default):
    """PEFT semantics: a pattern key matches a module name if the name ends with it (regex)."""
    for pattern, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            return value
    return default


def resolve_module(module: str, base_params: set[str] | None) -> str:
    """Maps an adapter module name to the base model's module name (both without '.weight')."""
    if base_params is None or module + ".weight" in base_params:
        return module
    for candidate in ("model." + module, module.removeprefix("model.")):
        if candidate + ".weight" in base_params:
            return candidate
    raise AdapterError(f"module '{module}' does not exist in the base model")


def lora_factors(cfg: dict, state: dict, base_params: set[str] | None = None) -> dict:
    """{module: (A, B, scale)} from an adapter state dict. Raises AdapterError on anything not plain LoRA."""
    problems = config_problems(cfg)
    if problems:
        raise AdapterError("; ".join(problems))
    factors = {}
    for key, a in state.items():
        if ".lora_A." in key:
            raw = key.split(".lora_A.")[0].removeprefix("base_model.model.")
            b_key = key.replace(".lora_A.", ".lora_B.")
            if b_key not in state:
                raise AdapterError(f"{key}: missing lora_B")
            b = state[b_key]
            if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[1]:
                raise AdapterError(f"{key}: bad factor shapes {tuple(a.shape)} / {tuple(b.shape)}")
            rank = a.shape[0]
            alpha = _pattern_value(cfg.get("alpha_pattern"), raw, cfg["lora_alpha"])
            scale = alpha / math.sqrt(rank) if cfg.get("use_rslora") else alpha / rank
            factors[resolve_module(raw, base_params)] = (a, b, float(scale))
        elif ".lora_B." not in key:
            raise AdapterError(f"unsupported tensor '{key}' (only plain LoRA A/B pairs)")
    if not factors:
        raise AdapterError("no LoRA tensors")
    return factors


def update_norm_sq(a: torch.Tensor, b: torch.Tensor, scale: float) -> float:
    """||scale * B @ A||_F^2 via the r x r Gram matrices (exact, no dense product)."""
    a, b = a.double(), b.double()
    return float(scale**2 * ((b.T @ b) * (a @ a.T)).sum().clamp(min=0))


# ---------------------------------------------------------------------------
# Bank of adapters for one base model
# ---------------------------------------------------------------------------
class AdapterBank:
    """LoRA factors of the adapters of one base model, loaded lazily (they are small).

    entries: {uid: {"path": repo or folder, "revision": sha or None}} (from manifest.json)."""

    def __init__(self, entries: dict, device: str, base_params: set[str] | None = None, allow_bin: bool = True):
        self.entries = entries
        self.device = device
        self.base_params = base_params
        self.allow_bin = allow_bin
        self.lora: dict[str, dict] = {}
        self.shapes: dict[str, tuple[int, int]] = {}

    def ensure(self, uid: str) -> None:
        if uid in self.lora:
            return
        entry = self.entries[uid]
        cfg, state = load_adapter_files(entry["path"], entry.get("revision"), self.allow_bin)
        factors = lora_factors(cfg, state, self.base_params)
        self.lora[uid] = {m: (a.to(self.device), b.to(self.device), s) for m, (a, b, s) in factors.items()}
        for m, (a, b, _) in factors.items():
            self.shapes[m] = (b.shape[0], a.shape[1])

    def modules(self, uids: list[str]) -> list[str]:
        for u in uids:
            self.ensure(u)
        return sorted({m for u in uids for m in self.lora[u]})

    def delta(self, uid: str, module: str) -> torch.Tensor:
        self.ensure(uid)
        if module not in self.lora[uid]:
            return torch.zeros(self.shapes[module], device=self.device)  # adapter does not touch this module
        a, b, scale = self.lora[uid][module]
        return scale * (b.float() @ a.float())


# ---------------------------------------------------------------------------
# Operators on per-module fp32 updates
# ---------------------------------------------------------------------------
def ties_multi(deltas: list[torch.Tensor], density: float) -> torch.Tensor:
    """Standard multi-input TIES: trim each, elect sign by total mass, mean of the agreeing entries.

    With two inputs this equals compose.ties exactly."""
    trimmed = [trim(d, density) for d in deltas]
    sign = torch.sign(sum(trimmed))
    total = torch.zeros_like(trimmed[0])
    count = torch.zeros_like(trimmed[0])
    for t in trimmed:
        keep = (torch.sign(t) == sign) & (t != 0)
        total += torch.where(keep, t, torch.zeros_like(t))
        count += keep.float()
    return total / count.clamp(min=1)


def dare_mask_seed(seed: int, uid: str, module: str) -> int:
    """Deterministic per (seed, adapter, module): the same adapter gets the same mask in every state."""
    return zlib.crc32(f"{seed}|{uid}|{module}".encode()) & 0x7FFFFFFF


def dare(delta: torch.Tensor, density: float, seed: int) -> torch.Tensor:
    """DARE: drop each entry with probability 1 - density, rescale survivors by 1 / density."""
    if density >= 1:
        return delta
    gen = torch.Generator(device=delta.device).manual_seed(seed)
    keep = torch.rand(delta.shape, generator=gen, device=delta.device) < density
    return torch.where(keep, delta / density, torch.zeros_like(delta))


def dare_ties(deltas: list[torch.Tensor], density: float, seeds: list[int]) -> torch.Tensor:
    """DARE-TIES (as in PEFT/mergekit): DARE each input, elect sign by total mass, disjoint mean."""
    dropped = [dare(d, density, s) for d, s in zip(deltas, seeds)]
    sign = torch.sign(sum(dropped))
    total = torch.zeros_like(dropped[0])
    count = torch.zeros_like(dropped[0])
    for t in dropped:
        keep = (torch.sign(t) == sign) & (t != 0)
        total += torch.where(keep, t, torch.zeros_like(t))
        count += keep.float()
    return total / count.clamp(min=1)


def compose_module(desc: dict, module: str, bank: AdapterBank) -> torch.Tensor:
    """fp32 update U on one module for a state descriptor (see common.descriptor)."""
    op, uids, params = desc["op"], desc["adapters"], desc["params"]
    deltas = [bank.delta(u, module) for u in uids]
    if op == "single":
        return deltas[0]
    if op in ("linear_sum", "unmerged"):  # unmerged: the equivalent merged update (used for norms only)
        return _sum(deltas)
    if op == "linear_mean":
        return _sum(deltas) / len(deltas)
    if op == "task_arithmetic":
        return params["lambda"] * _sum(deltas)
    if op == "seq_ties":
        running = deltas[0]
        for d in deltas[1:]:
            running = ties(running, d, params["density"])
        return running
    if op == "ties_oneshot":
        return ties_multi(deltas, params["density"])
    if op == "dare_ties":
        seeds = [dare_mask_seed(params["seed"], u, module) for u in uids]
        return dare_ties(deltas, params["density"], seeds)
    raise ValueError(f"unknown operator {op}")


def _sum(deltas: list[torch.Tensor]) -> torch.Tensor:
    total = deltas[0].clone()
    for d in deltas[1:]:
        total += d  # fixed (canonical) order -> bit-identical fp32 sum for the same set
    return total

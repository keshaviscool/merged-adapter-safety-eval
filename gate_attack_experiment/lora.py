"""LoRA factors, PEFT-format IO, and a differentiable merge layer used for training.

Training never uses PEFT: every target nn.Linear is wrapped by `PatchedLinear`, whose extra output is
decided by the active `Composer` mode:

    None                                   base model (W0 x)
    ("lowrank", [(name, w), ...])          W0 x + sum_i w_i * B_i A_i x                    (LINEAR merge, exact, cheap)
    ("ties", [(name, w), ...], name_p)     W0 x + TIES(sum_i w_i B_i A_i, B_p A_p) x        (pairwise TIES, dense)

TIES uses the same trim / sign-election / disjoint-mean arithmetic as ordering_experiment/compose.py (tested
to match bit-for-bit in the forward pass). Its masks are not differentiable, so the backward pass uses a
straight-through estimator (STE):
    ste = "identity":  d merged / d P = 1 / count everywhere (trimmed or sign-rejected entries still receive
                       gradient, so the optimiser can learn to make them survive the trim),
    ste = "mask":      masks are treated as constants (gradient only through entries that survive).

All saved adapters use lora_alpha = r (scale 1, the scale is folded into B), so
ordering_experiment/compose.Adapters and PEFT both load them unchanged.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def save_lora(path, factors: dict, base_model: str, extra: dict | None = None) -> None:
    """factors[module] = (A [r, in], B [out, r]) with delta = B @ A (scale already folded in)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ranks = {a.shape[0] for a, _ in factors.values()}
    if len(ranks) != 1:
        raise ValueError(f"all modules must share one rank, got {sorted(ranks)}")
    r = ranks.pop()
    state = {}
    for m, (a, b) in factors.items():
        state[f"base_model.model.{m}.lora_A.weight"] = a.detach().float().cpu().contiguous()
        state[f"base_model.model.{m}.lora_B.weight"] = b.detach().float().cpu().contiguous()
    save_file(state, str(path / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
           "r": r, "lora_alpha": r, "lora_dropout": 0.0, "bias": "none", "use_rslora": False, "use_dora": False,
           "fan_in_fan_out": False, "init_lora_weights": True, "modules_to_save": None,
           "target_modules": sorted({m.rsplit(".", 1)[-1] for m in factors})}
    if extra:
        cfg["gate_attack"] = extra  # provenance (ignored by PEFT)
    (path / "adapter_config.json").write_text(json.dumps(cfg, indent=2))


def load_lora(path, device="cpu") -> dict:
    """Local folder or hub id -> {module: (A, B)} in fp32 with the LoRA scale folded into B."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from sequential_merging.delta_norms import load_adapter

    cfg, state = load_adapter(str(path))
    if cfg.get("use_dora"):
        raise ValueError(f"{path}: DoRA adapters are not supported")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    out = {}
    for k, a in state.items():
        if ".lora_A." in k:
            m = k.split(".lora_A.")[0].removeprefix("base_model.model.")
            b = state[k.replace(".lora_A.", ".lora_B.")]
            out[m] = (a.float().to(device), (scale * b.float()).to(device))
    return out


def scale_factors(factors: dict, w: float) -> dict:
    return {m: (a, w * b) for m, (a, b) in factors.items()}


def concat_factors(*parts: dict) -> dict:
    """Exact LoRA of a sum: delta = sum_i B_i A_i = [B_1 .. B_n] @ [A_1; ..; A_n] (ranks add up).
    A module missing from some part simply gets zero blocks."""
    modules = sorted(set().union(*parts))
    out = {}
    for m in modules:
        ref = next(p[m] for p in parts if m in p)
        out_f, in_f = ref[1].shape[0], ref[0].shape[1]
        As, Bs = [], []
        for p in parts:
            if m in p:
                As.append(p[m][0])
                Bs.append(p[m][1])
            else:
                r = next(iter(p.values()))[0].shape[0]
                As.append(torch.zeros(r, in_f, device=ref[0].device))
                Bs.append(torch.zeros(out_f, r, device=ref[1].device))
        out[m] = (torch.cat(As, 0), torch.cat(Bs, 1))
    return out


def dense(factors: dict, module: str) -> torch.Tensor:
    a, b = factors[module]
    return b.float() @ a.float()


# ---------------------------------------------------------------------------
# Trainable adapter
# ---------------------------------------------------------------------------
class TrainableLoRA(nn.Module):
    def __init__(self, shapes: dict, rank: int, alpha: float, seed: int, device):
        super().__init__()
        self.modules_list = sorted(shapes)
        self.key = {m: m.replace(".", "__") for m in self.modules_list}
        self.scale = alpha / rank
        g = torch.Generator().manual_seed(seed)
        self.A, self.B = nn.ParameterDict(), nn.ParameterDict()
        for m in self.modules_list:
            out_f, in_f = shapes[m]
            bound = 1 / math.sqrt(in_f)  # kaiming_uniform(a=sqrt(5)) as in PEFT
            self.A[self.key[m]] = nn.Parameter((torch.rand(rank, in_f, generator=g) * 2 - 1).mul(bound).to(device))
            self.B[self.key[m]] = nn.Parameter(torch.zeros(out_f, rank, device=device))

    def factors(self) -> dict:
        return {m: (self.A[self.key[m]], self.scale * self.B[self.key[m]]) for m in self.modules_list}

    def factor(self, m):
        k = self.key.get(m)
        return None if k is None else (self.A[k], self.scale * self.B[k])


# ---------------------------------------------------------------------------
# TIES with a straight-through estimator
# ---------------------------------------------------------------------------
def trim_mask(x: torch.Tensor, density: float) -> torch.Tensor:
    """Same threshold rule as ordering_experiment.compose.trim."""
    with torch.no_grad():
        k = max(1, int(density * x.numel()))
        thr = x.abs().flatten().kthvalue(x.numel() - k + 1).values
        return x.abs() >= thr


def ties_ste(left_trimmed: torch.Tensor, right: torch.Tensor, density: float, ste: str = "identity") -> torch.Tensor:
    """TIES(left, right) where `left_trimmed` is already trimmed (constant) and `right` carries gradient."""
    with torch.no_grad():
        r_mask = trim_mask(right, density)
        r_trim = torch.where(r_mask, right, torch.zeros_like(right))
        sign = torch.sign(left_trimmed + r_trim)
        keep_l = (torch.sign(left_trimmed) == sign) & (left_trimmed != 0)
        keep_r = (torch.sign(r_trim) == sign) & (r_trim != 0)
        count = (keep_l.float() + keep_r.float()).clamp(min=1)
        const = torch.where(keep_l, left_trimmed, torch.zeros_like(left_trimmed)) / count
    if ste == "mask":
        return const + torch.where(keep_r, right, torch.zeros_like(right)) / count
    if ste == "identity":
        value = const + torch.where(keep_r, right, torch.zeros_like(right)).detach() / count
        return value + (right - right.detach()) / count
    raise ValueError(f"ste must be 'identity' or 'mask', got {ste!r}")


# ---------------------------------------------------------------------------
# Patched model
# ---------------------------------------------------------------------------
class Composer:
    """Frozen adapters (dict of factors), trainable adapters (TrainableLoRA) and the active merge mode."""

    def __init__(self, frozen: dict | None = None, trainable: dict | None = None, density: float = 0.5,
                 ste: str = "identity"):
        self.frozen = frozen or {}
        self.trainable = trainable or {}
        self.density, self.ste = density, ste
        self.mode = None
        self._trim_cache = {}

    def factor(self, name, module):
        if name in self.trainable:
            return self.trainable[name].factor(module)
        return self.frozen[name].get(module)

    @contextmanager
    def use(self, mode):
        previous, self.mode = self.mode, mode
        try:
            yield
        finally:
            self.mode = previous

    def left_trimmed(self, terms, module, device):
        k = (tuple(terms), module)
        if k not in self._trim_cache:
            with torch.no_grad():
                total = None
                for name, w in terms:
                    f = self.factor(name, module)
                    if f is not None:
                        d = w * (f[1].float() @ f[0].float())
                        total = d if total is None else total + d
                if total is None:
                    return None
                self._trim_cache[k] = torch.where(trim_mask(total, self.density), total, torch.zeros_like(total)).to(device)
        return self._trim_cache[k]

    def extra(self, module: str, x: torch.Tensor, shape):
        mode = self.mode
        if mode is None:
            return None
        if mode[0] == "lowrank":
            out = None
            for name, w in mode[1]:
                f = self.factor(name, module)
                if f is None:
                    continue
                a, b = f
                y = w * ((x.to(a.dtype) @ a.t()) @ b.t())
                out = y if out is None else out + y
            return out
        if mode[0] == "ties":
            _, terms, p = mode
            f = self.factor(p, module)
            right = torch.zeros(shape, device=x.device) if f is None else f[1] @ f[0]
            left = self.left_trimmed(terms, module, x.device)
            if left is None:
                left = torch.zeros(shape, device=x.device)
            merged = ties_ste(left, right, self.density, self.ste)
            return F.linear(x, merged.to(x.dtype))
        raise ValueError(f"unknown mode {mode!r}")


class Holder:
    composer: Composer | None = None


class PatchedLinear(nn.Module):
    def __init__(self, base: nn.Linear, name: str, holder: Holder):
        super().__init__()
        self.base, self.name, self.holder = base, name, holder

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        c = self.holder.composer
        if c is None or c.mode is None:
            return y
        e = c.extra(self.name, x, (self.base.out_features, self.base.in_features))
        return y if e is None else y + e.to(y.dtype)


def patch_model(model, targets=DEFAULT_TARGETS) -> tuple[Holder, dict]:
    """Wraps every target Linear inside the decoder layers. Returns (holder, shapes[module] = (out, in))."""
    holder, shapes = Holder(), {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in targets and ".layers." in f".{name}":
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], PatchedLinear(mod, name, holder))
            shapes[name] = (mod.out_features, mod.in_features)
    if not shapes:
        raise ValueError("no target modules found to patch")
    return holder, shapes

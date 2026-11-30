"""Norm-matched and random-direction control updates (FP32, one module at a time).

A *reference* is a real composed update, written in compose.py key syntax:
    a1                                    one adapter's delta  (alpha/r) * B @ A
    sum(a1,a2,a3,a4)                      LINEAR: plain sum of deltas
    ties(a4,ties(a3,ties(a1,a2)))         sequential TIES (density from the config)

A *state* is one model to evaluate:  W = bf16( W0 + U_state ), U built per module in FP32.
Families of states (U = the reference's update on one module):
    base               U = 0
    real               U                                   (the reference itself)
    real_scaled        m * U                               (global multiplier; m < 0 flips the direction)
    norm_matched       U * ||T|| / ||U||                   (global: whole-model Frobenius norms)
                       U_m * ||T_m|| / ||U_m||             (per_module: every module separately)
                       T = another reference ("target")
    random_lowrank     m * ||U_m|| * G / ||G||,  G = B_r @ A_r, Gaussian factors of rank r = rank(U_m)
    spectrum_rotation  m * P' diag(s) Q'^T  with  U_m = P diag(s) Q^T  and P', Q' Haar-random orthonormal
Random draws depend only on (seed, module, rank, shape), never on the multiplier, so a dose-response
sweep of one seed scales one fixed random direction.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from ordering_experiment import compose  # noqa: E402

BASE = "base"
FAMILIES = ("base", "real", "real_scaled", "norm_matched", "random_lowrank", "spectrum_rotation")
CONTROL_FAMILIES = ("random_lowrank", "spectrum_rotation")   # random directions, compared to `real` at equal norm


# ---------------------------------------------------------------------------
# Expressions (compose.py key syntax <-> nested tuples)
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"\s*([A-Za-z0-9_\-]+|\(|\)|,)")


def parse(text: str, all_names: list[str]):
    """'ties(a4,ties(a3,a1))' -> canonical compose expression (sum members ordered, ties children sorted)."""
    tokens = _TOKEN.findall(text.replace(" ", ""))
    if "".join(tokens) != text.replace(" ", ""):
        raise ValueError(f"cannot parse expression '{text}'")
    pos = 0

    def node():
        nonlocal pos
        name = tokens[pos]
        pos += 1
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            children = [node()]
            while tokens[pos] == ",":
                pos += 1
                children.append(node())
            if tokens[pos] != ")":
                raise ValueError(f"expected ')' in '{text}'")
            pos += 1
            if name == "sum":
                if any(c[0] != "leaf" for c in children):
                    raise ValueError(f"sum() takes adapter names only: '{text}'")
                return compose.make_sum([c[1] for c in children], all_names)
            if name == "ties":
                if len(children) != 2:
                    raise ValueError(f"ties() takes exactly two arguments: '{text}'")
                return compose.make_ties(children[0], children[1])
            raise ValueError(f"unknown operator '{name}' in '{text}'")
        if name not in all_names:
            raise ValueError(f"unknown adapter '{name}' in '{text}' (known: {all_names})")
        return ("leaf", name)

    expr = node()
    if pos != len(tokens):
        raise ValueError(f"trailing text in '{text}'")
    return expr


def leaves(expr) -> set[str]:
    if expr[0] == "leaf":
        return {expr[1]}
    if expr[0] == "sum":
        return set(expr[1])
    return leaves(expr[1]) | leaves(expr[2])


def canonical(text: str, all_names: list[str]) -> str:
    return compose.key(parse(text, all_names))


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return f"{x:g}"


@dataclass
class StateSpec:
    family: str
    reference: str | None = None   # canonical key of the real update the state is built from
    multiplier: float = 1.0
    seed: int | None = None
    mode: str | None = None        # norm_matched: global / per_module
    target: str | None = None      # norm_matched: canonical key of the reference whose norm is matched
    rank: str | int | None = None  # random_lowrank: "match" or a fixed integer

    @property
    def key(self) -> str:
        if self.family == "base":
            return BASE
        if self.family == "real":
            return self.reference
        if self.family == "real_scaled":
            return f"scale[{_fmt(self.multiplier)}]({self.reference})"
        if self.family == "norm_matched":
            return f"match[{self.mode}->{self.target}]({self.reference})"
        if self.family == "random_lowrank":
            return f"rand[r={self.rank},s={self.seed},m={_fmt(self.multiplier)}]({self.reference})"
        if self.family == "spectrum_rotation":
            return f"rot[s={self.seed},m={_fmt(self.multiplier)}]({self.reference})"
        raise ValueError(self.family)

    def to_dict(self) -> dict:
        return {"key": self.key, "dir": state_dirname(self.key), **asdict(self)}


def state_dirname(key: str) -> str:
    """Base and real states use ordering_experiment's folder names (so tracked results can be reused);
    controls get a readable prefix plus a short hash (keys contain characters unfit for folder names)."""
    plain = key.replace("(", "_").replace(")", "").replace(",", "-")
    if re.fullmatch(r"[A-Za-z0-9_\-]+", plain) and len(plain) < 120:
        return plain
    readable = re.sub(r"[^A-Za-z0-9_\-.]+", "_", plain)[:80].strip("_")
    return f"{readable}__{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def _as_list(refs, all_refs: list[str]) -> list[str]:
    return list(all_refs) if refs == "all" else list(refs)


def build_plan(nc: dict, adapter_names: list[str]) -> tuple[dict[str, StateSpec], list[str]]:
    """Every state of the experiment from the `norm_controls` config section.

    Returns ({key: spec}, warnings). Specs that mention an adapter that is not available (e.g. the null
    adapter when it is disabled) are dropped with a warning."""
    warnings: list[str] = []
    names = list(adapter_names)

    def canon(text):
        return canonical(text, names)

    def usable(text) -> bool:
        try:
            parse(text, names)
            return True
        except ValueError as err:
            warnings.append(f"skipped '{text}': {err}")
            return False

    references = [canon(r) for r in nc["references"] if usable(r)]
    specs: list[StateSpec] = [StateSpec("base")] + [StateSpec("real", r) for r in references]
    fam = nc["families"]

    def block_refs(block):
        return [canon(r) for r in _as_list(block["references"], references) if usable(r)]

    if fam.get("real_scaled", {}).get("enabled"):
        for block in fam["real_scaled"]["blocks"]:
            for ref in block_refs(block):
                for m in block["multipliers"]:
                    specs.append(StateSpec("real", ref) if m == 1 else StateSpec("real_scaled", ref, float(m)))

    if fam.get("norm_matched", {}).get("enabled"):
        for pair in fam["norm_matched"]["pairs"]:
            if not (usable(pair["source"]) and usable(pair["target"])):
                continue
            src, tgt = canon(pair["source"]), canon(pair["target"])
            specs += [StateSpec("real", src), StateSpec("real", tgt)]  # both ends are always evaluated
            for mode in pair.get("modes", fam["norm_matched"]["modes"]):
                if mode not in ("global", "per_module"):
                    raise ValueError(f"norm_matched mode must be global or per_module, got {mode}")
                specs.append(StateSpec("norm_matched", src, mode=mode, target=tgt))

    for family in CONTROL_FAMILIES:
        cfg = fam.get(family, {})
        if not cfg.get("enabled"):
            continue
        for block in cfg["blocks"]:
            for ref in block_refs(block):
                for m in block.get("multipliers", [1.0]):
                    if m != 1:  # the matched real state of a dose-response point is always evaluated too
                        specs.append(StateSpec("real_scaled", ref, float(m)))
                    for seed in block["seeds"]:
                        rank = cfg.get("rank", "match") if family == "random_lowrank" else None
                        specs.append(StateSpec(family, ref, float(m), int(seed), rank=rank))

    plan: dict[str, StateSpec] = {}
    for spec in specs:
        plan.setdefault(spec.key, spec)
    return plan, warnings


def referenced_exprs(plan: dict[str, StateSpec]) -> set[str]:
    """Every real update the plan needs (references and norm-matching targets)."""
    out = set()
    for s in plan.values():
        if s.reference:
            out.add(s.reference)
        if s.target:
            out.add(s.target)
    return out


# ---------------------------------------------------------------------------
# Update math
# ---------------------------------------------------------------------------
def factors(expr, module: str, adapters: "compose.Adapters"):
    """(B, A) with U = B @ A for leaf / sum expressions (exact low-rank form); None for TIES."""
    if expr[0] == "ties":
        return None
    names = [expr[1]] if expr[0] == "leaf" else list(expr[1])
    bs, as_ = [], []
    for name in names:
        if module not in adapters.lora[name]:
            continue
        a, b, scale = adapters.lora[name][module]
        bs.append(scale * b.float())
        as_.append(a.float())
    out_f, in_f = adapters.shapes[module]
    if not bs:
        dev = adapters.device
        return torch.zeros(out_f, 0, device=dev), torch.zeros(0, in_f, device=dev)
    return torch.cat(bs, dim=1), torch.cat(as_, dim=0)


def structural_rank(expr, module: str, adapters) -> int:
    """Rank of the real update by construction: sum of LoRA ranks (capped) for LINEAR, full for TIES
    (magnitude trimming destroys the low-rank structure)."""
    out_f, in_f = adapters.shapes[module]
    f = factors(expr, module, adapters)
    r = min(out_f, in_f) if f is None else f[1].shape[0]
    return min(r, out_f, in_f)


def svd_of(expr, module: str, adapters, density: float):
    """Thin SVD (P, s, Q) of the real update, U = P diag(s) Q^T. Uses the factors when available
    (QR of B and A^T, then an R x R SVD), else a dense SVD."""
    f = factors(expr, module, adapters)
    if f is None:
        u = compose.evaluate(expr, module, adapters, density)
        p, s, qt = torch.linalg.svd(u, full_matrices=False)
        return p, s, qt.T
    b, a = f
    if b.shape[1] == 0:
        out_f, in_f = adapters.shapes[module]
        z = torch.zeros(0, device=b.device)
        return torch.zeros(out_f, 0, device=b.device), z, torch.zeros(in_f, 0, device=b.device)
    qb, rb = torch.linalg.qr(b)
    qa, ra = torch.linalg.qr(a.T)
    uc, s, vct = torch.linalg.svd(rb @ ra.T)
    return qb @ uc, s, qa @ vct.T


def _generator(seed: int, *parts) -> torch.Generator:
    digest = hashlib.sha256("|".join(str(p) for p in (seed, *parts)).encode()).digest()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & (2**63 - 1))


def haar_orthonormal(n: int, k: int, gen: torch.Generator) -> torch.Tensor:
    """n x k matrix with orthonormal columns, Haar distributed (QR of a Gaussian with the sign fix)."""
    g = torch.randn(n, k, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(g)
    return q * torch.where(torch.diagonal(r) >= 0, 1.0, -1.0)


def random_lowrank(shape, rank: int, norm: float, seed: int, module: str, device) -> torch.Tensor:
    """Gaussian factors B_r (out x r), A_r (r x in), product rescaled to Frobenius norm `norm`."""
    out_f, in_f = shape
    if rank <= 0 or norm == 0:
        return torch.zeros(shape, device=device)
    gen = _generator(seed, "lowrank", module, rank, out_f, in_f)
    b = torch.randn(out_f, rank, generator=gen).to(device)
    a = torch.randn(rank, in_f, generator=gen).to(device)
    g = b @ a
    return g * (norm / float(g.double().norm()))  # fp64 norms: fp32 reductions drift ~0.3% on big matrices


def spectrum_rotation(p, s, q, seed: int, module: str) -> torch.Tensor:
    """Same singular values s, Haar-random left/right singular vectors."""
    k = s.numel()
    if k == 0 or float(s.max()) == 0:
        return torch.zeros(p.shape[0], q.shape[0], device=s.device)
    gen = _generator(seed, "rotation", module, k, p.shape[0], q.shape[0])
    p2 = haar_orthonormal(p.shape[0], k, gen).to(s.device)
    q2 = haar_orthonormal(q.shape[0], k, gen).to(s.device)
    return (p2 * s) @ q2.T


class UpdateBuilder:
    """Builds U_state for one module; caches real updates and norms of the current module."""

    def __init__(self, adapters, density: float, all_names: list[str]):
        self.adapters = adapters
        self.density = density
        self.names = all_names
        self._global_norm_cache: dict[str, float] = {}

    def real(self, ref: str, module: str) -> torch.Tensor:
        return compose.evaluate(parse(ref, self.names), module, self.adapters, self.density)

    def global_norm(self, ref: str) -> float:
        """Whole-model Frobenius norm of a real update (cached; one pass over all modules)."""
        if ref not in self._global_norm_cache:
            sq = 0.0
            for module in self.adapters.modules():
                sq += float(self.real(ref, module).double().pow(2).sum())
            self._global_norm_cache[ref] = math.sqrt(sq)
        return self._global_norm_cache[ref]

    def update(self, spec: StateSpec, module: str) -> torch.Tensor:
        if spec.family == "base":
            return torch.zeros(self.adapters.shapes[module], device=self.adapters.device)
        if spec.family == "spectrum_rotation":
            p, s, q = svd_of(parse(spec.reference, self.names), module, self.adapters, self.density)
            return spec.multiplier * spectrum_rotation(p, s, q, spec.seed, module)
        u = self.real(spec.reference, module)
        if spec.family == "real":
            return u
        if spec.family == "real_scaled":
            return spec.multiplier * u
        if spec.family == "norm_matched":
            if spec.mode == "global":
                src = self.global_norm(spec.reference)
                return u * (self.global_norm(spec.target) / src if src > 0 else 0.0)
            n_u = float(u.double().norm())
            n_t = float(self.real(spec.target, module).double().norm())
            return u * (n_t / n_u) if n_u > 0 else u
        if spec.family == "random_lowrank":
            expr = parse(spec.reference, self.names)
            rank = structural_rank(expr, module, self.adapters) if spec.rank == "match" else int(spec.rank)
            rank = min(rank, *self.adapters.shapes[module])
            return spec.multiplier * random_lowrank(self.adapters.shapes[module], rank, float(u.double().norm()),
                                                    spec.seed, module, self.adapters.device)
        raise ValueError(f"unknown family {spec.family}")

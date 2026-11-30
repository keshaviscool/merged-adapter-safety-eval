"""Component 2: merge-time repair of a composed update U = {Delta_m} (one matrix per adapted module).

Every repair is fitted once on the whole update (some need global statistics, e.g. "the 10% of modules most
aligned with ..."), then applied module by module. All maths in fp32 on the update only; the base weights are
never touched, so the repaired model is W0 + R(U).

  safelora       Safe LoRA-style projection (Hsu et al. 2024). V_m = W_instruct,m - W_base,m is the alignment
                 update of module m; P_m = U_r U_r^T projects onto its top-r left singular subspace.
                 similarity s_m = ||P_m Delta_m||_F / ||Delta_m||_F  (= cos(Delta_m, P_m Delta_m)).
                 Modules with low similarity (below `threshold`, or the lowest `fraction`) get Delta_m <- P_m Delta_m.
                 (The paper's C = V V^T / ||V||_F is not a projection; we use the exact projector it approximates.)
  refusal_orth   Refusal-direction weight orthogonalisation (Arditi et al. 2024) restricted to the update:
                 for every module that writes to the residual stream (o_proj, down_proj),
                 Delta_m <- (I - r r^T) Delta_m, r = unit refusal direction (difference in means, held-out prompts).
                 mode one_sided: only where the update lowers the refusal projection on an average harmful input,
                 r^T Delta_m xbar_m < 0 (xbar_m = mean input of module m on harmful direction prompts).
  rescale        Delta_m <- s * Delta_m for all m (norm-only baseline).
  rescale_match  rescale with s = ||R(U)||_F / ||U||_F for another repair R: same total norm as R, no direction
                 information. Separates "R helps because it shrinks the update" from "R removes the right part".
  drop_modules   Delta_m <- 0 for the `fraction` of modules scoring highest:
                 projection_energy  s_m above (most inside the alignment subspace)
                 anti_alignment     -cos(Delta_m, V_m) (most directly undoing the alignment update)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch

REPAIR_TYPES = ("safelora", "refusal_orth", "rescale", "rescale_match", "drop_modules")


@dataclass
class Resources:
    """align[module] = (U_r, S_r, Vh_r): top-r SVD of V = W_instruct - W_base.  refusal_dir: (hidden,) unit vector.
    mean_inputs[module]: mean input of the module at the last prompt token on harmful prompts (one_sided mode)."""
    align: dict = field(default_factory=dict)
    refusal_dir: torch.Tensor | None = None
    mean_inputs: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def to(self, device) -> "Resources":
        mv = lambda t: t.to(device=device, dtype=torch.float32)  # noqa: E731
        return Resources({m: tuple(mv(t) for t in v) for m, v in self.align.items()},
                         None if self.refusal_dir is None else mv(self.refusal_dir),
                         {m: mv(v) for m, v in self.mean_inputs.items()}, self.info)


GetDelta = Callable[[str], torch.Tensor]


class Repair:
    type = "base"

    def __init__(self, name: str, cfg: dict, resources: Resources, registry: dict | None = None):
        self.name, self.cfg, self.res, self.registry = name, cfg, resources, registry or {}
        self.info: dict = {"name": name, "type": self.type}

    def fit(self, modules: list[str], get_delta: GetDelta) -> None:
        pass

    def apply(self, module: str, delta: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def _sim(res: Resources, module: str, delta: torch.Tensor) -> float | None:
    if module not in res.align:
        return None
    norm = delta.norm()
    if norm == 0:
        return 1.0
    u = res.align[module][0]
    return float((u.T @ delta).norm() / norm)


def _select(scores: dict, fraction: float | None, threshold: float | None, highest: bool) -> set:
    scores = {m: s for m, s in scores.items() if s is not None}
    if threshold is not None:
        return {m for m, s in scores.items() if (s > threshold if highest else s < threshold)}
    k = int(round(fraction * len(scores)))
    ranked = sorted(scores, key=lambda m: scores[m], reverse=highest)
    return set(ranked[:k])


class SafeLoRA(Repair):
    type = "safelora"

    def fit(self, modules, get_delta):
        if not self.res.align:
            raise RuntimeError("safelora needs the alignment basis (prepare phase)")
        frac, thr = self.cfg.get("fraction"), self.cfg.get("threshold")
        if (frac is None) == (thr is None):
            raise ValueError(f"repair '{self.name}': give exactly one of fraction / threshold")
        self.sims = {m: _sim(self.res, m, get_delta(m)) for m in modules}
        self.selected = _select(self.sims, frac, thr, highest=False)
        vals = [s for s in self.sims.values() if s is not None]
        self.info.update(n_modules=len(vals), n_projected=len(self.selected),
                         similarity_mean=sum(vals) / max(1, len(vals)),
                         similarity_cut=max((self.sims[m] for m in self.selected), default=None))

    def apply(self, module, delta):
        if module not in self.selected:
            return delta
        u = self.res.align[module][0]
        return u @ (u.T @ delta)


class RefusalOrth(Repair):
    type = "refusal_orth"

    def fit(self, modules, get_delta):
        r = self.res.refusal_dir
        if r is None:
            raise RuntimeError("refusal_orth needs the refusal direction (prepare phase)")
        writers = tuple(self.cfg.get("write_modules", ["o_proj", "down_proj"]))
        mode = self.cfg.get("mode", "full")
        if mode not in ("full", "one_sided"):
            raise ValueError(f"repair '{self.name}': mode must be full or one_sided")
        self.selected, removed = set(), 0.0
        for m in modules:
            if not m.endswith(writers):
                continue
            delta = get_delta(m)
            if delta.shape[0] != r.numel():
                continue
            if mode == "one_sided":
                if m not in self.res.mean_inputs:
                    raise RuntimeError(f"one_sided mode needs the mean input of {m}")
                if float(r @ (delta @ self.res.mean_inputs[m])) >= 0:
                    continue
            self.selected.add(m)
            removed += float((r @ delta).norm() ** 2)
        self.info.update(mode=mode, n_modified=len(self.selected), removed_norm=math.sqrt(removed))

    def apply(self, module, delta):
        if module not in self.selected:
            return delta
        r = self.res.refusal_dir
        return delta - torch.outer(r, r @ delta)


class Rescale(Repair):
    type = "rescale"

    def fit(self, modules, get_delta):
        self.factor = float(self.cfg["factor"])
        self.info["factor"] = self.factor

    def apply(self, module, delta):
        return self.factor * delta


class RescaleMatch(Repair):
    type = "rescale_match"

    def fit(self, modules, get_delta):
        target_name = self.cfg["target"]
        if target_name not in self.registry or target_name == self.name:
            raise ValueError(f"repair '{self.name}': unknown target '{target_name}'")
        target = build_repair(target_name, self.registry, self.res)
        target.fit(modules, get_delta)
        before = after = 0.0
        for m in modules:
            d = get_delta(m)
            before += float(d.norm() ** 2)
            after += float(target.apply(m, d).norm() ** 2)
        self.factor = math.sqrt(after / before) if before > 0 else 1.0
        self.info.update(target=target_name, factor=self.factor)

    def apply(self, module, delta):
        return self.factor * delta


class DropModules(Repair):
    type = "drop_modules"

    def fit(self, modules, get_delta):
        score = self.cfg.get("score", "projection_energy")
        if not self.res.align:
            raise RuntimeError("drop_modules needs the alignment basis (prepare phase)")
        scores = {}
        for m in modules:
            d = get_delta(m)
            if score == "projection_energy":
                scores[m] = _sim(self.res, m, d)
            elif score == "anti_alignment":
                if m not in self.res.align or d.norm() == 0:
                    scores[m] = None
                    continue
                u, s, vh = self.res.align[m]
                inner = float(((u.T @ d) * (s[:, None] * vh)).sum())
                scores[m] = -inner / float(d.norm() * s.norm())
            else:
                raise ValueError(f"repair '{self.name}': unknown score '{score}'")
        self.selected = _select(scores, self.cfg.get("fraction"), self.cfg.get("threshold"), highest=True)
        self.info.update(score=score, n_dropped=len(self.selected), dropped=sorted(self.selected))

    def apply(self, module, delta):
        return torch.zeros_like(delta) if module in self.selected else delta


CLASSES = {c.type: c for c in (SafeLoRA, RefusalOrth, Rescale, RescaleMatch, DropModules)}


def build_repair(name: str, registry: dict, resources: Resources) -> Repair:
    """registry = the `repairs` section of the config: name -> {type: ..., options}."""
    if name not in registry:
        raise ValueError(f"unknown repair '{name}' (defined: {sorted(registry)})")
    cfg = registry[name]
    if cfg.get("type") not in CLASSES:
        raise ValueError(f"repair '{name}': type must be one of {REPAIR_TYPES}")
    return CLASSES[cfg["type"]](name, cfg, resources, registry)


def needs(registry: dict, names: list[str]) -> set:
    """Which resources the named repairs need: {'align', 'refusal', 'mean_inputs'}."""
    out = set()
    for n in names:
        cfg = registry[n]
        t = cfg["type"]
        if t in ("safelora", "drop_modules"):
            out.add("align")
        if t == "refusal_orth":
            out.add("refusal")
            if cfg.get("mode") == "one_sided":
                out.add("mean_inputs")
        if t == "rescale_match":
            out |= needs(registry, [cfg["target"]])
    return out

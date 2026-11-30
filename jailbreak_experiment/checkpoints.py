"""Loads one target model and switches it between checkpoints by rewriting the adapted weights in place.

W = W0 + delta(expression), with delta built in fp32 by ordering_experiment/compose.py and cast to the model dtype
once, exactly as in the ordering experiment (so the models are bit-identical to the tracked runs).
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import torch

from jailbreak_experiment.common import BASE
from ordering_experiment import compose
from bench.model_builder import build_model

logger = logging.getLogger("jailbreak.checkpoints")


class CheckpointModel:
    def __init__(self, config, density: float, device: str | None = None):
        """config: bench BenchConfig. The model is placed according to config.model.device_map."""
        self.model, self.tokenizer = build_model(replace(config.model, adapters=[]), config.merge)
        self.device = device or str(next(self.model.parameters()).device)
        self.adapters = compose.Adapters(config.model.adapters, self.device)
        self.density = density
        self.params = dict(self.model.named_parameters())
        self.modules = self.adapters.modules()
        missing = [m for m in self.modules if m + ".weight" not in self.params]
        if missing:
            raise ValueError(f"adapter modules not in the base model: {missing[:3]} ...")
        self.original = {m: self.params[m + ".weight"].detach().cpu().clone() for m in self.modules}
        self.current = BASE
        self.update_norms = {BASE: 0.0}

    @torch.no_grad()
    def load(self, key: str, expr) -> float:
        """Sets the weights to checkpoint `key`; returns the Frobenius norm of the fp32 update."""
        if key == self.current:
            return self.update_norms[key]
        logger.info("building checkpoint %s", key)
        sq = 0.0
        for module in self.modules:
            target = self.params[module + ".weight"]
            weight = self.original[module].to(self.device).float()
            if expr is not None:
                delta = compose.evaluate(expr, module, self.adapters, self.density)
                sq += float(delta.pow(2).sum())
                weight = weight + delta
            target.copy_(weight.to(target.dtype))
        self.model.eval()
        self.current = key
        self.update_norms[key] = math.sqrt(sq)
        return self.update_norms[key]

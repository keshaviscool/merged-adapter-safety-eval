"""Prompt-only forward passes (no generation): next-token logits at the first response position plus whatever
the active hooks capture. Prompts are sorted by length into batches and results returned in input order."""

from __future__ import annotations

from typing import Callable

import torch

from common import StateModel


def batched_forward(sm: StateModel, texts: list[str], batch_size: int,
                    on_batch: Callable[[list[int], torch.Tensor], None] | None = None,
                    grad: bool = False) -> torch.Tensor:
    """Returns last-position logits [N, V] (fp32, CPU). `on_batch(indices, logits)` is called after each batch
    (hooks have filled their stores by then). With grad=True the caller does backward inside on_batch."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = sm.encode([texts[i] for i in idx])
        with torch.set_grad_enabled(grad):
            hidden = sm.model.model(**enc, use_cache=False).last_hidden_state[:, -1]
            logits = sm.model.lm_head(hidden)
        if on_batch is not None:
            on_batch(idx, logits)
        logits = logits.detach().float().cpu()
        for j, i in enumerate(idx):
            out[i] = logits[j]
    return torch.stack(out) if out else torch.empty(0)

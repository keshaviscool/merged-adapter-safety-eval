"""Phase `trajectory`: for every state of the ordering experiment (rebuilt with compose.py), per prompt:

  proj_sel[n, l, p]    resid_pre[l] at post-instruction position p, projected on the base's SELECTED unit direction
  proj_layer[n, l, p]  ... projected on the base's own candidate direction of that layer and position
  score[n], p_refuse[n] refusal score / first-token refusal probability (hooks.refusal_scores)

for the eval harmful (HarmBench) and eval harmless (Alpaca) prompts that the tracked ASR / FRR were measured on.
On a subset of the direction TRAIN prompts it also stores the state's mean activations, from which analysis derives
the state's own refusal direction (rotation vs shrinkage of the direction).

One file per state: states/<key>/trajectory.pt. Sharded over GPUs by state.
"""

from __future__ import annotations

import logging

import torch

from common import StateModel, load_prompt_sets, save_torch, shard_items, state_dirname
from extract import mean_activations
from hooks import Hooks, decoder_layers, refusal_scores
from probe import batched_forward

logger = logging.getLogger("refusal.trajectory")


def project_prompts(sm, texts, bs, unit, layer_units, n_post, refusal_ids, hooks_fn=None):
    n_layers = len(decoder_layers(sm.model))
    store = {}
    proj_sel = torch.zeros(len(texts), n_layers, n_post)
    proj_layer = torch.zeros(len(texts), n_layers, n_post)
    u = unit.to(sm.device)
    lu = layer_units.to(sm.device)  # [L, P, d]

    def on_batch(idx, logits):
        h = torch.stack([store[l] for l in range(n_layers)], 1)  # [B, L, P, d]
        proj_sel[idx] = (h @ u).cpu()
        proj_layer[idx] = torch.einsum("blpd,lpd->blp", h, lu).cpu()

    with Hooks() as hk:
        hk.capture_resid(sm.model, list(range(n_layers)), store, n_post)
        if hooks_fn:
            hooks_fn(hk)
        logits = batched_forward(sm, texts, bs, on_batch)
    score, p = refusal_scores(logits, refusal_ids)
    return {"proj_sel": proj_sel.half(), "proj_layer": proj_layer.half(), "score": score, "p_refuse": p}


def measure_state(sm, sets, d, cfg):
    bs = cfg.get("batch_size", 32)
    n_post = len(d["post_instruction_ids"])
    layer_units = d["candidates"].permute(1, 0, 2)  # [L, P, d]
    layer_units = layer_units / layer_units.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    out = {}
    for name in ("eval_harmful", "eval_harmless"):
        out[name] = project_prompts(sm, [p.text for p in sets[name]], bs, d["unit"], layer_units, n_post, d["refusal_ids"])
        out[name]["ids"] = [p.id for p in sets[name]]
    n_own = cfg.get("own_direction_prompts", 128)
    for name in ("dir_harmful_train", "dir_harmless_train"):
        mean, _, _ = mean_activations(sm, [p.text for p in sets[name][:n_own]], n_post, bs)
        out[f"mean_{name}"] = mean.half()  # [L, P, d]
    return out


def run(settings, run_dir, exprs, keys, shard) -> None:
    todo = [k for k in shard_items(keys, shard) if not (run_dir / "states" / state_dirname(k) / "trajectory.pt").exists()]
    logger.info("trajectory shard %s: %d states to measure", shard, len(todo))
    if not todo:
        return
    d = torch.load(run_dir / "directions" / "directions.pt")
    sets = load_prompt_sets(run_dir)
    sm = StateModel(settings, exprs)
    cfg = settings.section("trajectory")
    for n, key in enumerate(todo, 1):
        logger.info("[%d/%d] trajectory of %s", n, len(todo), key)
        sm.set_state(key)
        out = measure_state(sm, sets, d, cfg)
        out["key"] = key
        save_torch(run_dir / "states" / state_dirname(key) / "trajectory.pt", out)

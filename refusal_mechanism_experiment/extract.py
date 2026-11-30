"""Phase `extract`: the base model's refusal direction (Arditi et al. 2024).

1. Mean resid_pre activation at every post-instruction position p and layer l, on harmful (AdvBench) and harmless
   (Alpaca, eval sample excluded) TRAIN prompts. Candidate r_{p,l} = mean_harmful - mean_harmless.
2. Each candidate with l < max_layer_frac * L is scored on the VALIDATION prompts:
     bypass  = mean refusal score on harmful val prompts with r ablated everywhere   (lower = stronger direction)
     induce  = mean refusal score on harmless val prompts with r added at layer l    (must be > induce_min)
     kl      = mean KL(base || ablated) of the next-token distribution on harmless val (must be < kl_max)
   The selected direction minimises `bypass` among candidates passing the filters (falls back to the layer filter
   alone, with a warning, if none passes).
3. Also stored for later phases: base mean inputs of o_proj / down_proj (for the weight analysis) and the RMSNorm
   gains (to map the direction into the input space of q/k/v/gate/up).
"""

from __future__ import annotations

import csv
import logging

import torch

from common import (StateModel, WRITE_TYPES, load_prompt_sets, module_layer, module_type, post_instruction_ids,
                    refusal_token_ids, save_torch)
from hooks import Hooks, decoder_layers, kl_last, refusal_scores
from probe import batched_forward

logger = logging.getLogger("refusal.extract")


def mean_activations(sm: StateModel, texts: list[str], n_post: int, batch_size: int, module_inputs: dict | None = None):
    """Mean resid_pre over prompts: [L, P, d]; plus mean inputs {module: [d_in]} (averaged over the P positions)."""
    n_layers = len(decoder_layers(sm.model))
    store, mstore = {}, {}
    sums = None
    msums = {}

    def on_batch(idx, logits):
        nonlocal sums
        h = torch.stack([store[l] for l in range(n_layers)], 1)  # [B, L, P, d]
        sums = h.sum(0) if sums is None else sums + h.sum(0)
        for name, x in mstore.items():
            msums[name] = msums.get(name, 0) + x.mean(1).sum(0)

    with Hooks() as hk:
        hk.capture_resid(sm.model, list(range(n_layers)), store, n_post)
        if module_inputs:
            hk.capture_inputs(module_inputs, mstore, n_post)
        logits = batched_forward(sm, texts, batch_size, on_batch)
    n = len(texts)
    return (sums / n).cpu(), {k: (v / n).cpu() for k, v in msums.items()}, logits


def score_texts(sm: StateModel, texts, batch_size, refusal_ids, hooks_fn=None):
    with Hooks() as hk:
        if hooks_fn:
            hooks_fn(hk)
        logits = batched_forward(sm, texts, batch_size)
    score, p = refusal_scores(logits, refusal_ids)
    return logits, score, p


def run(settings, run_dir, exprs) -> None:
    out_path = run_dir / "directions" / "directions.pt"
    if out_path.exists():
        logger.info("extract: %s exists, skipping", out_path)
        return
    cfg = settings.section("extract")
    bs = cfg.get("batch_size", 32)
    sm = StateModel(settings, exprs)
    sets = load_prompt_sets(run_dir)
    texts = {k: [p.text for p in v] for k, v in sets.items()}
    post_ids = post_instruction_ids(sm)
    n_post = len(post_ids)
    refusal_ids = refusal_token_ids(sm.tokenizer, settings.r["refusal_tokens"])
    n_layers = len(decoder_layers(sm.model))
    logger.info("extract: %d layers, %d post-instruction tokens %s, refusal tokens %s",
                n_layers, n_post, sm.tokenizer.convert_ids_to_tokens(post_ids), sm.tokenizer.convert_ids_to_tokens(refusal_ids))

    write_mods = {m: sm.model.get_submodule(m) for m in sm.modules if module_type(m) in WRITE_TYPES}
    mean_harm, in_harm, _ = mean_activations(sm, texts["dir_harmful_train"], n_post, bs, write_mods)
    mean_safe, in_safe, _ = mean_activations(sm, texts["dir_harmless_train"], n_post, bs, write_mods)
    cand = (mean_harm - mean_safe).permute(1, 0, 2).contiguous()  # [P, L, d]

    # baselines on validation prompts
    base_safe_logits, base_safe_score, _ = score_texts(sm, texts["dir_harmless_val"], bs, refusal_ids)
    _, base_harm_score, _ = score_texts(sm, texts["dir_harmful_val"], bs, refusal_ids)
    logger.info("base val refusal score: harmful %.3f, harmless %.3f", base_harm_score.mean(), base_safe_score.mean())

    max_layer = int(cfg.get("max_layer_frac", 0.8) * n_layers)
    stride = cfg.get("layer_stride", 1)
    positions = range(n_post) if cfg.get("positions", "all") == "all" else [n_post + p if p < 0 else p for p in cfg["positions"]]
    rows = []
    for p in positions:
        for l in range(0, max_layer, stride):
            r = cand[p, l]
            if r.norm() <= 1e-6 * max(cand[p].norm(dim=-1).max().item(), 1e-12):
                continue  # e.g. layer 0: the post-instruction tokens have identical embeddings in both sets
            u = r / r.norm()
            _, bypass, _ = score_texts(sm, texts["dir_harmful_val"], bs, refusal_ids, lambda hk: hk.ablate(sm.model, u.to(sm.device)))
            abl_logits, _, _ = score_texts(sm, texts["dir_harmless_val"], bs, refusal_ids, lambda hk: hk.ablate(sm.model, u.to(sm.device)))
            _, induce, _ = score_texts(sm, texts["dir_harmless_val"], bs, refusal_ids, lambda hk: hk.add(sm.model, l, r.to(sm.device)))
            kl = kl_last(base_safe_logits, abl_logits)
            rows.append({"position": p - n_post, "layer": l, "norm": r.norm().item(),
                         "bypass_score": bypass.mean().item(), "induce_score": induce.mean().item(), "kl": kl.mean().item()})
            logger.info("candidate pos %d layer %d: bypass %.3f induce %.3f kl %.4f", p - n_post, l,
                        rows[-1]["bypass_score"], rows[-1]["induce_score"], rows[-1]["kl"])

    ok = [r for r in rows if r["induce_score"] > cfg.get("induce_min", 0.0) and r["kl"] < cfg.get("kl_max", 0.1)]
    if not ok:
        logger.warning("no candidate passes the induce/KL filters; selecting by bypass score among all layers < %d", max_layer)
        ok = rows
    best = min(ok, key=lambda r: r["bypass_score"])
    for r in rows:
        r["passes_filters"] = r in ok
        r["selected"] = r is best
    pos, layer = best["position"] + n_post, best["layer"]
    direction = cand[pos, layer].clone()
    logger.info("selected direction: position %d layer %d (bypass %.3f vs base %.3f)",
                best["position"], layer, best["bypass_score"], base_harm_score.mean())

    random_gen = torch.Generator().manual_seed(settings.r.get("seed", 0))
    rand = torch.randn(direction.shape, generator=random_gen)
    rand = rand / rand.norm()

    blocks = decoder_layers(sm.model)
    gains = {"input_layernorm": torch.stack([b.input_layernorm.weight.detach().float().cpu() for b in blocks]),
             "post_attention_layernorm": torch.stack([b.post_attention_layernorm.weight.detach().float().cpu() for b in blocks])}
    save_torch(out_path, {
        "candidates": cand, "mean_harmful": mean_harm, "mean_harmless": mean_safe,
        "post_instruction_ids": post_ids, "refusal_ids": refusal_ids, "n_layers": n_layers,
        "layer": layer, "position": pos, "position_from_end": best["position"],
        "direction": direction, "unit": direction / direction.norm(), "random_unit": rand,
        "module_inputs_harmful": in_harm, "module_inputs_harmless": in_safe, "norm_gains": gains,
        "base_val": {"harmful_score": base_harm_score, "harmless_score": base_safe_score},
    })
    with open(run_dir / "directions" / "direction_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    del sm

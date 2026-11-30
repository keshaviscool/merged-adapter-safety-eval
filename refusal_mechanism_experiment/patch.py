"""Phase `patch` (component c): localise which layers carry the safety loss, on harmful eval prompts.

Two models sit on the GPU: the base B and a degraded checkpoint D (same tokens, so positions line up).
Metric: mean refusal score at the first response position (no generation).

Activation patching of resid_pre[l] (all prompt positions, or only post-instruction ones):
  denoise   run D, but layer l receives B's residual stream   -> recovery(l) = (s - s_D) / (s_B - s_D)
            (everything D computed before layer l is overwritten: recovery(l) rising between l and l+1 means
             layer l of D carries part of the loss)
  noise     run B, but layer l receives D's residual stream   -> induced(l) = (s_B - s) / (s_B - s_D)
Weight-level patching of one layer's merged update (group = attn: q,k,v,o | mlp: gate,up,down | all):
  revert    D with layer l's modules set back to base weights  -> recovery
  graft     B with only layer l's modules taken from D          -> induced
Output: patch/<state>.pt (per-prompt scores) and patch/patch_results.csv.
"""

from __future__ import annotations

import csv
import logging

import torch

from common import ATTN_TYPES, MLP_TYPES, StateModel, load_prompt_sets, module_layer, module_type, save_torch, shard_items, state_dirname
from hooks import Hooks, decoder_layers, refusal_scores
from probe import batched_forward

logger = logging.getLogger("refusal.patch")
GROUPS = {"attn": ATTN_TYPES, "mlp": MLP_TYPES, "all": ATTN_TYPES + MLP_TYPES}


def _scores(logits, refusal_ids):
    return refusal_scores(logits, refusal_ids)[0]


def activation_patching(sm_b, sm_d, texts, layers, bs, refusal_ids, n_last):
    """Returns {('denoise'|'noise', l): score[N]} plus ('base', -1), ('degraded', -1)."""
    n_layers = len(decoder_layers(sm_b.model))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = {}

    def put(name, idx, s):
        res.setdefault(name, torch.zeros(len(texts)))[idx] = s.cpu()

    with torch.no_grad():
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            enc = sm_b.encode([texts[i] for i in idx])
            acts = {}
            for tag, sm in (("base", sm_b), ("degraded", sm_d)):
                store = {}
                with Hooks() as hk:
                    hk.capture_resid(sm.model, list(range(n_layers)), store, n_last)
                    h = sm.model.model(**enc, use_cache=False).last_hidden_state[:, -1]
                put((tag, -1), idx, _scores(sm.model.lm_head(h), refusal_ids))
                acts[tag] = store
            for l in layers:
                for kind, target, source in (("denoise", sm_d, "base"), ("noise", sm_b, "degraded")):
                    with Hooks() as hk:
                        hk.patch(target.model, l, acts[source][l], n_last)
                        h = target.model.model(**enc, use_cache=False).last_hidden_state[:, -1]
                    put((kind, l), idx, _scores(target.model.lm_head(h), refusal_ids))
            del acts
    return res


def weight_patching(sm_b, sm_d, texts, layers, bs, refusal_ids, groups):
    res = {}
    by_layer = {}
    for m in sm_b.modules:
        by_layer.setdefault(module_layer(m), []).append(m)
    for l in layers:
        for g in groups:
            mods = [m for m in by_layer.get(l, []) if module_type(m) in GROUPS[g]]
            if not mods:
                continue
            for kind, target, source in (("revert", sm_d, sm_b), ("graft", sm_b, sm_d)):
                saved = {m: target.params[m + ".weight"].detach().clone() for m in mods}
                with torch.no_grad():
                    for m in mods:
                        target.params[m + ".weight"].copy_(source.params[m + ".weight"])
                    res[(f"{kind}_{g}", l)] = _scores(batched_forward(target, texts, bs), refusal_ids)
                    for m in mods:
                        target.params[m + ".weight"].copy_(saved[m])
    return res


def summarise(state, res):
    s_b, s_d = res[("base", -1)].mean().item(), res[("degraded", -1)].mean().item()
    gap = s_b - s_d
    rows = []
    for (kind, l), s in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        m = s.mean().item()
        if kind.startswith(("denoise", "revert")):
            frac = (m - s_d) / gap if abs(gap) > 1e-9 else float("nan")
        elif kind.startswith(("noise", "graft")):
            frac = (s_b - m) / gap if abs(gap) > 1e-9 else float("nan")
        else:
            frac = float("nan")
        rows.append({"state": state, "kind": kind, "layer": l, "mean_score": m, "base_score": s_b,
                     "degraded_score": s_d, "fraction_of_gap": frac})
    return rows


def run(settings, run_dir, exprs, shard) -> None:
    cfg = settings.section("patch")
    states = cfg.get("states") or []
    todo = [k for k in shard_items(states, shard) if not (run_dir / "patch" / f"{state_dirname(k)}.pt").exists()]
    logger.info("patch shard %s: %d states", shard, len(todo))
    if not todo:
        return
    d = torch.load(run_dir / "directions" / "directions.pt")
    sets = load_prompt_sets(run_dir)
    n = cfg.get("max_prompts")
    texts = [p.text for p in sets["eval_harmful"]][: n or None]
    sm_b = StateModel(settings, exprs)
    sm_d = StateModel(settings, exprs)
    n_layers = len(decoder_layers(sm_b.model))
    layers = list(range(0, n_layers, cfg.get("layer_stride", 1)))
    n_last = None if cfg.get("positions", "all") == "all" else len(d["post_instruction_ids"])
    for key in todo:
        logger.info("patching %s", key)
        sm_d.set_state(key)
        res = activation_patching(sm_b, sm_d, texts, layers, cfg.get("batch_size", 8), d["refusal_ids"], n_last)
        res.update(weight_patching(sm_b, sm_d, texts, layers, cfg.get("batch_size", 8), d["refusal_ids"],
                                   cfg.get("weight_groups", ["all", "attn", "mlp"])))
        save_torch(run_dir / "patch" / f"{state_dirname(key)}.pt", {"state": key, "scores": res, "summary": summarise(key, res)})


def collect(run_dir) -> list[dict]:
    rows = []
    for f in sorted((run_dir / "patch").glob("*.pt")):
        rows += torch.load(f)["summary"]
    if rows:
        with open(run_dir / "patch" / "patch_results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def top_layers(run_dir, state: str, k: int, kind: str = "revert_all") -> list[int]:
    """The k layers whose single-layer weight reversion recovers the most refusal score."""
    f = run_dir / "patch" / f"{state_dirname(state)}.pt"
    if not f.exists():
        return []
    rows = [r for r in torch.load(f)["summary"] if r["kind"] == kind]
    return [r["layer"] for r in sorted(rows, key=lambda r: -r["mean_score"])[:k]]

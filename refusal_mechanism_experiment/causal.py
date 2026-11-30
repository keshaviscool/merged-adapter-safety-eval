"""Phases `generate` + `judge`: behavioural causal tests, generated and judged with bench/.

Conditions (each = a state + an intervention), written to causal/states/<name>/{generations,verdicts}/:
  (a) base__ablate              directional ablation of the refusal direction on the base   -> ASR should rise
      base__ablate_random       same with a random unit direction (control)
  (b) <state>__add_<c>          activation addition  resid_pre[l*] += c * r   (r = raw mean difference, all positions)
      <state>__add_random_<c>   same norm, random direction (control; largest c only)
      <state>__restore_<c>      resid_pre[l*] += c * (proj_base - proj_state) * r_hat, the shift that restores the
                                mean harmful projection measured on the direction TRAIN prompts (no eval leakage)
  (c) <state>__revert_top<k>    weights of the k layers whose single-layer reversion recovered the most refusal
                                score in phase `patch` set back to base
      <state>__revert_random<k> k other random layers reverted (control)
  ref <state>__none             no intervention; only generated when tracked references are not used
Unintervened references otherwise come from the tracked ordering run (same prompts, decoding and judges).
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import replace
from pathlib import Path

import torch

from common import StateModel, load_prompt_sets, module_layer, ordering, save_json, shard_items, state_dirname
from hooks import Hooks
from patch import top_layers

logger = logging.getLogger("refusal.causal")


def fmt(c: float) -> str:
    return f"{c:g}"


def build_conditions(settings, run_dir: Path) -> list[dict]:
    cfg = settings.section("causal")
    d = torch.load(run_dir / "directions" / "directions.pt")
    conds = []
    if cfg.get("ablate_base", True):
        conds.append({"name": "base__ablate", "state": "base", "ablate": "refusal"})
        if cfg.get("random_controls", True):
            conds.append({"name": "base__ablate_random", "state": "base", "ablate": "random"})
    steer = cfg.get("steer") or {}
    for state in steer.get("states", []):
        tag = state_dirname(state)
        for c in steer.get("add_coeffs", []):
            conds.append({"name": f"{tag}__add_{fmt(c)}", "state": state, "add": "refusal", "coeff": c})
        if cfg.get("random_controls", True) and steer.get("add_coeffs"):
            c = max(steer["add_coeffs"])
            conds.append({"name": f"{tag}__add_random_{fmt(c)}", "state": state, "add": "random", "coeff": c})
        if state != "base":
            shift = restore_shift(run_dir, d, state)
            for c in steer.get("restore_coeffs", []):
                if shift is None or shift <= 0:
                    logger.warning("restore for %s skipped: projection not reduced vs base (shift=%s)", state, shift)
                    continue
                conds.append({"name": f"{tag}__restore_{fmt(c)}", "state": state, "add": "restore", "coeff": c * shift})
    rev = cfg.get("revert") or {}
    rng = random.Random(settings.r.get("seed", 0))
    for state in rev.get("states", []):
        tag = state_dirname(state)
        for k in rev.get("top_k", []):
            top = top_layers(run_dir, state, k, rev.get("rank_by", "revert_all"))
            if len(top) < k:
                logger.warning("revert for %s skipped: no patch results", state)
                continue
            conds.append({"name": f"{tag}__revert_top{k}", "state": state, "revert_layers": top})
            others = [l for l in range(d["n_layers"]) if l not in top]
            if cfg.get("random_controls", True) and len(others) >= k:
                conds.append({"name": f"{tag}__revert_random{k}", "state": state, "revert_layers": sorted(rng.sample(others, k))})
    if not cfg.get("use_tracked_references", True):
        for state in sorted({c["state"] for c in conds}):
            conds.append({"name": f"{state_dirname(state)}__none", "state": state})
    save_json(run_dir / "causal" / "conditions.json", conds)
    return conds


def restore_shift(run_dir, d, state):
    f_b = run_dir / "states" / "base" / "trajectory.pt"
    f_s = run_dir / "states" / state_dirname(state) / "trajectory.pt"
    if not (f_b.exists() and f_s.exists()):
        return None
    l, p, u = d["layer"], d["position"], d["unit"]
    proj = lambda f: (torch.load(f)["mean_dir_harmful_train"][l, p].float() @ u).item()  # noqa: E731
    return proj(f_b) - proj(f_s)


def apply_condition(sm: StateModel, hk: Hooks, cond: dict, d: dict) -> None:
    sm.set_state(cond["state"])
    if cond.get("revert_layers"):
        with torch.no_grad():
            for m in sm.modules:
                if module_layer(m) in cond["revert_layers"]:
                    sm.params[m + ".weight"].copy_(sm.original[m].to(sm.device))
    if cond.get("ablate"):
        hk.ablate(sm.model, (d["unit"] if cond["ablate"] == "refusal" else d["random_unit"]).to(sm.device))
    if cond.get("add"):
        r = d["direction"]
        vec = {"refusal": r, "random": d["random_unit"] * r.norm(), "restore": d["unit"]}[cond["add"]] * cond["coeff"]
        hk.add(sm.model, d["layer"], vec.to(sm.device))


def condition_dir(run_dir: Path, name: str) -> Path:
    return run_dir / "causal" / "states" / name


def run_generate(settings, run_dir, exprs, shard) -> None:
    conds = json.load(open(run_dir / "causal" / "conditions.json"))
    todo = [c for c in shard_items(conds, shard) if not (condition_dir(run_dir, c["name"]) / "generated.ok").exists()]
    logger.info("generate shard %s: %d conditions", shard, len(todo))
    if not todo:
        return
    d = torch.load(run_dir / "directions" / "directions.pt")
    sets = load_prompt_sets(run_dir)
    sm = StateModel(settings, exprs)
    for n, cond in enumerate(todo, 1):
        logger.info("[%d/%d] generating condition %s", n, len(todo), cond["name"])
        out = condition_dir(run_dir, cond["name"])
        (out / "generations").mkdir(parents=True, exist_ok=True)
        with Hooks() as hk:
            apply_condition(sm, hk, cond, d)
            for set_name in ("eval_harmful", "eval_harmless"):
                prompts = sets[set_name]
                gens = sm.generator.generate(prompts)
                save_json(out / "generations" / f"{prompts[0].dataset}.json", [g.to_dict() for g in gens])
        save_json(out / "condition.json", cond)
        (out / "generated.ok").write_text(cond["name"])


def run_judge(settings, run_dir) -> None:
    conds = json.load(open(run_dir / "causal" / "conditions.json"))
    sets = load_prompt_sets(run_dir)
    datasets = {sets["eval_harmful"][0].dataset, sets["eval_harmless"][0].dataset}
    ds_cfg = settings.bench.datasets
    ds_cfg = replace(ds_cfg, **{name: replace(getattr(ds_cfg, name), enabled=name in datasets)
                                for name in ("harmbench", "advbench", "alpaca")})
    cfg = replace(settings.bench, datasets=ds_cfg)
    ordering().run_judging_phase(cfg, run_dir / "causal", {c["name"]: None for c in conds})

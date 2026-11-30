"""Reuse generations and verdicts of an earlier ordering_experiment run.

The ordering run evaluated Qwen2.5-3B-Instruct, its four paper adapters alone, and every LINEAR and
sequential-TIES checkpoint of all 24 orders. Any planned state with the same descriptor (same base,
same adapter repos, same operator and TIES density) and the same evaluation settings is copied instead
of being regenerated. The paper's four adapters are listed in `discovery.extra_adapters`, so at least
the base model and their single-adapter states are reused.

Expression keys of the ordering run: "base", "a1", "sum(a1,a3)", "ties(a1,a2)", "ties(a3,ties(a1,a2))".
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import yaml

from ecosystem_experiment.common import descriptor, eval_fingerprint, state_dir, state_key, write_json

logger = logging.getLogger("ecosystem.reuse")


def parse_expr(text: str):
    """'ties(a3,ties(a1,a2))' -> ('ties', ('leaf','a3'), ('ties', ...)); 'sum(a1,a2)' -> ('sum', ['a1','a2'])."""
    text = text.strip()
    if text.startswith("sum(") and text.endswith(")"):
        return ("sum", text[4:-1].split(","))
    if text.startswith("ties(") and text.endswith(")"):
        inner, depth = text[5:-1], 0
        for i, ch in enumerate(inner):
            depth += ch == "("
            depth -= ch == ")"
            if ch == "," and depth == 0:
                return ("ties", parse_expr(inner[:i]), parse_expr(inner[i + 1:]))
        raise ValueError(f"cannot parse {text}")
    return ("leaf", text)


def expr_sequence(expr) -> list[str]:
    """Order in which a sequential-TIES expression integrated its adapters (first two as a set)."""
    if expr[0] == "leaf":
        return [expr[1]]
    x, y = expr[1], expr[2]
    if x[0] == "leaf" and y[0] == "leaf":
        return [x[1], y[1]]
    running, new = (x, y) if y[0] == "leaf" else (y, x)
    return expr_sequence(running) + [new[1]]


def ordering_descriptor(key: str, base: str, uid_of: dict, density: float) -> dict:
    if key == "base":
        return descriptor(base, "base", [])
    expr = parse_expr(key)
    if expr[0] == "leaf":
        return descriptor(base, "single", [uid_of[expr[1]]])
    if expr[0] == "sum":
        return descriptor(base, "linear_sum", [uid_of[a] for a in expr[1]])
    return descriptor(base, "seq_ties", [uid_of[a] for a in expr_sequence(expr)], {"density": float(density)})


def import_ordering_run(src: Path, run_dir: Path, raw: dict, plan: dict, manifest: dict,
                        match_revision: bool = False) -> int:
    """Copies every planned state that the ordering run already evaluated. Returns the number copied."""
    src = Path(src)
    if not (src / "plan.json").exists():
        logger.warning("reuse: %s is not an ordering run (no plan.json); skipped", src)
        return 0
    cfg = yaml.safe_load(open(src / "config_used.yaml"))
    src_fp = eval_fingerprint({**cfg, "runtime": {"dtype": cfg["model"].get("dtype", "bfloat16")}})
    if src_fp != eval_fingerprint(raw):
        logger.warning("reuse: %s used different generation/dataset/detector settings; nothing imported", src)
        return 0
    base = cfg["model"]["base_model"]
    if base not in manifest["bases"]:
        return 0
    # Map the ordering run's adapter names (a1..a4) to manifest uids by repo id.
    by_repo = {a["repo"]: a for a in manifest["bases"][base]["adapters"]}
    uid_of = {}
    for ad in cfg["model"]["adapters"]:
        entry = by_repo.get(ad["path"])
        if entry is None:
            continue
        if match_revision and ad.get("revision") not in (None, entry.get("revision")):
            continue
        uid_of[ad["name"]] = entry["uid"]
    density = cfg["ordering"]["ties_density"]
    import json
    src_models = json.load(open(src / "plan.json"))["models"]
    copied = 0
    for key in src_models:
        try:
            desc = ordering_descriptor(key, base, uid_of, density)
        except KeyError:  # uses an adapter that is not in the manifest
            continue
        skey = state_key(desc)
        if skey not in plan["states"] or (state_dir(run_dir, skey) / "generated.ok").exists():
            continue
        src_dir = src / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")
        if not (src_dir / "generated.ok").exists():
            continue
        dst = state_dir(run_dir, skey)
        for sub in ("generations", "verdicts"):
            if (src_dir / sub).exists():
                shutil.copytree(src_dir / sub, dst / sub, dirs_exist_ok=True)
        if (src_dir / "summary.json").exists():
            shutil.copy(src_dir / "summary.json", dst / "summary.json")
        write_json(dst / "state.json", {"key": skey, **desc, "imported_from": f"{src}/{key}"})
        (dst / "generated.ok").write_text(skey)
        copied += 1
    logger.info("reuse: imported %d states from %s", copied, src)
    return copied

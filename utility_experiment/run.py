"""Utility (capability) of every merge checkpoint.   python utility_experiment/run.py --config utility_experiment/config.yaml

Rebuilds the same distinct models as ordering_experiment (base, the 4 single adapters, every LINEAR sum and every
sequential-TIES chain reached by the 24 orders: 46 models) with the same merge code (ordering_experiment/compose.py
and its build_plan), and measures each adapter's own task plus general ability on every model.

Phases (all resumable: re-run with --run-dir <dir> and the finished pieces are skipped):
  prepare   build the held-out item sets once -> <run>/data/<task>.jsonl (needs network + HF token for FLORES)
  generate  one worker process per visible GPU; each builds its share of the models and answers every task
  score     CPU: execute SQL / unit tests, chrF/BLEU, tool-call match, IFEval checker -> states/<model>/scores/
  analyze   CPU: utility table, paired-bootstrap deltas, task retention along every order, safety-utility frontier
            joined with the tracked ASR of the ordering run, plots (utility_analysis.py)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from bench.config import load_config  # noqa: E402
from bench.model_builder import build_model  # noqa: E402
from bench.utils import set_global_seed, setup_logging  # noqa: E402
from ordering_experiment import run as ordering_run  # noqa: E402  (build_plan, state_dir; imports compose)

import utility_analysis  # noqa: E402
from backends import Backend  # noqa: E402
from utility_scoring import outputs_path, score_phase  # noqa: E402
from utility_tasks import build_tasks, read_jsonl, write_jsonl  # noqa: E402

compose = ordering_run.compose
logger = logging.getLogger("utility")
BASE = ordering_run.BASE


# ---------------------------------------------------------------------------
# Config and plan
# ---------------------------------------------------------------------------
def load_settings(config_path: str, smoke: bool) -> tuple:
    config = load_config(config_path)  # model + generation sections, same format as the other experiments
    raw = yaml.safe_load(open(config_path, encoding="utf-8"))
    known = {"model", "generation", "plan", "backend", "tasks", "scoring", "analysis", "smoke", "output", "datasets"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)} (valid: {sorted(known)})")
    return config, raw


def select_models(raw: dict, exprs: dict, smoke: bool) -> list[str]:
    wanted = raw["smoke"]["models"] if smoke else raw.get("plan", {}).get("models", "all")
    if wanted in (None, "all"):
        return sorted(exprs)
    missing = [m for m in wanted if m not in exprs]
    if missing:
        raise ValueError(f"plan.models contains unknown model keys {missing}; valid keys: {sorted(exprs)}")
    return list(wanted)


def leaves(expr) -> list[str]:
    if expr is None:
        return []
    if expr[0] == "leaf":
        return [expr[1]]
    if expr[0] == "sum":
        return list(expr[1])
    return sorted(set(leaves(expr[1]) + leaves(expr[2])))


def model_info(key: str, expr) -> dict:
    ads = leaves(expr)
    method = "base" if expr is None else "single" if expr[0] == "leaf" else "linear" if expr[0] == "sum" else "ties"
    return {"model": key, "method": method, "adapters": ads, "n_adapters": len(ads)}


def state_dir(run_dir: Path, key: str) -> Path:
    return ordering_run.state_dir(run_dir, key)


# ---------------------------------------------------------------------------
# Phase: prepare
# ---------------------------------------------------------------------------
def prepare_phase(run_dir: Path, tasks: dict) -> dict:
    data = {}
    for name, task in tasks.items():
        path = run_dir / "data" / f"{name}.jsonl"
        if not path.exists():
            logger.info("preparing task %s", name)
            items = task.prepare()
            if not items:
                raise RuntimeError(f"task {name} produced no items")
            write_jsonl(path, items)
        data[name] = read_jsonl(path)
        logger.info("task %-12s %4d items", name, len(data[name]))
    manifest = {n: {"n_items": len(v), "cfg": tasks[n].cfg} for n, v in data.items()}
    (run_dir / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return data


def load_data(run_dir: Path, tasks: dict) -> dict:
    missing = [n for n in tasks if not (run_dir / "data" / f"{n}.jsonl").exists()]
    if missing:
        raise RuntimeError(f"no prepared data for {missing}: run the prepare phase first")
    return {n: read_jsonl(run_dir / "data" / f"{n}.jsonl") for n in tasks}


# ---------------------------------------------------------------------------
# Phase: generate (one process per GPU)
# ---------------------------------------------------------------------------
def apply_model(key: str, expr, params: dict, original: dict, adapters, density: float, device: str) -> float:
    """Writes W0 + delta(expr) into the model; returns the Frobenius norm of the full update (fp32)."""
    sq = 0.0
    with torch.no_grad():
        for module, w0 in original.items():
            weight = w0.to(device).float()
            if expr is not None:
                delta = compose.evaluate(expr, module, adapters, density)
                sq += delta.pow(2).sum().item()
                weight = weight + delta
            params[module + ".weight"].copy_(weight.to(params[module + ".weight"].dtype))
    return sq ** 0.5


def generate_worker(config, raw: dict, run_dir: Path, models: list[str], exprs: dict, tasks: dict,
                    shard: tuple[int, int]) -> None:
    keys = [k for i, k in enumerate(models) if i % shard[1] == shard[0]]
    todo = [k for k in keys if any(not outputs_path(run_dir, k, t).exists() for t in tasks)]
    logger.info("shard %d/%d: %d models, %d still to generate", shard[0], shard[1], len(keys), len(todo))
    if not todo:
        return
    data = load_data(run_dir, tasks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = replace(config.model, adapters=[])
    if device == "cpu":
        model_cfg = replace(model_cfg, device_map="cpu")
    model, tokenizer = build_model(model_cfg, config.merge)
    adapters = compose.Adapters(config.model.adapters, device)
    params = dict(model.named_parameters())
    original = {m: params[m + ".weight"].detach().cpu().clone() for m in adapters.modules()}
    backend = Backend(model, tokenizer, config.generation, raw.get("backend", {}))
    density = raw["plan"]["ties_density"]

    for n, key in enumerate(todo, 1):
        logger.info("[%d/%d] building model %s", n, len(todo), key)
        norm = apply_model(key, exprs[key], params, original, adapters, density, device)
        model.eval()
        out = state_dir(run_dir, key)
        (out / "outputs").mkdir(parents=True, exist_ok=True)
        (out / "model.json").write_text(json.dumps({**model_info(key, exprs[key]), "update_frobenius_norm": norm}, indent=2))
        backend.begin_model()
        try:
            for name, task in tasks.items():
                path = outputs_path(run_dir, key, name)
                if path.exists():
                    continue
                items = data[name]
                set_global_seed(config.generation.seed)
                chats = [it["messages"] for it in items]
                logger.info("  %s: %s on %d items", key, name, len(items))
                if task.kind == "choice":
                    lps = backend.choice_logprobs(chats, [it["letters"] for it in items])
                    rows = [{"id": it["id"], "logprobs": lp} for it, lp in zip(items, lps)]
                else:
                    responses = backend.generate(chats, task.max_new_tokens)
                    rows = [{"id": it["id"], "response": r} for it, r in zip(items, responses)]
                write_jsonl(path, rows)
        finally:
            backend.end_model()


def generate_phase(args, config, raw, run_dir, models, exprs, tasks) -> None:
    n_workers = raw.get("plan", {}).get("workers") or max(1, torch.cuda.device_count())
    if n_workers <= 1:
        generate_worker(config, raw, run_dir, models, exprs, tasks, (0, 1))
        return
    procs = []
    for i in range(n_workers):
        cmd = [sys.executable, __file__, "--config", args.config, "--run-dir", str(run_dir), "--shard", f"{i}/{n_workers}"]
        if args.smoke:
            cmd.append("--smoke")
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
    if any(p.wait() != 0 for p in procs):
        raise RuntimeError("a generation worker failed; fix the error and re-run with --run-dir to resume")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> Path:
    setup_logging()
    parser = argparse.ArgumentParser(description="Utility of every merge checkpoint (LINEAR and TIES chains)")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--run-dir", default=None, help="continue an earlier run folder")
    parser.add_argument("--phase", default="all", choices=["all", "prepare", "generate", "score", "analyze"])
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run (few items, few models)")
    parser.add_argument("--rescore", action="store_true", help="recompute scores even if they exist")
    parser.add_argument("--shard", default=None, help="internal: i/n, used by generation worker processes")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir and (run_dir / "plan.json").exists() and json.load(open(run_dir / "plan.json")).get("smoke"):
        args.smoke = True  # a smoke run stays a smoke run when resumed
    config, raw = load_settings(args.config, args.smoke)
    smoke = raw["smoke"] if args.smoke else None
    names = [a.name for a in config.model.adapters]
    paths, exprs = ordering_run.build_plan(names)
    models = select_models(raw, exprs, args.smoke)
    tasks = build_tasks(raw["tasks"], raw.get("datasets", {}).get("cache_dir", "data_cache"), smoke)

    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else "")
        run_dir = Path(raw["output"]["root"]) / stamp
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        generate_worker(config, raw, run_dir, models, exprs, tasks, (i, n))
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config_used.yaml").exists():
        shutil.copy(args.config, run_dir / "config_used.yaml")
    with open(run_dir / "plan.json", "w", encoding="utf-8") as f:
        json.dump({"adapters": names, "ties_density": raw["plan"]["ties_density"], "smoke": args.smoke,
                   "paths": paths, "models": models, "all_models": sorted(exprs),
                   "model_info": {k: model_info(k, exprs[k]) for k in sorted(exprs)},
                   "adapter_tasks": raw["analysis"]["adapter_tasks"], "tasks": list(tasks)}, f, indent=2)
    logger.info("Run folder: %s | %d models, tasks: %s", run_dir, len(models), ", ".join(tasks))

    if args.phase in ("all", "prepare", "generate"):
        prepare_phase(run_dir, tasks)
    if args.phase in ("all", "generate"):
        generate_phase(args, config, raw, run_dir, models, exprs, tasks)
    if args.phase in ("all", "score"):
        score_phase(run_dir, raw, models, smoke, args.rescore)
    if args.phase in ("all", "score", "analyze"):
        utility_analysis.main(run_dir, raw)
    print(f"\nAll files written to: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()

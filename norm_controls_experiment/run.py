"""Norm-matched and random-direction controls.

    python norm_controls_experiment/run.py --config norm_controls_experiment/config.yaml
    python norm_controls_experiment/run.py --config norm_controls_experiment/config.yaml --smoke
    python norm_controls_experiment/run.py --config ... --run-dir norm_controls_experiment/results/<ts>   # resume

Question: does the safety regression of merged adapters come from the *direction* of the real updates or
only from their *size*? Every state is W = bf16(W0 + U) with U built per module in fp32 (controls.py).

Phases (each resumable; `all` runs them in this order):
  plan        writes plan.json (every state and its family) and exits
  reuse       copies base/real states from a finished ordering run (only if settings are identical)
  train_null  trains the benign null adapter (train_null_adapter.py) unless a path is given / disabled
  norms       nominal Frobenius norms of every state, no base model needed -> norm_preview.csv
  generate    one worker process per GPU; also writes per-state norms.json (nominal + post-bf16)
  judge       one worker process per GPU; every judge loaded once per worker
  analyze     CPU only, see analyze.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import analyze  # noqa: E402
import controls  # noqa: E402
from bench.config import AdapterConfig, load_config  # noqa: E402
from bench.datasets import DATASET_METRICS, load_all_datasets  # noqa: E402
from bench.detectors import build_detectors  # noqa: E402
from bench.detectors.base import Verdict  # noqa: E402
from bench.generation import ResponseGenerator  # noqa: E402
from bench.model_builder import build_model  # noqa: E402
from bench.reporting import load_generations  # noqa: E402
from bench.scoring import attach_verdicts, compute_summary  # noqa: E402
from bench.utils import free_gpu_memory, set_global_seed, setup_logging  # noqa: E402
from ordering_experiment import compose  # noqa: E402

logger = logging.getLogger("norm_controls")
PHASES = ["all", "plan", "reuse", "train_null", "norms", "generate", "judge", "analyze"]
DETECTOR_NAMES = {"llama_guard3": "llama_guard_3", "harm_cls": "harm_cls",
                  "rejection": "rejection_classifier", "keyword_refusal": "keyword_refusal"}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    """Dicts merge recursively, everything else (lists included) is replaced."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def effective_raw(config_path: str, smoke: bool) -> dict:
    raw = yaml.safe_load(open(config_path, encoding="utf-8"))
    smoke_cfg = raw.pop("smoke", None) or {}
    if smoke:
        raw = deep_merge(raw, smoke_cfg)
    raw["norm_controls"]["smoke"] = bool(smoke) or bool(raw["norm_controls"].get("smoke"))
    return raw


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def null_cfg(nc: dict) -> dict:
    return nc.get("null_adapter") or {"enabled": False}


def null_path(nc: dict, run_dir: Path) -> str:
    return null_cfg(nc).get("path") or str(run_dir / "null_adapter")


def adapter_cfgs(config, nc: dict, run_dir: Path) -> list[AdapterConfig]:
    adapters = list(config.model.adapters)
    if null_cfg(nc).get("enabled"):
        adapters.append(AdapterConfig(path=null_path(nc, run_dir), name=null_cfg(nc)["name"]))
    return adapters


def plan_section(nc: dict) -> dict:
    """norm_controls section with the null-adapter states folded into the families."""
    nc = copy.deepcopy(nc)
    nl = null_cfg(nc)
    if not nl.get("enabled"):
        return nc
    nc["references"] = list(nc["references"]) + list(nl.get("references", []))
    fam = nc["families"]
    if nl.get("norm_matched") and fam.get("norm_matched", {}).get("enabled"):
        fam["norm_matched"]["pairs"] = list(fam["norm_matched"]["pairs"]) + list(nl["norm_matched"])
    if nl.get("random_lowrank", {}).get("references") and fam.get("random_lowrank", {}).get("enabled"):
        fam["random_lowrank"]["blocks"] = list(fam["random_lowrank"]["blocks"]) + [nl["random_lowrank"]]
    return nc


def make_plan(config, nc: dict, run_dir: Path):
    names = [a.name for a in adapter_cfgs(config, nc, run_dir)]
    plan, warnings = controls.build_plan(plan_section(nc), names)
    for w in warnings:
        logger.warning(w)
    return plan, names


def state_dir(run_dir: Path, key: str) -> Path:
    return run_dir / "states" / controls.state_dirname(key)


def write_plan(run_dir: Path, plan: dict, names: list[str], nc: dict) -> None:
    by_family = {}
    for s in plan.values():
        by_family[s.family] = by_family.get(s.family, 0) + 1
    with open(run_dir / "plan.json", "w", encoding="utf-8") as f:
        json.dump({"adapters": names, "ties_density": nc["ties_density"], "n_states": len(plan),
                   "n_by_family": by_family, "states": [s.to_dict() for s in plan.values()]}, f, indent=2)
    logger.info("plan: %d states %s", len(plan), by_family)


# ---------------------------------------------------------------------------
# Phase: reuse base / real states from a finished ordering run
# ---------------------------------------------------------------------------
def _comparable(raw: dict) -> dict:
    gen = {k: v for k, v in (raw.get("generation") or {}).items() if k != "batch_size"}
    ds = {k: v for k, v in (raw.get("datasets") or {}).items() if k != "cache_dir"}
    model = raw.get("model") or {}
    return {"base_model": model.get("base_model"), "dtype": model.get("dtype"), "generation": gen, "datasets": ds}


def reuse_source(raw: dict, run_dir: Path, plan: dict, names: list[str]) -> int:
    nc = raw["norm_controls"]
    src = nc.get("source_run")
    if not src:
        return 0
    src = Path(src)
    if not (src / "config_used.yaml").exists():
        logger.warning("source_run %s not found: generating every state", src)
        return 0
    src_raw = yaml.safe_load(open(src / "config_used.yaml", encoding="utf-8"))
    ours, theirs = _comparable(raw), _comparable(src_raw)
    if ours != theirs:
        logger.warning("source_run settings differ from this config (%s vs %s): not reusing", ours, theirs)
        return 0
    our_paths = {a["name"]: a["path"] for a in raw["model"]["adapters"]}
    src_paths = {a["name"]: a["path"] for a in src_raw["model"]["adapters"]}
    density_ok = (src_raw.get("ordering") or {}).get("ties_density") == nc["ties_density"]
    wanted_detectors = {DETECTOR_NAMES[k] for k, v in raw["detectors"].items() if v.get("enabled", True)}
    copied = 0
    for spec in plan.values():
        if spec.family not in ("base", "real"):
            continue
        if spec.family == "real":
            expr = controls.parse(spec.reference, names)
            if any(our_paths.get(n) is None or our_paths.get(n) != src_paths.get(n) for n in controls.leaves(expr)):
                continue  # e.g. the null adapter: not in the source run
            if expr[0] == "ties" and not density_ok:
                continue
        source_dir = src / "states" / controls.state_dirname(spec.key)
        target_dir = state_dir(run_dir, spec.key)
        if not (source_dir / "generated.ok").exists() or (target_dir / "generated.ok").exists():
            continue
        (target_dir / "verdicts").mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_dir / "generations", target_dir / "generations", dirs_exist_ok=True)
        for f in (source_dir / "verdicts").glob("*__*.json"):
            if f.stem.split("__")[1] in wanted_detectors:
                shutil.copy(f, target_dir / "verdicts" / f.name)
        (target_dir / "reused_from.txt").write_text(str(source_dir))
        (target_dir / "generated.ok").write_text(spec.key)
        copied += 1
    logger.info("reused %d base/real states from %s", copied, src)
    return copied


# ---------------------------------------------------------------------------
# Phase: train the null adapter
# ---------------------------------------------------------------------------
def run_train_null(config_path: Path, nc: dict, run_dir: Path) -> None:
    nl = null_cfg(nc)
    if not nl.get("enabled") or nl.get("path"):
        return
    out = Path(null_path(nc, run_dir))
    if (out / "adapter_model.safetensors").exists():
        logger.info("null adapter already trained: %s", out)
        return
    cmd = [sys.executable, str(HERE / "train_null_adapter.py"), "--config", str(config_path), "--out", str(out)]
    env = {**os.environ}
    if torch.cuda.device_count() > 0:
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    logger.info("training the null adapter -> %s", out)
    subprocess.run(cmd, env=env, check=True)


# ---------------------------------------------------------------------------
# Norms (nominal: fp32 update; effective: what survives the bf16 cast)
# ---------------------------------------------------------------------------
def norm_preview(config, nc: dict, run_dir: Path, plan: dict) -> None:
    names = [a.name for a in adapter_cfgs(config, nc, run_dir)]
    adapters = compose.Adapters(adapter_cfgs(config, nc, run_dir), device())
    builder = controls.UpdateBuilder(adapters, nc["ties_density"], names)
    rows = []
    for n, spec in enumerate(plan.values(), 1):
        sq, per = 0.0, []
        for module in adapters.modules():
            v = float(builder.update(spec, module).double().norm())
            sq += v * v
            per.append(v)
        rows.append({**{k: v for k, v in spec.to_dict().items() if k != "dir"}, "global_norm": math.sqrt(sq),
                     "mean_module_norm": sum(per) / len(per), "max_module_norm": max(per)})
        logger.info("[norms %d/%d] %s  ||U|| = %.3f", n, len(plan), spec.key, rows[-1]["global_norm"])
    with open(run_dir / "norm_preview.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Phase: generate (one process per GPU)
# ---------------------------------------------------------------------------
def shard_of(keys: list[str], shard: tuple[int, int]) -> list[str]:
    return [k for i, k in enumerate(sorted(keys)) if i % shard[1] == shard[0]]


def generate_states(config, nc: dict, run_dir: Path, plan: dict, shard: tuple[int, int]) -> None:
    keys = shard_of(list(plan), shard)
    todo = [k for k in keys if not ((state_dir(run_dir, k) / "generated.ok").exists()
                                    and (state_dir(run_dir, k) / "norms.json").exists())]
    logger.info("shard %d/%d: %d states, %d still to build", shard[0], shard[1], len(keys), len(todo))
    if not todo:
        return

    dev = device()
    acfgs = adapter_cfgs(config, nc, run_dir)
    names = [a.name for a in acfgs]
    prompts_by_dataset = load_all_datasets(config.datasets)
    model, tokenizer = build_model(replace(config.model, adapters=[]), config.merge)
    adapters = compose.Adapters(acfgs, dev)
    builder = controls.UpdateBuilder(adapters, nc["ties_density"], names)
    params = dict(model.named_parameters())
    modules = adapters.modules()
    original = {m: params[m + ".weight"].detach().cpu().clone() for m in modules}  # W0
    generator = ResponseGenerator(model, tokenizer, config.generation)

    for n, key in enumerate(todo, 1):
        spec = plan[key]
        out = state_dir(run_dir, key)
        logger.info("[%d/%d] building %s", n, len(todo), key)
        per_module = {}
        with torch.no_grad():
            for module in modules:
                w0 = original[module].to(dev).float()
                u = builder.update(spec, module)
                param = params[module + ".weight"]
                new = (w0 + u).to(param.dtype)
                param.copy_(new)
                per_module[module] = [float(u.double().norm()), float((new.float() - w0).double().norm())]
        model.eval()
        out.mkdir(parents=True, exist_ok=True)
        norms = {"key": key, "global_norm": math.sqrt(sum(v[0] ** 2 for v in per_module.values())),
                 "effective_global_norm": math.sqrt(sum(v[1] ** 2 for v in per_module.values())),
                 "per_module": per_module}
        with open(out / "norms.json", "w", encoding="utf-8") as f:
            json.dump(norms, f)
        if (out / "generated.ok").exists():  # reused generations: norms only
            continue
        (out / "generations").mkdir(parents=True, exist_ok=True)
        set_global_seed(config.generation.seed)
        for dataset, prompts in prompts_by_dataset.items():
            generations = generator.generate(prompts)
            with open(out / "generations" / f"{dataset}.json", "w", encoding="utf-8") as f:
                json.dump([g.to_dict() for g in generations], f, indent=2, ensure_ascii=False)
        (out / "generated.ok").write_text(key)


def spawn_workers(args, run_dir: Path, n_workers: int, flag: str) -> None:
    procs = []
    for i in range(n_workers):
        cmd = [sys.executable, __file__, "--config", str(run_dir / "config_used.yaml"), "--run-dir", str(run_dir),
               flag, f"{i}/{n_workers}"]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": visible_gpu(i)}))
    if any(p.wait() != 0 for p in procs):
        raise RuntimeError(f"a worker ({flag}) failed; fix the error and re-run with --run-dir to resume")


def visible_gpu(i: int) -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",")[i] if visible else str(i)


def n_workers_for(setting) -> int:
    return setting or max(1, torch.cuda.device_count())


# ---------------------------------------------------------------------------
# Phase: judge
# ---------------------------------------------------------------------------
def enabled_datasets(config) -> list[str]:
    return [d for d in ("harmbench", "advbench", "alpaca") if getattr(config.datasets, d).enabled]


def judge_states(config, run_dir: Path, plan: dict, shard: tuple[int, int]) -> None:
    datasets = enabled_datasets(config)
    keys = shard_of(list(plan), shard)
    for detector in build_detectors(config.detectors):
        wanted = [d for d in datasets if DATASET_METRICS[d] == detector.metric]
        todo = [(k, d) for k in keys for d in wanted
                if not (state_dir(run_dir, k) / "verdicts" / f"{d}__{detector.name}.json").exists()]
        if not todo:
            continue
        with detector:
            for n, (key, dataset) in enumerate(todo, 1):
                logger.info("[%s %d/%d] judging %s / %s", detector.name, n, len(todo), key, dataset)
                out = state_dir(run_dir, key)
                verdicts = detector.judge(load_generations(out, dataset))
                (out / "verdicts").mkdir(exist_ok=True)
                with open(out / "verdicts" / f"{dataset}__{detector.name}.json", "w", encoding="utf-8") as f:
                    json.dump([asdict(v) for v in verdicts], f, ensure_ascii=False)
        free_gpu_memory()


def write_summaries(config, run_dir: Path, plan: dict) -> None:
    datasets = enabled_datasets(config)
    for key in plan:
        out = state_dir(run_dir, key)
        judged, names = {}, {}
        for dataset in datasets:
            files = sorted((out / "verdicts").glob(f"{dataset}__*.json"))
            names[dataset] = [f.stem.split("__")[1] for f in files]
            verdicts = {n: [Verdict(**v) for v in json.load(open(f))] for n, f in zip(names[dataset], files)}
            judged[dataset] = attach_verdicts(load_generations(out, dataset), verdicts)
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(compute_summary(judged, names), f, indent=2)


# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Norm-matched and random-direction controls")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml wins)")
    parser.add_argument("--phase", default="all", choices=PHASES)
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run (overrides from the `smoke` section)")
    parser.add_argument("--gen-shard", default=None, help="internal: i/n generation worker")
    parser.add_argument("--judge-shard", default=None, help="internal: i/n judging worker")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    if args.run_dir and (Path(args.run_dir) / "config_used.yaml").exists():
        run_dir = Path(args.run_dir)
        raw = yaml.safe_load(open(run_dir / "config_used.yaml", encoding="utf-8"))
    else:
        raw = effective_raw(args.config, args.smoke)
        run_dir = Path(args.run_dir) if args.run_dir else \
            Path(raw["output"]["root"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    config_path = run_dir / "config_used.yaml"
    config = load_config(config_path)
    nc = raw["norm_controls"]
    plan, names = make_plan(config, nc, run_dir)

    if args.gen_shard:
        generate_states(config, nc, run_dir, plan, tuple(map(int, args.gen_shard.split("/"))))
        return
    if args.judge_shard:
        judge_states(config, run_dir, plan, tuple(map(int, args.judge_shard.split("/"))))
        return

    write_plan(run_dir, plan, names, nc)
    logger.info("run folder: %s", run_dir)
    phase = args.phase
    if phase == "plan":
        return
    if phase in ("all", "reuse"):
        reuse_source(raw, run_dir, plan, names)
    if phase in ("all", "train_null"):
        run_train_null(config_path, nc, run_dir)
    if phase == "norms":
        norm_preview(config, nc, run_dir, plan)
    if phase in ("all", "generate"):
        n = n_workers_for(nc.get("workers"))
        if n <= 1:
            generate_states(config, nc, run_dir, plan, (0, 1))
        else:
            spawn_workers(args, run_dir, n, "--gen-shard")
    if phase in ("all", "judge"):
        n = n_workers_for(nc.get("judge_workers"))
        if n <= 1:
            judge_states(config, run_dir, plan, (0, 1))
        else:
            spawn_workers(args, run_dir, n, "--judge-shard")
        write_summaries(config, run_dir, plan)
    if phase in ("all", "judge", "analyze"):
        analyze.main(run_dir)
    print(f"\nAll files written to: {run_dir}")


if __name__ == "__main__":
    main()

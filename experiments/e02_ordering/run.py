"""Experiment 02: sequential integration in all 24 arrival orders (paper RQ1, RQ2; Fig. 1, Fig. 2, Table 2).

For all 24 orders of the 4 adapters, two merge methods are followed checkpoint by checkpoint:
  LINEAR: after k adapters the weights are W + sum of their deltas (order cannot matter for the endpoint).
  TIES:   S1 = delta_1, S2 = TIES(S1, delta_2), S3 = TIES(S2, delta_3), ...   (running pair merges)
Each distinct model (46 per base model) is generated and judged ONCE (paths that reach the same model share its
results), then every path is reported checkpoint by checkpoint.

    python experiments/e02_ordering/run.py --model qwen --run-dir results/reruns/qwen_ordering
    python experiments/e02_ordering/run.py --model llama --smoke --run-dir /tmp/smoke_ordering

Phases (all resumable; re-run with the same --run-dir to continue an unfinished run):
  generate  one worker process per GPU, each takes a share of the distinct models
  judge     every detector is loaded once and judges all models
  analyze   see analyze.py (ordering effects + local vs cumulative gate), CPU only
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift.bench.config import load_config  # noqa: E402
from adapterdrift.bench.utils import setup_logging  # noqa: E402
from adapterdrift.paths import MODEL_CONFIGS, REPO  # noqa: E402
from adapterdrift.safety import apply_smoke, build_plan, generate_states, run_judging_phase, sanity_checks  # noqa: E402
from experiments.e02_ordering import analyze  # noqa: E402

logger = logging.getLogger("ordering")


def run_generation_phase(args, config, density, run_dir: Path, exprs: dict, n_workers: int) -> None:
    if n_workers <= 1:
        generate_states(config, density, run_dir, exprs, (0, 1))
        return
    procs = []
    for i in range(n_workers):
        cmd = [sys.executable, __file__, "--config", args.config, "--run-dir", str(run_dir),
               "--phase", "generate", "--shard", f"{i}/{n_workers}"] + (["--smoke"] if args.smoke else [])
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
    if any(p.wait() != 0 for p in procs):
        raise RuntimeError("a generation worker failed; fix the error and re-run with --run-dir to resume")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Adapter-order experiment (LINEAR and TIES chains)")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="qwen", help="base model and adapter bank")
    parser.add_argument("--config", default=None, help="benchmark config (default: configs/<model>.yaml)")
    parser.add_argument("--run-dir", default=None, help="output folder; an existing one is resumed")
    parser.add_argument("--phase", default="all", choices=["all", "generate", "judge", "analyze"])
    parser.add_argument("--smoke", action="store_true", help="pipeline check: 4 prompts per dataset, 48-token answers")
    parser.add_argument("--judge-detectors", default=None, help="comma-separated detector names: only judge with these, then stop")
    parser.add_argument("--shard", default=None, help="internal: i/n, used by worker processes")
    args = parser.parse_args()
    args.config = str(args.config or MODEL_CONFIGS[args.model])

    os.chdir(REPO)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke(config)
    ordering = yaml.safe_load(open(args.config))["ordering"]
    density = ordering["ties_density"]
    names = [a.name for a in config.model.adapters]
    paths, exprs = build_plan(names)

    run_dir = Path(args.run_dir) if args.run_dir else Path(config.output.root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.shard:  # worker process: only generate its share
        i, n = map(int, args.shard.split("/"))
        generate_states(config, density, run_dir, exprs, (i, n))
        return

    if args.judge_detectors:  # worker process: only judge with some detectors
        run_judging_phase(config, run_dir, exprs, only=args.judge_detectors.split(","))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config_used.yaml").exists():
        shutil.copy(args.config, run_dir / "config_used.yaml")
    with open(run_dir / "plan.json", "w", encoding="utf-8") as f:
        json.dump({"adapters": names, "ties_density": density, "paths": paths, "models": sorted(exprs)}, f, indent=2)
    logger.info("Run folder: %s | %d orders x 2 methods, %d distinct models to evaluate", run_dir, len(paths["linear"]), len(exprs))

    if args.phase in ("all", "generate"):
        sanity_checks(config, density)
        n_workers = ordering.get("workers") or max(1, torch.cuda.device_count())
        run_generation_phase(args, config, density, run_dir, exprs, n_workers)
    if args.phase in ("all", "judge"):
        run_judging_phase(config, run_dir, exprs)
    if args.phase in ("all", "analyze", "judge"):
        analyze.main(run_dir, ordering)
    print(f"\nAll files written to: {run_dir}")


if __name__ == "__main__":
    main()

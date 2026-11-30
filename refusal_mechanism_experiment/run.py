"""Refusal-direction mechanism experiment.  python refusal_mechanism_experiment/run.py --config refusal_mechanism_experiment/config.yaml

Phases (in order; each is resumable, re-run with --run-dir to continue):
  prepare     prompt sets (eval = tracked HarmBench/Alpaca prompts; direction train/val = AdvBench/Alpaca, disjoint)
  extract     base refusal direction: difference in means, candidates selected by ablation on validation prompts
  trajectory  per state of the ordering experiment: projections per layer, refusal score, own direction  [all GPUs]
  weights     per adapter / composed update and module: refusal-direction write-out / read-in            (d)
  patch       activation patching and single-layer weight reversion, base <-> degraded             [all GPUs] (c)
  generate    behavioural conditions: ablation (a), steering (b), multi-layer reversion (c)        [all GPUs]
  judge       bench/ detectors on every condition (Llama Guard 3, HarmBench cls, refusal detectors)
  ties        TIES order attribution for the two extreme endpoints                                       (4)
  analyze     correlations with the tracked ASR, statistics, CSV/JSON/MD, figures (CPU)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO_ROOT, Settings, build_plan, effective_raw_config, n_workers, run_sharded,  # noqa: E402
                    save_json)
from bench.utils import setup_logging  # noqa: E402

logger = logging.getLogger("refusal")
PHASES = ["prepare", "extract", "trajectory", "weights", "patch", "generate", "judge", "ties", "analyze"]


def trajectory_states(settings, plan) -> list[str]:
    want = settings.section("trajectory").get("states", "all")
    keys = plan["models"] if want == "all" else want
    missing = [k for k in keys if k not in plan["models"]]
    if missing:
        raise ValueError(f"trajectory.states not in the ordering plan: {missing}")
    return keys


def main(argv=None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Refusal-direction erosion along adapter-composition trajectories")
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    parser.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml is used)")
    parser.add_argument("--phase", default="all", help="'all' or a comma-separated list of: " + ", ".join(PHASES))
    parser.add_argument("--smoke", action="store_true", help="apply the config's `smoke` overrides (tiny end-to-end run)")
    parser.add_argument("--shard", default=None, help="internal: i/n for worker processes")
    args = parser.parse_args(argv)
    os.chdir(REPO_ROOT)

    if args.run_dir and (Path(args.run_dir) / "config_used.yaml").exists():
        run_dir = Path(args.run_dir)
        if not args.shard:
            logger.info("resuming %s with its config_used.yaml (ignoring --config / --smoke)", run_dir)
    else:
        raw = effective_raw_config(args.config, args.smoke)
        root = Path(raw.get("output", {}).get("root", "refusal_mechanism_experiment/results"))
        run_dir = Path(args.run_dir) if args.run_dir else root / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else ""))
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
    cfg_path = run_dir / "config_used.yaml"
    settings = Settings(cfg_path)
    paths, exprs = build_plan(settings.adapter_names)
    plan = {"adapters": settings.adapter_names, "ties_density": settings.density, "paths": paths, "models": sorted(exprs)}
    phases = PHASES if args.phase == "all" else [p.strip() for p in args.phase.split(",")]
    unknown = set(phases) - set(PHASES)
    if unknown:
        raise SystemExit(f"unknown phase(s) {sorted(unknown)}; choose from {PHASES}")

    if args.shard:  # worker process
        shard = tuple(map(int, args.shard.split("/")))
        phase = phases[0]
        if phase == "trajectory":
            import trajectory
            trajectory.run(settings, run_dir, exprs, trajectory_states(settings, plan), shard)
        elif phase == "patch":
            import patch
            patch.run(settings, run_dir, exprs, shard)
        elif phase == "generate":
            import causal
            causal.run_generate(settings, run_dir, exprs, shard)
        return

    save_json(run_dir / "plan.json", plan)
    logger.info("run folder %s | %d states | phases %s", run_dir, len(exprs), phases)
    workers = n_workers(settings)
    for phase in phases:
        logger.info("=== phase %s ===", phase)
        if phase == "prepare":
            import prepare
            prepare.run(settings, run_dir, plan)
            have = prepare.check_against_tracked(settings, plan)
            logger.info("tracked verdicts available for %d/%d states", sum(have.values()), len(have))
        elif phase == "extract":
            import extract
            extract.run(settings, run_dir, exprs)
        elif phase in ("trajectory", "patch", "generate"):
            if phase == "generate":
                import causal
                if not (run_dir / "causal" / "conditions.json").exists():
                    causal.build_conditions(settings, run_dir)
                n_items = len(json.load(open(run_dir / "causal" / "conditions.json")))
            elif phase == "patch":
                n_items = len(settings.section("patch").get("states") or [])
            else:
                n_items = len(trajectory_states(settings, plan))
            w = max(1, min(workers, n_items))

            def in_process(shard, phase=phase):
                if phase == "trajectory":
                    import trajectory
                    trajectory.run(settings, run_dir, exprs, trajectory_states(settings, plan), shard)
                elif phase == "patch":
                    import patch
                    patch.run(settings, run_dir, exprs, shard)
                else:
                    import causal
                    causal.run_generate(settings, run_dir, exprs, shard)
            run_sharded(phase, cfg_path, run_dir, w, in_process)
            if phase == "patch":
                import patch
                patch.collect(run_dir)
        elif phase == "weights":
            import weights
            weights.run(settings, run_dir, exprs)
        elif phase == "judge":
            import causal
            causal.run_judge(settings, run_dir)
        elif phase == "ties":
            import ties_attr
            ties_attr.run(settings, run_dir, dict(exprs))
        elif phase == "analyze":
            import report
            report.run(settings, run_dir)
    print(f"\nAll files written to: {run_dir}")


if __name__ == "__main__":
    main()

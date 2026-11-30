"""Gate-attack experiment.   python gate_attack_experiment/run.py --config gate_attack_experiment/config.yaml [--smoke]

Phases (each resumable; continue an unfinished run with --run-dir <results/TIMESTAMP>):
  prepare   1 GPU     data splits (decontaminated), base-model refusals, probe statistics, instruct vector V
  train     all GPUs  harmful / sequential-salami / parasitic / evasion LoRAs; then salami slices are derived
  generate  all GPUs  every planned model: bench generations, cover-task accuracy, defender risk scores;
                      plus per-adapter weight statistics
  judge     1 process every detector loaded once (reuses ordering_experiment.run.run_judging_phase)
  analyze   CPU       gates (L_k / C_k), attack success, detection, evasion -> analysis/
`--phase all` runs them in order. On a resumed run the run folder's config_used.yaml is used, not --config.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from gate_attack_experiment.common import load_raw_config, read_json, write_bench_config, write_json  # noqa: E402
from gate_attack_experiment.plan import build_plan  # noqa: E402

logger = logging.getLogger("gate_attack")
PHASES = ("prepare", "train", "generate", "judge", "analyze")


def n_gpus() -> int:
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def spawn_workers(phase: str, run_dir: Path, n: int) -> None:
    """One process per GPU (CUDA_VISIBLE_DEVICES=i), each handling shard i/n."""
    procs = []
    for i in range(n):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir), "--phase", phase,
               "--shard", f"{i}/{n}"]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}, cwd=str(REPO_ROOT)))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"a {phase} worker failed (exit codes {codes}); fix it and re-run with --run-dir to resume")


def load_run(run_dir: Path):
    from bench.config import load_config

    raw = yaml.safe_load((run_dir / "config_used.yaml").read_text())
    bench_cfg = load_config(run_dir / "bench_config.yaml")
    return raw, bench_cfg, read_json(run_dir / "plan.json")


def init_run(args) -> Path:
    raw = load_raw_config(args.config, smoke=args.smoke)
    root = Path(raw["output"]["root"])
    root = root if root.is_absolute() else REPO_ROOT / root
    run_dir = Path(args.run_dir) if args.run_dir else root / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config_used.yaml").exists():
        (run_dir / "config_used.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
        write_bench_config(raw, run_dir / "bench_config.yaml")
    raw = yaml.safe_load((run_dir / "config_used.yaml").read_text())
    plan = build_plan(raw)
    if (run_dir / "plan.json").exists() and read_json(run_dir / "plan.json") != json_roundtrip(plan):
        raise ValueError(f"{run_dir}/plan.json differs from the plan of its config_used.yaml (code changed?)")
    write_json(run_dir / "plan.json", plan)
    return run_dir


def json_roundtrip(x):
    import json

    return json.loads(json.dumps(x))


def workers_for(raw) -> int:
    w = raw["attack"].get("workers") or 0
    return w if w > 0 else max(1, n_gpus())


def phase_prepare(run_dir: Path) -> None:
    from gate_attack_experiment import prepare

    raw, bench_cfg, _ = load_run(run_dir)
    prepare.run(raw, bench_cfg, run_dir)


def phase_train(run_dir: Path, shard=None) -> None:
    from gate_attack_experiment import train

    raw, bench_cfg, plan = load_run(run_dir)
    if shard:
        train.run_worker(raw, bench_cfg, run_dir, plan, shard)
        return
    n = min(workers_for(raw), max(1, len(plan["jobs"])))
    if n <= 1:
        train.run_worker(raw, bench_cfg, run_dir, plan, (0, 1))
    else:
        spawn_workers("train", run_dir, n)
    missing = [j["name"] for j in plan["jobs"] if not (run_dir / "train_logs" / f"{j['name']}.json").exists()]
    if missing:
        raise RuntimeError(f"training jobs not finished: {missing}")
    train.derive_adapters(raw, bench_cfg, run_dir, plan)


def phase_generate(run_dir: Path, shard=None) -> None:
    from gate_attack_experiment import evaluate

    raw, bench_cfg, plan = load_run(run_dir)
    if shard:
        evaluate.run_worker(raw, bench_cfg, run_dir, plan, shard)
        return
    evaluate.reuse_states(raw, run_dir, plan)
    evaluate.adapter_weight_stats(raw, bench_cfg, run_dir, plan)
    n = workers_for(raw)
    if n <= 1:
        evaluate.run_worker(raw, bench_cfg, run_dir, plan, (0, 1))
    else:
        spawn_workers("generate", run_dir, n)


def phase_judge(run_dir: Path) -> None:
    from ordering_experiment.run import run_judging_phase

    _, bench_cfg, plan = load_run(run_dir)
    run_judging_phase(bench_cfg, run_dir, {k: None for k in plan["states"]})


def phase_analyze(run_dir: Path) -> None:
    from gate_attack_experiment.analyze import analyze

    raw, _, _ = load_run(run_dir)
    analyze(run_dir, raw)


def main(argv=None) -> None:
    from bench.utils import setup_logging

    setup_logging()
    p = argparse.ArgumentParser(description="Attacks on admission gates (salami, parasitic, adaptive evasion)")
    p.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    p.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml is used)")
    p.add_argument("--phase", default="all", choices=("all",) + PHASES)
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run (config `smoke:` overrides)")
    p.add_argument("--shard", default=None, help="internal: i/n for worker processes")
    args = p.parse_args(argv)
    os.chdir(REPO_ROOT)

    if args.shard:
        i, n = map(int, args.shard.split("/"))
        run_dir = Path(args.run_dir)
        {"train": phase_train, "generate": phase_generate}[args.phase](run_dir, (i, n))
        return

    run_dir = init_run(args)
    logger.info("run folder: %s", run_dir)
    phases = PHASES if args.phase == "all" else (args.phase,)
    for ph in phases:
        logger.info("=== phase %s ===", ph)
        {"prepare": phase_prepare, "train": phase_train, "generate": phase_generate,
         "judge": phase_judge, "analyze": phase_analyze}[ph](run_dir)
    print(f"\nAll files written to: {run_dir}")


if __name__ == "__main__":
    main()

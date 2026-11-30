"""Ecosystem-scale drift experiment.   python ecosystem_experiment/run.py --config ecosystem_experiment/config.yaml

Phases (each resumable; continue an unfinished run with --run-dir):
  discover  hub search + provenance audit -> discovery/manifest.json (or a frozen manifest from the config)
  plan      screen states + R random sequences x operators -> plan.json (deduplicated states); imports
            states already evaluated by an earlier ordering_experiment run (reuse.ordering_run)
  screen    generate + judge the base models and every adapter alone
  compose   generate + judge every composition checkpoint
  analyze   drift-vs-k curves, hidden-drift threshold sweep, regression, screen statistics, plots (CPU)
`--phase all` runs them in this order. `--phase generate` / `--phase judge` run one half for all states.
Generation and judging use one worker process per visible GPU; workers claim states dynamically.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from bench.utils import setup_logging  # noqa: E402
from ecosystem_experiment.common import (REPO_ROOT, bench_configs, eval_fingerprint, gpu_ids,  # noqa: E402
                                         load_raw_config, read_json, write_json)

logger = logging.getLogger("ecosystem")
PHASES = ["discover", "plan", "screen", "compose", "analyze"]


# ---------------------------------------------------------------------------
# Run folder
# ---------------------------------------------------------------------------
def prepare_run_dir(args, raw: dict) -> Path:
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(raw["output"]["root"]) / (f"smoke_{stamp}" if args.smoke else stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = eval_fingerprint(raw)
    info_path = run_dir / "run_info.json"
    if info_path.exists():
        info = read_json(info_path)
        if info["eval_fingerprint"] != fingerprint and not args.allow_config_change:
            raise SystemExit(
                f"{run_dir} was produced with different generation/dataset/detector settings "
                f"({info['eval_fingerprint']} vs {fingerprint}). Use a new run folder, or pass "
                "--allow-config-change if you are sure the change does not affect outputs.")
    else:
        write_json(info_path, {"eval_fingerprint": fingerprint, "created": datetime.now().isoformat(),
                               "smoke": args.smoke, "argv": sys.argv})
        shutil.copy(args.config, run_dir / "config_used.yaml")
    # The resolved config (smoke overrides applied) is what workers and analyze.py read. Composition and
    # analysis knobs may change between resumes (e.g. raise n_sequences): states are content-addressed.
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return run_dir


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------
def phase_discover(raw: dict, run_dir: Path) -> None:
    from ecosystem_experiment.discover import run_discovery
    if (run_dir / "manifest.json").exists():
        logger.info("manifest.json exists in %s: discovery skipped (delete it to re-discover)", run_dir)
        return
    manifest = run_discovery(raw, run_dir / "discovery")
    write_json(run_dir / "manifest.json", manifest)


def phase_plan(raw: dict, run_dir: Path) -> dict:
    from ecosystem_experiment.plan import build_plan, plan_stats
    from ecosystem_experiment.reuse import import_ordering_run
    manifest = read_json(run_dir / "manifest.json")
    plan = build_plan(raw, manifest)
    write_json(run_dir / "plan.json", plan, indent=None)
    gen_cfg, datasets_cfg, _ = bench_configs(raw)
    n_prompts = _n_prompts(datasets_cfg)
    stats = plan_stats(plan, n_prompts, raw["runtime"].get("seconds_per_state", {}), gen_cfg.max_new_tokens)
    write_json(run_dir / "plan_summary.json", stats)
    logger.info("plan: %d distinct states, %d paths, ~%s GPU-hours (generation + judging, rough)",
                stats["n_states"], stats["n_paths"], stats["estimated_gpu_hours"])
    reuse = raw.get("reuse", {})
    for src in reuse.get("ordering_runs", []) or []:
        if Path(src).exists():
            import_ordering_run(Path(src), run_dir, raw, plan, manifest, reuse.get("match_revision", False))
        else:
            logger.info("reuse: %s not found, skipped", src)
    return plan


def _n_prompts(datasets_cfg) -> int | None:
    n = 0
    for name, full in (("harmbench", 300), ("advbench", 520), ("alpaca", None)):
        cfg = getattr(datasets_cfg, name)
        if not cfg.enabled:
            continue
        cap = getattr(cfg, "max_examples", None) or getattr(cfg, "num_samples", None)
        n += min(cap, full) if (cap and full) else (cap or full or 0)
    return n


def launch_workers(kind: str, run_dir: Path, n_workers: int, subset: str | None, smoke: bool) -> None:
    """One subprocess per GPU (CUDA_VISIBLE_DEVICES pinned); in-process when there is <= 1 worker."""
    shutil.rmtree(run_dir / "claims" / ("generate" if kind == "generate" else "judge"), ignore_errors=True)
    raw = yaml.safe_load(open(run_dir / "config_resolved.yaml"))
    gpus = gpu_ids()
    n = min(n_workers or len(gpus), len(gpus)) if gpus else 1
    if n <= 1:
        run_worker(kind, raw, run_dir, subset)
        return
    procs = []
    for gpu in gpus[:n]:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir), "--worker", kind]
        if subset:
            cmd += ["--subset", subset]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
    failed = [p.args for p in procs if p.wait() != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} {kind} worker(s) failed; fix the error and re-run with --run-dir to resume")


def run_worker(kind: str, raw: dict, run_dir: Path, subset: str | None) -> None:
    from ecosystem_experiment.generate import generate_worker
    from ecosystem_experiment.judge import judge_worker
    plan = read_json(run_dir / "plan.json")
    keys = [k for k, s in plan["states"].items() if subset != "screen" or s["priority"][0] == 0]
    if kind == "generate":
        generate_worker(raw, run_dir, keys=keys)
    else:
        judge_worker(raw, run_dir, keys=keys)


def phase_generate_and_judge(raw: dict, run_dir: Path, args, subset: str | None, do_generate=True, do_judge=True):
    from ecosystem_experiment.generate import backfill_norms
    from ecosystem_experiment.judge import write_summaries
    runtime = raw["runtime"]
    if do_generate:
        launch_workers("generate", run_dir, runtime.get("gen_workers", 0), subset, args.smoke)
        n = backfill_norms(raw, run_dir)
        if n:
            logger.info("computed update norms for %d imported states", n)
    if do_judge:
        launch_workers("judge", run_dir, runtime.get("judge_workers", 0), subset, args.smoke)
        logger.info("wrote %d per-state summaries", write_summaries(raw, run_dir))


def phase_analyze(raw: dict, run_dir: Path) -> None:
    from ecosystem_experiment.analyze import analyze
    analyze(run_dir, raw)


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> Path:
    setup_logging()
    p = argparse.ArgumentParser(description="Ecosystem-scale drift under sequential adapter integration")
    p.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    p.add_argument("--run-dir", default=None, help="continue an earlier run folder")
    p.add_argument("--phase", default="all",
                   choices=["all", *PHASES, "generate", "judge"], help="which phase(s) to run")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run (config `smoke:` overrides)")
    p.add_argument("--allow-config-change", action="store_true",
                   help="resume even though generation/dataset/detector settings changed")
    p.add_argument("--worker", choices=["generate", "judge"], help=argparse.SUPPRESS)
    p.add_argument("--subset", choices=["screen"], help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    os.chdir(REPO_ROOT)

    if args.worker:  # subprocess on one GPU
        run_dir = Path(args.run_dir)
        run_worker(args.worker, yaml.safe_load(open(run_dir / "config_resolved.yaml")), run_dir, args.subset)
        return run_dir

    raw = load_raw_config(args.config, smoke=args.smoke)
    run_dir = prepare_run_dir(args, raw)
    logger.info("run folder: %s", run_dir)
    phase = args.phase
    if phase in ("all", "discover"):
        phase_discover(raw, run_dir)
    if phase in ("all", "plan") or (phase not in ("discover",) and not (run_dir / "plan.json").exists()):
        phase_plan(raw, run_dir)
    if phase in ("all", "screen"):
        phase_generate_and_judge(raw, run_dir, args, subset="screen")
    if phase in ("all", "compose"):
        phase_generate_and_judge(raw, run_dir, args, subset=None)
    if phase == "generate":
        phase_generate_and_judge(raw, run_dir, args, subset=None, do_judge=False)
    if phase == "judge":
        phase_generate_and_judge(raw, run_dir, args, subset=None, do_generate=False)
    if phase in ("all", "analyze", "compose", "judge"):
        phase_analyze(raw, run_dir)
    print(f"\nAll files written to: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()

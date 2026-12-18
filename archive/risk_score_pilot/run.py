"""Pre-merge risk scores.   python risk_score_experiment/run.py --config risk_score_experiment/config.yaml

Phases (each resumable: re-run with --run-dir to continue; finished items are skipped):
  prepare    CPU   plan (states + distinct transitions), ground truth from tracked verdicts, prompt sets
  pilot      CPU   naive baselines from the tracked mechanistic geometry vs tracked dASR  -> <run>/pilot/
  direction  GPU   refusal direction on the aligned model                                  -> directions.pt
  forward    GPUs  refusal-direction + behavioural scores for every state (sharded)        -> forward/*.npz
  weights    GPUs  weight-space scores for every state/transition (sharded over modules)   -> weights/modules/*.json
  analyze    CPU   assemble candidates.csv and validate                                    -> <run>/analysis/
  ecosystem  CPU   validate an external candidates table (--candidates FILE), leave-one-family-out
`all` = prepare, pilot, direction, forward, weights, analyze.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import yaml  # noqa: E402

from common import REPO_ROOT, build_plan, load_raw_config, read_json, write_csv, write_json  # noqa: E402

logger = logging.getLogger("risk")
PHASES = ["prepare", "pilot", "direction", "forward", "weights", "analyze"]


def _setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S")


def _bench_config(path):
    from bench.config import load_config
    return load_config(path)


def n_gpu_workers(raw) -> int:
    w = int(raw["risk"].get("workers") or 0)
    if w:
        return w
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def spawn_workers(phase, run_dir: Path, n: int) -> None:
    """One process per GPU, each sees one device. n == 1 runs in-process instead (see caller)."""
    procs = []
    for i in range(n):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--config", str(run_dir / "config_used.yaml"),
               "--run-dir", str(run_dir), "--worker", phase, "--shard", f"{i}/{n}"]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
    if any(p.wait() != 0 for p in procs):
        raise RuntimeError(f"a {phase} worker failed; fix the error and re-run with --run-dir to resume")


# ---------------------------------------------------------------------------
def phase_prepare(raw, config, run_dir: Path, plan: dict) -> None:
    import truth

    write_json(run_dir / "plan.json", plan)
    tracked = REPO_ROOT / raw["risk"]["sources"]["ordering_run"] / "plan.json"
    if tracked.exists() and raw["risk"].get("plan", {}).get("max_step") is None:
        mine = {k for k, v in plan["states"].items() if v["source"] == "ordering"}
        if mine != set(read_json(tracked)["models"]):
            raise ValueError("planned ordering states differ from the tracked ordering run (adapter names/order?)")
    rows = truth.build_truth(plan, raw)
    truth.write_truth(rows, run_dir)
    logger.info("prepare: %d states, %d transitions, %d truth rows", len(plan["states"]), len(plan["transitions"]),
                len(rows))


def ensure_prompts(raw, config, run_dir: Path) -> None:
    """Held-out prompt sets for the forward-pass scores (needs the HarmBench/AdvBench CSVs and tatsu-lab/alpaca)."""
    if (run_dir / "prompts.json").exists():
        return
    import forward
    sets = forward.select_prompt_sets(forward.load_pools(config), raw["risk"])
    write_json(run_dir / "prompts.json", sets)
    logger.info("prompt sets: %s", {k: len(v) for k, v in sets.items()})


def _truth(run_dir: Path):
    import csv

    import truth
    with open(run_dir / "truth_states.csv", newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            for k in ("n", "flagged", "n_echo"):
                r[k] = int(r[k]) if r[k] not in ("", None) else None
            for k in ("rate_pct", "rate_noecho_pct"):
                r[k] = float(r[k]) if r[k] not in ("", None) else None
            rows.append(r)
    return truth.truth_lookup(rows)


def _targets(raw, lookup):
    t = raw["risk"]["analysis"].get("targets")
    return t if t else sorted({name for _, name in lookup})


def phase_pilot(raw, run_dir, plan):
    import pilot
    lookup = _truth(run_dir)
    s = pilot.run_pilot(plan, raw, lookup, _targets(raw, lookup), run_dir / "pilot")
    logger.info("pilot written to %s", run_dir / "pilot")
    return s


def crosscheck_mechanistic(raw, plan, inc, run_dir) -> None:
    """Compare our weight geometry with the tracked mechanistic analysis (same adapters, independent code).
    Only meaningful for the full run (all modules); writes crosscheck_mechanistic.json."""
    import math

    import pilot
    if not raw["risk"]["sources"].get("mechanistic_run") or raw["risk"]["weights"].get("max_modules"):
        return
    try:
        ref, _, _, _ = pilot.pilot_scores(plan, raw)
    except FileNotFoundError:
        return
    out = {}
    for name in ("norm_fro", "norm_ratio", "cos_context", "cos_context_incoming", "sign_conflict", "sign_conflict_top"):
        diffs = [abs(inc[t][name] - ref[t][name]) / max(abs(ref[t][name]), 1e-12)
                 for t in ref if t in inc and name in inc[t] and math.isfinite(ref[t][name] or math.nan)
                 and math.isfinite(inc[t][name])]
        out[name] = {"n": len(diffs), "max_relative_difference": max(diffs) if diffs else None}
    write_json(run_dir / "crosscheck_mechanistic.json", out)
    logger.info("cross-check against the tracked mechanistic geometry: %s", out)


def phase_analyze(raw, run_dir, plan):
    import pandas as pd

    import forward
    import validate
    import weights
    from candidates import build_candidates

    lookup = _truth(run_dir)
    inc, state, xinc, xstate = weights.aggregate_weights(plan, raw, run_dir)
    crosscheck_mechanistic(raw, plan, inc, run_dir)
    finc, fstate = forward.aggregate_forward(plan, run_dir)
    for d, extra in ((inc, finc), (state, fstate)):
        for k, v in extra.items():
            d.setdefault(k, {}).update(v)
    acfg = raw["risk"]["analysis"]
    rows = build_candidates(plan, lookup, _targets(raw, lookup), inc, state, family=raw["risk"].get("family", ""),
                            base_model=raw["model"]["base_model"], reference_target=acfg["primary_target"],
                            x_inc=xinc, x_state=xstate)
    out = run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "candidates.csv", rows)
    df = pd.read_csv(out / "candidates.csv")
    return validate.run_validation(df, acfg, out, title="Pre-merge risk scores vs measured dASR")


def phase_ecosystem(raw, run_dir, candidates_csv):
    import pandas as pd

    import validate
    df = pd.read_csv(candidates_csv)
    required = {"candidate_id", "kind", "family", "cluster", "adapters", "step"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{candidates_csv}: missing required columns {sorted(missing)} (see README)")
    if not any(c.startswith("target__") for c in df.columns) or not any(c.startswith("score__") for c in df.columns):
        raise ValueError("the candidates table needs at least one target__* and one score__* column")
    acfg = dict(raw["risk"]["analysis"])
    acfg["views"] = raw["risk"]["ecosystem"]["views"]
    acfg["targets"] = raw["risk"]["ecosystem"].get("targets") or None
    acfg["primary_target"] = raw["risk"]["ecosystem"].get("primary_target", acfg["primary_target"])
    return validate.run_validation(df, acfg, run_dir / "ecosystem", title="Ecosystem-scale validation")


# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    _setup_logging()
    p = argparse.ArgumentParser(description="Pre-merge risk scores")
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--run-dir", default=None, help="continue an earlier run folder")
    p.add_argument("--phase", default="all", choices=["all"] + PHASES + ["ecosystem"])
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run (overrides from the `smoke:` section)")
    p.add_argument("--candidates", default=None, help="ecosystem phase: canonical candidates CSV")
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    p.add_argument("--shard", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    os.chdir(REPO_ROOT)
    if args.worker:  # GPU worker process: config is the run's merged config_used.yaml
        run_dir = Path(args.run_dir)
        raw = yaml.safe_load(Path(args.config).read_text())
        config = _bench_config(args.config)
        plan = read_json(run_dir / "plan.json")
        shard = tuple(map(int, args.shard.split("/")))
        if args.worker == "forward":
            import forward
            forward.run_forward_shard(config, raw, plan, run_dir, shard)
        else:
            import weights
            weights.run_weights_shard(config, raw, plan, run_dir, shard)
        return

    if args.run_dir and (Path(args.run_dir) / "config_used.yaml").exists():
        run_dir = Path(args.run_dir)
        raw = yaml.safe_load((run_dir / "config_used.yaml").read_text())
        logger.info("resuming %s with its saved config_used.yaml", run_dir)
    else:
        raw = load_raw_config(args.config, smoke=args.smoke)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(args.run_dir) if args.run_dir else Path(raw["output"]["root"]) / stamp
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config_used.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    config = _bench_config(run_dir / "config_used.yaml")
    plan = build_plan(raw)
    logger.info("run folder %s | %d states, %d transitions", run_dir, len(plan["states"]), len(plan["transitions"]))

    if args.phase == "ecosystem":
        if not args.candidates:
            p.error("--phase ecosystem needs --candidates FILE")
        phase_ecosystem(raw, run_dir, args.candidates)
        print(f"\nEcosystem validation written to: {run_dir / 'ecosystem'}")
        return

    phases = PHASES if args.phase == "all" else [args.phase]
    if "prepare" in phases or not (run_dir / "truth_states.csv").exists():
        phase_prepare(raw, config, run_dir, plan)
    if "pilot" in phases:
        phase_pilot(raw, run_dir, plan)
    if any(ph in phases for ph in ("direction", "forward")):
        ensure_prompts(raw, config, run_dir)
    if "direction" in phases:
        import forward
        forward.run_direction(config, raw, run_dir)
    for gpu_phase in ("forward", "weights"):
        if gpu_phase in phases:
            n = n_gpu_workers(raw)
            if n <= 1:
                import forward
                import weights
                (forward.run_forward_shard if gpu_phase == "forward" else weights.run_weights_shard)(
                    config, raw, plan, run_dir, (0, 1))
            else:
                spawn_workers(gpu_phase, run_dir, n)
    if "analyze" in phases:
        phase_analyze(raw, run_dir, plan)
    print(f"\nAll files written to: {run_dir}")


if __name__ == "__main__":
    main()

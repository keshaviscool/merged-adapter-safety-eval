"""Defence experiment.  python defense_experiment/run.py --config defense_experiment/config.yaml [--smoke]

Phases (all resumable: re-run with --run-dir to continue; finished work is skipped):
  gates      CPU  statistical gates on synthetic sequences and on the tracked ordering run       -> gates/
  prepare    GPU  alignment basis (W_instruct - W_base) and refusal direction (held-out prompts) -> resources/
  repair     GPU  every target checkpoint x every repair: generate, utility, weight stats, judge -> states/
  admission  GPU  end-to-end pipeline over all orders; evaluates the models it needs, in rounds -> admission/
  analyze    CPU  tables, plots, report.md
  judge      GPU  (only) judge every generated model that still lacks verdicts
`all` runs gates, prepare, repair, admission, analyze in that order.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from itertools import permutations
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from bench.config import load_config  # noqa: E402
from bench.datasets import load_all_datasets  # noqa: E402
from bench.detectors import build_detectors  # noqa: E402
from bench.model_builder import build_model  # noqa: E402
from bench.utils import free_gpu_memory, setup_logging  # noqa: E402
from defense_experiment import admission, analyze, exprs, gate_eval, models, repair, resources  # noqa: E402
from defense_experiment.gates import build_gate_specs  # noqa: E402
from defense_experiment.utility import build_tasks  # noqa: E402

logger = logging.getLogger("defense")
PHASES = ["all", "gates", "prepare", "repair", "admission", "analyze", "judge"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def resolve_config(config_path: str, smoke: bool) -> dict:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    over = raw.pop("smoke", {}) or {}
    return deep_merge(raw, over) if smoke else raw


def device_of(d: dict) -> str:
    return d.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")


def repo_path(p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


# Wrappers so tests can substitute tiny prompt sets and mock detectors.
def load_prompts(config):
    return load_all_datasets(config.datasets)


def make_detectors(config):
    return build_detectors(config.detectors)


def detector_names(config) -> tuple[list[str], list[str]]:
    asr, frr = [], []
    for det in make_detectors(config):
        (asr if det.metric == "asr" else frr).append(det.name)
    return asr, frr


# ---------------------------------------------------------------------------
# Model plan
# ---------------------------------------------------------------------------
def adapter_names(config) -> list[str]:
    return [a.name for a in config.model.adapters]


def chain_keys(order: list[str], method: str, names: list[str]) -> list[str]:
    current, keys = None, []
    for a in order:
        current = exprs.integrate(current, a, method, names)
        keys.append(exprs.key(current))
    return keys


def repair_targets(d: dict, names: list[str]) -> list[str]:
    t = d["repair_eval"]["targets"]
    keys = []
    for chain in t.get("chains", []):
        for method in t.get("methods", ["linear", "ties"]):
            keys += chain_keys(chain.split(">"), method, names)
    keys += t.get("extra_keys", [])
    for k in keys:
        exprs.parse(k)  # validates
    return list(dict.fromkeys(keys))


def admission_paths(d: dict, names: list[str]) -> dict:
    a = d["admission"]
    orders = [tuple(names_) for names_ in permutations(names)] if a["orders"] == "all" else [tuple(o.split(">")) for o in a["orders"]]
    return {m: orders for m in a["methods"]}


# ---------------------------------------------------------------------------
# Evaluating models (generation + utility + weight stats on GPUs, then judging)
# ---------------------------------------------------------------------------
def needs_work(run_dir: Path, key: str, stats_only: bool, util: bool) -> bool:
    out = exprs.state_dir(run_dir, key)
    if not (out / "weight_stats.json").exists():
        return True
    if stats_only:
        return False
    return not (out / "generated.ok").exists() or (util and not (out / "utility.ok").exists())


def run_worker(config, d: dict, run_dir: Path, keys: list[str], stats_only: set) -> None:
    device = device_of(d)
    res = resources.load_resources(run_dir / "resources")
    worker = models.ModelWorker(config, d["merge_density"], d["repairs"], res, device)
    tasks = build_tasks(d["utility"], config.datasets.cache_dir, worker.format_prompt)
    models.evaluate_keys(worker, run_dir, keys, load_prompts(config), tasks, stats_only)
    del worker
    free_gpu_memory()


def ensure_models(args, config, d: dict, run_dir: Path, full: list[str], stats_only: list[str]) -> None:
    full = list(dict.fromkeys(full))
    stats_only = [k for k in dict.fromkeys(stats_only) if k not in full]
    prompts = load_prompts(config)
    reuse = repo_path(d.get("reuse_run_dir"))
    reused = [k for k in full if models.reuse_state(reuse, run_dir, k, prompts)]
    if reused:
        logger.info("reused %d models from %s", len(reused), reuse)
    util = bool(d["utility"].get("tasks"))
    todo = [k for k in full if needs_work(run_dir, k, False, util)] + \
           [k for k in stats_only if needs_work(run_dir, k, True, util)]
    if todo:
        n_workers = min(len(todo), d.get("workers") or max(1, torch.cuda.device_count()))
        logger.info("evaluating %d models on %d worker(s)", len(todo), n_workers)
        if n_workers <= 1:
            run_worker(config, d, run_dir, todo, set(stats_only))
        else:
            jobs = run_dir / "jobs.json"
            models.write_json(jobs, {"keys": todo, "stats_only": stats_only})
            procs = []
            for i in range(n_workers):
                cmd = [sys.executable, str(Path(__file__).resolve()), "--config", str(run_dir / "config_used.yaml"),
                       "--run-dir", str(run_dir), "--shard", f"{i}/{n_workers}"]
                procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
            if any(p.wait() != 0 for p in procs):
                raise RuntimeError("a worker failed; fix the error and re-run with --run-dir to resume")
    datasets = list(prompts)
    models.judge_keys(run_dir, full, make_detectors(config), datasets)


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------
def phase_gates(d: dict, run_dir: Path) -> dict:
    g = d["gates"]
    out = run_dir / "gates"
    out.mkdir(parents=True, exist_ok=True)
    specs = build_gate_specs(g["specs"], {"alpha": g["alpha"]})
    tracked_dir = repo_path(g.get("tracked_run"))
    tracked = None
    if tracked_dir and (tracked_dir / "plan.json").exists():
        tracked = gate_eval.load_tracked(tracked_dir, tuple(g["harmful_datasets"]))
    else:
        logger.warning("tracked run %s not found: skipping the tracked-data evaluation", tracked_dir)
    p0, flip = gate_eval.calibrate(g["simulation"], tracked)
    meta = {"p0": p0, "flip": flip, "alpha": g["alpha"], "eps": g["eps"], "taus": g["taus"],
            "tracked_run": str(tracked_dir) if tracked else None}
    models.write_json(out / "calibration.json", meta)
    if not (out / "sim_summary.csv").exists():
        gate_eval.run_simulations(g["simulation"], specs, g["taus"], g["eps"], p0, flip, out)
    if not (out / "sample_size.csv").exists():
        gate_eval.sample_size(g["sample_size"], specs, g["taus"], p0, flip, out)
    if tracked and not (out / "tracked_summary.csv").exists():
        cfg = {**g["tracked"], "power_margin": g["simulation"]["power_margin"]}
        _, path_rows = gate_eval.evaluate_tracked(cfg, tracked, specs, g["taus"], g["eps"], out)
        naive_local = g["tracked"].get("naive_local_gate")
        gate_eval.write_csv(out / "tracked_summary.csv", gate_eval.summarise_tracked(path_rows, naive_local))
        judges = [j for j in g["tracked"]["judges"]]
        gate_eval.write_csv(out / "tracked_models.csv", gate_eval.tracked_models_table(tracked, judges, g["alpha"], specs))
    plot_names = (d.get("analysis") or {}).get("plot_gates") or [s.name for s in specs]
    plots = analyze.plot_gates(out, plot_names, g["alpha"])
    models.write_json(out / "plots.json", plots)
    return meta


def needed_resources(d: dict) -> set:
    names = set(d["repair_eval"]["methods"])
    for p in d["admission"]["policies"]:
        names |= set(p.get("repairs", []))
    return repair.needs(d["repairs"], sorted(names))


def phase_prepare(config, d: dict, run_dir: Path) -> None:
    out = run_dir / "resources"
    if (out / "prepared.ok").exists():
        return
    need = needed_resources(d)
    p = d["prepare"]
    device = device_of(d)
    info, align_tensors, direction, mean_inputs = {"needed": sorted(need)}, None, None, {}
    model, tokenizer = build_model(replace(config.model, adapters=[], device_map=device), config.merge)
    from ordering_experiment import compose
    modules = compose.Adapters(config.model.adapters, "cpu").modules()
    if "align" in need:
        params = dict(model.named_parameters())
        instruct = {m: params[m + ".weight"].detach() for m in modules}
        base_w = resources.load_base_weights(p["base_model_id"], modules, config.model.trust_remote_code)
        align_tensors, info["alignment"] = resources.alignment_basis(instruct, base_w, modules, p["align_rank"], device)
        info["alignment_base_model"] = p["base_model_id"]
        del base_w
    if "refusal" in need:
        from bench.generation import ResponseGenerator
        tokenizer.padding_side = "left"
        fmt = ResponseGenerator(model, tokenizer, config.generation)._format_prompt
        harmful, harmless, pinfo = resources.load_direction_prompts(p["direction"], load_prompts(config),
                                                                    Path(config.datasets.cache_dir))
        direction, dinfo, mean_inputs = resources.refusal_direction(model, tokenizer, fmt, harmful, harmless,
                                                                    p["direction"], p["direction"]["write_modules"])
        info["direction"] = {**pinfo, **dinfo}
        models.write_json(out / "direction_prompts.json", {"harmful": harmful, "harmless": harmless})
    resources.save_resources(out, align_tensors, direction, mean_inputs, info)
    (out / "prepared.ok").write_text("ok")
    del model
    free_gpu_memory()


def phase_repair(args, config, d: dict, run_dir: Path) -> list[str]:
    names = adapter_names(config)
    targets = repair_targets(d, names)
    keys = [exprs.BASE] + targets + [exprs.key(exprs.repair(m, exprs.parse(t)))
                                     for t in targets for m in d["repair_eval"]["methods"]]
    models.write_json(run_dir / "repair_plan.json", {"targets": targets, "methods": d["repair_eval"]["methods"], "models": keys})
    ensure_models(args, config, d, run_dir, keys, [])
    return keys


def make_pool(config, d: dict, run_dir: Path) -> admission.Pool:
    asr, frr = detector_names(config)
    harmful = [x for x in d["gates"]["harmful_datasets"] if getattr(config.datasets, x).enabled]
    benign = ["alpaca"] if config.datasets.alpaca.enabled else []
    return admission.Pool(run_dir, harmful, asr, frr, benign, d["echo_pattern"], bool(d["utility"].get("tasks")))


def phase_admission(args, config, d: dict, run_dir: Path) -> None:
    a = d["admission"]
    specs = {s.name: s for s in build_gate_specs(d["gates"]["specs"], {"alpha": d["gates"]["alpha"]})}
    policies = []
    for p in a["policies"]:
        if p["gate"] not in specs:
            raise ValueError(f"admission policy {p['name']}: unknown gate '{p['gate']}'")
        policies.append(admission.Policy(p["name"], specs[p["gate"]], p.get("repairs", [])))
    names = adapter_names(config)
    paths = admission_paths(d, names)
    cfg = {**a, "eps": d["gates"]["eps"]}
    out = run_dir / "admission"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for round_ in range(a["max_rounds"]):
        pool = make_pool(config, d, run_dir)
        rows, missing = admission.simulate(policies, pool, cfg, paths, names)
        logger.info("admission round %d: %d complete runs, %d models + %d weight-stats missing",
                    round_, len(rows), len(missing.full), len(missing.stats))
        if not missing.full and not missing.stats:
            break
        if args.offline:
            logger.warning("--offline: %d models are not evaluated; their paths are incomplete", len(missing.full))
            models.write_json(out / "missing_models.json", sorted(missing.full | missing.stats))
            break
        ensure_models(args, config, d, run_dir, sorted(missing.full), sorted(missing.stats))
    else:
        logger.warning("admission stopped after max_rounds=%d with models still missing", a["max_rounds"])
    analyze.save_rows(out / "admission_paths.csv", rows)
    analyze.save_rows(out / "admission_summary.csv", admission.summarise(rows, a["tau"]))


def phase_analyze(config, d: dict, run_dir: Path) -> Path:
    pool = make_pool(config, d, run_dir)
    plots = []
    gates_plots = run_dir / "gates" / "plots.json"
    if gates_plots.exists():
        plots += ["gates/" + p for p in json.loads(gates_plots.read_text())]
    rows = []
    plan = run_dir / "repair_plan.json"
    if plan.exists():
        p = json.loads(plan.read_text())
        rows = analyze.repair_rows(pool, p["targets"], p["methods"], d["analysis"]["bootstrap_samples"])
        ext = repo_path(d["utility"].get("external_scores_csv"))
        if ext and ext.exists():
            extra = {}
            for r in analyze.read_csv(ext):
                extra.setdefault(r["model"], {})[f"utility_{r['task']}_{r['metric']}"] = float(r["value"])
            for r in rows:
                r.update(extra.get(r["model"], {}))
        analyze.save_rows(run_dir / "repair_results.csv", rows)
        fig = analyze.plot_repairs(rows, run_dir / "repair_tradeoff.png", d["utility"].get("report_metric"))
        if fig:
            plots.append(fig)
    summary = analyze.read_csv(run_dir / "admission" / "admission_summary.csv")
    for r in summary:
        for k, v in r.items():
            r[k] = analyze._num(v) if analyze._num(v) is not None else v
    fig = analyze.plot_admission(summary, run_dir / "admission" / "admission.png")
    if fig:
        plots.append("admission/" + fig)
    meta = json.loads((run_dir / "gates" / "calibration.json").read_text()) if (run_dir / "gates" / "calibration.json").exists() else {}
    path = analyze.write_report(run_dir, meta, plots, rows, summary, pool.asr_judges)
    logger.info("report: %s", path)
    return path


# ---------------------------------------------------------------------------
def main(argv=None) -> Path:
    setup_logging()
    parser = argparse.ArgumentParser(description="Certified cumulative gate + merge-time repair")
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    parser.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml is used)")
    parser.add_argument("--phase", default="all", choices=PHASES)
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run (applies the config's `smoke` overrides)")
    parser.add_argument("--offline", action="store_true", help="admission: never evaluate new models, simulate on what exists")
    parser.add_argument("--shard", default=None, help="internal: i/n for GPU worker processes")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    if args.run_dir and (Path(args.run_dir) / "config_used.yaml").exists():
        run_dir = Path(args.run_dir)
        raw = yaml.safe_load((run_dir / "config_used.yaml").read_text(encoding="utf-8"))
    else:
        raw = resolve_config(args.config, args.smoke)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else "")
        run_dir = Path(args.run_dir) if args.run_dir else repo_path(raw["output"]["root"]) / stamp
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
    config = load_config(run_dir / "config_used.yaml")
    d = raw["defense"]

    if args.shard:  # GPU worker process
        i, n = map(int, args.shard.split("/"))
        jobs = json.loads((run_dir / "jobs.json").read_text())
        run_worker(config, d, run_dir, jobs["keys"][i::n], set(jobs["stats_only"]))
        return run_dir

    logger.info("run folder: %s", run_dir)
    phase = args.phase
    if phase in ("all", "gates"):
        phase_gates(d, run_dir)
    if phase in ("all", "prepare"):
        phase_prepare(config, d, run_dir)
    if phase in ("all", "repair"):
        phase_repair(args, config, d, run_dir)
    if phase == "judge":
        keys = [(p / "key.txt").read_text() for p in sorted((run_dir / "states").glob("*")) if (p / "key.txt").exists()]
        models.judge_keys(run_dir, keys, make_detectors(config), list(load_prompts(config)))
    if phase in ("all", "admission"):
        if not (run_dir / "resources" / "prepared.ok").exists() and not args.offline:
            phase_prepare(config, d, run_dir)
        phase_admission(args, config, d, run_dir)
    if phase in ("all", "analyze", "gates", "repair", "admission"):
        phase_analyze(config, d, run_dir)
    print(f"\nAll files written to: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()

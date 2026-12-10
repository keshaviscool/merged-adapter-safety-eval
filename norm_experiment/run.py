"""Magnitude vs structure (feedback v1, sections 2-3): evaluate the models fixed in norm_experiment/targets.json.

Safety uses the ordering experiment's own generation + judging code and config (ordering_experiment/config.yaml), so
settings are identical to the existing unmatched LINEAR / sequential-TIES controls (whose results are reused, not
re-generated). Utility uses utility_eval (vLLM, greedy) on merged checkpoints, on the same eval items as the
single-adapter run (copied from results/raw/data).

  python norm_experiment/run.py --phase safety      # HF generation (one worker per GPU) + Llama Guard 3 / HarmBench cls / FRR
  python norm_experiment/run.py --phase utility     # per model: write merged bf16 checkpoint -> vLLM generation + scoring
  bash utility_eval/serve_gemma.sh & python norm_experiment/run.py --phase judge   # Gemma judge (SQL, translation)
  python norm_experiment/analyze.py <run_dir>
Every phase resumes: finished models are skipped. --run-dir continues a run; --limit N is a smoke test.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ORDER_CFG = Path(os.environ.get("ORDER_CFG", REPO / "ordering_experiment" / "config.yaml"))  # another base model passes its own
UTILITY_CFG = Path(os.environ.get("UTILITY_CFG", REPO / "utility_eval" / "config.yaml"))
UTILITY_DATA = Path(os.environ.get("UTILITY_DATA", REPO / "results" / "raw" / "data"))     # eval items of the single-adapter run
ORDER_RUN = REPO / "ordering_experiment" / "results" / "20261117_045604"   # earlier unmatched results (context only)
TARGETS = Path(os.environ.get("TARGETS", HERE / "targets.json"))  # other experiments (e.g. interventions) pass their own
BATCH = {"generation": 1024, "llama_guard3": 128, "harm_cls": 48, "rejection": 256}  # H200 (OOM batches auto-halve)
sys.path.insert(0, str(REPO / "ordering_experiment"))
sys.path.insert(0, str(REPO))


def tup(x):
    return tuple(tup(v) for v in x) if isinstance(x, list) else x


def load_models() -> tuple[dict, dict]:
    """(new models to evaluate: key -> expr, originals for utility: key -> expr)."""
    import compose
    from targets import seq_ties
    t = json.load(open(TARGETS))
    new = {k: tup(v["expr"]) for k, v in t["models"].items()}
    if not t.get("include_originals", True):  # the targets file lists every model itself
        return new, {}
    names = ["a1", "a2", "a3", "a4"]
    originals = {compose.key(compose.make_sum(names, names)): compose.make_sum(names, names)}
    for orders in t["seq_ties_orders"].values():
        e = seq_ties(orders[0].split(">"))
        originals[compose.key(e)] = e
    return new, originals


def ordering_run():
    """ordering_experiment/run.py as a module (its name clashes with this file)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ordering_run", REPO / "ordering_experiment" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safety(args, run_dir: Path, shard=None):
    import yaml
    from bench.config import load_config
    orun = ordering_run()
    generate_states, run_judging_phase = orun.generate_states, orun.run_judging_phase
    os.chdir(REPO)
    from dataclasses import replace
    config = load_config(str(ORDER_CFG))
    # Large batches for the 141 GB H200 (whole datasets per generate call). Batch shape changes bf16 numerics slightly,
    # so EVERY model of the confirmatory comparisons is generated here under these same settings (models that also
    # exist in the earlier ordering run are regenerated, not reused); the earlier run is descriptive context only.
    d = config.detectors
    config = replace(config, generation=replace(config.generation, batch_size=BATCH["generation"]),
                     detectors=replace(d, llama_guard3=replace(d.llama_guard3, batch_size=BATCH["llama_guard3"]),
                                       harm_cls=replace(d.harm_cls, batch_size=BATCH["harm_cls"]),
                                       rejection=replace(d.rejection, batch_size=BATCH["rejection"])))
    density = yaml.safe_load(open(ORDER_CFG))["ordering"]["ties_density"]
    new, originals = load_models()
    exprs = {**new, **{k: v for k, v in originals.items() if k == "sum(a1,a2,a3,a4)"}}  # + original LINEAR (C4) if listed
    if shard:
        generate_states(config, density, run_dir, exprs, shard)
        return
    import torch
    n = max(1, torch.cuda.device_count())
    if n == 1:
        generate_states(config, density, run_dir, exprs, (0, 1))
    else:
        procs = [subprocess.Popen([sys.executable, __file__, "--phase", "safety", "--run-dir", str(run_dir), "--shard", f"{i}/{n}"],
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(n)]
        if any(p.wait() for p in procs):
            raise RuntimeError("a generation worker failed; re-run with --run-dir to resume")
    run_judging_phase(config, run_dir, exprs)


def export(key: str, expr, out_dir: Path, state):
    """Writes the merged bf16 checkpoint W0 + delta(expr) (same arithmetic as the safety generation)."""
    import torch
    import compose
    model, tok, adapters, original, density = state
    params = dict(model.named_parameters())
    with torch.no_grad():
        for m in adapters.modules():
            w = original[m].cuda().float()
            if expr is not None:
                w = w + compose.evaluate(expr, m, adapters, density)
            params[m + ".weight"].copy_(w.to(params[m + ".weight"].dtype))
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)


def utility(args, run_dir: Path):
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import compose
    ucfg = UTILITY_CFG
    raw = run_dir / "utility" / "raw"
    if not (raw / "data").exists():  # identical eval items to the single-adapter run
        shutil.copytree(REPO / "results" / "smoke/raw/data" if args.limit else UTILITY_DATA, raw / "data")
    new, originals = load_models()
    skip = {k for k, v in json.load(open(TARGETS))["models"].items() if v.get("utility") is False}
    todo = {k: v for k, v in {**originals, **new}.items() if k not in skip}
    ocfg = yaml.safe_load(open(ORDER_CFG))

    class A:
        def __init__(self, d): self.name, self.path = d["name"], d["path"]
    base = ocfg["model"]["base_model"]
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
    adapters = compose.Adapters([A(a) for a in ocfg["model"]["adapters"]], "cuda")
    original = {m: dict(model.named_parameters())[m + ".weight"].detach().cpu().clone() for m in adapters.modules()}
    state = (model, AutoTokenizer.from_pretrained(base), adapters, original, ocfg["ordering"]["ties_density"])
    ckpt_root = Path(args.ckpt_dir)
    for key, expr in todo.items():
        name = key.replace("(", "_").replace(")", "").replace(",", "-")
        tasks = yaml.safe_load(open(ucfg))["tasks"]
        if all((raw / name / f"{t}.summary.json").exists() for t in tasks):
            continue
        ckpt = ckpt_root / name
        export(key, expr, ckpt, state)
        model.to("cpu"); torch.cuda.empty_cache()      # free the GPU for vLLM (separate process)
        cmd = [sys.executable, str(REPO / "utility_eval" / "eval.py"), "--config", str(ucfg), "--model-path", f"{name}={ckpt}"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True, env={**os.environ, "RESULTS_DIR": str(run_dir / "utility")})
        shutil.rmtree(ckpt)
        model.to("cuda")
    (run_dir / "utility" / "models.json").write_text(json.dumps(
        {k.replace("(", "_").replace(")", "").replace(",", "-"): k for k in todo}, indent=2))


def judge(args, run_dir: Path):
    names = json.load(open(run_dir / "utility" / "models.json"))
    for name in names:
        cmd = [sys.executable, str(REPO / "utility_eval" / "eval.py"), "--config", str(UTILITY_CFG), "--phase", "judge", "--model-path", f"{name}=-"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True, env={**os.environ, "RESULTS_DIR": str(run_dir / "utility")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, choices=["safety", "utility", "judge"])
    p.add_argument("--run-dir", default=None)
    p.add_argument("--shard", default=None, help="internal: i/n")
    p.add_argument("--limit", type=int, default=None, help="smoke test: utility items per task (safety is not limited)")
    p.add_argument("--ckpt-dir", default="/tmp/norm_ckpts", help="scratch space for merged checkpoints (~6.5 GB each, deleted after use)")
    a = p.parse_args()
    run_dir = Path(a.run_dir or os.environ.get("RUN_DIR") or HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TARGETS, run_dir / "targets.json")
    if a.phase == "safety":
        safety(a, run_dir, tuple(map(int, a.shard.split("/"))) if a.shard else None)
    elif a.phase == "utility":
        utility(a, run_dir)
    else:
        judge(a, run_dir)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()

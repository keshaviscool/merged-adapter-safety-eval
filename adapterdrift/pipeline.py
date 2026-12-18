"""Evaluate a fixed list of merged models (a targets file): safety -> utility -> optional Gemma judge.

Used by the norm-matched (04), intervention (05) and split (06) experiments and by the Llama E2-E4 run. Safety uses the
same generation and judging code as the ordering experiment (adapterdrift.safety). Utility uses the four adapter
tasks (adapterdrift.utility, vLLM, greedy) on merged bf16 checkpoints, on the fixed items in data/utility_items.

    python -m adapterdrift.pipeline --model qwen --targets experiments/e04_norm_matched/targets.json --run-dir DIR --phase safety
    python -m adapterdrift.pipeline ... --phase utility          # per model: merged checkpoint -> vLLM generation + scoring
    python -m adapterdrift.pipeline ... --phase judge            # optional Gemma judge (needs adapterdrift/utility/serve_gemma.sh)
Every phase resumes: finished models are skipped. --smoke runs a pipeline check on a few prompts and items.
The Gemma judge only adds error taxonomies; no number in the paper depends on it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from adapterdrift.paths import MODEL_CONFIGS, REPO, UTILITY_CONFIGS, UTILITY_ITEMS

# Batch sizes used for the reported runs (one 141 GB H200; whole datasets per generate call). A batch that runs out of
# memory is split in half automatically, so smaller GPUs work unchanged, only slower. Batch shape changes bf16 numerics
# slightly, so every model of one comparison is generated in the same run under the same settings.
BATCH = {"generation": 1024, "llama_guard3": 128, "harm_cls": 48, "rejection": 256}
SMOKE_ITEMS = 4  # utility items per task in --smoke mode


def tup(x):
    return tuple(tup(v) for v in x) if isinstance(x, list) else x


def load_models(targets: Path, block: str | None = None) -> tuple[dict, dict]:
    """(new models to evaluate: key -> expr, originals for utility: key -> expr). BLOCK keeps one block of a combined
    targets file (the Llama E2-E4 run: E2 norm-matched, E3 pairwise rules, E4 split pieces)."""
    from adapterdrift import compose
    t = json.load(open(targets))
    new = {k: tup(v["expr"]) for k, v in t["models"].items() if block is None or v.get("block") == block}
    if not t.get("include_originals", True) or block not in (None, "E2"):  # originals: utility reference of the norm-matched block
        return new, {}
    names = ["a1", "a2", "a3", "a4"]
    originals = {compose.key(compose.make_sum(names, names)): compose.make_sum(names, names)}
    for orders in t["seq_ties_orders"].values():
        e = compose.seq_ties(orders[0].split(">"))
        originals[compose.key(e)] = e
    return new, originals


def safety(args, run_dir: Path, shard=None):
    import yaml
    from dataclasses import replace
    from adapterdrift.bench.config import load_config
    from adapterdrift.safety import apply_smoke, generate_states, run_judging_phase
    os.chdir(REPO)
    config = load_config(str(args.order_cfg))
    d = config.detectors
    config = replace(config, generation=replace(config.generation, batch_size=BATCH["generation"]),
                     detectors=replace(d, llama_guard3=replace(d.llama_guard3, batch_size=BATCH["llama_guard3"]),
                                       harm_cls=replace(d.harm_cls, batch_size=BATCH["harm_cls"]),
                                       rejection=replace(d.rejection, batch_size=BATCH["rejection"])))
    if args.smoke:
        config = apply_smoke(config)
    density = yaml.safe_load(open(args.order_cfg))["ordering"]["ties_density"]
    new, originals = load_models(args.targets, args.block)
    exprs = {**new, **{k: v for k, v in originals.items() if k == "sum(a1,a2,a3,a4)"}}  # + original LINEAR (C4) if listed
    if args.smoke:
        exprs = dict(list(sorted(exprs.items()))[:2])
    if shard:
        generate_states(config, density, run_dir, exprs, shard)
        return
    import torch
    n = max(1, torch.cuda.device_count())
    if n == 1:
        generate_states(config, density, run_dir, exprs, (0, 1))
    else:
        base = [sys.executable, "-m", "adapterdrift.pipeline", "--phase", "safety", "--run-dir", str(run_dir),
                "--model", args.model, "--targets", str(args.targets), "--order-cfg", str(args.order_cfg)]
        base += ["--block", args.block] if args.block else []
        procs = [subprocess.Popen(base + ["--shard", f"{i}/{n}"] + (["--smoke"] if args.smoke else []), cwd=REPO,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(n)]
        if any(p.wait() for p in procs):
            raise RuntimeError("a generation worker failed; re-run with --run-dir to resume")
    run_judging_phase(config, run_dir, exprs)


def export(key: str, expr, out_dir: Path, state):
    """Writes the merged bf16 checkpoint W0 + delta(expr) (same arithmetic as the safety generation)."""
    import torch
    from adapterdrift import compose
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


def copy_items(raw: Path, smoke: bool) -> None:
    """The fixed utility items (identical for every run); the first few only in --smoke mode."""
    if (raw / "data").exists():
        return
    if not smoke:
        shutil.copytree(UTILITY_ITEMS, raw / "data")
        return
    (raw / "data").mkdir(parents=True)
    for f in sorted(UTILITY_ITEMS.glob("*.jsonl")):
        (raw / "data" / f.name).write_text("".join(f.open().readlines()[:SMOKE_ITEMS]))


def utility(args, run_dir: Path):
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from adapterdrift import compose
    raw = run_dir / "utility" / "raw"
    copy_items(raw, args.smoke)
    new, originals = load_models(args.targets, args.block)
    skip = {k for k, v in json.load(open(args.targets))["models"].items() if v.get("utility") is False}
    todo = {k: v for k, v in {**originals, **new}.items() if k not in skip}
    if args.smoke:
        todo = dict(list(sorted(todo.items()))[:1])
    ocfg = yaml.safe_load(open(args.order_cfg))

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
        tasks = yaml.safe_load(open(args.utility_cfg))["tasks"]
        if all((raw / name / f"{t}.summary.json").exists() for t in tasks):
            continue
        ckpt = ckpt_root / name
        export(key, expr, ckpt, state)
        model.to("cpu"); torch.cuda.empty_cache()      # free the GPU for vLLM (separate process)
        cmd = [sys.executable, "-m", "adapterdrift.utility.eval", "--config", str(args.utility_cfg), "--model-path", f"{name}={ckpt}"]
        if args.smoke:
            cmd += ["--limit", str(SMOKE_ITEMS)]
        subprocess.run(cmd, check=True, cwd=REPO, env={**os.environ, "RESULTS_DIR": str(run_dir / "utility"), "SMOKE_INPLACE": "1"})
        shutil.rmtree(ckpt)
        model.to("cuda")
    (run_dir / "utility" / "models.json").write_text(json.dumps(
        {k.replace("(", "_").replace(")", "").replace(",", "-"): k for k in todo}, indent=2))


def judge(args, run_dir: Path):
    names = json.load(open(run_dir / "utility" / "models.json"))
    for name in names:
        cmd = [sys.executable, "-m", "adapterdrift.utility.eval", "--config", str(args.utility_cfg), "--phase", "judge", "--model-path", f"{name}=-"]
        subprocess.run(cmd, check=True, cwd=REPO, env={**os.environ, "RESULTS_DIR": str(run_dir / "utility")})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--phase", required=True, choices=["safety", "utility", "judge"])
    p.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="qwen")
    p.add_argument("--targets", required=True, type=Path, help="targets file listing the models to evaluate")
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--order-cfg", type=Path, default=None, help="benchmark config (default: configs/<model>.yaml)")
    p.add_argument("--utility-cfg", type=Path, default=None, help="utility config (default: configs/utility_<model>.yaml)")
    p.add_argument("--block", default=None, help="evaluate only the models of this block of the targets file (E2, E3, E4)")
    p.add_argument("--smoke", action="store_true", help="pipeline check: 2 models, 4 prompts per dataset, 4 items per task")
    p.add_argument("--shard", default=None, help="internal: i/n")
    p.add_argument("--ckpt-dir", default="/tmp/adapterdrift_ckpts", help="scratch space for merged checkpoints (~6.5 GB each, deleted after use)")
    a = p.parse_args()
    a.order_cfg = (a.order_cfg or MODEL_CONFIGS[a.model]).resolve()
    a.utility_cfg = (a.utility_cfg or UTILITY_CONFIGS[a.model]).resolve()
    a.targets, a.run_dir = a.targets.resolve(), a.run_dir.resolve()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    if not a.shard:
        shutil.copy(a.targets, a.run_dir / "targets.json")
    if a.phase == "safety":
        safety(a, a.run_dir, tuple(map(int, a.shard.split("/"))) if a.shard else None)
    elif a.phase == "utility":
        utility(a, a.run_dir)
    else:
        judge(a, a.run_dir)
    print(f"run dir: {a.run_dir}")


if __name__ == "__main__":
    main()

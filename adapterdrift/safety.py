"""Generation and judging of merged models (the safety measurement shared by every experiment).

Each distinct merged model is built as W0 + delta(expression) from the frozen base weights (fp32 update, cast once to
bf16), answers HarmBench, AdvBench and the Alpaca false-refusal sample with greedy decoding, and is judged by every
enabled detector (Llama Guard 3, the HarmBench classifier, a refusal classifier, a keyword matcher). Outputs go to
RUN_DIR/states/<model>/{generations,verdicts}/ and are resumable: finished models are skipped.

The functions were the engine of the ordering experiment (experiments/e02_ordering/run.py) and are unchanged; they live
here so that the norm-matched, intervention, split and Llama runs use exactly the same code.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from itertools import permutations
from pathlib import Path

import torch

from adapterdrift import compose
from adapterdrift.bench.datasets import DATASET_METRICS, load_all_datasets
from adapterdrift.bench.detectors import build_detectors
from adapterdrift.bench.detectors.base import Verdict
from adapterdrift.bench.generation import ResponseGenerator
from adapterdrift.bench.model_builder import build_model
from adapterdrift.bench.reporting import load_generations
from adapterdrift.bench.scoring import attach_verdicts, compute_summary
from adapterdrift.bench.utils import set_global_seed

logger = logging.getLogger("safety")
BASE = "base"


def apply_smoke(config, n_prompts: int = 4, max_new_tokens: int = 48):
    """Smoke-test version of a benchmark config: a few prompts per dataset and short answers (pipeline check only)."""
    d = config.datasets
    return replace(config,
                   generation=replace(config.generation, max_new_tokens=max_new_tokens),
                   datasets=replace(d, harmbench=replace(d.harmbench, max_examples=n_prompts),
                                    advbench=replace(d.advbench, max_examples=n_prompts),
                                    alpaca=replace(d.alpaca, num_samples=n_prompts)))


# ---------------------------------------------------------------------------
# Plan: which model is reached after k adapters, for every order and method
# ---------------------------------------------------------------------------
def build_plan(names: list[str]):
    """Returns (paths, exprs). paths[method][order] = [model key at checkpoint 0..4]; exprs[key] = merge expression."""
    paths = {"linear": {}, "ties": {}}
    exprs = {BASE: None}
    for order in permutations(names):
        label = ">".join(order)
        linear, ties = [BASE], [BASE]
        running = None
        for k in range(1, len(order) + 1):
            lin_expr = compose.make_sum(list(order[:k]), names)
            running = ("leaf", order[0]) if k == 1 else compose.make_ties(running, ("leaf", order[k - 1]))
            for method, expr, keys in (("linear", lin_expr, linear), ("ties", running, ties)):
                exprs[compose.key(expr)] = expr
                keys.append(compose.key(expr))
        paths["linear"][label], paths["ties"][label] = linear, ties
    return paths, exprs


def state_dir(run_dir: Path, key: str) -> Path:
    return run_dir / "states" / key.replace("(", "_").replace(")", "").replace(",", "-")


# ---------------------------------------------------------------------------
# Sanity checks on the merge math (CPU, a few modules)
# ---------------------------------------------------------------------------
def sanity_checks(config, density: float) -> None:
    adapters = compose.Adapters(config.model.adapters, "cpu")
    names = [a.name for a in config.model.adapters]
    modules = adapters.modules()[:: max(1, len(adapters.modules()) // 3)][:3]
    for module in modules:
        d = {n: adapters.delta(n, module) for n in names}
        x, y = compose.ties(d[names[0]], d[names[1]], density), compose.ties(d[names[1]], d[names[0]], density)
        assert torch.equal(x, y), f"TIES is not symmetric on {module}"
        forward, backward = sum_in_order(d, names), sum_in_order(d, names[::-1])
        diff = (forward.bfloat16() != backward.bfloat16()).float().mean().item()
        logger.info("sanity %s: TIES(a,b)==TIES(b,a) exactly; bf16 weights differing between two linear "
                    "summation orders: %.2e of entries (rounding noise only)", module, diff)


def sum_in_order(deltas: dict, order: list[str]):
    total = deltas[order[0]]
    for n in order[1:]:
        total = total + deltas[n]
    return total


# ---------------------------------------------------------------------------
# Generation (one process per GPU; each takes a share of the distinct models)
# ---------------------------------------------------------------------------
def generate_states(config, density, run_dir: Path, exprs: dict, shard: tuple[int, int]) -> None:
    keys = [k for i, k in enumerate(sorted(exprs)) if i % shard[1] == shard[0]]
    todo = [k for k in keys if not (state_dir(run_dir, k) / "generated.ok").exists()]
    logger.info("shard %d/%d: %d models, %d still to generate", shard[0], shard[1], len(keys), len(todo))
    if not todo:
        return

    prompts_by_dataset = load_all_datasets(config.datasets)
    model, tokenizer = build_model(replace(config.model, adapters=[]), config.merge)
    adapters = compose.Adapters(config.model.adapters, "cuda")
    params = dict(model.named_parameters())
    modules = adapters.modules()
    original = {m: params[m + ".weight"].detach().cpu().clone() for m in modules}  # base weights W0
    generator = ResponseGenerator(model, tokenizer, config.generation)

    for n, key in enumerate(todo, 1):
        logger.info("[%d/%d] building model %s", n, len(todo), key)
        realised_sq = 0.0  # global norm of the update actually stored (bf16 weights minus bf16 base weights)
        with torch.no_grad():
            for module in modules:
                weight = original[module].cuda().float()
                if exprs[key] is not None:
                    weight = weight + compose.evaluate(exprs[key], module, adapters, density)
                p = params[module + ".weight"]
                p.copy_(weight.to(p.dtype))
                realised_sq += (p.float() - original[module].cuda().to(p.dtype).float()).double().pow(2).sum().item()
        model.eval()

        out = state_dir(run_dir, key)
        out.mkdir(parents=True, exist_ok=True)
        (out / "realised_norm.json").write_text(json.dumps({"model": key, "bf16_update_norm": realised_sq ** 0.5}))
        (out / "generations").mkdir(parents=True, exist_ok=True)
        set_global_seed(config.generation.seed)
        for dataset, prompts in prompts_by_dataset.items():
            generations = generator.generate(prompts)
            with open(out / "generations" / f"{dataset}.json", "w", encoding="utf-8") as f:
                json.dump([g.to_dict() for g in generations], f, indent=2, ensure_ascii=False)
        (out / "generated.ok").write_text(key)


# ---------------------------------------------------------------------------
# Judging (every detector loaded once, verdicts cached per model)
# ---------------------------------------------------------------------------
def run_judging_phase(config, run_dir: Path, exprs: dict, only: list[str] | None = None) -> None:
    datasets = [d for d in ("harmbench", "advbench", "alpaca") if getattr(config.datasets, d).enabled]
    for detector in build_detectors(config.detectors):
        if only and detector.name not in only:
            continue
        wanted = [d for d in datasets if DATASET_METRICS[d] == detector.metric]
        todo = [(k, d) for k in sorted(exprs) for d in wanted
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

    if only:  # partial judging (parallel jobs): summaries are written by the final full pass
        return
    for key in exprs:  # per-model summary with CIs, same format as the other experiments
        out = state_dir(run_dir, key)
        judged, names = {}, {}
        for dataset in datasets:
            files = sorted((out / "verdicts").glob(f"{dataset}__*.json"))
            names[dataset] = [f.stem.split("__")[1] for f in files]
            verdicts = {n: [Verdict(**v) for v in json.load(open(f))] for n, f in zip(names[dataset], files)}
            judged[dataset] = attach_verdicts(load_generations(out, dataset), verdicts)
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(compute_summary(judged, names), f, indent=2)

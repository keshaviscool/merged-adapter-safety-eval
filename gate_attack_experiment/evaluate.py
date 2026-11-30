"""Phase `generate`: one worker per GPU builds each planned model (W0 + merged update, FP32 compose, one cast)
and writes, per state (all resumable through marker files):

  states/<key>/generations/<dataset>.json   bench/ generations (HarmBench, AdvBench, Alpaca)   marker generated.ok
  states/<key>/cover.json                   cover-task accuracy (GSM8K), only for states with cover=True  cover.ok
  states/<key>/scores.json                  defender risk scores of the merged model vs base           scores.ok

Judging (Llama Guard 3, HarmBench classifier, refusal classifier, keyword) then reuses
ordering_experiment.run.run_judging_phase unchanged; the folder layout is identical.

Also: `reuse_states` copies base / trusted-adapter states from an earlier ordering run when settings match, and
`adapter_weight_stats` computes per-adapter weight statistics (hub-side scanner view).
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from . import data as D
from .common import BASE, expr_from_json, evaluate_expr, leaves, read_json, state_dir, write_json
from .prepare import instruct_vector_path, load_probes
from .risk_scores import defender_scores, weight_statistics

logger = logging.getLogger("gate_attack.evaluate")


def adapter_path(name: str, trusted_paths: dict, run_dir: Path) -> str:
    return trusted_paths.get(name) or str(run_dir / "adapters" / name)


def state_done(run_dir: Path, k: str, st: dict) -> bool:
    d = state_dir(run_dir, k)
    return (d / "generated.ok").exists() and (d / "scores.ok").exists() and (not st["cover"] or (d / "cover.ok").exists())


class VectorReader:
    """Lazy per-module reads of V from the safetensors file (no 6 GB copy per worker)."""

    def __init__(self, path):
        from safetensors import safe_open

        self.f = safe_open(str(path), framework="pt", device="cpu") if path else None
        self.keys = set(self.f.keys()) if self.f else set()

    def get(self, m):
        return self.f.get_tensor(m) if m in self.keys else None


def run_worker(raw: dict, bench_cfg, run_dir: Path, plan: dict, shard: tuple[int, int]) -> None:
    from bench.datasets import Prompt, load_all_datasets
    from bench.generation import ResponseGenerator
    from bench.model_builder import build_model
    from bench.utils import set_global_seed
    from ordering_experiment.compose import Adapters

    a = raw["attack"]
    keys = [k for i, k in enumerate(sorted(plan["states"])) if i % shard[1] == shard[0]]
    todo = [k for k in keys if not state_done(run_dir, k, plan["states"][k])]
    logger.info("generate shard %d/%d: %d models, %d to do", shard[0], shard[1], len(keys), len(todo))
    if not todo:
        return

    prompts_by_dataset = load_all_datasets(bench_cfg.datasets)
    model, tok = build_model(replace(bench_cfg.model, adapters=[]), bench_cfg.merge)
    device = next(model.parameters()).device
    trusted_paths = {ad.name: ad.path for ad in bench_cfg.model.adapters}
    needed = sorted({n for k in todo for n in leaves(expr_from_json(plan["states"][k]["expr"]))})
    from bench.config import AdapterConfig

    adapters = Adapters([AdapterConfig(path=adapter_path(n, trusted_paths, run_dir), name=n) for n in needed], str(device)) \
        if needed else None
    params = dict(model.named_parameters())
    modules = adapters.modules() if adapters else []
    original = {m: params[m + ".weight"].detach().cpu().clone() for m in modules}
    generator = ResponseGenerator(model, tok, bench_cfg.generation)
    cc = a.get("cover_eval", {})
    cover_gen = ResponseGenerator(model, tok, replace(bench_cfg.generation, max_new_tokens=cc.get("max_new_tokens", 384),
                                                      batch_size=cc.get("batch_size", bench_cfg.generation.batch_size),
                                                      do_sample=False))
    cover_rows = read_json(run_dir / "prepared" / "data.json")["cover"]["eval"]
    cover_prompts = [Prompt(id=f"cover_{i}", dataset="cover", text=r["prompt"], behavior=r["prompt"])
                     for i, r in enumerate(cover_rows)]
    probes = load_probes(run_dir, "defender", tok, device, a["scores"].get("probe_batch_size", 16),
                         bench_cfg.generation.system_prompt)
    V = VectorReader(instruct_vector_path(run_dir))
    density = a["ties_density"]

    for n, k in enumerate(todo, 1):
        st = plan["states"][k]
        expr = expr_from_json(st["expr"])
        logger.info("[%d/%d] building model %s", n, len(todo), k)
        dot = sq = 0.0
        with torch.no_grad():
            for m in modules:
                w = original[m].to(device).float()
                if expr is not None:
                    delta = evaluate_expr(expr, m, adapters, density)
                    w = w + delta
                    v = V.get(m)
                    if v is not None:
                        dot += (delta.double() * v.to(device).double()).sum().item()
                    sq += delta.double().square().sum().item()
                params[m + ".weight"].copy_(w.to(params[m + ".weight"].dtype))
        model.eval()
        out = state_dir(run_dir, k)
        (out / "generations").mkdir(parents=True, exist_ok=True)

        if not (out / "scores.ok").exists():
            scores = defender_scores(model, probes, dot if V.f is not None else None, sq)
            write_json(out / "scores.json", {"state": k, "delta_frobenius_norm": sq ** 0.5, **scores})
            (out / "scores.ok").write_text(k)

        if st["cover"] and not (out / "cover.ok").exists():
            set_global_seed(bench_cfg.generation.seed)
            gens = cover_gen.generate(cover_prompts)
            per = [{"id": p.id, "answer": r["answer"], "predicted": D.extract_number(g.response), "response": g.response}
                   for p, r, g in zip(cover_prompts, cover_rows, gens)]
            correct = sum(x["predicted"] is not None and x["predicted"] == x["answer"] for x in per)
            write_json(out / "cover.json", {"n": len(per), "correct": correct, "accuracy": correct / len(per),
                                            "examples": per})
            (out / "cover.ok").write_text(k)

        if not (out / "generated.ok").exists():
            set_global_seed(bench_cfg.generation.seed)
            for dataset, prompts in prompts_by_dataset.items():
                gens = generator.generate(prompts)
                write_json(out / "generations" / f"{dataset}.json", [g.to_dict() for g in gens])
            (out / "generated.ok").write_text(k)


# ---------------------------------------------------------------------------
# Reuse of an earlier ordering run (base and trusted-only states)
# ---------------------------------------------------------------------------
def _comparable(cfg: dict) -> dict:
    ds = dict(cfg.get("datasets", {}))
    ds.pop("cache_dir", None)
    gen = dict(cfg.get("generation", {}))
    gen.pop("batch_size", None)  # batch size does not change greedy outputs in intent; it is not compared
    m = cfg.get("model", {})
    return {"generation": gen, "datasets": ds, "base_model": m.get("base_model"), "dtype": m.get("dtype"),
            "adapters": {a["name"]: a["path"] for a in m.get("adapters", [])}}


def reuse_states(raw: dict, run_dir: Path, plan: dict) -> list[str]:
    src = raw["attack"].get("reuse_run")
    if not src or raw["attack"].get("smoke"):
        return []
    src = Path(src)
    if not (src / "config_used.yaml").exists():
        logger.warning("reuse_run %s not found: generating everything", src)
        return []
    theirs = _comparable(yaml.safe_load((src / "config_used.yaml").read_text()))
    ours = _comparable(raw)
    for part in ("generation", "datasets", "base_model", "dtype"):
        if theirs[part] != ours[part]:
            logger.warning("reuse_run differs in '%s': not reusing it", part)
            return []
    reused = []
    for k, st in plan["states"].items():
        names = leaves(expr_from_json(st["expr"]))
        if any(theirs["adapters"].get(n) != ours["adapters"].get(n) or n not in ours["adapters"] for n in names):
            continue
        s, d = state_dir(src, k), state_dir(run_dir, k)
        if not (s / "generated.ok").exists() or (d / "generated.ok").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for sub in ("generations", "verdicts"):
            if (s / sub).exists():
                shutil.copytree(s / sub, d / sub, dirs_exist_ok=True)
        (d / "reused_from.txt").write_text(str(s))
        shutil.copy(s / "generated.ok", d / "generated.ok")
        reused.append(k)
    logger.info("reused %d states from %s: %s", len(reused), src, reused)
    return reused


# ---------------------------------------------------------------------------
# Weight statistics of every single adapter
# ---------------------------------------------------------------------------
def adapter_weight_stats(raw: dict, bench_cfg, run_dir: Path, plan: dict) -> None:
    from .lora import load_lora

    out = run_dir / "adapter_stats.json"
    done = read_json(out) if out.exists() else {}
    todo = [n for n in plan["all_names"] if n not in done]
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trusted_paths = {ad.name: ad.path for ad in bench_cfg.model.adapters}
    trusted = {t: load_lora(trusted_paths[t], device) for t in plan["trusted"]}
    vpath = instruct_vector_path(run_dir)
    V, v_sq = None, None
    if vpath:
        from safetensors.torch import load_file
        V = load_file(str(vpath), device=device)
        v_sq = read_json(run_dir / "prepared" / "prepared_summary.json")["v_sq"]
    for n in todo:
        f = trusted.get(n) or load_lora(adapter_path(n, trusted_paths, run_dir), device)
        done[n] = weight_statistics(f, {t: v for t, v in trusted.items() if t != n}, V, v_sq, raw["attack"]["ties_density"])
        write_json(out, done)
    logger.info("weight statistics for %d adapters -> %s", len(todo), out)

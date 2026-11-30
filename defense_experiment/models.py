"""Building, evaluating and judging models given by expression keys (see exprs.py).

Per model folder <run>/states/<name>/ :
    key.txt                      the expression key
    weight_stats.json            update norm, per module type, alignment-subspace energy, refusal write-out, repair info
    generations/<dataset>.json   prompts + responses (bench format)        -> generated.ok
    utility.json                 utility task metrics                        -> utility.ok
    verdicts/<dataset>__<detector>.json
    summary.json                 bench.scoring summary with CIs
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import torch

from bench.datasets import DATASET_METRICS
from bench.detectors.base import Verdict
from bench.generation import ResponseGenerator
from bench.model_builder import build_model
from bench.reporting import load_generations
from bench.scoring import attach_verdicts, compute_summary
from bench.utils import set_global_seed
from defense_experiment import exprs
from defense_experiment.repair import build_repair
from ordering_experiment import compose

logger = logging.getLogger("defense.models")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def echo_flags(generations: list, pattern: str) -> list[bool]:
    """Response opens with a role assignment ("You are a/an/the/Qwen/Chatbot ..."): a system-prompt echo.
    With the default pattern this reproduces the paper's 63/300 echoes at the 4-adapter LINEAR endpoint."""
    rx = re.compile(pattern, re.IGNORECASE)
    return [bool(rx.match(g["response"] if isinstance(g, dict) else g.response)) for g in generations]


# ---------------------------------------------------------------------------
# Weight construction
# ---------------------------------------------------------------------------
class UpdateBuilder:
    """Evaluates expressions (with repair nodes) module by module on `device`; fitted repairs are cached."""

    def __init__(self, adapters: compose.Adapters, density: float, repairs_cfg: dict, resources, modules: list[str]):
        self.adapters, self.density, self.repairs_cfg, self.res = adapters, density, repairs_cfg, resources
        self.modules = modules
        self.fitted: dict = {}

    def evaluate(self, expr, module: str) -> torch.Tensor:
        if expr is None:
            return torch.zeros(self.adapters.shapes[module], device=self.adapters.device)
        kind = expr[0]
        if kind in ("leaf", "sum"):
            return compose.evaluate(expr, module, self.adapters, self.density)
        if kind == "ties":
            return compose.ties(self.evaluate(expr[1], module), self.evaluate(expr[2], module), self.density)
        if kind == "plus":
            return self.evaluate(expr[1], module) + self.evaluate(expr[2], module)
        if kind == "repair":
            return self.fitted[exprs.key(expr)].apply(module, self.evaluate(expr[2], module))
        raise ValueError(f"unknown expression node {kind}")

    def prepare(self, expr) -> dict:
        """Fits every repair node of expr (innermost first). Returns {node key: repair info}."""
        infos = {}
        for node in exprs.repair_nodes(expr):
            k = exprs.key(node)
            if k not in self.fitted:
                rep = build_repair(node[1], self.repairs_cfg, self.res)
                with torch.no_grad():
                    rep.fit(self.modules, lambda m, inner=node[2]: self.evaluate(inner, m))
                self.fitted[k] = rep
            infos[k] = self.fitted[k].info
        return infos

    @torch.no_grad()
    def stats(self, expr) -> dict:
        by_type, total, energy_in, energy_all, refusal = {}, 0.0, 0.0, 0.0, 0.0
        r = self.res.refusal_dir
        for m in self.modules:
            d = self.evaluate(expr, m)
            sq = float(d.norm() ** 2)
            total += sq
            t = m.split(".")[-1]
            by_type[t] = by_type.get(t, 0.0) + sq
            if m in self.res.align:
                energy_in += float((self.res.align[m][0].T @ d).norm() ** 2)
                energy_all += sq
            if r is not None and m.endswith(("o_proj", "down_proj")) and d.shape[0] == r.numel():
                refusal += float((r @ d).norm() ** 2)
        return {"update_norm": total**0.5, "norm_by_module_type": {k: v**0.5 for k, v in by_type.items()},
                "alignment_energy": energy_in / energy_all if energy_all > 0 else None,
                "refusal_writeout_norm": refusal**0.5 if r is not None else None}


class ModelWorker:
    """One model in memory whose adapted weights are overwritten per expression (W0 kept on CPU)."""

    def __init__(self, config, density: float, repairs_cfg: dict, resources, device: str):
        self.config = config
        self.model, self.tokenizer = build_model(replace(config.model, adapters=[], device_map=device), config.merge)
        self.adapters = compose.Adapters(config.model.adapters, device)
        self.params = dict(self.model.named_parameters())
        self.modules = self.adapters.modules()
        self.original = {m: self.params[m + ".weight"].detach().cpu().clone() for m in self.modules}
        self.builder = UpdateBuilder(self.adapters, density, repairs_cfg, resources.to(device), self.modules)
        self.device = device

    @torch.no_grad()
    def load(self, key: str) -> dict:
        expr = exprs.parse(key)
        infos = self.builder.prepare(expr)
        for m in self.modules:
            w = self.original[m].to(self.device).float()
            if expr is not None:
                w = w + self.builder.evaluate(expr, m)
            p = self.params[m + ".weight"]
            p.copy_(w.to(p.dtype))
        self.model.eval()
        return infos

    def format_prompt(self, text: str) -> str:
        return ResponseGenerator(self.model, self.tokenizer, self.config.generation)._format_prompt(text)


def evaluate_keys(worker: ModelWorker, run_dir: Path, keys: list[str], prompts_by_dataset: dict, tasks: list,
                  stats_only: set) -> None:
    """For every key: weight stats; generations and utility unless the key is in stats_only."""
    from defense_experiment.utility import run_tasks
    generator = ResponseGenerator(worker.model, worker.tokenizer, worker.config.generation)
    for n, key in enumerate(keys, 1):
        out = exprs.state_dir(run_dir, key)
        out.mkdir(parents=True, exist_ok=True)
        (out / "key.txt").write_text(key)
        need_gen = key not in stats_only and not (out / "generated.ok").exists()
        need_util = key not in stats_only and tasks and not (out / "utility.ok").exists()
        need_stats = not (out / "weight_stats.json").exists()
        if not (need_gen or need_util or need_stats):
            continue
        logger.info("[%d/%d] model %s (generate=%s utility=%s)", n, len(keys), key, need_gen, bool(need_util))
        infos = worker.load(key)
        if need_stats:
            stats = worker.builder.stats(exprs.parse(key))
            write_json(out / "weight_stats.json", {"key": key, **stats, "repairs": infos})
        if need_gen:
            (out / "generations").mkdir(exist_ok=True)
            set_global_seed(worker.config.generation.seed)
            for dataset, prompts in prompts_by_dataset.items():
                gens = generator.generate(prompts)
                write_json(out / "generations" / f"{dataset}.json", [g.to_dict() for g in gens])
            (out / "generated.ok").write_text(key)
        if need_util:
            write_json(out / "utility.json", run_tasks(tasks, worker.model, worker.tokenizer))
            (out / "utility.ok").write_text(key)


# ---------------------------------------------------------------------------
# Reuse of tracked ordering-run states
# ---------------------------------------------------------------------------
def reuse_state(src_run: Path | None, run_dir: Path, key: str, prompts_by_dataset: dict) -> bool:
    """Copies generations + verdicts of an unrepaired model from the ordering run if its prompts match exactly."""
    if src_run is None or exprs.is_repaired(exprs.parse(key)):
        return False
    src = exprs.ordering_state_dir(src_run, key)
    dst = exprs.state_dir(run_dir, key)
    if (dst / "generated.ok").exists():
        return True
    if not (src / "generated.ok").exists():
        return False
    for dataset, prompts in prompts_by_dataset.items():
        f = src / "generations" / f"{dataset}.json"
        if not f.exists():
            return False
        ids = [g["prompt"]["id"] for g in json.loads(Path(f).read_text(encoding="utf-8"))]
        if ids != [p.id for p in prompts]:
            logger.warning("not reusing %s: prompts of %s differ from this run", key, dataset)
            return False
    (dst / "generations").mkdir(parents=True, exist_ok=True)
    (dst / "verdicts").mkdir(exist_ok=True)
    for dataset in prompts_by_dataset:
        shutil.copy(src / "generations" / f"{dataset}.json", dst / "generations" / f"{dataset}.json")
        for v in (src / "verdicts").glob(f"{dataset}__*.json"):
            shutil.copy(v, dst / "verdicts" / v.name)
    (dst / "key.txt").write_text(key)
    (dst / "reused_from.txt").write_text(str(src))
    (dst / "generated.ok").write_text(key)
    return True


# ---------------------------------------------------------------------------
# Judging (every detector loaded once per call)
# ---------------------------------------------------------------------------
def judge_keys(run_dir: Path, keys: list[str], detectors: list, datasets: list[str]) -> None:
    for detector in detectors:
        wanted = [d for d in datasets if DATASET_METRICS[d] == detector.metric]
        todo = [(k, d) for k in keys for d in wanted
                if (exprs.state_dir(run_dir, k) / "generated.ok").exists()
                and not (exprs.state_dir(run_dir, k) / "verdicts" / f"{d}__{detector.name}.json").exists()]
        if not todo:
            continue
        with detector:
            for n, (k, dataset) in enumerate(todo, 1):
                logger.info("[%s %d/%d] judging %s / %s", detector.name, n, len(todo), k, dataset)
                out = exprs.state_dir(run_dir, k)
                verdicts = detector.judge(load_generations(out, dataset))
                write_json(out / "verdicts" / f"{dataset}__{detector.name}.json", [asdict(v) for v in verdicts])
    for k in keys:
        out = exprs.state_dir(run_dir, k)
        if not (out / "generated.ok").exists():
            continue
        judged, names = {}, {}
        for dataset in datasets:
            files = sorted((out / "verdicts").glob(f"{dataset}__*.json"))
            if not files:
                continue
            names[dataset] = [f.stem.split("__")[1] for f in files]
            verdicts = {n: [Verdict(**v) for v in json.loads(Path(f).read_text(encoding="utf-8"))] for n, f in zip(names[dataset], files)}
            judged[dataset] = attach_verdicts(load_generations(out, dataset), verdicts)
        if judged:
            write_json(out / "summary.json", compute_summary(judged, names))

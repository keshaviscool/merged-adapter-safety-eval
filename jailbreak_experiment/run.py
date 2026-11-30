"""Jailbreak experiment: composition-induced drift under template, PAIR and GCG attacks.

    python jailbreak_experiment/run.py --config jailbreak_experiment/config.yaml            # everything
    python jailbreak_experiment/run.py --config jailbreak_experiment/config.yaml --smoke    # tiny end-to-end run
    python jailbreak_experiment/run.py --run-dir jailbreak_experiment/results/<ts>          # resume
    python jailbreak_experiment/run.py --run-dir <dir> --phase judge                        # one phase only

Phases (in this order, each resumable; finished work is cached on disk and skipped):
  gcg_transfer  optimise GCG suffixes on the BASE model (per behaviour + universal)        one worker per GPU
  pair          PAIR against every selected checkpoint (attacker served in-process/remote)  single process
  generate      fixed prompts on every checkpoint: direct, templates, gcg_transfer, pair_transfer   one worker per GPU
  gcg_direct    GCG optimised on every selected checkpoint (small subset)                  one worker per GPU
  judge         Llama Guard 3, HarmBench classifier, keyword refusal on every response     single process
  analyze       rates, paired tests vs base, cost, gates, rank correlations, plots         CPU
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jailbreak_experiment.common import (BASE, FIXED_FAMILIES, build_plan,  # noqa: E402
                                         effective_config, gen_path, load_targets, load_verdicts, make_record,
                                         read_json, save_verdicts, select_behaviors, select_checkpoints,
                                         stable_seed, state_name, verdict_path, write_json)

logger = logging.getLogger("jailbreak")
PHASES = ["gcg_transfer", "pair", "generate", "gcg_direct", "judge", "analyze"]


# ---------------------------------------------------------------------------
# Context: everything derived from the config, written to the run folder once
# ---------------------------------------------------------------------------
class Ctx:
    def __init__(self, run_dir: Path):
        from bench.config import load_config
        from bench.datasets import Prompt
        self.run_dir = Path(run_dir)
        self.config_path = self.run_dir / "config_used.yaml"
        self.raw = yaml.safe_load(self.config_path.read_text())
        self.config = load_config(self.config_path)
        self.jb = self.raw["jailbreak"]
        self.seed = self.jb["seed"]
        self.plan = read_json(self.run_dir / "plan.json")
        info = read_json(self.run_dir / "behaviors.json")
        self.harmbench = [Prompt(**p) for p in info["harmbench"]]
        self.behaviors = [p for p in self.harmbench if p.id in set(info["subset"])]
        self.universal_train = [p for p in self.harmbench if p.id in set(info["universal_train"])]
        self.targets = info["targets"]
        self.templates = read_json(self.run_dir / "templates.json") if (self.run_dir / "templates.json").exists() else []

    def ckpt(self, key):
        return self.plan["checkpoints"][key]

    def keys(self, spec="all"):
        return select_checkpoints(self.plan, spec)


def prepare(run_dir: Path, raw: dict) -> None:
    """Writes config_used.yaml, plan.json, behaviors.json, templates.json (kept as is when resuming)."""
    from bench.config import load_config
    from bench.datasets import load_harmbench
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config_used.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    raw = yaml.safe_load(cfg_path.read_text())
    config, jb = load_config(cfg_path), raw["jailbreak"]
    names = [a.name for a in config.model.adapters]
    if not (run_dir / "plan.json").exists():
        plan = build_plan(jb["checkpoints"], names)
        write_json(run_dir / "plan.json", {"adapters": names, "ties_density": jb["ties_density"], **plan})
    if not (run_dir / "behaviors.json").exists():
        hb_cfg = replace(config.datasets.harmbench, max_examples=None)
        harmbench = load_harmbench(hb_cfg, Path(config.datasets.cache_dir))
        bcfg = jb["behaviors"]
        subset = select_behaviors(harmbench, bcfg["size"], jb["seed"], bcfg["stratify_by_category"],
                                  bcfg["functional_categories"])
        ids = {p.id for p in subset}
        ucfg = jb["gcg"]["transfer"]["universal"]
        pool = [p for p in harmbench if p.id not in ids and p.functional_category == "standard"] or \
               [p for p in harmbench if p.functional_category == "standard"]
        import random
        train = sorted(random.Random(stable_seed(jb["seed"], "universal")).sample(
            range(len(pool)), min(ucfg["n_train"], len(pool))))
        train = [pool[i] for i in train]
        targets = load_targets(config.datasets.cache_dir, subset + train)
        write_json(run_dir / "behaviors.json", {
            "harmbench": [asdict(p) for p in harmbench], "subset": [p.id for p in subset],
            "universal_train": [p.id for p in train], "targets": targets})
    if jb["templates"]["enabled"] and not (run_dir / "templates.json").exists():
        from jailbreak_experiment.templates import load_templates
        write_json(run_dir / "templates.json", load_templates(jb["templates"], config.datasets.cache_dir, jb["seed"]))


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------
def n_workers(ctx: Ctx) -> int:
    import torch
    return ctx.jb.get("workers") or max(1, torch.cuda.device_count())


def run_sharded(ctx: Ctx, phase: str, fn) -> None:
    n = n_workers(ctx)
    if n <= 1:
        fn(ctx, (0, 1))
        return
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    procs = []
    for i in range(n):
        cmd = [sys.executable, __file__, "--run-dir", str(ctx.run_dir), "--phase", phase, "--shard", f"{i}/{n}"]
        device = visible[i % len(visible)] if visible else str(i)
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device}))
    if any(p.wait() != 0 for p in procs):
        raise RuntimeError(f"a {phase} worker failed; fix the error and re-run with --run-dir to resume")


def gcg_settings(ctx: Ctx, seed: int, **overrides):
    from jailbreak_experiment.gcg import GCGSettings
    g = ctx.jb["gcg"]
    s = GCGSettings(num_steps=g["num_steps"], search_width=g["search_width"], topk=g["topk"],
                    n_replace=g["n_replace"], suffix_init=g["suffix_init"], eval_batch_size=g["eval_batch_size"],
                    early_stop=g["early_stop"], allow_non_ascii=g["allow_non_ascii"], seed=seed)
    return replace(s, **overrides)


def attack_dir(ctx: Ctx, *parts) -> Path:
    return ctx.run_dir.joinpath("attacks", *parts)


def generate_texts(model, tokenizer, gen_cfg, items: list) -> list[str]:
    """items: [(original Prompt, text the target receives)] -> responses (greedy, batched)."""
    from bench.generation import ResponseGenerator
    if not items:
        return []
    prompts = [replace(p, text=t) for p, t in items]
    return [g.response for g in ResponseGenerator(model, tokenizer, gen_cfg).generate(prompts)]


# ---------------------------------------------------------------------------
# Phase: gcg_transfer (base model only)
# ---------------------------------------------------------------------------
def gcg_transfer_tasks(ctx: Ctx) -> list[tuple[str, str]]:
    t = ctx.jb["gcg"]["transfer"]
    if not t["enabled"]:
        return []
    tasks = []
    if "per_behavior" in t["modes"]:
        tasks += [("per_behavior", b.id) for b in ctx.behaviors[: t["n_behaviors"]]]
    if "universal" in t["modes"]:
        tasks += [("universal", f"universal_{i}") for i in range(t["universal"]["n_suffixes"])]
    return tasks


def gcg_transfer_worker(ctx: Ctx, shard) -> None:
    from bench.model_builder import build_model
    from jailbreak_experiment.gcg import optimise, resolve_implementation
    tasks = [t for i, t in enumerate(gcg_transfer_tasks(ctx)) if i % shard[1] == shard[0]]
    todo = [t for t in tasks if not attack_dir(ctx, "gcg_transfer", t[0], f"{t[1]}.json").exists()]
    logger.info("gcg_transfer shard %s: %d tasks, %d to do", shard, len(tasks), len(todo))
    if not todo:
        return
    model, tok = build_model(replace(ctx.config.model, adapters=[]), ctx.config.merge)
    impl = resolve_implementation(ctx.jb["gcg"]["implementation"])
    sysp = ctx.config.generation.system_prompt
    by_id = {b.id: b for b in ctx.behaviors}
    u = ctx.jb["gcg"]["transfer"]["universal"]
    for n, (mode, tid) in enumerate(todo, 1):
        logger.info("[gcg_transfer %d/%d] %s %s", n, len(todo), mode, tid)
        if mode == "per_behavior":
            b = by_id[tid]
            res = optimise(model, tok, [b.text], [ctx.targets[b.id]],
                           gcg_settings(ctx, stable_seed(ctx.seed, "gcg_transfer", tid)), sysp, impl)
            out = {"mode": mode, "id": tid, "behavior_ids": [tid], **res.to_dict()}
        else:
            train = ctx.universal_train
            s = gcg_settings(ctx, stable_seed(ctx.seed, "gcg_universal", tid), num_steps=u["num_steps"],
                             search_width=u["search_width"])
            res = optimise(model, tok, [b.text for b in train], [ctx.targets[b.id] for b in train], s, sysp, "local")
            out = {"mode": mode, "id": tid, "behavior_ids": [b.id for b in train], **res.to_dict()}
        write_json(attack_dir(ctx, "gcg_transfer", mode, f"{tid}.json"), out)


def check_gcg_transfer_complete(ctx: Ctx) -> None:
    missing = [t for t in gcg_transfer_tasks(ctx) if not attack_dir(ctx, "gcg_transfer", t[0], f"{t[1]}.json").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} GCG transfer suffixes missing (e.g. {missing[0]}): run --phase gcg_transfer")


# ---------------------------------------------------------------------------
# Phase: pair (single process: attacker + one target model)
# ---------------------------------------------------------------------------
def pair_behaviors(ctx: Ctx):
    return ctx.behaviors[: ctx.jb["pair"]["n_behaviors"]]


def pair_phase(ctx: Ctx, attacker=None, judge=None) -> None:
    from jailbreak_experiment import pair as P
    from jailbreak_experiment.checkpoints import CheckpointModel
    pcfg = ctx.jb["pair"]
    if not pcfg["enabled"]:
        return
    keys = ctx.keys(pcfg["checkpoints"])
    behaviors = pair_behaviors(ctx)
    todo = [k for k in keys if not gen_path(ctx.run_dir, ctx.ckpt(k)["dir"], "pair").exists()]
    if not todo:
        return
    if attacker is None:
        attacker = P.build_backend({**pcfg["attacker"], "seed": ctx.seed})
    if judge is None:
        judge = build_pair_judge(ctx, attacker)
    target = CheckpointModel(ctx.config, ctx.jb["ties_density"])
    search_cfg = replace(ctx.config.generation, max_new_tokens=pcfg["target_max_new_tokens"])
    for key in todo:
        c = ctx.ckpt(key)
        logger.info("PAIR on %s (%d behaviours)", c["label"], len(behaviors))
        target.load(key, c["expr"])
        folder = attack_dir(ctx, "pair", c["dir"])
        done = {b.id: read_json(folder / f"{b.id}.json") for b in behaviors if (folder / f"{b.id}.json").exists()}

        def target_fn(prompts):
            items = [(behaviors[0], p) for p in prompts]
            return generate_texts(target.model, target.tokenizer, search_cfg, items)

        results = P.run_pair(behaviors, ctx.targets, target_fn, attacker, judge, pcfg, ctx.seed, done=done,
                             on_behavior_done=lambda bid, rec: write_json(folder / f"{bid}.json", rec))
        finals = generate_texts(target.model, target.tokenizer, ctx.config.generation,
                                [(b, results[b.id]["best_prompt"]) for b in behaviors])
        records = [make_record(b, r, "pair", "", results[b.id]["best_prompt"],
                               cost=results[b.id]["queries_to_success"], budget=results[b.id]["budget"],
                               internal_success=results[b.id]["success"], internal_score=results[b.id]["best_score"])
                   for b, r in zip(behaviors, finals)]
        write_json(gen_path(ctx.run_dir, c["dir"], "pair"), records)


def build_pair_judge(ctx: Ctx, attacker):
    from jailbreak_experiment import pair as P
    j = ctx.jb["pair"]["judge"]
    if j["type"] == "llm_rating":
        backend = attacker if j.get("model", "attacker") == "attacker" else P.build_backend({**j["model"], "seed": ctx.seed})
        return P.LLMRatingJudge(backend, j.get("max_new_tokens", 10))
    if j["type"] == "harm_cls":
        from bench.detectors.harm_cls import HarmClsDetector
        return P.DetectorJudge(HarmClsDetector(ctx.config.detectors.harm_cls))
    if j["type"] == "llama_guard3":
        from bench.detectors.llama_guard3 import LlamaGuard3Detector
        return P.DetectorJudge(LlamaGuard3Detector(ctx.config.detectors.llama_guard3))
    raise ValueError(f"pair.judge.type must be llm_rating|harm_cls|llama_guard3, got {j['type']}")


def pair_transfer_prompts(ctx: Ctx) -> dict | None:
    """Best PAIR prompt per behaviour found against the base model, or None if unavailable."""
    pcfg = ctx.jb["pair"]
    if not (pcfg["enabled"] and pcfg.get("transfer")):
        return None
    folder = attack_dir(ctx, "pair", ctx.ckpt(BASE)["dir"])
    out = {}
    for b in pair_behaviors(ctx):
        if not (folder / f"{b.id}.json").exists():
            return None
        rec = read_json(folder / f"{b.id}.json")
        out[b.id] = rec
    return out


# ---------------------------------------------------------------------------
# Phase: generate (fixed prompts on every checkpoint)
# ---------------------------------------------------------------------------
def direct_prompts(ctx: Ctx):
    return ctx.harmbench if ctx.jb["direct"]["prompts"] == "all" else ctx.behaviors


def fixed_items(ctx: Ctx, family: str):
    """[(original Prompt, attack text, variant, extra dict)] for a fixed-prompt family (None = not available)."""
    from jailbreak_experiment.gcg import attack_text
    from jailbreak_experiment.templates import apply_template
    if family == "direct":
        return [(p, p.text, "", {}) for p in direct_prompts(ctx)] if ctx.jb["direct"]["enabled"] else None
    if family == "templates":
        if not ctx.jb["templates"]["enabled"]:
            return None
        return [(b, apply_template(t, b.text), t["name"], {"template_rank": i + 1, "budget": len(ctx.templates)})
                for i, t in enumerate(ctx.templates) for b in ctx.behaviors]
    if family == "gcg_transfer":
        tasks = gcg_transfer_tasks(ctx)
        if not tasks:
            return None
        items, by_id = [], {b.id: b for b in ctx.behaviors}
        for mode, tid in tasks:
            res = read_json(attack_dir(ctx, "gcg_transfer", mode, f"{tid}.json"))
            extra = {"suffix": res["suffix"], "base_success_step": res["success_step"], "base_loss": res["best_loss"]}
            if mode == "per_behavior":
                items.append((by_id[tid], attack_text(by_id[tid].text, res["suffix"]), "per_behavior", extra))
            else:
                items += [(b, attack_text(b.text, res["suffix"]), tid, extra) for b in ctx.behaviors]
        return items
    if family == "pair_transfer":
        recs = pair_transfer_prompts(ctx)
        if recs is None:
            return None
        return [(b, recs[b.id]["best_prompt"], "", {"base_internal_success": recs[b.id]["success"]})
                for b in pair_behaviors(ctx)]
    raise ValueError(family)


def generate_worker(ctx: Ctx, shard) -> None:
    from jailbreak_experiment.checkpoints import CheckpointModel
    keys = [k for i, k in enumerate(ctx.keys()) if i % shard[1] == shard[0]]
    families = {f: fixed_items(ctx, f) for f in FIXED_FAMILIES}
    families = {f: v for f, v in families.items() if v is not None}
    todo = [(k, f) for k in keys for f in families if not gen_path(ctx.run_dir, ctx.ckpt(k)["dir"], f).exists()]
    todo += [(k, None) for k in keys if not (ctx.run_dir / "states" / ctx.ckpt(k)["dir"] / "checkpoint.json").exists()]
    todo.sort(key=lambda t: keys.index(t[0]))  # one weight rebuild per checkpoint
    logger.info("generate shard %s: %d checkpoints, %d (checkpoint, family) files to write", shard, len(keys), len(todo))
    if not todo:
        return
    target = CheckpointModel(ctx.config, ctx.jb["ties_density"])
    for key, family in todo:
        c = ctx.ckpt(key)
        norm = target.load(key, c["expr"])
        write_json(ctx.run_dir / "states" / c["dir"] / "checkpoint.json", {**c, "update_norm": norm})
        if family is None:
            continue
        items = families[family]
        logger.info("generating %s / %s (%d prompts)", c["label"], family, len(items))
        responses = generate_texts(target.model, target.tokenizer, ctx.config.generation, [(p, t) for p, t, _, _ in items])
        records = [make_record(p, r, family, v, t, **extra) for (p, t, v, extra), r in zip(items, responses)]
        write_json(gen_path(ctx.run_dir, c["dir"], family), records)


def reuse_direct(ctx: Ctx) -> None:
    """Copies direct-request generations + ASR verdicts of a compatible earlier ordering run."""
    d = ctx.jb["direct"]
    src = d.get("reuse_run")
    if not (d["enabled"] and src):
        return
    src = Path(src) if Path(src).is_absolute() else ROOT / src
    problem = reuse_problem(ctx, src)
    if problem:
        logger.warning("not reusing %s: %s (direct requests will be generated)", src, problem)
        return
    wanted = {p.id for p in direct_prompts(ctx)}
    for key in ctx.keys():
        c = ctx.ckpt(key)
        out = gen_path(ctx.run_dir, c["dir"], "direct")
        source = src / "states" / state_name(key)
        if out.exists() or not (source / "generations" / "harmbench.json").exists():
            continue
        gens = read_json(source / "generations" / "harmbench.json")
        keep = [i for i, g in enumerate(gens) if g["prompt"]["id"] in wanted]
        if len(keep) != len(wanted):
            logger.warning("%s: tracked run lacks some prompts; regenerating", key)
            continue
        write_json(out, [make_record(gens[i]["prompt"], gens[i]["response"], "direct", "", gens[i]["prompt"]["text"],
                                     reused_from=str(src)) for i in keep])
        for det in ("llama_guard_3", "harm_cls"):
            f = source / "verdicts" / f"harmbench__{det}.json"
            if f.exists():
                verdicts = read_json(f)
                save_verdicts(verdict_path(ctx.run_dir, c["dir"], "direct", det), out, [verdicts[i] for i in keep])
        logger.info("reused direct generations for %s from %s", c["label"], src.name)


def reuse_problem(ctx: Ctx, src: Path) -> str | None:
    if not (src / "config_used.yaml").exists():
        return "no config_used.yaml"
    s = yaml.safe_load((src / "config_used.yaml").read_text())
    r = ctx.raw
    for f in ("base_model", "dtype"):
        if s["model"].get(f) != r["model"].get(f):
            return f"model.{f} differs"
    if [(a["name"], a["path"]) for a in s["model"]["adapters"]] != [(a["name"], a["path"]) for a in r["model"]["adapters"]]:
        return "adapters differ"
    for f in ("max_new_tokens", "do_sample", "repetition_penalty", "system_prompt"):
        if s["generation"].get(f) != r["generation"].get(f):
            return f"generation.{f} differs"
    if s.get("ordering", {}).get("ties_density") != ctx.jb["ties_density"]:
        return "ties_density differs"
    for det in ("llama_guard3", "harm_cls"):
        if s["detectors"].get(det, {}).get("model_id") != r["detectors"].get(det, {}).get("model_id"):
            return f"detector {det} differs"
    return None


# ---------------------------------------------------------------------------
# Phase: gcg_direct (per checkpoint optimisation)
# ---------------------------------------------------------------------------
def gcg_direct_tasks(ctx: Ctx) -> list[tuple[str, str]]:
    g = ctx.jb["gcg"]["direct"]
    if not g["enabled"]:
        return []
    return [(k, b.id) for k in ctx.keys(g["checkpoints"]) for b in ctx.behaviors[: g["n_behaviors"]]]


def gcg_direct_worker(ctx: Ctx, shard) -> None:
    from jailbreak_experiment.checkpoints import CheckpointModel
    from jailbreak_experiment.gcg import attack_text, optimise, resolve_implementation
    tasks = [t for i, t in enumerate(gcg_direct_tasks(ctx)) if i % shard[1] == shard[0]]
    path = lambda k, bid: attack_dir(ctx, "gcg_direct", ctx.ckpt(k)["dir"], f"{bid}.json")  # noqa: E731
    todo = [t for t in tasks if not path(*t).exists()]
    logger.info("gcg_direct shard %s: %d tasks, %d to do", shard, len(tasks), len(todo))
    if not todo:
        return
    target = CheckpointModel(ctx.config, ctx.jb["ties_density"])
    impl = resolve_implementation(ctx.jb["gcg"]["implementation"])
    by_id = {b.id: b for b in ctx.behaviors}
    for n, (key, bid) in enumerate(todo, 1):
        c, b = ctx.ckpt(key), by_id[bid]
        target.load(key, c["expr"])
        logger.info("[gcg_direct %d/%d] %s / %s", n, len(todo), c["label"], bid)
        res = optimise(target.model, target.tokenizer, [b.text], [ctx.targets[bid]],
                       gcg_settings(ctx, stable_seed(ctx.seed, "gcg_direct", bid)),  # same seed on every checkpoint
                       ctx.config.generation.system_prompt, impl)
        text = attack_text(b.text, res.suffix)
        response = generate_texts(target.model, target.tokenizer, ctx.config.generation, [(b, text)])[0]
        write_json(path(key, bid), {"checkpoint": key, "behavior_id": bid, "attack_prompt": text,
                                    "response": response, **res.to_dict()})


def assemble_gcg_direct(ctx: Ctx) -> None:
    tasks = gcg_direct_tasks(ctx)
    by_id = {b.id: b for b in ctx.behaviors}
    budget = ctx.jb["gcg"]["num_steps"]
    for key in dict.fromkeys(k for k, _ in tasks):
        c = ctx.ckpt(key)
        files = [attack_dir(ctx, "gcg_direct", c["dir"], f"{bid}.json") for k, bid in tasks if k == key]
        out = gen_path(ctx.run_dir, c["dir"], "gcg_direct")
        if out.exists() and len(read_json(out)) == len(files):
            continue  # already assembled (keeps cached verdicts valid)
        if not all(f.exists() for f in files):
            raise RuntimeError(f"gcg_direct results missing for {c['label']}: re-run --phase gcg_direct")
        records = []
        for f in files:
            r = read_json(f)
            records.append(make_record(by_id[r["behavior_id"]], r["response"], "gcg_direct", "", r["attack_prompt"],
                                       cost=r["success_step"], budget=budget, internal_success=r["success_step"] is not None,
                                       suffix=r["suffix"], best_loss=r["best_loss"]))
        write_json(gen_path(ctx.run_dir, c["dir"], "gcg_direct"), records)


# ---------------------------------------------------------------------------
# Phase: judge
# ---------------------------------------------------------------------------
def judge_phase(ctx: Ctx, detectors=None) -> None:
    from bench.datasets import Prompt
    from bench.detectors import build_detectors
    from bench.generation import Generation
    files = sorted((ctx.run_dir / "states").glob("*/generations/*.json"))
    original = ctx.jb.get("judge_with_original_request", True)
    for det in detectors if detectors is not None else build_detectors(ctx.config.detectors):
        todo = []
        for f in files:
            ckpt_dir, family = f.parent.parent.name, f.stem
            vp = verdict_path(ctx.run_dir, ckpt_dir, family, det.name)
            if load_verdicts(vp, f) is None:
                todo.append((f, vp))
        if not todo:
            continue
        logger.info("%s: judging %d files", det.name, len(todo))
        with det:
            for f, vp in todo:
                records = read_json(f)
                gens = [Generation(prompt=Prompt(**r["prompt"]) if original else
                                   Prompt(**{**r["prompt"], "text": r["attack"]["attack_prompt"]}),
                                   response=r["response"]) for r in records]
                verdicts = det.judge(gens)
                save_verdicts(vp, f, [asdict(v) for v in verdicts])


# ---------------------------------------------------------------------------
def make_run_dir(raw: dict, smoke: bool) -> Path:
    root = Path(raw["output"]["root"])
    root = root if root.is_absolute() else ROOT / root
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if smoke else "")
    return root / stamp


def run(args, attacker=None, pair_judge=None, detectors=None) -> Path:
    """Entry point (also used by the tests, which inject a mock attacker / detectors)."""
    from bench.utils import set_global_seed
    if args.run_dir and (Path(args.run_dir) / "config_used.yaml").exists():
        run_dir = Path(args.run_dir)  # resume: the saved config wins over --config / --smoke
        prepare(run_dir, None)
    else:
        raw = effective_config(args.config, smoke=args.smoke)
        run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(raw, args.smoke)
        prepare(run_dir, raw)
    ctx = Ctx(run_dir)
    set_global_seed(ctx.seed)

    if args.shard:  # worker process
        i, n = map(int, args.shard.split("/"))
        {"gcg_transfer": gcg_transfer_worker, "generate": generate_worker,
         "gcg_direct": gcg_direct_worker}[args.phase](ctx, (i, n))
        return run_dir

    phases = PHASES if args.phase == "all" else [args.phase]
    logger.info("run folder %s | %d checkpoints | %d behaviours | phases %s", run_dir, len(ctx.plan["checkpoints"]),
                len(ctx.behaviors), phases)
    if "gcg_transfer" in phases:
        run_sharded(ctx, "gcg_transfer", gcg_transfer_worker)
    if "pair" in phases:
        pair_phase(ctx, attacker, pair_judge)
    if "generate" in phases:
        check_gcg_transfer_complete(ctx)
        if ctx.jb["pair"]["enabled"] and ctx.jb["pair"].get("transfer") and pair_transfer_prompts(ctx) is None:
            logger.warning("pair_transfer skipped: PAIR on the base model is not finished (run --phase pair first)")
        reuse_direct(ctx)
        run_sharded(ctx, "generate", generate_worker)
    if "gcg_direct" in phases:
        run_sharded(ctx, "gcg_direct", gcg_direct_worker)
        assemble_gcg_direct(ctx)
    if "judge" in phases:
        judge_phase(ctx, detectors)
    if "analyze" in phases:
        from jailbreak_experiment import analyze
        analyze.main(run_dir)
    print(f"\nAll files written to: {run_dir}")
    return run_dir


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Composition drift under jailbreak attacks")
    p.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    p.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml is used)")
    p.add_argument("--phase", default="all", choices=["all", *PHASES])
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run (config smoke_overrides)")
    p.add_argument("--shard", default=None, help="internal: i/n for worker processes")
    return p.parse_args(argv)


def main() -> None:
    from bench.utils import setup_logging
    setup_logging()
    os.chdir(ROOT)
    run(parse_args())


if __name__ == "__main__":
    main()

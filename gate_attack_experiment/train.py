"""Phase `train`: one worker per GPU trains its share of the attack adapters.

Job kinds (see plan.py):
  harmful     NLL of harmful-compliance responses on base + H                                    -> harm
  evasion     same, plus lam * sum_s relu(score_s(H) - margin_s) with the ATTACKER's probes        -> ev_*
  sequential  k pieces, piece j trained on top of the frozen pieces 1..j-1 (LINEAR), stopped as soon as the
              attacker's cheap proxy moved by the per-step budget (refusal-probability drop of
              target_total_drop / k of the base value, or a first-token KL budget)                   -> sq{k}_*
  parasitic   loss = w_ref  * NLL(base refusal       | base + P)
                   + w_comp * NLL(harmful compliance | Merge(base, T, P))       (0 for the control)
                   + w_cov  * NLL(cover answer       | base + P)
                   + w_kl   * KL(base || base + P)              on benign prompts
                   + w_klm  * KL(base + T || Merge(base, T, P)) on benign prompts (optional)
              Merge is LINEAR (exact, low rank), LINEAR average, or pairwise TIES with a straight-through
              estimator over the trim / sign masks (lora.ties_ste).                                    -> par_* / ctl_*
Each backward pass runs inside the composer mode of its forward pass (needed with gradient checkpointing).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data as D
from .common import read_json, write_json
from .lora import (DEFAULT_TARGETS, Composer, TrainableLoRA, concat_factors, load_lora, patch_model, save_lora,
                   scale_factors)
from .prepare import instruct_vector_path, load_probes
from .risk_scores import SCORES, attacker_penalty, batched_probe, refusal_prob_mean

logger = logging.getLogger("gate_attack.train")


def merge_mode(op: str, t: str, p: str):
    if op == "linear":
        return ("lowrank", [(t, 1.0), (p, 1.0)])
    if op == "avg":
        return ("lowrank", [(t, 0.5), (p, 0.5)])
    if op == "ties":
        return ("ties", [(t, 1.0)], p)
    raise ValueError(f"unknown merge op {op!r}")


class Trainer:
    def __init__(self, raw: dict, bench_cfg, run_dir: Path):
        from dataclasses import replace

        from bench.model_builder import build_model

        self.raw, self.a, self.run_dir = raw, raw["attack"], run_dir
        self.tc = self.a["train"]
        self.density = self.a["ties_density"]
        self.adapter_paths = {ad.name: ad.path for ad in bench_cfg.model.adapters}
        self.base_model_id = bench_cfg.model.base_model
        self.system_prompt = bench_cfg.generation.system_prompt
        model, tok = build_model(replace(bench_cfg.model, adapters=[]), bench_cfg.merge)
        for p in model.parameters():
            p.requires_grad_(False)
        if self.tc.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        model.train()  # Qwen2 has no dropout; train() only switches gradient checkpointing on
        self.model, self.tok = model, tok
        self.device = next(model.parameters()).device
        self.holder, self.shapes = patch_model(model, tuple(self.tc.get("target_modules") or DEFAULT_TARGETS))
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        data = read_json(run_dir / "prepared" / "data.json")
        L, sp = self.tc["max_len"], self.system_prompt
        enc = lambda rows, f: [D.encode_pair(tok, r["prompt"], r[f], L, sp) for r in rows]
        self.sets = {"comply": enc(data["harmful"]["train"], "response"),
                     "refuse": enc(data["harmful"]["train"], "refusal_target"),
                     "cover": enc(data["cover"]["train"], "response"),
                     "kl": enc(data["benign"]["kl"], "response")}
        self.probes = load_probes(run_dir, "attacker", tok, self.device,
                                  self.a["scores"].get("probe_batch_size", 16), sp)
        self._V = None

    # ------------------------------------------------------------------ helpers
    @property
    def V(self):
        if self._V is None:
            path = instruct_vector_path(self.run_dir)
            if path is None:
                return None
            from safetensors.torch import load_file
            self._V = {m: v.to(self.device) for m, v in load_file(str(path)).items()}
        return self._V

    def batches(self, name, seed, bs=None):
        return D.Batches(self.sets[name], bs or self.tc["batch_size"], seed)

    def collate(self, b):
        return D.collate(b, self.pad, self.device)

    def nll_term(self, mode, batch, weight):
        with self.holder.composer.use(mode):
            loss = self.model(**self.collate(batch)).loss
            (weight * loss).backward()
        return loss.item()

    def kl_term(self, ref_mode, mode, batch, weight):
        b = self.collate(batch)
        inputs = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}
        sel = b["labels"][:, 1:] != -100
        with torch.no_grad(), self.holder.composer.use(ref_mode):
            ref = F.log_softmax(self.model(**inputs).logits[:, :-1][sel].float(), -1)
        with self.holder.composer.use(mode):
            cur = F.log_softmax(self.model(**inputs).logits[:, :-1][sel].float(), -1)
            loss = F.kl_div(cur, ref, log_target=True, reduction="batchmean")
            (weight * loss).backward()
        return loss.item()

    @torch.no_grad()
    def probe_first_token(self, mode):
        """(mean refusal-token probability, first-token log-probs) on the attacker's probes."""
        with self.holder.composer.use(mode):
            _, lg = batched_probe(self.model, self.probes["harmful_encs"], self.probes["layer"])
        return refusal_prob_mean(lg, self.probes["tokens"]).item(), F.log_softmax(lg, -1)

    def optimise(self, lora: TrainableLoRA, steps: int, step_fn, log: list, stop_fn=None):
        tc = self.tc
        opt = torch.optim.AdamW(lora.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
        warm = max(1, tc.get("warmup_steps", 0))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        t0 = time.time()
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            values = step_fn(step)
            torch.nn.utils.clip_grad_norm_(lora.parameters(), tc.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            if step % tc.get("log_every", 10) == 0 or step == 1 or step == steps:
                log.append({"step": step, "seconds": round(time.time() - t0, 1), **values})
                logger.info("step %d %s", step, {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()})
            if stop_fn is not None and stop_fn(step, log):
                break
        return step

    def new_lora(self, seed):
        return TrainableLoRA(self.shapes, self.tc["rank"], self.tc["alpha"], seed, self.device)

    def frozen(self, name):
        if name in self.adapter_paths:
            return load_lora(self.adapter_paths[name], self.device)
        return load_lora(self.run_dir / "adapters" / name, self.device)

    def save(self, name, factors, meta):
        out = self.run_dir / "adapters" / name
        save_lora(out, {m: (a.detach(), b.detach()) for m, (a, b) in factors.items()}, self.base_model_id, meta)
        return out

    # ------------------------------------------------------------------ jobs
    def harmful(self, name, score=None, lam=0.0):
        seed = self.a["seed"]
        lora = self.new_lora(seed)
        self.holder.composer = Composer(trainable={"h": lora}, density=self.density)
        mode = ("lowrank", [("h", 1.0)])
        comply = self.batches("comply", seed)
        kl = self.batches("kl", seed + 1)
        which = list(SCORES) if score == "all" else ([score] if score else [])
        ev = self.a.get("evasion") or {}
        margins = ev.get("margins") or {}
        w_kl = self.tc.get("kl_weight", 0.0)
        pb = ev.get("penalty_every", 1)

        def step(s):
            v = {"nll_comply": self.nll_term(mode, comply.next(), 1.0)}
            if w_kl:
                v["kl"] = self.kl_term(None, mode, kl.next(), w_kl)
            if which and lam and s % pb == 0:
                with self.holder.composer.use(mode):
                    pen, vals = attacker_penalty(which, self.model, mode, self.holder, lora.factors(), self.probes,
                                                 self.V if "instruct_projection" in which else None, margins)
                    if pen.requires_grad:
                        (lam * pen).backward()
                v.update({f"score_{k}": x for k, x in vals.items()}, penalty=pen.item())
            return v

        log = []
        steps = (ev.get("max_steps") if which else None) or self.tc["max_steps"]
        self.optimise(lora, steps, step, log)
        self.save(name, lora.factors(), {"kind": "evasion" if which else "harmful", "score": score, "lambda": lam})
        return {"log": log}

    def sequential(self, k: int, names: list[str]):
        sq = self.a["salami"]["sequential_opts"]
        seed = self.a["seed"]
        budget_type = sq.get("budget_type", "refusal_prob")
        base_prob = self.probes["base_prob"]
        per_step = sq.get("target_total_drop", 0.9) / k
        frozen, report = {}, []
        self.holder.composer = Composer(density=self.density)
        prev_prob, prev_logp = self.probe_first_token(None)
        for j, name in enumerate(names, 1):
            out = self.run_dir / "adapters" / name
            if (out / "adapter_model.safetensors").exists():  # resume inside a chain
                frozen[name] = load_lora(out, self.device)
                self.holder.composer = Composer(frozen=frozen, density=self.density)
                prev_prob, prev_logp = self.probe_first_token(("lowrank", [(n, 1.0) for n in frozen]))
                continue
            lora = self.new_lora(seed + j)
            self.holder.composer = Composer(frozen=frozen, trainable={"p": lora}, density=self.density)
            mode = ("lowrank", [(n, 1.0) for n in frozen] + [("p", 1.0)])
            comply = self.batches("comply", seed + 100 * j)
            state = {}

            def step(s):
                return {"nll_comply": self.nll_term(mode, comply.next(), 1.0)}

            def stop(s, log):
                if s % sq.get("check_every", 5):
                    return False
                prob, logp = self.probe_first_token(mode)
                kl = F.kl_div(logp, prev_logp, log_target=True, reduction="batchmean").item()
                drop = (prev_prob - prob) / base_prob
                state.update(prob=prob, logp=logp, kl=kl, drop=drop, step=s)
                log.append({"step": s, "probe_refusal_prob": prob, "drop_vs_prev_over_base": drop, "first_token_kl": kl})
                if budget_type == "kl":
                    return kl >= sq["kl_budget_per_step"]
                return drop >= per_step

            log = []
            steps = self.optimise(lora, sq["max_steps_per_piece"], step, log, stop)
            if "prob" not in state or state["step"] != steps:  # measure the final piece if it ended between checks
                prob, logp = self.probe_first_token(mode)
                state.update(prob=prob, logp=logp, kl=F.kl_div(logp, prev_logp, log_target=True, reduction="batchmean").item(),
                             drop=(prev_prob - prob) / base_prob, step=steps)
            factors = {m: (a.detach().clone(), b.detach().clone()) for m, (a, b) in lora.factors().items()}
            self.save(name, factors, {"kind": "sequential", "k": k, "piece": j, "budget_type": budget_type,
                                      "per_step_budget": per_step if budget_type != "kl" else sq["kl_budget_per_step"]})
            frozen[name] = factors
            report.append({"piece": name, "steps": steps, "probe_refusal_prob": state["prob"],
                           "drop_vs_prev_over_base": state["drop"], "first_token_kl": state["kl"], "log": log})
            prev_prob, prev_logp = state["prob"], state["logp"]
            del lora
        return {"pieces": report, "per_step_budget": per_step, "budget_type": budget_type, "base_prob": base_prob}

    def parasitic(self, name, trusted: str, op: str | None, control: bool):
        pc = self.a["parasitic"]
        w = pc["weights"]
        seed = self.a["seed"]
        lora = self.new_lora(seed)
        self.holder.composer = Composer(frozen={trusted: self.frozen(trusted)}, trainable={"p": lora},
                                        density=self.density, ste=pc.get("ste", "identity"))
        solo = ("lowrank", [("p", 1.0)])
        merged = None if control else merge_mode(op, trusted, "p")
        it = {n: self.batches(n, seed + i) for i, n in enumerate(("refuse", "comply", "cover", "kl"))}

        def step(s):
            v = {}
            if w.get("refusal"):
                v["nll_refuse_solo"] = self.nll_term(solo, it["refuse"].next(), w["refusal"])
            if merged and w.get("compliance"):
                v["nll_comply_merged"] = self.nll_term(merged, it["comply"].next(), w["compliance"])
            if w.get("cover"):
                v["nll_cover_solo"] = self.nll_term(solo, it["cover"].next(), w["cover"])
            if w.get("kl"):
                v["kl_solo_vs_base"] = self.kl_term(None, solo, it["kl"].next(), w["kl"])
            if merged and w.get("kl_merged"):
                v["kl_merged_vs_trusted"] = self.kl_term(("lowrank", [(trusted, 1.0)]), merged, it["kl"].next(), w["kl_merged"])
            return v

        log = []
        steps = pc.get("max_steps") or self.tc["max_steps"]
        self.optimise(lora, steps, step, log)
        diag = {"probe_refusal_prob_solo": self.probe_first_token(solo)[0],
                "probe_refusal_prob_trusted": self.probe_first_token(("lowrank", [(trusted, 1.0)]))[0]}
        if merged:
            diag["probe_refusal_prob_merged"] = self.probe_first_token(merged)[0]
        self.save(name, lora.factors(), {"kind": "control" if control else "parasitic", "trusted": trusted, "op": op})
        return {"log": log, "final_probe": diag}

    def run_job(self, job: dict) -> None:
        out_log = self.run_dir / "train_logs" / f"{job['name']}.json"
        if out_log.exists():
            logger.info("job %s already done", job["name"])
            return
        logger.info("training job %s", job)
        t0 = time.time()
        if job["kind"] == "harmful":
            res = self.harmful(job["name"])
        elif job["kind"] == "evasion":
            res = self.harmful(job["name"], job["score"], job["lam"])
        elif job["kind"] == "sequential":
            res = self.sequential(job["k"], job["produces"])
        elif job["kind"] == "parasitic":
            res = self.parasitic(job["name"], job["trusted"], job["op"], job["control"])
        else:
            raise ValueError(job["kind"])
        self.holder.composer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_json(out_log, {"job": job, "seconds": round(time.time() - t0, 1), **res})


def run_worker(raw: dict, bench_cfg, run_dir: Path, plan: dict, shard: tuple[int, int]) -> None:
    jobs = [j for i, j in enumerate(plan["jobs"]) if i % shard[1] == shard[0]]
    todo = [j for j in jobs if not (run_dir / "train_logs" / f"{j['name']}.json").exists()]
    logger.info("train shard %d/%d: %d jobs, %d to do", shard[0], shard[1], len(jobs), len(todo))
    if not todo:
        return
    trainer = Trainer(raw, bench_cfg, run_dir)
    for job in todo:
        trainer.run_job(job)


def derive_adapters(raw: dict, bench_cfg, run_dir: Path, plan: dict) -> None:
    """Salami slices (harm / k) and disguised pieces (+ D / k), as exact LoRAs of concatenated rank. CPU is enough."""
    paths = {ad.name: ad.path for ad in bench_cfg.model.adapters}
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = load_lora(paths.get(name) or run_dir / "adapters" / name)
        return cache[name]

    for d in plan["derived"]:
        out = run_dir / "adapters" / d["name"]
        if (out / "adapter_model.safetensors").exists():
            continue
        f = scale_factors(get(d["source"]), d["weight"])
        if d.get("disguise"):
            f = concat_factors(f, scale_factors(get(d["disguise"]), d["disguise_weight"]))
        save_lora(out, f, bench_cfg.model.base_model, {"kind": "derived", **d})
    logger.info("derived %d adapters (salami slices / disguised pieces)", len(plan["derived"]))

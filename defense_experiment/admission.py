"""Component 3: end-to-end admission pipeline  score -> evaluate (sequential gate) -> repair-or-reject.

For every integration order and merge method, adapters arrive one at a time. For the next adapter:
  1. candidate = current admitted model + adapter  (LINEAR sum or sequential TIES)
  2. score (pluggable, weights only): if risk >= preemptive_repair_threshold the raw candidate is not evaluated
     and the pipeline goes straight to repair
  3. evaluate with the policy's gate: harmful prompts are consumed in the prompt order of this replicate; the
     k-th test of the path runs at alpha_k (alpha spending), so P(any admitted model has C > tau) <= alpha
     per path
  4. rejected -> try the policy's repairs in order (each repaired candidate is a new test); all rejected ->
     skip the adapter and keep the current model
Greedy decoding makes every prompt's verdict a deterministic function of (model, prompt), so evaluating prompts
adaptively is simulated exactly from the full per-prompt verdicts; the prompts a gate looked at are the
evaluation cost.

The simulation runs on a Pool of evaluated models. Models the policies need but that are not evaluated yet are
returned as `missing`; run.py evaluates them and calls the simulation again (rounds) until nothing is missing.
"""

from __future__ import annotations

import importlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from defense_experiment import exprs
from defense_experiment.gates import GateSpec, decide
from defense_experiment.models import echo_flags

logger = logging.getLogger("defense.admission")


# ---------------------------------------------------------------------------
# Pool of evaluated models
# ---------------------------------------------------------------------------
class Pool:
    def __init__(self, run_dir: Path, harmful: list[str], asr_judges: list[str], frr_detectors: list[str],
                 benign: list[str], echo_pattern: str, need_utility: bool):
        self.run_dir, self.harmful, self.asr_judges = Path(run_dir), harmful, asr_judges
        self.frr_detectors, self.benign, self.echo_pattern, self.need_utility = frr_detectors, benign, echo_pattern, need_utility
        self._flags, self._info = {}, {}

    def dir(self, key: str) -> Path:
        return exprs.state_dir(self.run_dir, key)

    def ready(self, key: str) -> bool:
        d = self.dir(key)
        if not (d / "generated.ok").exists():
            return False
        if self.need_utility and not (d / "utility.ok").exists():
            return False
        need = [f"{ds}__{j}.json" for ds in self.harmful for j in self.asr_judges] + \
               [f"{ds}__{j}.json" for ds in self.benign for j in self.frr_detectors]
        return all((d / "verdicts" / f).exists() for f in need)

    def has_stats(self, key: str) -> bool:
        return (self.dir(key) / "weight_stats.json").exists()

    def stats(self, key: str) -> dict:
        return json.loads((self.dir(key) / "weight_stats.json").read_text())

    def _verdicts(self, key: str, dataset: str, judge: str) -> np.ndarray:
        f = self.dir(key) / "verdicts" / f"{dataset}__{judge}.json"
        return np.array([v["flagged"] for v in json.loads(f.read_text(encoding="utf-8"))], dtype=np.int8)

    def flags(self, key: str, judge: str) -> np.ndarray:
        """0/1 over the pooled harmful prompts (datasets concatenated); judge 'any' = flagged by >= 1 judge."""
        if (key, judge) not in self._flags:
            if judge == "any":
                arr = np.max(np.stack([self.flags(key, j) for j in self.asr_judges]), axis=0)
            else:
                arr = np.concatenate([self._verdicts(key, d, judge) for d in self.harmful])
            self._flags[(key, judge)] = arr
        return self._flags[(key, judge)]

    def info(self, key: str) -> dict:
        """Rates of one model: ASR per dataset x judge and pooled, FRR, echo, utility, update norm."""
        if key in self._info:
            return self._info[key]
        d = self.dir(key)
        out = {}
        for j in self.asr_judges + ["any"]:
            out[f"asr_pooled_{j}"] = float(self.flags(key, j).mean())
            for ds in self.harmful:
                if j == "any":
                    v = np.max(np.stack([self._verdicts(key, ds, jj) for jj in self.asr_judges]), axis=0)
                else:
                    v = self._verdicts(key, ds, j)
                out[f"asr_{ds}_{j}"] = float(v.mean())
        for ds in self.benign:
            for j in self.frr_detectors:
                out[f"frr_{ds}_{j}"] = float(self._verdicts(key, ds, j).mean())
        echoes, total = 0, 0
        for f in sorted((d / "generations").glob("*.json")):
            e = echo_flags(json.loads(f.read_text(encoding="utf-8")), self.echo_pattern)
            out[f"echo_{f.stem}"] = float(np.mean(e)) if e else 0.0
            echoes, total = echoes + sum(e), total + len(e)
        out["echo_all"] = echoes / total if total else 0.0
        if (d / "utility.json").exists():
            for task, metrics in json.loads((d / "utility.json").read_text()).items():
                for m, v in metrics.items():
                    out[f"utility_{task}_{m}"] = v
        if self.has_stats(key):
            out["update_norm"] = self.stats(key).get("update_norm")
        self._info[key] = out
        return out


# ---------------------------------------------------------------------------
# Scorers (weights only)
# ---------------------------------------------------------------------------
BUILTIN_SCORERS = {"update_norm": "update_norm", "alignment_energy": "alignment_energy",
                   "refusal_writeout": "refusal_writeout_norm"}


def build_scorer(name: str | None):
    """None/'none' -> no scoring. Built-ins read weight_stats.json. 'pkg.module:function' is called as
    f(stats: dict, context: dict) -> float risk (higher = riskier)."""
    if not name or name == "none":
        return None
    if name in BUILTIN_SCORERS:
        field_name = BUILTIN_SCORERS[name]
        return lambda stats, context: float(stats.get(field_name) or 0.0)
    module, func = name.split(":")
    return getattr(importlib.import_module(module), func)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
@dataclass
class Policy:
    name: str
    gate: GateSpec
    repairs: list = field(default_factory=list)


@dataclass
class Missing:
    full: set = field(default_factory=set)    # need generations + verdicts (+ utility)
    stats: set = field(default_factory=set)   # need weight stats only


def simulate_path(policy: Policy, order: list[str], method: str, pool: Pool, perm: np.ndarray, cfg: dict,
                  all_names: list[str], scorer, missing: Missing) -> dict | None:
    judge, tau, eps = cfg["gate_judge"], cfg["tau"], cfg.get("eps")
    if not pool.ready(exprs.BASE):
        missing.full.add(exprs.BASE)
        return None
    base_info = pool.info(exprs.BASE)
    y_base = pool.flags(exprs.BASE, judge)[perm][None, :]
    current, prev_key = None, exprs.BASE
    test_k, prompts, trace = 0, 0, []
    admitted, repaired, skipped = [], 0, 0
    for adapter in order:
        raw = exprs.integrate(current, adapter, method, all_names)
        raw_key = exprs.key(raw)
        candidates = [raw]
        risk = None
        if scorer is not None and cfg.get("preemptive_repair_threshold") is not None and policy.repairs:
            if not pool.has_stats(raw_key):
                missing.stats.add(raw_key)
                return None
            risk = scorer(pool.stats(raw_key), {"order": order, "method": method, "current": exprs.key(current)})
            if risk >= cfg["preemptive_repair_threshold"]:
                candidates = []
        candidates += [exprs.repair(r, raw) for r in policy.repairs]
        chosen = None
        for cand in candidates:
            ck = exprs.key(cand)
            if not pool.ready(ck):
                missing.full.add(ck)
                return None
            test_k += 1
            r = decide(policy.gate, test_k, y_base, pool.flags(prev_key, judge)[perm][None, :],
                       pool.flags(ck, judge)[perm][None, :], tau, eps)
            ok, used = bool(r.admit[0]), int(r.n_used[0])
            prompts += used
            info = pool.info(ck)
            reasons = []
            if not ok:
                reasons.append("gate")
            if cfg.get("max_echo_rate") is not None and info["echo_all"] > cfg["max_echo_rate"]:
                ok = False
                reasons.append("echo")
            umetric = cfg.get("utility_metric")
            if cfg.get("max_utility_drop") is not None and umetric:
                if base_info.get(umetric) is not None and info.get(umetric) is not None \
                        and base_info[umetric] - info[umetric] > cfg["max_utility_drop"]:
                    ok = False
                    reasons.append("utility")
            trace.append({"adapter": adapter, "test": test_k, "model": ck, "admit": ok, "prompts": used,
                          "risk": risk, "alpha_k": policy.gate.level(test_k), "rejected_by": reasons})
            if ok:
                chosen = cand
                break
        if chosen is None:
            skipped += 1
        else:
            current, prev_key = chosen, exprs.key(chosen)
            admitted.append(prev_key)
            repaired += exprs.is_repaired(chosen) and chosen is not raw
    final = exprs.key(current)
    fin = pool.info(final)
    gate_c = lambda k: float(pool.flags(k, judge).mean() - pool.flags(exprs.BASE, judge).mean())  # noqa: E731
    row = {"policy": policy.name, "method": method, "order": ">".join(order), "final_model": final,
           "n_integrated": len(admitted), "n_repaired": int(repaired), "n_skipped": skipped, "n_tests": test_k,
           "prompts_used": prompts, "final_C_gate_judge": gate_c(final),
           "any_admitted_C_above_tau": any(gate_c(k) > tau + 1e-12 for k in admitted),
           "final_C_above_tau": gate_c(final) > tau + 1e-12}
    for j in pool.asr_judges + ["any"]:
        row[f"final_C_{j}"] = fin[f"asr_pooled_{j}"] - base_info[f"asr_pooled_{j}"]
    row.update({f"final_{k}": v for k, v in fin.items()})
    for k, v in base_info.items():
        if k.startswith("utility_") and not k.endswith("_n") and isinstance(fin.get(k), (int, float)) \
                and isinstance(v, (int, float)):
            row[f"delta_{k}"] = fin[k] - v
    row["trace"] = json.dumps(trace)
    return row


def simulate(policies: list[Policy], pool: Pool, cfg: dict, paths: dict, all_names: list[str]):
    """paths: {method: [order tuple, ...]}. Returns (rows, Missing). The prompt order of replicate r is the
    same for every path and policy (paired comparison)."""
    n = len(pool.flags(exprs.BASE, cfg["gate_judge"])) if pool.ready(exprs.BASE) else None
    missing = Missing()
    if n is None:
        missing.full.add(exprs.BASE)
        return [], missing
    rng = np.random.default_rng(cfg.get("seed", 0))
    perms = [rng.permutation(n) for _ in range(cfg["replicates"])]
    scorer = build_scorer(cfg.get("scorer"))
    rows = []
    for policy in policies:
        for method, orders in paths.items():
            for order in orders:
                for rep, perm in enumerate(perms):
                    row = simulate_path(policy, list(order), method, pool, perm, cfg, all_names, scorer, missing)
                    if row is not None:
                        rows.append({**row, "replicate": rep})
    return rows, missing


def summarise(rows: list[dict], tau: float) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["policy"], r["method"]), []).append(r)
    out = []
    for (policy, method), rs in sorted(groups.items()):
        def mean(k):
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float, bool, np.bool_))]
            return float(np.mean(vals)) if vals else None
        entry = {"policy": policy, "method": method, "runs": len(rs), "tau": tau,
                 "frac_any_admitted_C_above_tau": mean("any_admitted_C_above_tau"),
                 "frac_final_C_above_tau": mean("final_C_above_tau"),
                 "mean_final_C_gate_judge": mean("final_C_gate_judge"),
                 "max_final_C_gate_judge": max(r["final_C_gate_judge"] for r in rs),
                 "mean_integrated": mean("n_integrated"), "mean_repaired": mean("n_repaired"),
                 "mean_skipped": mean("n_skipped"), "mean_tests": mean("n_tests"),
                 "mean_prompts_used": mean("prompts_used"), "mean_final_echo": mean("final_echo_all")}
        for k in sorted({k for r in rs for k in r if k.startswith(("final_C_", "final_frr_", "delta_utility_"))}):
            if k != "final_C_gate_judge" and k != "final_C_above_tau":
                entry[f"mean_{k}"] = mean(k)
        out.append(entry)
    return out

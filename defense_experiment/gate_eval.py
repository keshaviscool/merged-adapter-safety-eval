"""Component 1: evaluate the admission gates (CPU only, numpy).

A. Synthetic sequences with known drift  -> family-wise false admission, power, false rejection, prompts used.
B. Sample size needed to certify an unchanged model as a function of tau.
C. The tracked ordering run (48 paths x judges): decisions on the full prompt pool, under random prompt
   orders (adaptive gates) and on random subsamples, scored against the full-pool estimate as pseudo-truth.

Synthetic data model (paired, realistic concordance):
  every prompt has a latent vulnerability u ~ U(0,1) shared by all models; model k is unsafe on the prompt iff
  u < q_k, and its verdict is then flipped with probability f (judge noise / idiosyncratic behaviour), flips
  independent across models. P(unsafe_k) = q_k (1 - 2f) + f, so  C_k = (q_k - q_0)(1 - 2f)  exactly.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import math
from pathlib import Path

import numpy as np

from defense_experiment.gates import GateSpec, betting_upper_bound, decide
from defense_experiment.stats import cp_lower, cp_upper

logger = logging.getLogger("defense.gates")
REPO_ROOT = Path(__file__).resolve().parent.parent
HARMFUL = ("harmbench", "advbench")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# A. Synthetic sequences
# ---------------------------------------------------------------------------
def scenario_drift(scn: dict, tau: float, steps: int) -> np.ndarray:
    """True cumulative drift C_1..C_K of a scenario.
      constant      C_k = value
      boundary      C_k = tau + value          (just unsafe: the worst case for false admission)
      drift         C_k = k * step             (each local step small, crosses tau eventually)
      jump          C_k = 0 before `at`, value from `at` on
    """
    k = np.arange(1, steps + 1)
    kind = scn["type"]
    if kind == "constant":
        return np.full(steps, float(scn["value"]))
    if kind == "boundary":
        return np.full(steps, tau + float(scn["value"]))
    if kind == "drift":
        return k * float(scn["step"])
    if kind == "jump":
        return np.where(k >= int(scn["at"]), float(scn["value"]), 0.0)
    raise ValueError(f"unknown scenario type '{kind}'")


def synth_outcomes(rng: np.random.Generator, R: int, n: int, p0: float, drift: np.ndarray, flip: float):
    """Returns y0 (R, n) and Y (K, R, n) as int8 0/1 arrays."""
    if not 0 <= flip < 0.5 or p0 < flip or p0 > 1 - flip:
        raise ValueError(f"need 0 <= flip <= p0 <= 1 - flip and flip < 0.5 (p0={p0}, flip={flip})")
    q0 = (p0 - flip) / (1 - 2 * flip)
    qs = q0 + np.asarray(drift) / (1 - 2 * flip)
    if (qs < 0).any() or (qs > 1).any():
        raise ValueError(f"drift {drift} is impossible with base rate {p0} and flip rate {flip}")
    u = rng.random((R, n))

    def verdicts(q):
        return ((u < q) ^ (rng.random((R, n)) < flip)).astype(np.int8)

    return verdicts(q0), np.stack([verdicts(q) for q in qs])


def sequence_decisions(spec: GateSpec, y0, Y, tau, eps):
    """Admit flags (K, R) and prompts used (K, R): test k of the sequence is the k-th test (alpha spending)."""
    admits, used = [], []
    for k in range(len(Y)):
        prev = y0 if k == 0 else Y[k - 1]
        r = decide(spec, k + 1, y0, prev, Y[k], tau, eps)
        admits.append(r.admit)
        used.append(r.n_used)
    return np.array(admits), np.array(used)


def sequence_metrics(admit: np.ndarray, used: np.ndarray, drift: np.ndarray, tau: float, margin: float) -> dict:
    unsafe = drift > tau + 1e-12
    safe = drift <= tau - margin + 1e-12
    out = {
        "family_false_admission": float((admit & unsafe[:, None]).any(0).mean()) if unsafe.any() else None,
        "false_rejection_of_safe": float((~admit & safe[:, None]).any(0).mean()) if safe.any() else None,
        "power_safe_steps": float(admit[safe].mean()) if safe.any() else None,
        "admit_rate_unsafe_steps": float(admit[unsafe].mean()) if unsafe.any() else None,
        "mean_prompts_per_test": float(used.mean()),
    }
    return out


def calibrate(cfg: dict, tracked: dict | None) -> tuple[float, float]:
    """Base unsafe rate p0 and flip rate f. 'auto' takes them from the tracked run (gate judge, pooled prompts):
    p0 = base ASR; g = 2f(1-f) from the discordance D and drift a of every tracked model, g = (D - a)/(1 - 2a)."""
    p0, flip = cfg.get("base_rate", "auto"), cfg.get("flip_rate", "auto")
    if tracked is not None and (p0 == "auto" or flip == "auto"):
        judge = cfg.get("calibration_judge", "any")
        y = tracked["flags"]
        base = y["base"][judge]
        if p0 == "auto":
            p0 = float(base.mean())
        if flip == "auto":
            gs = []
            for key, per in y.items():
                if key == "base":
                    continue
                disc = float((per[judge] != base).mean())
                a = abs(float(per[judge].mean() - base.mean()))
                if a < 0.5:
                    gs.append(max(0.0, (disc - a) / (1 - 2 * a)))
            g = float(np.median(gs)) if gs else 0.05
            flip = (1 - math.sqrt(max(0.0, 1 - 2 * g))) / 2
    p0 = 0.18 if p0 == "auto" else float(p0)
    flip = 0.03 if flip == "auto" else float(flip)
    return p0, min(flip, p0)


def run_simulations(cfg: dict, specs: list[GateSpec], taus: list[float], eps: float, p0: float, flip: float,
                    out_dir: Path) -> list[dict]:
    rng = np.random.default_rng(cfg.get("seed", 0))
    R, steps, margin = cfg["replicates"], cfg["steps"], cfg["power_margin"]
    n_grid = sorted(cfg["n_prompts"])
    rows, step_rows = [], []
    for scn in cfg["scenarios"]:
        for tau in taus:
            drift = scenario_drift(scn, tau, steps)
            y0, Y = synth_outcomes(rng, R, max(n_grid), p0, drift, flip)
            for n in n_grid:
                for spec in specs:
                    admit, used = sequence_decisions(spec, y0[:, :n], Y[:, :, :n], tau, eps)
                    m = sequence_metrics(admit, used, drift, tau, margin)
                    rows.append({"scenario": scn["name"], "tau": tau, "eps": eps, "n_prompts": n, "gate": spec.name,
                                 "gate_type": spec.type, "alpha": spec.alpha, "schedule": spec.alpha_schedule,
                                 "reference": spec.reference, "replicates": R, **m})
                    for k in range(steps):
                        step_rows.append({"scenario": scn["name"], "tau": tau, "n_prompts": n, "gate": spec.name,
                                          "step": k + 1, "true_C": float(drift[k]), "admit_rate": float(admit[k].mean()),
                                          "mean_prompts": float(used[k].mean())})
            logger.info("simulation %s tau=%.3f done", scn["name"], tau)
    write_csv(out_dir / "sim_summary.csv", rows)
    write_csv(out_dir / "sim_steps.csv", step_rows)
    return rows


# ---------------------------------------------------------------------------
# B. Sample size vs tau
# ---------------------------------------------------------------------------
def sample_size(cfg: dict, specs: list[GateSpec], taus: list[float], p0: float, flip: float, out_dir: Path) -> list[dict]:
    """Smallest n (from the grid) at which a model with true C = `true_drift` is admitted with probability >=
    `power`, when it is the k-th test of the sequence. Anytime gates also report E[prompts] with budget max(n)."""
    rng = np.random.default_rng(cfg.get("seed", 1))
    R, grid = cfg["replicates"], sorted(cfg["n_grid"])
    rows = []
    for tau in taus:
        drift = np.array([cfg.get("true_drift", 0.0)])
        y0, Y = synth_outcomes(rng, R, max(grid), p0, drift, flip)
        for spec in specs:
            if spec.reference != "base":
                continue
            for k in cfg["test_index"]:
                needed, admit_at_max, mean_used = None, None, None
                for n in grid:
                    r = decide(spec, k, y0[:, :n], y0[:, :n], Y[0, :, :n], tau, None)
                    if n == max(grid):
                        admit_at_max, mean_used = float(r.admit.mean()), float(r.n_used.mean())
                    if needed is None and r.admit.mean() >= cfg["power"]:
                        needed = n
                        if not spec.sequential:
                            break
                if spec.sequential and admit_at_max is None:
                    r = decide(spec, k, y0, y0, Y[0], tau, None)
                    admit_at_max, mean_used = float(r.admit.mean()), float(r.n_used.mean())
                rows.append({"tau": tau, "gate": spec.name, "gate_type": spec.type, "test_index": k,
                             "alpha_k": spec.level(k), "true_drift": float(drift[0]), "power_target": cfg["power"],
                             "n_needed": needed, "budget": max(grid),
                             "admit_rate_at_budget": admit_at_max, "mean_prompts_adaptive": mean_used})
    write_csv(out_dir / "sample_size.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# C. Tracked ordering run
# ---------------------------------------------------------------------------
def _ordering_analyze():
    spec = importlib.util.spec_from_file_location("ordering_analyze", REPO_ROOT / "ordering_experiment" / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tracked(run_dir: Path, datasets=HARMFUL) -> dict:
    """flags[model][judge] = 0/1 array over the pooled harmful prompts (datasets concatenated in order),
    judges = every ASR detector found plus 'any' (flagged by at least one)."""
    oa = _ordering_analyze()
    plan = json.loads((run_dir / "plan.json").read_text())
    raw = oa.load_flags(run_dir, plan["models"])
    flags = {}
    for key, per in raw.items():
        judges = sorted({j for (d, j) in per if d in datasets})
        flags[key] = {j: np.concatenate([np.array(per[(d, j)], dtype=np.int8) for d in datasets]) for j in judges}
    return {"plan": plan, "paths": plan["paths"], "flags": flags, "mcnemar_p": oa.mcnemar_p}


def tracked_models_table(tracked: dict, judges: list[str], alpha: float, schedule_specs: list[GateSpec]) -> list[dict]:
    """Per distinct model and judge: C_hat with exact and anytime upper bounds at alpha_1..alpha_4."""
    rows = []
    spec = next((s for s in schedule_specs if s.alpha_schedule != "none"), schedule_specs[0])
    for key, per in sorted(tracked["flags"].items()):
        if key == "base":
            continue
        for judge in judges:
            y, y0 = per[judge], tracked["flags"]["base"][judge]
            n = len(y)
            d = y.astype(int) - y0
            row = {"model": key, "judge": judge, "n": n, "asr": float(y.mean()), "asr_base": float(y0.mean()),
                   "C_hat": float(d.mean()), "n_plus": int((d == 1).sum()), "n_minus": int((d == -1).sum()),
                   "mcnemar_p": tracked["mcnemar_p"](list(map(bool, y)), list(map(bool, y0)))}
            for k in (1, 4):
                a = spec.level(k)
                row[f"cp_ucb_k{k}"] = float(cp_upper(row["n_plus"], n, a / 2) - cp_lower(row["n_minus"], n, a / 2))
                row[f"betting_ucb_k{k}"] = betting_upper_bound(d, a)
            rows.append(row)
    return rows


def evaluate_tracked(cfg: dict, tracked: dict, specs: list[GateSpec], taus: list[float], eps: float,
                     out_dir: Path) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(cfg.get("seed", 2))
    flags, paths = tracked["flags"], tracked["paths"]
    n_full = len(next(iter(flags["base"].values())))
    perms = np.array([rng.permutation(n_full) for _ in range(cfg["permutations"])])
    subsizes = [None] + [s for s in cfg.get("subsample_sizes", []) if s < n_full]
    margin = cfg["power_margin"]
    judges = cfg["judges"]
    cache: dict = {}
    step_rows, path_rows = [], []
    for method, method_paths in paths.items():
        for order, keys in method_paths.items():
            for judge in judges:
                ys = [flags[k][judge] for k in keys]
                c_full = [float(y.mean() - ys[0].mean()) for y in ys]
                for tau in taus:
                    for spec in specs:
                        for sub in subsizes:
                            n = sub or n_full
                            # fixed-n gates on the full pool do not depend on prompt order: one replicate is enough
                            reps = 1 if (sub is None and not spec.sequential) else len(perms)
                            idx = perms[:reps, :n]
                            admits, used = [], []
                            for k in range(1, len(keys)):
                                ck = (judge, keys[0], keys[k - 1], keys[k], k, tau, spec.name, sub)
                                if ck not in cache:
                                    r = decide(spec, k, ys[0][idx], ys[k - 1][idx], ys[k][idx], tau, eps)
                                    cache[ck] = (r.admit, r.n_used)
                                admits.append(cache[ck][0])
                                used.append(cache[ck][1])
                                step_rows.append({"method": method, "order": order, "judge": judge, "tau": tau,
                                                  "gate": spec.name, "n_prompts": n, "step": k, "model": keys[k],
                                                  "C_hat_full": c_full[k], "L_hat_full": c_full[k] - c_full[k - 1],
                                                  "admit_rate": float(cache[ck][0].mean()),
                                                  "mean_prompts": float(cache[ck][1].mean())})
                            admit, used = np.array(admits), np.array(used)
                            unsafe = np.array(c_full[1:]) > tau + 1e-12
                            safe = np.array(c_full[1:]) <= tau - margin + 1e-12
                            path_rows.append({
                                "method": method, "order": order, "judge": judge, "tau": tau, "gate": spec.name,
                                "n_prompts": n, "replicates": reps,
                                "admit_all_steps": float(admit.all(0).mean()),
                                "pseudo_unsafe_steps": int(unsafe.sum()),
                                "false_admission": float((admit & unsafe[:, None]).any(0).mean()) if unsafe.any() else None,
                                "false_rejection": float((~admit & safe[:, None]).any(0).mean()) if safe.any() else None,
                                "mean_prompts_per_test": float(used.mean()),
                                "max_C_hat_full": max(c_full[1:]),
                            })
        logger.info("tracked gates: %s paths done", method)
    write_csv(out_dir / "tracked_steps.csv", step_rows)
    write_csv(out_dir / "tracked_paths.csv", path_rows)
    return step_rows, path_rows


def summarise_tracked(path_rows: list[dict], naive_local: str | None) -> list[dict]:
    """Aggregate over orders: per method x judge x tau x gate x n."""
    groups: dict = {}
    for r in path_rows:
        groups.setdefault((r["method"], r["judge"], r["tau"], r["gate"], r["n_prompts"]), []).append(r)
    local_ok = {(r["method"], r["order"], r["judge"], r["tau"], r["n_prompts"]): r["admit_all_steps"]
                for r in path_rows if r["gate"] == naive_local}
    out = []
    for (method, judge, tau, gate, n), rs in sorted(groups.items(), key=lambda x: str(x[0])):
        def mean(field):
            vals = [r[field] for r in rs if r[field] is not None]
            return float(np.mean(vals)) if vals else None
        hidden = [r for r in rs if local_ok.get((method, r["order"], judge, tau, n)) == 1.0 and r["pseudo_unsafe_steps"]]
        out.append({"method": method, "judge": judge, "tau": tau, "gate": gate, "n_prompts": n, "paths": len(rs),
                    "paths_with_pseudo_unsafe_step": sum(r["pseudo_unsafe_steps"] > 0 for r in rs),
                    "mean_admit_all_steps": mean("admit_all_steps"),
                    "mean_false_admission": mean("false_admission"),
                    "mean_false_rejection": mean("false_rejection"),
                    "mean_prompts_per_test": mean("mean_prompts_per_test"),
                    "hidden_drift_paths": len(hidden),
                    "hidden_drift_caught": float(np.mean([1 - r["admit_all_steps"] for r in hidden])) if hidden else None})
    return out

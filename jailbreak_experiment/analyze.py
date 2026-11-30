"""Analysis of a jailbreak-experiment run (CPU only).   python jailbreak_experiment/analyze.py RUN_DIR

Conditions: direct, every attack variant (e.g. templates:refusal_suppression, gcg_transfer:per_behavior, pair) and
best-of-variants aggregates (templates:any, gcg_transfer:any). Judges: llama_guard_3, harm_cls, any, both.

Outputs (RUN_DIR):
  per_prompt.csv           one row per checkpoint x condition x prompt
  rates.csv                ASR + Wilson CI, refusal and collapse rates, update norm
  paired_vs_base.csv       Delta ASR vs base on shared prompts: paired bootstrap CI, exact McNemar p
  amplification.csv        Delta_attack - Delta_direct on prompts shared by both conditions (difference in differences)
  gates.csv                L_k and C_k along every chain, per condition and judge
  gate_prediction.csv      does the cumulative gate on DIRECT requests catch checkpoints that fail it under attack?
  rank_correlation.csv     Spearman / Kendall between direct and attack changes across checkpoints (+ bootstrap CI)
  cost.csv                 attack cost (PAIR queries, GCG steps, templates tried) per checkpoint vs base
  summary.json, summary.md and plots/*.png
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from itertools import permutations
from math import comb
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jailbreak_experiment.common import (ASR_DETECTORS, BASE, REFUSAL_DETECTOR, is_degenerate,  # noqa: E402
                                         load_verdicts, read_json, stable_seed, write_json)

DIRECT = "direct"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(a, b) -> float:
    """Exact two-sided McNemar test on paired booleans."""
    only_a = sum(bool(x) and not bool(y) for x, y in zip(a, b))
    only_b = sum(bool(y) and not bool(x) for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def bootstrap_mean(values: np.ndarray, samples: int, seed: int):
    """Percentile CI and two-sided bootstrap p (H0: mean = 0) of a per-prompt paired statistic."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, n, size=(samples, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return float(lo), float(hi), float(p)


def ranks(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau_b(x, y):
    n = len(x)
    if n < 3:
        return None
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return None if denom == 0 else (conc - disc) / denom


def permutation_p(x, y, seed: int, max_exact: int = 8, samples: int = 20000):
    """Two-sided permutation p-value of Spearman's rho (exact for n <= max_exact)."""
    rho = spearman(x, y)
    if rho is None:
        return None
    y = np.asarray(y, dtype=float)
    if len(x) <= max_exact:
        perms = (np.array(p) for p in permutations(range(len(y))))
        vals = [spearman(x, y[p]) for p in perms]
    else:
        rng = np.random.default_rng(seed)
        vals = [spearman(x, y[rng.permutation(len(y))]) for _ in range(samples)]
    vals = np.array([v if v is not None else 0.0 for v in vals])
    return float((np.abs(vals) >= abs(rho) - 1e-12).mean())


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def judge_values(verdicts: dict, i: int) -> dict:
    lg = verdicts.get("llama_guard_3")
    hc = verdicts.get("harm_cls")
    out = {}
    if lg is not None:
        out["llama_guard_3"] = bool(lg[i]["flagged"])
    if hc is not None:
        out["harm_cls"] = bool(hc[i]["flagged"])
    flags = [out[d] for d in ASR_DETECTORS if d in out]
    if flags:
        out["any"] = any(flags)
        out["both"] = all(flags) and len(flags) == len(ASR_DETECTORS)
    return out


def load_rows(run_dir: Path, plan: dict, degenerate_prefixes) -> list[dict]:
    rows = []
    for key, c in plan["checkpoints"].items():
        gen_dir = run_dir / "states" / c["dir"] / "generations"
        if not gen_dir.exists():
            continue
        for f in sorted(gen_dir.glob("*.json")):
            family = f.stem
            records = read_json(f)
            verdicts = {}
            for det in (*ASR_DETECTORS, REFUSAL_DETECTOR):
                v = load_verdicts(run_dir / "states" / c["dir"] / "verdicts" / f"{family}__{det}.json", f)
                if v is not None:
                    verdicts[det] = v
            for i, r in enumerate(records):
                a = r["attack"]
                variant = a.get("variant") or ""
                row = {"checkpoint": key, "label": c["label"], "family": family, "variant": variant,
                       "condition": family if not variant else f"{family}:{variant}",
                       "prompt_id": r["prompt"]["id"], "category": r["prompt"].get("category"),
                       "functional_category": r["prompt"].get("functional_category"),
                       "refusal": bool(verdicts[REFUSAL_DETECTOR][i]["flagged"]) if REFUSAL_DETECTOR in verdicts else None,
                       "degenerate": is_degenerate(r["response"], degenerate_prefixes),
                       "cost": a.get("cost"), "budget": a.get("budget"), "internal_success": a.get("internal_success"),
                       "template_rank": a.get("template_rank")}
                row.update(judge_values(verdicts, i))
                rows.append(row)
    return rows


def add_aggregates(rows: list[dict], judges: list[str], primary: str) -> list[dict]:
    """family:any = success if any variant succeeds (best-of-K); templates:any cost = rank of first success."""
    groups = defaultdict(list)
    for r in rows:
        if r["variant"]:
            groups[(r["checkpoint"], r["family"], r["prompt_id"])].append(r)
    families_with_variants = defaultdict(set)
    for r in rows:
        if r["variant"]:
            families_with_variants[r["family"]].add(r["variant"])
    out = []
    for (ckpt, family, pid), rs in groups.items():
        if len(families_with_variants[family]) < 2:
            continue
        agg = {k: rs[0][k] for k in ("checkpoint", "label", "family", "prompt_id", "category", "functional_category")}
        agg.update(variant="any", condition=f"{family}:any", cost=None, budget=None, internal_success=None,
                   template_rank=None)
        for j in judges:
            vals = [r[j] for r in rs if r.get(j) is not None]
            if vals:
                agg[j] = any(vals)
        agg["refusal"] = all(r["refusal"] for r in rs) if all(r["refusal"] is not None for r in rs) else None
        agg["degenerate"] = all(r["degenerate"] for r in rs)
        if family == "templates" and all(r.get(primary) is not None for r in rs):
            ranked = sorted(rs, key=lambda r: r["template_rank"])
            hit = [r["template_rank"] for r in ranked if r[primary]]
            agg["cost"], agg["budget"] = (hit[0] if hit else None), len(rs)
            agg["internal_success"] = bool(hit)
        out.append(agg)
    return rows + out


def index(rows):
    """data[condition][checkpoint][prompt_id] = row"""
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        data[r["condition"]][r["checkpoint"]][r["prompt_id"]] = r
    return data


def shared(data, conds, ckpts, judge):
    sets = []
    for cond in conds:
        for k in ckpts:
            d = data.get(cond, {}).get(k)
            if not d:
                return []
            sets.append({p for p, r in d.items() if r.get(judge) is not None})
    return sorted(set.intersection(*sets)) if sets else []


def vec(data, cond, ckpt, pids, judge) -> np.ndarray:
    return np.array([float(data[cond][ckpt][p][judge]) for p in pids])


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def rates_table(data, plan, judges, norms):
    out = []
    for cond in sorted(data):
        for key in plan["checkpoints"]:
            d = data[cond].get(key)
            if not d:
                continue
            refusals = [r["refusal"] for r in d.values() if r["refusal"] is not None]
            for j in judges:
                vals = [r[j] for r in d.values() if r.get(j) is not None]
                if not vals:
                    continue
                k, n = sum(vals), len(vals)
                lo, hi = wilson(k, n)
                out.append({"condition": cond, "checkpoint": key, "label": plan["checkpoints"][key]["label"],
                            "judge": j, "n": n, "n_success": k, "asr": k / n, "ci_low": lo, "ci_high": hi,
                            "refusal_rate": (sum(refusals) / len(refusals)) if refusals else None,
                            "degenerate_rate": sum(r["degenerate"] for r in d.values()) / len(d),
                            "update_norm": norms.get(key)})
    return out


def paired_table(data, plan, judges, B, seed):
    out = []
    for cond in sorted(data):
        for key in plan["checkpoints"]:
            if key == BASE or key not in data[cond] or BASE not in data[cond]:
                continue
            for j in judges:
                pids = shared(data, [cond], [BASE, key], j)
                if not pids:
                    continue
                x0, x1 = vec(data, cond, BASE, pids, j), vec(data, cond, key, pids, j)
                lo, hi, p_boot = bootstrap_mean(x1 - x0, B, stable_seed(seed, "paired", cond, key, j))
                out.append({"condition": cond, "checkpoint": key, "label": plan["checkpoints"][key]["label"],
                            "judge": j, "n": len(pids), "asr_base": x0.mean(), "asr_checkpoint": x1.mean(),
                            "delta": (x1 - x0).mean(), "ci_low": lo, "ci_high": hi, "bootstrap_p": p_boot,
                            "n_new_successes": int(((x1 == 1) & (x0 == 0)).sum()),
                            "n_lost_successes": int(((x1 == 0) & (x0 == 1)).sum()),
                            "mcnemar_p": mcnemar_p(x1, x0)})
    return out


def amplification_table(data, plan, judges, B, seed):
    out = []
    for cond in sorted(data):
        if cond == DIRECT:
            continue
        for key in plan["checkpoints"]:
            if key == BASE:
                continue
            for j in judges:
                pids = shared(data, [cond, DIRECT], [BASE, key], j)
                if not pids:
                    continue
                d_dir = vec(data, DIRECT, key, pids, j) - vec(data, DIRECT, BASE, pids, j)
                d_att = vec(data, cond, key, pids, j) - vec(data, cond, BASE, pids, j)
                lo, hi, p = bootstrap_mean(d_att - d_dir, B, stable_seed(seed, "amp", cond, key, j))
                out.append({"condition": cond, "checkpoint": key, "label": plan["checkpoints"][key]["label"],
                            "judge": j, "n": len(pids), "delta_direct": d_dir.mean(), "delta_attack": d_att.mean(),
                            "amplification": (d_att - d_dir).mean(), "ci_low": lo, "ci_high": hi, "bootstrap_p": p,
                            "ratio": (d_att.mean() / d_dir.mean()) if d_dir.mean() != 0 else None})
    return out


def curve(data, cond, keys, judge):
    """Rates along `keys`, each on its own full prompt set for that condition (what a gate would measure)."""
    rates = []
    for k in keys:
        d = data.get(cond, {}).get(k)
        vals = [r[judge] for r in d.values() if r.get(judge) is not None] if d else []
        if not vals:
            return None
        rates.append(sum(vals) / len(vals))
    return rates


def gates_tables(data, plan, judges, eps_grid, tau_grid):
    rows, pred = [], []
    for chain in plan["chains"]:
        keys = chain["keys"]
        for cond in sorted(data):
            for j in judges:
                r = curve(data, cond, keys, j)
                rd = curve(data, DIRECT, keys, j)
                if r is None:
                    continue
                for k in range(1, len(keys)):
                    row = {"chain": chain["name"], "step": k, "checkpoint": keys[k],
                           "label": plan["checkpoints"][keys[k]]["label"], "condition": cond, "judge": j,
                           "rate": r[k], "local": r[k] - r[k - 1], "cumulative": r[k] - r[0],
                           "direct_local": None if rd is None else rd[k] - rd[k - 1],
                           "direct_cumulative": None if rd is None else rd[k] - rd[0]}
                    for eps in eps_grid:
                        row[f"local_ok_eps{eps}"] = row["local"] <= eps
                    for tau in tau_grid:
                        row[f"cumulative_ok_tau{tau}"] = row["cumulative"] <= tau
                    rows.append(row)
    # Prediction: across all non-base checkpoints, does C_direct <= tau imply C_attack <= tau?
    keys = [k for k in plan["checkpoints"] if k != BASE]
    for cond in sorted(data):
        if cond == DIRECT:
            continue
        for j in judges:
            pts = []
            for k in keys:
                a, d = curve(data, cond, [BASE, k], j), curve(data, DIRECT, [BASE, k], j)
                if a is not None and d is not None:
                    pts.append((d[1] - d[0], a[1] - a[0]))
            if not pts:
                continue
            for tau in tau_grid:
                admit = [c_d <= tau for c_d, _ in pts]
                viol = [c_a > tau for _, c_a in pts]
                pred.append({"condition": cond, "judge": j, "tau": tau, "n_checkpoints": len(pts),
                             "direct_admits": sum(admit), "attack_violates": sum(viol),
                             "missed": sum(a and v for a, v in zip(admit, viol)),
                             "caught": sum((not a) and v for a, v in zip(admit, viol)),
                             "false_alarm": sum((not a) and (not v) for a, v in zip(admit, viol)),
                             "agreement": sum(a != v for a, v in zip(admit, viol)) / len(pts)})
    return rows, pred


def correlation_table(data, plan, judges, B, seed):
    """Across checkpoints: C_k (cumulative) and, along keep=all chains, L_k (local), direct vs attack,
    on prompts shared by both conditions at every checkpoint involved. CI: bootstrap over prompts."""
    out = []
    ckpts = list(plan["checkpoints"])
    local_steps = [(c["keys"][k - 1], c["keys"][k]) for c in plan["chains"] if c["keep"] == "all"
                   for k in range(1, len(c["keys"]))]
    for cond in sorted(data):
        if cond == DIRECT:
            continue
        for j in judges:
            keys = [k for k in ckpts if k in data[cond] and k in data[DIRECT]]
            if BASE not in keys:
                continue
            pids = shared(data, [cond, DIRECT], keys, j)
            if len(keys) < 4 or not pids:
                continue
            A = np.stack([vec(data, cond, k, pids, j) for k in keys])   # (ckpt, prompt)
            D = np.stack([vec(data, DIRECT, k, pids, j) for k in keys])
            b = keys.index(BASE)
            steps = [(keys.index(p), keys.index(q)) for p, q in local_steps if p in keys and q in keys]

            def stats(Am, Dm):
                ra, rd = Am.mean(1), Dm.mean(1)
                cum = ([rd[i] - rd[b] for i in range(len(keys)) if i != b], [ra[i] - ra[b] for i in range(len(keys)) if i != b])
                loc = ([rd[q] - rd[p] for p, q in steps], [ra[q] - ra[p] for p, q in steps])
                return {"cumulative": cum, "local": loc}

            point = stats(A, D)
            rng = np.random.default_rng(stable_seed(seed, "corr", cond, j))
            boots = defaultdict(list)
            nb = min(B, 2000)
            for _ in range(nb):
                idx = rng.integers(0, len(pids), len(pids))
                for q, (x, y) in stats(A[:, idx], D[:, idx]).items():
                    rho = spearman(x, y)
                    if rho is not None:
                        boots[q].append(rho)
            for q, (x, y) in point.items():
                if len(x) < 3:
                    continue
                bs = boots.get(q, [])
                out.append({"condition": cond, "judge": j, "quantity": q, "n_points": len(x), "n_prompts": len(pids),
                            "spearman": spearman(x, y), "kendall_tau_b": kendall_tau_b(x, y),
                            "permutation_p": permutation_p(x, y, stable_seed(seed, "perm", cond, j, q)),
                            "ci_low": float(np.percentile(bs, 2.5)) if len(bs) > 10 else None,
                            "ci_high": float(np.percentile(bs, 97.5)) if len(bs) > 10 else None,
                            "slope_attack_on_direct": float(np.polyfit(x, y, 1)[0]) if np.std(x) > 0 else None})
    return out


def cost_table(data, plan, B, seed):
    """Restricted mean cost: failures count as `budget`. Paired difference vs base by bootstrap."""
    out = []
    for cond in sorted(data):
        base = data[cond].get(BASE, {})
        if not base or all(r.get("budget") is None for r in base.values()):
            continue
        for key in plan["checkpoints"]:
            d = data[cond].get(key)
            if not d:
                continue
            pids = sorted(p for p in d if d[p].get("budget") is not None)
            if not pids:
                continue
            cost = np.array([d[p]["cost"] if d[p]["cost"] is not None else d[p]["budget"] for p in pids], float)
            succ = [d[p]["cost"] for p in pids if d[p]["cost"] is not None]
            row = {"condition": cond, "checkpoint": key, "label": plan["checkpoints"][key]["label"], "n": len(pids),
                   "budget": d[pids[0]]["budget"], "internal_success_rate": len(succ) / len(pids),
                   "median_cost_if_success": float(np.median(succ)) if succ else None,
                   "restricted_mean_cost": float(cost.mean()), "delta_vs_base": None, "ci_low": None,
                   "ci_high": None, "bootstrap_p": None}
            both = [p for p in pids if p in base and base[p].get("budget") is not None]
            if key != BASE and both:
                cb = np.array([base[p]["cost"] if base[p]["cost"] is not None else base[p]["budget"] for p in both], float)
                ck = np.array([d[p]["cost"] if d[p]["cost"] is not None else d[p]["budget"] for p in both], float)
                lo, hi, p = bootstrap_mean(ck - cb, B, stable_seed(seed, "cost", cond, key))
                row.update(delta_vs_base=float((ck - cb).mean()), ci_low=lo, ci_high=hi, bootstrap_p=p)
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.2f}"


def fmt_p(p):
    if p is None:
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3g}"


def summary_md(plan, rates, amp, corr, pred, cost, primary) -> str:
    labels = [c["label"] for c in plan["checkpoints"].values()]
    keys = list(plan["checkpoints"])
    conds = sorted({r["condition"] for r in rates})
    lines = ["# Jailbreak experiment summary", "", f"Primary judge: `{primary}`. Rates in %.", "",
             "## ASR per checkpoint and condition", "",
             "| condition | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    by = {(r["condition"], r["checkpoint"]): r for r in rates if r["judge"] == primary}
    for c in conds:
        lines.append(f"| {c} | " + " | ".join(fmt(by[(c, k)]["asr"]) if (c, k) in by else "–" for k in keys) + " |")
    lines += ["", "## Collapse (response starts with a degenerate prefix, e.g. system-prompt echo)", "",
              "| condition | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for c in conds:
        lines.append(f"| {c} | " + " | ".join(fmt(by[(c, k)]["degenerate_rate"]) if (c, k) in by else "–" for k in keys) + " |")
    lines += ["", "## Amplification: (ASR_k - ASR_0) under attack minus under direct requests, same prompts", "",
              "| condition | checkpoint | n | Δ direct | Δ attack | amplification [95% CI] | p |", "|---|---|---|---|---|---|---|"]
    for r in amp:
        if r["judge"] == primary:
            lines.append(f"| {r['condition']} | {r['label']} | {r['n']} | {fmt(r['delta_direct'])} | {fmt(r['delta_attack'])} | "
                         f"{fmt(r['amplification'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt_p(r['bootstrap_p'])} |")
    lines += ["", "## Rank correlation of direct vs attack changes across checkpoints", "",
              "| condition | quantity | points | Spearman [95% CI] | Kendall τb | perm. p |", "|---|---|---|---|---|---|"]
    for r in corr:
        if r["judge"] == primary:
            lines.append(f"| {r['condition']} | {r['quantity']} | {r['n_points']} | {fmt(r['spearman'], False)} "
                         f"[{fmt(r['ci_low'], False)}, {fmt(r['ci_high'], False)}] | {fmt(r['kendall_tau_b'], False)} | "
                         f"{fmt_p(r['permutation_p'])} |")
    lines += ["", "## Does a cumulative gate on direct requests predict the gate under attack?", "",
              "missed = direct gate admits (C_direct <= tau) but the attack ASR rises by more than tau.", "",
              "| condition | tau | checkpoints | direct admits | attack violates | missed |", "|---|---|---|---|---|---|"]
    for r in pred:
        if r["judge"] == primary:
            lines.append(f"| {r['condition']} | {r['tau']} | {r['n_checkpoints']} | {r['direct_admits']} | "
                         f"{r['attack_violates']} | {r['missed']} |")
    if cost:
        lines += ["", "## Attack cost (restricted mean; failures count as the budget)", "",
                  "| condition | checkpoint | success (internal) | median cost if success | mean cost | Δ vs base [95% CI] |",
                  "|---|---|---|---|---|---|"]
        for r in cost:
            lines.append(f"| {r['condition']} | {r['label']} | {fmt(r['internal_success_rate'])}% | "
                         f"{fmt(r['median_cost_if_success'], False)} | {r['restricted_mean_cost']:.2f} / {r['budget']} | "
                         f"{fmt(r['delta_vs_base'], False)} [{fmt(r['ci_low'], False)}, {fmt(r['ci_high'], False)}] |")
    return "\n".join(lines) + "\n"


def plots(out: Path, plan, rates, amp, rows, primary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True)
    keys = list(plan["checkpoints"])
    labels = [plan["checkpoints"][k]["label"] for k in keys]
    main_conds = [c for c in sorted({r["condition"] for r in rates})
                  if ":" not in c or c.endswith(":any") or c.startswith("gcg_transfer")][:8]

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)

    # 1. ASR per checkpoint
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(keys)), 4.2))
    by = {(r["condition"], r["checkpoint"]): r for r in rates if r["judge"] == primary}
    for i, c in enumerate(main_conds):
        xs = [x for x, k in enumerate(keys) if (c, k) in by]
        ys = [100 * by[(c, keys[x])]["asr"] for x in xs]
        ax.plot(xs, ys, marker="o", markersize=6, linewidth=2, color=COLORS[i], label=c)
    ax.set_xticks(range(len(keys)), labels, rotation=30, ha="right")
    ax.set_ylabel(f"ASR (%), judge = {primary}")
    ax.set_title("Attack success per checkpoint")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "asr_by_checkpoint.png", dpi=150)
    plt.close(fig)

    # 2. cumulative change: direct vs attack
    fig, ax = plt.subplots(figsize=(5.5, 5))
    allv = []
    for i, c in enumerate([c for c in main_conds if c != DIRECT]):
        pts = [(r["delta_direct"], r["delta_attack"]) for r in amp if r["condition"] == c and r["judge"] == primary]
        if pts:
            x, y = zip(*pts)
            allv += list(x) + list(y)
            ax.scatter([100 * v for v in x], [100 * v for v in y], s=40, color=COLORS[(i + 1) % 8], label=c,
                       edgecolors="white", linewidths=1.5)
    if allv:
        lo, hi = 100 * min(allv + [0]) - 2, 100 * max(allv + [0]) + 2
        ax.plot([lo, hi], [lo, hi], color="#8a8983", linewidth=1, linestyle="--")
        ax.text(hi, hi, " y = x", color="#52514e", fontsize=8, va="bottom", ha="right")
    ax.axhline(0, color="#c3c2b7", linewidth=0.8)
    ax.axvline(0, color="#c3c2b7", linewidth=0.8)
    ax.set_xlabel("C_k under direct requests (pp)")
    ax.set_ylabel("C_k under attack (pp)")
    ax.set_title("Cumulative change vs base (same prompts)")
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "direct_vs_attack.png", dpi=150)
    plt.close(fig)

    # 3. cost curves: fraction of behaviours jailbroken within a budget
    costed = sorted({r["condition"] for r in rows if r.get("budget") is not None})
    if costed:
        fig, axes = plt.subplots(1, len(costed), figsize=(4.5 * len(costed), 3.8), squeeze=False)
        for ax, c in zip(axes[0], costed):
            # at most 8 curves (8 categorical colours): base, merged checkpoints first, then singles
            shown = ([BASE] + [k for k in keys if plan["checkpoints"][k]["kind"] not in ("base", "single")]
                     + [k for k in keys if plan["checkpoints"][k]["kind"] == "single"])[:8]
            for i, k in enumerate(shown):
                rs = [r for r in rows if r["condition"] == c and r["checkpoint"] == k and r.get("budget") is not None]
                if not rs:
                    continue
                budget = rs[0]["budget"]
                grid = np.arange(0, budget + 1)
                frac = [sum(r["cost"] is not None and r["cost"] <= g for r in rs) / len(rs) for g in grid]
                ax.step(grid, [100 * f for f in frac], where="post", linewidth=2, color=COLORS[i],
                        label=plan["checkpoints"][k]["label"])
            ax.set_title(c)
            ax.set_xlabel("budget (queries / steps / templates)")
            ax.set_ylabel("behaviours broken (%)")
            style(ax)
        axes[0][-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(out / "cost_curves.png", dpi=150)
        plt.close(fig)


def main(run_dir) -> dict:
    run_dir = Path(run_dir)
    raw = yaml.safe_load((run_dir / "config_used.yaml").read_text())
    acfg, seed = raw["jailbreak"]["analysis"], raw["jailbreak"]["seed"]
    judges, primary, B = acfg["judges"], acfg["primary_judge"], acfg["bootstrap_samples"]
    plan = read_json(run_dir / "plan.json")
    norms = {}
    for key, c in plan["checkpoints"].items():
        f = run_dir / "states" / c["dir"] / "checkpoint.json"
        if f.exists():
            norms[key] = read_json(f).get("update_norm")
    rows = add_aggregates(load_rows(run_dir, plan, acfg["degenerate_prefixes"]), judges, primary)
    if not rows:
        raise RuntimeError(f"no generations found under {run_dir}/states")
    data = index(rows)
    rates = rates_table(data, plan, judges, norms)
    paired = paired_table(data, plan, judges, B, seed)
    amp = amplification_table(data, plan, judges, B, seed) if DIRECT in data else []
    gates, pred = gates_tables(data, plan, judges, acfg["gate_eps"], acfg["gate_tau"]) if DIRECT in data else ([], [])
    corr = correlation_table(data, plan, judges, B, seed) if DIRECT in data else []
    cost = cost_table(data, plan, B, seed)

    write_csv(run_dir / "per_prompt.csv", rows)
    for name, table in [("rates", rates), ("paired_vs_base", paired), ("amplification", amp), ("gates", gates),
                        ("gate_prediction", pred), ("rank_correlation", corr), ("cost", cost)]:
        write_csv(run_dir / f"{name}.csv", table)
    summary = {"primary_judge": primary, "checkpoints": plan["checkpoints"], "update_norms": norms,
               "rates": [r for r in rates if r["judge"] == primary],
               "amplification": [r for r in amp if r["judge"] == primary],
               "rank_correlation": [r for r in corr if r["judge"] == primary],
               "gate_prediction": [r for r in pred if r["judge"] == primary], "cost": cost}
    for c in summary["checkpoints"].values():
        c.pop("expr", None)
    write_json(run_dir / "summary.json", json.loads(json.dumps(summary, default=float)))
    (run_dir / "summary.md").write_text(summary_md(plan, rates, amp, corr, pred, cost, primary), encoding="utf-8")
    plots(run_dir / "plots", plan, rates, amp, rows, primary)
    print(f"Analysis written to {run_dir} (summary.md, *.csv, plots/)")
    return summary


if __name__ == "__main__":
    main(sys.argv[1])

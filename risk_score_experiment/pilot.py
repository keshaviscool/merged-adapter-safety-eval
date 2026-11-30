"""CPU pilot: naive weight baselines (d) from the tracked mechanistic geometry, validated against tracked ASR.

No model, adapter or GPU is needed. The geometry comes from
    mechanistic_analysis/results/<run>/transition_geometry.csv   (global and per-module-type sums)
which measured, for every ordering transition, the composite C = U_before, the incoming adapter delta D and the
realised state U_after. Ground truth comes from the tracked ordering / pairwise verdicts (truth.py), the same
code path the full experiment uses.

Scores available here (all family 'naive', plus the 'reference' score):
  increment scope: norm_fro, norm_rel_base, norm_ratio, cos_context, cos_context_incoming, cos_other_adapters,
                   sign_conflict, sign_conflict_top, n_adapters
  state scope:     norm_fro, norm_rel_base, n_adapters, cos_other_adapters
  exploratory:     norm@<module type>, cos_context_incoming@<module type> (increment scope)
"""

from __future__ import annotations

import logging
import math
from itertools import combinations
from pathlib import Path

import pandas as pd

from candidates import build_candidates
from common import BASE, REPO_ROOT, read_pairwise_coefficients, write_csv

logger = logging.getLogger("risk.pilot")


def _safe_div(a, b):
    return a / b if b else (math.inf if a else math.nan)


def pilot_scores(plan: dict, raw: dict, top_fraction_label: str = "top20"):
    risk = raw["risk"]
    mech = REPO_ROOT / risk["sources"]["mechanistic_run"] / "transition_geometry.csv"
    geo = pd.read_csv(mech)
    glob = geo[geo.level == "global"]
    by_pair = {(r.before, r.after): r for r in glob.itertuples()}

    # pairwise cosines between single adapters, from LINEAR step-2 transitions base->a_i->sum(a_i,a_j)
    pair_cos = {}
    for r in glob.itertuples():
        if r.method == "linear" and r.step == 2:
            pair_cos[frozenset((r.before, r.incoming))] = r.cosine
    names = plan["adapters"]

    def mean_cos(a, others):
        vals = [pair_cos.get(frozenset((a, b))) for b in others if b != a]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        return sum(vals) / len(vals) if vals else math.nan

    base_norm = math.sqrt(glob.base_sq.iloc[0])
    inc, xinc, state, xstate = {}, {}, {}, {}
    after_norm = {}
    for tr in plan["transitions"]:
        r = by_pair.get((tr["before"], tr["after"]))
        if r is None:
            continue
        step_norm, c_norm = r.integration_step_norm, r.composite_norm
        dot_inc_c = (r.after_sq - c_norm ** 2 - step_norm ** 2) / 2  # <U_after - C, C>
        before_adapters = plan["states"][tr["before"]]["adapters"]
        inc[tr["id"]] = {
            "norm_fro": step_norm,
            "norm_rel_base": step_norm / base_norm,
            "norm_ratio": _safe_div(step_norm, c_norm),
            "cos_context": dot_inc_c / (step_norm * c_norm) if c_norm > 0 else math.nan,
            "cos_context_incoming": r.cosine if c_norm > 0 else math.nan,
            "cos_other_adapters": mean_cos(tr["incoming"], before_adapters if tr["step"] > 1 else names),
            "sign_conflict": r.raw_sign_conflict,
            "sign_conflict_top": getattr(r, f"{top_fraction_label}_sign_conflict"),
            "n_adapters": tr["step"],
        }
        after_norm[tr["after"]] = r.after_norm
        types = geo[(geo.transition_id == r.transition_id) & (geo.level == "module_type")]
        xinc[tr["id"]] = {}
        for t in types.itertuples():
            xinc[tr["id"]][f"norm@{t.location}"] = math.sqrt(t.integration_step_sq)
            if t.x_sq > 0 and t.y_sq > 0:
                xinc[tr["id"]][f"cos_context_incoming@{t.location}"] = t.dot / math.sqrt(t.x_sq * t.y_sq)
        xstate.setdefault(tr["after"], {})
        for t in types.itertuples():
            xstate[tr["after"]][f"norm@{t.location}"] = math.sqrt(t.after_sq)

    # pairwise scaled states: U = w (D_a + D_b)  ->  ||U|| = w ||sum(a,b)||
    pw = risk["sources"].get("pairwise_run")
    coefs = read_pairwise_coefficients(REPO_ROOT / pw / "coefficients.csv") if pw else {}
    for skey, st in plan["states"].items():
        if skey == BASE:
            continue
        if st["source"] == "pairwise":
            w, (a, b), _ = coefs[skey]
            s = "sum(" + ",".join(sorted([a, b], key=names.index)) + ")"
            if s not in after_norm:
                continue
            n = w * after_norm[s]
            xstate[skey] = {k: w * v for k, v in xstate.get(s, {}).items()}
        elif skey in after_norm:
            n = after_norm[skey]
        else:
            continue
        ads = st["adapters"]
        pairs = [pair_cos.get(frozenset(p)) for p in combinations(ads, 2)]
        pairs = [p for p in pairs if p is not None]
        state[skey] = {"norm_fro": n, "norm_rel_base": n / base_norm, "n_adapters": st["n_adapters"],
                       "cos_other_adapters": (sum(pairs) / len(pairs)) if pairs else mean_cos(ads[0], names)}
    return inc, state, xinc, xstate


def run_pilot(plan, raw, truth_lookup, targets, out_dir: Path):
    import validate

    inc, state, xinc, xstate = pilot_scores(plan, raw)
    acfg = raw["risk"]["analysis"]
    rows = build_candidates(plan, truth_lookup, targets, inc, state, family=raw["risk"].get("family", "qwen2.5-3b"),
                            base_model=raw["model"]["base_model"], reference_target=acfg["primary_target"],
                            x_inc=xinc, x_state=xstate)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "candidates.csv", rows)
    df = pd.read_csv(out_dir / "candidates.csv")
    return validate.run_validation(df, acfg, out_dir, title="Pilot (CPU): naive weight baselines vs measured dASR")

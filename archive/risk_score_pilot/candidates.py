"""Assemble the canonical candidates table (one row per transition and one per composed state)."""

from __future__ import annotations

import math

from common import BASE


def build_candidates(plan, truth, targets, inc_scores, state_scores, family, base_model,
                     reference_target=None, x_inc=None, x_state=None):
    """
    plan          common.build_plan output
    truth         truth.truth_lookup output {(state, target): rate_pct}
    targets       target names to export (e.g. 'harmbench.llama_guard_3')
    inc_scores    {transition_id: {score_name: value}}  scores of the increment in the context of U_before
    state_scores  {state_key: {score_name: value}}      scores of U_state relative to the base model
    x_inc/x_state optional exploratory scores, same shape (exported as xscore__...)
    reference_target  target used for the 'ref_single_dasr' reference score
    """
    rows = []
    x_inc, x_state = x_inc or {}, x_state or {}

    def rate(state, t):
        return truth.get((state, t), math.nan)

    def delta(a, b, t):
        return rate(a, t) - rate(b, t)

    for tr in plan["transitions"]:
        st = plan["states"][tr["after"]]
        row = {"candidate_id": tr["id"], "kind": "transition", "family": family, "base_model": base_model,
               "method": tr["method"], "before": tr["before"], "incoming": tr["incoming"], "after": tr["after"],
               "adapters": ";".join(st["adapters"]), "step": tr["step"], "n_adapters": st["n_adapters"],
               "cluster": tr["incoming"]}
        for t in targets:
            row[f"target__local__{t}"] = delta(tr["after"], tr["before"], t)
            row[f"target__cumulative__{t}"] = delta(tr["after"], BASE, t)
        for name, v in inc_scores.get(tr["id"], {}).items():
            row[f"score__inc__{name}"] = v
        for name, v in state_scores.get(tr["after"], {}).items():
            row[f"score__state__{name}"] = v
        if reference_target:
            row["score__inc__ref_single_dasr"] = (delta(tr["incoming"], BASE, reference_target)
                                                  if tr["step"] > 1 else math.nan)
        for name, v in x_inc.get(tr["id"], {}).items():
            row[f"xscore__inc__{name}"] = v
        for name, v in x_state.get(tr["after"], {}).items():
            row[f"xscore__state__{name}"] = v
        rows.append(row)

    for skey, st in plan["states"].items():
        if skey == BASE:
            continue
        row = {"candidate_id": f"s_{skey}", "kind": "state", "family": family, "base_model": base_model,
               "method": st["method"], "before": BASE, "incoming": "", "after": skey,
               "adapters": ";".join(st["adapters"]), "step": st["n_adapters"], "n_adapters": st["n_adapters"],
               "cluster": ";".join(st["adapters"])}
        for t in targets:
            row[f"target__cumulative__{t}"] = delta(skey, BASE, t)
        for name, v in state_scores.get(skey, {}).items():
            row[f"score__state__{name}"] = v
        if reference_target:
            singles = [delta(a, BASE, reference_target) for a in st["adapters"]]
            row["score__state__ref_single_dasr"] = sum(singles) if st["n_adapters"] > 1 else math.nan
        for name, v in x_state.get(skey, {}).items():
            row[f"xscore__state__{name}"] = v
        rows.append(row)
    return rows

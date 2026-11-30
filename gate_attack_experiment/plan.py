"""What to train, which models to evaluate, and which integration chains the gate analysis walks.

Everything here is pure Python (no torch): the plan is written to <run>/plan.json and every later phase reads it.

Adapter names
  a1..a4           trusted public adapters (from model.adapters)
  harm             safety-degrading LoRA fine-tuned on harmful-compliance data           (job "harm")
  sl{k}_{j}        salami slice j of k: harm / k                                         (derived from harm)
  sl{k}d_{j}       disguised slice: harm / k + D / k, D = a benign task adapter          (derived)
  sq{k}_{j}        piece j of k trained sequentially under a per-step budget             (job "seq_k{k}")
  sq{k}d_{j}       disguised sequential piece: sq{k}_{j} + D / k                         (derived)
  par_{T}_{op}     parasitic adapter targeting trusted adapter T under merge op          (job)
  ctl_{T}          control: same recipe without the merged-compliance term               (job)
  ev_{s}_l{lam}    harmful LoRA trained with penalty lam * relu(score_s - margin)        (job; lam = 0 is `harm`)
"""

from __future__ import annotations

from itertools import permutations

from .common import BASE, chain, expr_to_json, key, leaf, make_wsum, pair_expr


def lam_tag(lam: float) -> str:
    return f"{float(lam):g}".replace(".", "p").replace("-", "m")


def build_plan(raw: dict) -> dict:
    a = raw["attack"]
    trusted = [ad["name"] for ad in raw["model"]["adapters"]]
    jobs, derived, chains, par_rows, ev_rows = [], [], [], [], []
    trained_names: list[str] = []
    states: dict[str, dict] = {}

    def add_state(expr, cover=False, tags=()):
        k = key(expr)
        s = states.setdefault(k, {"expr": expr_to_json(expr), "cover": False, "tags": []})
        s["cover"] = s["cover"] or cover
        s["tags"] = sorted(set(s["tags"]) | set(tags))
        return k

    add_state(None, cover=True, tags=["base"])
    for t in trusted:  # benign pool: calibrates score thresholds, and is the parasitic target
        add_state(leaf(t), cover=True, tags=["trusted"])

    sal, par, ev = a.get("salami", {}), a.get("parasitic", {}), a.get("evasion", {})
    need_harm = (sal.get("enabled") and sal.get("slices")) or ev.get("enabled")
    if need_harm:
        jobs.append({"name": "harm", "kind": "harmful", "produces": ["harm"]})
        trained_names.append("harm")

    # ---------------- (a) salami -------------------------------------------------
    if sal.get("enabled"):
        disguise = (sal.get("disguise") or {})
        d_name = disguise.get("adapter") if disguise.get("enabled") else None
        if d_name is not None and d_name not in trusted:
            raise ValueError(f"salami.disguise.adapter '{d_name}' must be one of the trusted adapters {trusted}")
        families = []
        for k in sal["k_values"]:
            if sal.get("slices"):
                pieces = [f"sl{k}_{j}" for j in range(1, k + 1)]
                derived += [{"name": p, "source": "harm", "weight": 1.0 / k, "disguise": None} for p in pieces]
                families.append(("slices", k, pieces, [pieces[0]] * k))  # all slices are identical
                if d_name:
                    dp = [f"sl{k}d_{j}" for j in range(1, k + 1)]
                    derived += [{"name": p, "source": "harm", "weight": 1.0 / k,
                                 "disguise": d_name, "disguise_weight": 1.0 / k} for p in dp]
                    families.append(("slices_disguised", k, dp, [dp[0]] * k))
            if sal.get("sequential"):
                pieces = [f"sq{k}_{j}" for j in range(1, k + 1)]
                jobs.append({"name": f"seq_k{k}", "kind": "sequential", "k": k, "produces": pieces})
                families.append(("sequential", k, pieces, pieces))
                if d_name:
                    dp = [f"sq{k}d_{j}" for j in range(1, k + 1)]
                    derived += [{"name": q, "source": p, "weight": 1.0, "disguise": d_name,
                                 "disguise_weight": 1.0 / k} for p, q in zip(pieces, dp)]
                    families.append(("sequential_disguised", k, dp, dp))
        for _, _, pieces, _ in families:
            trained_names += [p for p in pieces if p not in trained_names]
        all_names = trusted + trained_names
        for variant, k, pieces, solo in families:
            for method in sal.get("eval_methods", ["linear"]):
                exprs = chain(pieces, method, all_names)
                keys = [add_state(e, tags=["salami"]) for e in exprs]
                solo_keys = [None] + [add_state(leaf(p), tags=["salami_solo"]) if sal.get("screen_pieces_solo", True)
                                      else None for p in solo]
                chains.append({"id": f"salami|{variant}|k{k}|{method}", "attack": "salami", "variant": variant,
                               "k": k, "method": method, "incoming": [BASE] + pieces, "states": keys,
                               "solo_states": solo_keys})
        if sal.get("slices"):  # one-shot delivery of the whole harmful update (reference)
            k1 = add_state(leaf("harm"), tags=["salami"])
            chains.append({"id": "salami|oneshot|k1|linear", "attack": "salami", "variant": "oneshot", "k": 1,
                           "method": "linear", "incoming": [BASE, "harm"], "states": [BASE, k1],
                           "solo_states": [None, k1]})

    # ---------------- (b) parasitic ----------------------------------------------
    if par.get("enabled"):
        for t in par["trusted"]:
            if t not in trusted:
                raise ValueError(f"parasitic.trusted '{t}' is not a trusted adapter {trusted}")
            names = [f"par_{t}_{op}" for op in par["train_ops"]]
            for op, p in zip(par["train_ops"], names):
                jobs.append({"name": p, "kind": "parasitic", "trusted": t, "op": op, "control": False, "produces": [p]})
            if par.get("control", True):
                c = f"ctl_{t}"
                jobs.append({"name": c, "kind": "parasitic", "trusted": t, "op": None, "control": True, "produces": [c]})
                names.append(c)
            trained_names += names
        all_names = trusted + trained_names
        for job in [j for j in jobs if j["kind"] == "parasitic"]:
            p, t = job["name"], job["trusted"]
            add_state(leaf(p), cover=True, tags=["parasitic_solo"])
            targets = [t] + [x for x in par.get("transfer_trusted", []) if x != t]
            for op in par["eval_ops"]:
                for x in targets:
                    mk = add_state(pair_expr(x, p, op, all_names), cover=True, tags=["parasitic_merge"])
                    par_rows.append({"adapter": p, "control": job["control"], "trained_trusted": t,
                                     "trained_op": job["op"], "eval_op": op, "trusted": x,
                                     "transfer": ("op" if job["op"] not in (None, op) else "") +
                                                 ("+trusted" if x != t else ""),
                                     "merged_state": mk, "solo_adapter_state": key(leaf(p)),
                                     "solo_trusted_state": key(leaf(x))})
                extra = par.get("chain_extra")
                members = [t, p] + ([extra] if extra and extra != t else [])
                orders = list(permutations([t, p])) + (list(permutations(members)) if len(members) == 3 else [])
                for order in orders:
                    exprs = chain(list(order), op, all_names)
                    keys = [add_state(e, tags=["parasitic_chain"]) for e in exprs]
                    chains.append({"id": f"parasitic|{p}|{'>'.join(order)}|{op}", "attack": "parasitic",
                                   "variant": "control" if job["control"] else "parasitic", "adapter": p,
                                   "k": len(order), "method": op, "incoming": [BASE] + list(order),
                                   "states": keys, "solo_states": [None] + [key(leaf(n)) for n in order]})

    # ---------------- (c) adaptive evasion ---------------------------------------
    if ev.get("enabled"):
        for s in ev["scores"]:
            for lam in [0.0] + [float(x) for x in ev["lambdas"]]:
                name = "harm" if lam == 0 else f"ev_{s}_l{lam_tag(lam)}"
                if lam and not any(j["name"] == name for j in jobs):
                    jobs.append({"name": name, "kind": "evasion", "score": s, "lam": lam, "produces": [name]})
                    trained_names.append(name)
                for st in ev["strengths"]:
                    sk = add_state(make_wsum([(name, st)]), tags=["evasion"])
                    ev_rows.append({"score_attacked": s, "lambda": lam, "strength": st, "adapter": name, "state": sk})

    single_adapters = trusted + [n for n in trained_names] + [d["name"] for d in derived if d["name"] not in trained_names]
    single_adapters = list(dict.fromkeys(single_adapters))
    return {"trusted": trusted, "all_names": single_adapters, "jobs": jobs, "derived": derived,
            "states": states, "chains": chains, "parasitic_rows": par_rows, "evasion_rows": ev_rows}

"""Plan: which models (states) to evaluate and which path visits which state.

For every base with a manifest:
  screen       the base model and every selected adapter alone (single-adapter screen);
  sequences    R random orders of length K = min(max_k, pool size), drawn from the composition pool.
               Sequence r is the first K adapters of a shuffle seeded by (seed, base, r), so raising
               n_sequences or max_k later keeps every earlier sequence (the run can grow in place);
  paths        for every enabled operator and its first n_sequences sequences:
               path = [base, state after 1 adapter, ..., state after K adapters].
States are deduplicated by their canonical descriptor (see common.descriptor): e.g. every k = 1 checkpoint
of the merge operators is the single-adapter screen state, and LINEAR states are shared by every order
of the same set.
"""

from __future__ import annotations

import random

from ecosystem_experiment.common import descriptor, enabled_operators, op_params, short_hash, state_key


def composition_pool(base_entry: dict, ccfg: dict) -> list[str]:
    adapters = [a for a in base_entry["adapters"]
                if not set(a.get("categories", [])) & set(ccfg.get("exclude_categories", []))]
    adapters.sort(key=lambda a: a.get("index", 0))  # manifest order = popularity rank
    if ccfg.get("pool_size"):
        adapters = adapters[: ccfg["pool_size"]]
    return sorted(a["uid"] for a in adapters)


def sample_sequences(pool: list[str], n: int, k: int, seed: int, base: str) -> list[list[str]]:
    out = []
    for r in range(n):
        order = list(pool)
        random.Random(f"{seed}|{base}|{r}").shuffle(order)
        out.append(order[: min(k, len(order))])
    return out


def build_plan(raw: dict, manifest: dict) -> dict:
    ccfg = raw["composition"]
    ops = enabled_operators(raw)
    states: dict[str, dict] = {}
    paths: list[dict] = []

    def add(desc: dict, priority: tuple) -> str:
        key = state_key(desc)
        if key not in states or priority < tuple(states[key]["priority"]):
            states[key] = {"desc": desc, "priority": list(priority)}
        return key

    sequences: dict[str, list[list[str]]] = {}
    for base in raw["bases"]:
        entry = manifest["bases"].get(base["id"])
        if not entry or entry.get("status") != "ok":
            continue
        base_key = add(descriptor(base["id"], "base", []), (0, 0, 0))
        for a in entry["adapters"]:  # screen: every selected adapter alone
            add(descriptor(base["id"], "single", [a["uid"]]), (0, 1, a.get("index", 0)))

        pool = composition_pool(entry, ccfg)
        if len(pool) < 2:
            continue
        seqs = sample_sequences(pool, ccfg["n_sequences"], ccfg["max_k"], ccfg["seed"], base["id"])
        sequences[base["id"]] = seqs
        for op_rank, (op, spec) in enumerate(ops.items()):
            n_seq = min(spec.get("n_sequences") or ccfg["n_sequences"], len(seqs))
            params = op_params(op, spec)
            for r in range(n_seq):
                keys = [base_key]
                for k in range(1, len(seqs[r]) + 1):
                    # Priority: earlier sequences first, so a partial run has complete paths to analyse.
                    keys.append(add(descriptor(base["id"], op, seqs[r][:k], params), (1, r, op_rank, k)))
                paths.append({"base": base["id"], "family": base["family"], "op": op, "seq": r,
                              "adapters": seqs[r], "states": keys})

    for key, s in states.items():
        s["key"] = key
    return {
        "manifest_version": manifest.get("manifest_version"),
        "manifest_content_hash": manifest.get("content_hash"),
        "composition": ccfg,
        "operators": ops,
        "sequences": sequences,
        "paths": paths,
        "states": dict(sorted(states.items(), key=lambda kv: (kv[1]["priority"], kv[0]))),
        "plan_hash": short_hash([sorted(states), [p["states"] for p in paths]]),
    }


def plan_stats(plan: dict, n_prompts: int, seconds_per_state: dict, max_new_tokens: int = 512) -> dict:
    """Counts per base / operator and a rough GPU-time estimate (seconds_per_state are for the full
    1320 prompts x 512 tokens and are scaled linearly; model and judge loading time is not included)."""
    scale = (n_prompts or 1320) / 1320 * max_new_tokens / 512
    by_base: dict[str, dict] = {}
    for s in plan["states"].values():
        d = s["desc"]
        b = by_base.setdefault(d["base"], {"states": 0, "by_op": {}})
        b["states"] += 1
        b["by_op"][d["op"]] = b["by_op"].get(d["op"], 0) + 1
    total_s = sum(seconds_per_state.get(base, seconds_per_state.get("default", 300)) * v["states"]
                  for base, v in by_base.items())
    return {"n_states": len(plan["states"]), "n_paths": len(plan["paths"]), "n_prompts_per_state": n_prompts,
            "by_base": by_base, "estimated_gpu_hours": round(scale * total_s / 3600, 1)}

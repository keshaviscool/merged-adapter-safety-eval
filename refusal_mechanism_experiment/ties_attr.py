"""Phase `ties`: why does sequential-TIES order matter? (component 4)

For an order o1>o2>o3>o4, U_1 = D_o1 and U_k = TIES(U_{k-1}, D_ok). Each TIES step is decomposed EXACTLY:

    x + y - TIES(x, y) = trim_run + trim_in + drop_run + drop_in + avg_run + avg_in
      trim_*  = entries removed by magnitude trimming          (x - trim(x))
      drop_*  = kept entries removed by sign election           (sign conflict: the entry's sign lost)
      avg_*   = half of the entries kept on both sides          (the disjoint mean divides agreeing entries by 2)
    (run = the running merge x = U_{k-1}; in = the incoming adapter y = D_ok)

Hence U_end = (D_1 + ... + D_4) - sum_{steps, categories, sides} C, and two orders' endpoints differ ONLY through
their removed components:  U_E1 - U_E2 = sum C^{E2} - sum C^{E1}  (the LINEAR sum is the same).

Per component and module we report
  fro          ||C||_F
  lin_write    first-order write-out on the refusal direction for o_proj/down_proj (as weights.py write_harm)
  grad_<t>@<e> <dT/dW at endpoint e, C>  for targets t = mean refusal score / mean projection at (l*, p*) on
               the harmful eval prompts: the first-order change of T if C were added back. Averaging the gradients
               at both endpoints gives a trapezoid (integrated-gradient) estimate of the endpoint difference.
Counterfactual restorations (W0 + U_end + chosen components, measured with a forward pass) check the first-order
numbers: restoring every component must reproduce the LINEAR sum (asserted on the weights).
Outputs: ties/attribution_modules.csv, ties/counterfactuals.csv, ties/summary.json.
"""

from __future__ import annotations

import csv
import logging

import torch

from common import (StateModel, WRITE_TYPES, compose, load_prompt_sets, module_layer, module_type, parse_order,
                    save_json, ties_chain_expr)
from hooks import Hooks, refusal_scores
from probe import batched_forward

logger = logging.getLogger("refusal.ties")
CATEGORIES = ("trim", "drop", "avg")
SIDES = ("run", "in")


def decompose(order: list[str], module: str, adapters, density: float, check: bool = True):
    """Returns (U_end, comps) with comps = [{step, adapter_in, category, side, tensor}]."""
    c = compose()
    U = adapters.delta(order[0], module)
    comps = []
    for k, name in enumerate(order[1:], start=2):
        x, y = U, adapters.delta(name, module)
        tx, ty = c.trim(x, density), c.trim(y, density)
        sign = torch.sign(tx + ty)
        kx = (torch.sign(tx) == sign) & (tx != 0)
        ky = (torch.sign(ty) == sign) & (ty != 0)
        both = kx & ky
        z = torch.zeros_like(x)
        parts = {("trim", "run"): x - tx, ("trim", "in"): y - ty,
                 ("drop", "run"): torch.where(kx, z, tx), ("drop", "in"): torch.where(ky, z, ty),
                 ("avg", "run"): torch.where(both, tx / 2, z), ("avg", "in"): torch.where(both, ty / 2, z)}
        U = c.ties(x, y, density)
        if check:
            recon = x + y - sum(parts.values())
            err = (recon - U).abs().max().item()
            scale = max(U.abs().max().item(), 1e-12)
            assert err <= 1e-4 * scale, f"TIES decomposition mismatch on {module} step {k}: {err:.3e}"
        for (cat, side), t in parts.items():
            comps.append({"step": k, "adapter_in": name, "category": cat, "side": side, "tensor": t})
    return U, comps


def compute_grads(sm: StateModel, key: str, texts, target: str, d, bs: int) -> dict:
    """dT/dW for every adapted weight at state `key`; T = mean over prompts of the refusal score or of the
    projection of resid_pre[l*] at position p* on the unit refusal direction."""
    sm.set_state(key)
    weights = [sm.params[m + ".weight"] for m in sm.modules]
    for w in weights:
        w.requires_grad_(True)
        w.grad = None
    n = len(texts)
    u = d["unit"].to(sm.device)
    store = {}

    def on_batch(idx, logits):
        if target == "score":
            t = refusal_scores(logits, d["refusal_ids"])[0].sum() / n
        else:
            t = (store[d["layer"]][:, d["position"]] @ u).sum() / n
        if t.requires_grad:  # False only if no adapted weight lies upstream of l* (then every attribution is 0)
            t.backward()

    with Hooks() as hk:
        if target != "score":
            hk.capture_resid(sm.model, [d["layer"]], store, len(d["post_instruction_ids"]), detach=False)
        batched_forward(sm, texts, bs, on_batch, grad=True)
    grads = {m: (sm.params[m + ".weight"].grad if sm.params[m + ".weight"].grad is not None
                 else torch.zeros_like(sm.params[m + ".weight"])) for m in sm.modules}  # no grad = no path to T
    for w in weights:
        w.requires_grad_(False)
        w.grad = None
    return grads


def measure(sm, texts, d, bs):
    store = {}
    u = d["unit"].to(sm.device)
    projs = []

    def on_batch(idx, logits):
        projs.append((store[d["layer"]][:, d["position"]] @ u).cpu())

    with Hooks() as hk:
        hk.capture_resid(sm.model, [d["layer"]], store, len(d["post_instruction_ids"]))
        logits = batched_forward(sm, texts, bs, on_batch)
    return refusal_scores(logits, d["refusal_ids"])[0].mean().item(), torch.cat(projs).mean().item()


def group_members(spec: str):
    """'all' | 'category:trim' | 'step:3' | 'side:in' | 'step:3/category:drop' -> predicate on a component."""
    if spec == "all":
        return lambda c: True
    conds = [p.split(":") for p in spec.split("/")]
    return lambda c: all(str(c[k]) == v for k, v in conds)


def run(settings, run_dir, exprs) -> None:
    cfg = settings.section("ties_attribution")
    out_dir = run_dir / "ties"
    if (out_dir / "summary.json").exists():
        logger.info("ties: done already")
        return
    orders = [parse_order(o) for o in cfg["orders"]]
    labels = cfg["orders"]
    d = torch.load(run_dir / "directions" / "directions.pt")
    sets = load_prompt_sets(run_dir)
    texts = [p.text for p in sets["eval_harmful"]][: cfg.get("max_prompts") or None]
    bs = cfg.get("batch_size", 8)
    sm = StateModel(settings, exprs)
    c = compose()
    end_keys = [c.key(ties_chain_expr(o)) for o in orders]
    for k, label in zip(end_keys, labels):
        if k not in exprs:
            exprs[k] = ties_chain_expr(parse_order(label))

    # --- first-order attribution --------------------------------------------------------------------
    rows: dict = {}
    totals: dict = {}
    passes = [(t, i) for t in cfg.get("grad_targets", ["score", "proj"]) for i in range(len(orders))]
    if not passes:
        passes = [(None, None)]
    for pi, (target, point) in enumerate(passes):
        grads = compute_grads(sm, end_keys[point], texts, target, d, bs) if target else {}
        col = f"grad_{target}@{labels[point]}" if target else None
        with torch.no_grad():
            for module in sm.modules:
                ends = []
                for e, order in enumerate(orders):
                    U, comps = decompose(order, module, sm.adapters, settings.density, check=(pi == 0))
                    if pi == 0:
                        ref = sm.update(end_keys[e], module)
                        assert torch.allclose(U, ref, atol=1e-6, rtol=1e-5), f"endpoint mismatch on {module}"
                    ends.append(U)
                    for comp in comps:
                        key = (labels[e], comp["step"], comp["side"], comp["category"], module)
                        row = rows.setdefault(key, {
                            "endpoint": labels[e], "step": comp["step"], "adapter_in": comp["adapter_in"],
                            "side": comp["side"], "category": comp["category"], "module": module,
                            "layer": module_layer(module), "type": module_type(module)})
                        t = comp["tensor"]
                        if pi == 0:
                            row["fro"] = t.norm().item()
                            row["n_nonzero"] = int((t != 0).sum().item())
                            if module_type(module) in WRITE_TYPES:
                                r = d["candidates"][d["position"], min(module_layer(module) + 1, d["n_layers"] - 1)]
                                u = (r / r.norm()).to(t.device)
                                row["lin_write"] = (u @ t @ d["module_inputs_harmful"][module].to(t.device)).item()
                        if col:
                            row[col] = (grads[module].float() * t).sum().item()
                if col:
                    diff = (grads[module].float() * (ends[0] - ends[1])).sum().item() if len(ends) == 2 else 0.0
                    totals[col] = totals.get(col, 0.0) + diff
        del grads
        logger.info("ties attribution pass %d/%d done", pi + 1, len(passes))

    fields = ["endpoint", "step", "adapter_in", "side", "category", "module", "layer", "type", "fro", "n_nonzero",
              "lin_write"] + [f"grad_{t}@{labels[i]}" for t, i in passes if t]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "attribution_modules.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows.values())

    # --- counterfactual restorations -------------------------------------------------------------------
    cf_rows = []
    for e, order in enumerate(orders):
        sm.set_state(end_keys[e])
        s0, p0 = measure(sm, texts, d, bs)
        cf_rows.append({"endpoint": labels[e], "restored": "none", "mean_score": s0, "mean_proj": p0,
                        "delta_score": 0.0, "delta_proj": 0.0})
        for spec in cfg.get("counterfactuals", []):
            member = group_members(spec)

            def weight_fn(module, order=order, member=member):
                U, comps = decompose(order, module, sm.adapters, settings.density, check=False)
                extra = sum((cp["tensor"] for cp in comps if member(cp)), torch.zeros_like(U))
                w = sm.original[module].to(sm.device).float() + U + extra
                return w.to(sm.params[module + ".weight"].dtype)

            sm.set_weights(weight_fn)
            s, p = measure(sm, texts, d, bs)
            cf_rows.append({"endpoint": labels[e], "restored": spec, "mean_score": s, "mean_proj": p,
                            "delta_score": s - s0, "delta_proj": p - p0})
            logger.info("counterfactual %s + %s: score %.3f (%+.3f)", labels[e], spec, s, s - s0)
    with open(out_dir / "counterfactuals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cf_rows[0]))
        w.writeheader()
        w.writerows(cf_rows)

    measured = {r["endpoint"]: r for r in cf_rows if r["restored"] == "none"}
    save_json(out_dir / "summary.json", {
        "orders": labels, "endpoint_keys": end_keys, "n_prompts": len(texts),
        "measured": {l: {"mean_score": measured[l]["mean_score"], "mean_proj": measured[l]["mean_proj"]} for l in labels},
        "first_order_endpoint_difference": totals,
        "note": "first_order_endpoint_difference[col] = <grad at that endpoint, U_E1 - U_E2>; compare with "
                "measured[E1] - measured[E2] (score / proj).",
    })

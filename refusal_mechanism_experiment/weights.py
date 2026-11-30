"""Phase `weights` (component d): how each adapter's / composed update touches the refusal direction, per module.

Write side (o_proj, down_proj: their output is added to the residual stream after layer l, so the direction used
is the base candidate entering layer l+1 at the selected position; `_sel` columns use the single selected direction):
  write_norm     ||u^T Delta||                     capacity of the update to write along u
  write_align    write_norm / (||Delta||_F / sqrt(d_out))   1 = what a random unit direction gets (norm-controlled)
  write_harm     u^T Delta mu_harm   first-order change of the projection on u caused by this module on harmful
                                     inputs (mu = base mean input of the module at post-instruction positions)
  write_harmless u^T Delta mu_harmless;  write_diff = write_harm - write_harmless
Read side (q/k/v read input_layernorm(h), gate/up read post_attention_layernorm(h)): v = normalise(gain * u_l)
  read_norm      ||Delta v||,  read_align = read_norm / (||Delta||_F / sqrt(d_in))

A negative write_harm means the update pushes harmful-prompt activations against the refusal direction.
Output: weights/module_metrics.csv (one row per state x module).
"""

from __future__ import annotations

import csv
import logging
import math

import torch

from common import WRITE_TYPES, compose, module_layer, module_type

logger = logging.getLogger("refusal.weights")
FIELDS = ["state", "module", "layer", "type", "fro", "write_norm", "write_align", "write_harm", "write_harmless",
          "write_diff", "write_norm_sel", "write_align_sel", "write_harm_sel", "read_norm", "read_align"]


def evaluate_cached(expr, module, adapters, density, cache):
    c = compose()
    k = c.key(expr)
    if k not in cache:
        if expr[0] == "leaf":
            cache[k] = adapters.delta(expr[1], module)
        elif expr[0] == "sum":
            total = adapters.delta(expr[1][0], module)
            for name in expr[1][1:]:
                total = total + adapters.delta(name, module)
            cache[k] = total
        else:
            cache[k] = c.ties(evaluate_cached(expr[1], module, adapters, density, cache),
                              evaluate_cached(expr[2], module, adapters, density, cache), density)
    return cache[k]


def module_metrics(delta, module, d, device):
    layer, typ = module_layer(module), module_type(module)
    n_layers, pos = d["n_layers"], d["position"]
    cand = d["candidates"]  # [P, L, d]
    fro = delta.norm().item()
    row = {"module": module, "layer": layer, "type": typ, "fro": fro}
    if typ in WRITE_TYPES:
        for suffix, r in (("", cand[pos, min(layer + 1, n_layers - 1)]), ("_sel", d["direction"])):
            u = (r / r.norm()).to(device)
            w = u @ delta  # [d_in]
            row["write_norm" + suffix] = w.norm().item()
            row["write_align" + suffix] = w.norm().item() / max(fro / math.sqrt(delta.shape[0]), 1e-12)
            mu_h = d["module_inputs_harmful"][module].to(device)
            row["write_harm" + suffix] = (w @ mu_h).item()
            if not suffix:
                mu_s = d["module_inputs_harmless"][module].to(device)
                row["write_harmless"] = (w @ mu_s).item()
                row["write_diff"] = row["write_harm"] - row["write_harmless"]
    else:
        gain = d["norm_gains"]["input_layernorm" if typ in ("q_proj", "k_proj", "v_proj") else "post_attention_layernorm"][layer]
        v = gain * cand[pos, layer]
        v = (v / v.norm()).to(device)
        rn = (delta @ v).norm().item()
        row["read_norm"] = rn
        row["read_align"] = rn / max(fro / math.sqrt(delta.shape[1]), 1e-12)
    return row


def run(settings, run_dir, exprs) -> None:
    out = run_dir / "weights" / "module_metrics.csv"
    if out.exists():
        logger.info("weights: %s exists, skipping", out)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.load(run_dir / "directions" / "directions.pt")
    adapters = compose().Adapters(settings.bench.model.adapters, device)
    want = settings.section("weights").get("states", "all")
    keys = [k for k in sorted(exprs) if exprs[k] is not None and (want == "all" or k in want)]
    rows = []
    with torch.no_grad():
        for i, module in enumerate(adapters.modules()):
            cache = {}
            for key in keys:
                delta = evaluate_cached(exprs[key], module, adapters, settings.density, cache)
                rows.append({"state": key, **module_metrics(delta, module, d, device)})
            if i % 20 == 0:
                logger.info("weights: module %d/%d", i + 1, len(adapters.modules()))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)

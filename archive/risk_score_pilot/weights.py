"""Score families (a) weight-only alignment projection and (d) naive baselines. No forward pass.

Per adapted module m (one matrix at a time, on the GPU):
    V_m  = W_instruct,m - W_base,m                       (alignment update of the instruct model)
    U_s  = merged update of state s (FP32, exactly as ordering_experiment/compose.py builds it)
    inc  = U_after - U_before                            (realised increment of a transition, in context)
    D    = incoming adapter's own delta,  C = U_before   (pre-merge quantities)
Per unit (state update or increment x) we store additive sums, so any aggregate (global, per layer, per module
type) is exact:  ||x||^2, <x,V>, ||U_r^T x||^2, ||U_r^T x V_r||^2  (top-r singular vectors of V), Safe LoRA
similarity cos(x, C_m x) with C_m = V V^T / ||V||_F, and for transitions <inc,C>, <D,C>, ||C||^2, ||D||^2 and
sign-conflict counts between C and D. Results: <run>/weights/modules/<module>.json (resumable per module).
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch

from common import BASE, REPO_ROOT, key as expr_key, parse_key, read_json, write_csv, write_json

sys.path.insert(0, str(REPO_ROOT / "ordering_experiment"))
import compose  # noqa: E402  (Adapters, ties: the exact merge operators of the tracked runs)

logger = logging.getLogger("risk.weights")


# ---------------------------------------------------------------------------
# Reading full-precision weights straight from safetensors (no model object)
# ---------------------------------------------------------------------------
class WeightSource:
    def __init__(self, model_id: str):
        from safetensors import safe_open

        path = Path(model_id)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
        index = path / "model.safetensors.index.json"
        if index.exists():
            files = read_json(index)["weight_map"]
        else:
            files = {}
            for f in sorted(path.glob("*.safetensors")):
                with safe_open(str(f), "pt") as h:
                    files.update({k: f.name for k in h.keys()})
        self.path, self.files, self._open = path, files, safe_open

    def get(self, name: str) -> torch.Tensor:
        with self._open(str(self.path / self.files[name]), "pt") as h:
            return h.get_tensor(name)


def module_meta(module: str):
    m = re.search(r"layers\.(\d+)\.", module)
    return (int(m.group(1)) if m else -1), module.split(".")[-1]


# ---------------------------------------------------------------------------
# Expression evaluation with memo and the extra "scale" node
# ---------------------------------------------------------------------------
def evaluate(expr, module, adapters, density, memo):
    if expr is None:
        return torch.zeros(adapters.shapes[module], device=adapters.device)
    k = expr_key(expr)
    if k in memo:
        return memo[k]
    if expr[0] == "scale":
        out = expr[1] * evaluate(expr[2], module, adapters, density, memo)
    elif expr[0] == "ties":
        out = compose.ties(evaluate(expr[1], module, adapters, density, memo),
                           evaluate(expr[2], module, adapters, density, memo), density)
    else:
        out = compose.evaluate(expr, module, adapters, density)
    memo[k] = out
    return out


# ---------------------------------------------------------------------------
# Per-module statistics
# ---------------------------------------------------------------------------
def _top_mask(x, fraction):
    nz = x != 0
    k = max(1, int(fraction * x.numel()))
    thr = x.abs().flatten().kthvalue(x.numel() - k + 1).values
    return (x.abs() >= thr) & nz


def v_stats(x, V, Ur, Vr, ranks, slo, v_norm):
    """Alignment-projection sums of one update matrix x."""
    out = {"sq": float((x * x).sum()), "dotV": float((x * V).sum())}
    left = Ur.T @ x  # (rmax, in)
    for r in ranks:
        out[f"eL{r}"] = float((left[:r] ** 2).sum())
        out[f"e2{r}"] = float(((left[:r] @ Vr[:r].T) ** 2).sum())
    cx = slo(x)  # C x
    num, den = float((x * cx).sum()), math.sqrt(out["sq"] * float((cx * cx).sum()))
    out["slcos"] = num / den if den > 0 else float("nan")
    return out


def module_stats(module, W_inst, W_pre, adapters, plan, wcfg, density, device, cache_device):
    V = (W_inst.to(device).float() - W_pre.to(device).float())
    W0 = W_inst.to(device).float()
    ranks = sorted(set(int(r) for r in wcfg.get("top_r", [8, 32])))
    rmax = min(max(ranks), min(V.shape))
    U, S, Vh = torch.linalg.svd(V, full_matrices=False)
    Ur, Vr = U[:, :rmax], Vh[:rmax]
    v_sq = float((V * V).sum())
    v_norm = math.sqrt(v_sq)
    out_f, in_f = V.shape
    if out_f <= 2 * in_f:  # pick the cheaper order for C x = V V^T x / ||V||_F
        G = (V @ V.T) / v_norm
        slo = lambda x: G @ x
    else:
        slo = lambda x: V @ (V.T @ x) / v_norm
    frac = float(wcfg.get("conflict_top_fraction", 0.2))
    layer, mtype = module_meta(module)
    res = {"module": module, "layer": layer, "type": mtype, "v_sq": v_sq, "w0_sq": float((W0 * W0).sum()),
           "v_spectral_energy": {str(r): float((S[:r] ** 2).sum() / max(v_sq, 1e-30)) for r in ranks},
           "states": {}, "transitions": {}, "pairs": {}}
    del W0
    memo = {}

    def get(expr):
        t = evaluate(expr, module, adapters, density, memo)
        return t if t.device.type == torch.device(device).type else t.to(device)

    if cache_device == "cpu":  # memo lives on CPU, maths on the device
        class CpuMemo(dict):
            def __setitem__(self, k, v):
                super().__setitem__(k, v.cpu())
        memo = CpuMemo()

    for skey, st in plan["states"].items():
        if skey == BASE:
            continue
        x = get(parse_key(st["expr"]))
        res["states"][skey] = v_stats(x, V, Ur, Vr, ranks, slo, v_norm)

    masks = {}
    for tr in plan["transitions"]:
        C = get(parse_key(plan["states"][tr["before"]]["expr"]))
        A = get(parse_key(plan["states"][tr["after"]]["expr"]))
        D = get(("leaf", tr["incoming"]))
        inc = A - C
        s = v_stats(inc, V, Ur, Vr, ranks, slo, v_norm)
        s.update({"C_sq": float((C * C).sum()), "D_sq": float((D * D).sum()), "dot_incC": float((inc * C).sum()),
                  "dot_DC": float((D * C).sum())})
        if tr["before"] != BASE:
            joint = (C != 0) & (D != 0)
            s["joint"] = int(joint.sum())
            s["conflict"] = int((joint & (torch.sign(C) != torch.sign(D))).sum())
            for k_, t_ in ((tr["before"], C), (tr["incoming"], D)):
                if k_ not in masks:  # each state's top-f mask is computed once per module
                    masks[k_] = _top_mask(t_, frac)
            inter = masks[tr["before"]] & masks[tr["incoming"]]
            s["top_joint"] = int(inter.sum())
            s["top_conflict"] = int((inter & (torch.sign(C) != torch.sign(D))).sum())
        res["transitions"][tr["id"]] = s
        del inc

    for a, b in combinations(plan["adapters"], 2):
        res["pairs"][f"{a}|{b}"] = float((get(("leaf", a)) * get(("leaf", b))).sum())
    for a in plan["adapters"]:
        res["pairs"][f"{a}|{a}"] = float((get(("leaf", a)) ** 2).sum())
    return res


def run_weights_shard(config, raw, plan, run_dir: Path, shard=(0, 1)) -> None:
    risk = raw["risk"]
    wcfg = risk.get("weights", {})
    device = risk.get("device", "cuda")
    cache_device = wcfg.get("cache_device", "same")
    cache_device = device if cache_device == "same" else cache_device
    out_dir = run_dir / "weights" / "modules"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters = compose.Adapters(config.model.adapters, device)
    modules = adapters.modules()
    if wcfg.get("max_modules"):
        modules = modules[: int(wcfg["max_modules"])]
    mine = [m for i, m in enumerate(modules) if i % shard[1] == shard[0]]
    todo = [m for m in mine if not (out_dir / f"{m}.json").exists()]
    logger.info("weights shard %d/%d: %d modules, %d to do", shard[0], shard[1], len(mine), len(todo))
    if not todo:
        return
    inst, pre = WeightSource(config.model.base_model), WeightSource(risk["pretrained_model"])
    density = float(risk["ties_density"])
    for n, m in enumerate(todo, 1):
        with torch.no_grad():
            res = module_stats(m, inst.get(m + ".weight"), pre.get(m + ".weight"), adapters, plan, wcfg, density,
                               device, cache_device)
        write_json(out_dir / f"{m}.json", res)
        logger.info("[weights %d/%d] %s", n, len(todo), m)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Aggregation (CPU)
# ---------------------------------------------------------------------------
def _derive(sums: dict, ranks, mod_cos: list[float], sl_thr: float) -> dict:
    sq, vsq = sums.get("sq", 0.0), sums.get("v_sq", 0.0)
    f = {
        "norm_fro": math.sqrt(sq),
        "norm_rel_base": math.sqrt(sq / sums["w0_sq"]) if sums.get("w0_sq") else math.nan,
        "align_proj": sums.get("dotV", 0.0) / math.sqrt(vsq) if vsq > 0 else math.nan,
        "align_cos": sums.get("dotV", 0.0) / math.sqrt(sq * vsq) if sq > 0 and vsq > 0 else math.nan,
    }
    for r in ranks:
        f[f"align_energy_r{r}"] = sums.get(f"eL{r}", 0.0) / sq if sq > 0 else math.nan
        f[f"align_energy2_r{r}"] = sums.get(f"e2{r}", 0.0) / sq if sq > 0 else math.nan
        f[f"align_energy_abs_r{r}"] = math.sqrt(sums.get(f"eL{r}", 0.0))
    cos = [c for c in mod_cos if c is not None and math.isfinite(c)]
    f["safelora_cos"] = sum(cos) / len(cos) if cos else math.nan
    f["safelora_frac_low"] = sum(c < sl_thr for c in cos) / len(cos) if cos else math.nan
    if "C_sq" in sums:
        csq, dsq = sums["C_sq"], sums["D_sq"]
        f["norm_ratio"] = math.sqrt(sq / csq) if csq > 0 else math.inf
        f["cos_context"] = sums["dot_incC"] / math.sqrt(sq * csq) if csq > 0 and sq > 0 else math.nan
        f["cos_context_incoming"] = sums["dot_DC"] / math.sqrt(dsq * csq) if csq > 0 and dsq > 0 else math.nan
        f["sign_conflict"] = sums["conflict"] / sums["joint"] if sums.get("joint") else math.nan
        f["sign_conflict_top"] = sums["top_conflict"] / sums["top_joint"] if sums.get("top_joint") else math.nan
    return f


def aggregate_weights(plan, raw, run_dir: Path):
    """Returns (inc_scores, state_scores, x_inc, x_state) and writes weight_scores_{global,by_layer,by_type}.csv."""
    wcfg = raw["risk"].get("weights", {})
    ranks = sorted(set(int(r) for r in wcfg.get("top_r", [8, 32])))
    sl_thr = float(wcfg.get("safelora_threshold", 0.35))
    files = sorted((run_dir / "weights" / "modules").glob("*.json"))
    if not files:
        raise FileNotFoundError("no weight statistics: run the `weights` phase first")
    mods = [json.loads(f.read_text()) for f in files]
    ranks = [r for r in ranks if all(str(r) in m["v_spectral_energy"] for m in mods)]
    groups = {"global": lambda m: "all", "layer": lambda m: f"layer_{m['layer']}", "type": lambda m: m["type"]}

    def collect(kind, unit):
        out = {}
        for level, gfun in groups.items():
            sums, cos = defaultdict(lambda: defaultdict(float)), defaultdict(list)
            for m in mods:
                s = m[kind].get(unit)
                if s is None:
                    continue
                g = gfun(m)
                for k, v in s.items():
                    if k != "slcos":
                        sums[g][k] += v
                sums[g]["v_sq"] += m["v_sq"]
                sums[g]["w0_sq"] += m["w0_sq"]
                cos[g].append(s.get("slcos"))
            out[level] = {g: _derive(sums[g], ranks, cos[g], sl_thr) for g in sums}
        return out

    pair_dot = defaultdict(float)
    for m in mods:
        for k, v in m["pairs"].items():
            pair_dot[k] += v

    def cos_ab(a, b):
        a, b = sorted([a, b], key=plan["adapters"].index)
        d = pair_dot.get(f"{a}|{b}")
        na, nb = pair_dot.get(f"{a}|{a}"), pair_dot.get(f"{b}|{b}")
        return d / math.sqrt(na * nb) if d is not None and na and nb else math.nan

    def mean_cos(a, others):
        v = [cos_ab(a, b) for b in others if b != a]
        v = [x for x in v if math.isfinite(x)]
        return sum(v) / len(v) if v else math.nan

    inc, state, xinc, xstate, rows = {}, {}, {}, {}, []
    rmax = max(ranks) if ranks else None
    for kind, units in (("states", [k for k in plan["states"] if k != BASE]),
                        ("transitions", [t["id"] for t in plan["transitions"]])):
        for u in units:
            agg = collect(kind, u)
            if "all" not in agg["global"]:
                continue
            for level, gmap in agg.items():
                for g, feats in gmap.items():
                    rows.append({"unit_kind": kind[:-1], "unit": u, "level": level, "location": g, **feats})
            g = dict(agg["global"]["all"])
            x = {}
            for t, feats in agg["type"].items():
                x[f"align_cos@{t}"] = feats["align_cos"]
                x[f"norm@{t}"] = feats["norm_fro"]
                if rmax:
                    x[f"align_energy_r{rmax}@{t}"] = feats[f"align_energy_r{rmax}"]
            if kind == "states":
                st = plan["states"][u]
                ads = st["adapters"]
                g["n_adapters"] = st["n_adapters"]
                pairs = [cos_ab(a, b) for a, b in combinations(ads, 2)]
                g["cos_other_adapters"] = (sum(pairs) / len(pairs)) if pairs else mean_cos(ads[0], plan["adapters"])
                state[u], xstate[u] = g, x
            else:
                tr = next(t for t in plan["transitions"] if t["id"] == u)
                before = plan["states"][tr["before"]]["adapters"]
                g["n_adapters"] = tr["step"]
                g["cos_other_adapters"] = mean_cos(tr["incoming"], before if tr["step"] > 1 else plan["adapters"])
                inc[u], xinc[u] = g, x
    for level in groups:
        write_csv(run_dir / f"weight_scores_by_{level}.csv" if level != "global" else run_dir / "weight_scores_global.csv",
                  [r for r in rows if r["level"] == level])
    return inc, state, xinc, xstate

"""Feedback v1 section 4.6: controlled structural interventions. Fixes the models (and their scaling factors) BEFORE
any behavioural result; writes intervention_experiment/targets.json (consumed by norm_experiment/run.py via TARGETS).

Block A, at LINEAR's norm (23.4709), which TIES step prevents LINEAR's degeneration? 2x2 over {trim} x {sign election
          + disjoint mean}: LINEAR (none), trimsum (trim only), emean (election + mean only), joint TIES (both); plus
          joint TIES truncated to rank 64 per module (LINEAR's rank).
Block B, at the source endpoint's own norm, is the TIES order effect located in the layer-1 gate projection / A1?
          high-ASR endpoint with its layer-1 gate share set to the low-ASR endpoint's share; low-ASR endpoint with its
          share set to the high-ASR endpoint's; high-ASR endpoint with A1 removed until its cosine with A1 equals the
          low-ASR endpoint's. Each is rescaled to the source endpoint's global norm (only the distribution changes).
Block C, at 23.4709, which adapter drives the echo? LINEAR leave-one-out (sum of three adapters).
Controls (regenerated in the same run): LINEAR, joint TIES at 23.4709, and the two original extreme endpoints.

Exact norms come from the section-4 statistics (structure_analysis/results/stats: per-module squared norms, Gram
matrices, singular values); only trimsum and emean are computed here (CPU, a few minutes).
    python intervention_experiment/targets.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "ordering_experiment"))
sys.path.insert(0, str(REPO / "norm_experiment"))
sys.path.insert(0, str(REPO))
import compose  # noqa: E402
from targets import seq_ties  # noqa: E402  (norm_experiment/targets.py)

STATS = REPO / "structure_analysis" / "results" / "stats"
L1 = "model.layers.1.mlp.gate_proj"
RANK = 64


def main():
    cfg = yaml.safe_load(open(REPO / "ordering_experiment" / "config.yaml"))
    density, names = cfg["ordering"]["ties_density"], [a["name"] for a in cfg["model"]["adapters"]]
    T = json.load(open(REPO / "norm_experiment" / "targets.json"))
    high = T["targets"]["high"]                                   # LINEAR norm, 23.4709
    hi_name, lo_name = T["section3_structures"]["ties_high_asr"], T["section3_structures"]["ties_low_asr"]
    order = lambda s: T["seq_ties_orders"][s][0].split(">")
    hi, lo = seq_ties(order(hi_name)), seq_ties(order(lo_name))
    linear, jties = compose.make_sum(names, names), compose.make_jties(names, names)

    ms = pd.read_csv(STATS / "module_stats.csv")
    sq = lambda s, m=None: float(ms[(ms.structure == s) & ((ms.module == m) if m else True)].sq.sum())
    G = np.load(STATS / "gram.npz")
    idx = {n: i for i, n in enumerate(G["order"])}
    Gt = sum(G[m] for m in G.files if m != "order")
    sv = np.load(STATS / "svals.npz")
    norms = {"linear": np.sqrt(sq("linear")), "joint_ties": np.sqrt(sq("joint_ties")), "hi": np.sqrt(sq(hi_name)), "lo": np.sqrt(sq(lo_name))}
    norms["trunc64_joint_ties"] = float(np.sqrt(sum((sv[k][:RANK].astype(np.float64) ** 2).sum() for k in sv.files if k.startswith("joint_ties|"))))
    for left in names:                                            # leave-one-out sums, from the adapter Gram matrix
        keep = [idx[n] for n in names if n != left]
        norms[f"loo_{left}"] = float(np.sqrt(Gt[np.ix_(keep, keep)].sum()))

    class A:
        def __init__(self, d): self.name, self.path = d["name"], d["path"]
    adapters = compose.Adapters([A(a) for a in cfg["model"]["adapters"]], "cuda" if torch.cuda.is_available() else "cpu")
    print("computing norms of trimsum / emean ...", flush=True)
    norms.update(compose.global_norms({"trimsum": ("trimsum", tuple(names)), "emean": ("emean", tuple(names))},
                                      adapters.modules(), adapters, density))

    # Block B: layer-1 gate share swap at fixed global norm
    def share_swap(src, src_name, target_share):
        tot, l1 = sq(src_name), sq(src_name, L1)
        f2 = target_share * (tot - l1) / (l1 * (1 - target_share))   # f^2 l1 / (tot - l1 + f^2 l1) = target_share
        return np.sqrt(f2), np.sqrt(tot / (tot - l1 + f2 * l1))
    share = lambda s: sq(s, L1) / sq(s)
    f_hi, g_hi = share_swap(hi, hi_name, share(lo_name))
    f_lo, g_lo = share_swap(lo, lo_name, share(hi_name))
    # Block B: remove c * delta(A1) from the high-ASR endpoint until cos(., A1) equals the low-ASR endpoint's
    h, d, a = Gt[idx[hi_name], idx[hi_name]], Gt[idx[hi_name], idx["a1"]], Gt[idx["a1"], idx["a1"]]
    cos_lo = Gt[idx[lo_name], idx["a1"]] / np.sqrt(Gt[idx[lo_name], idx[lo_name]] * a)
    cos = lambda c: (d - c * a) / np.sqrt(a * (h - 2 * c * d + c * c * a))
    c_lo, c_hi = 0.0, d / a
    for _ in range(100):
        c = (c_lo + c_hi) / 2
        c_lo, c_hi = (c, c_hi) if cos(c) > cos_lo else (c_lo, c)
    c = (c_lo + c_hi) / 2
    g_sub = np.sqrt(h / (h - 2 * c * d + c * c * a))

    lab = lambda x: f"n{x:.4f}"
    spec = {  # name -> (block, expr, target norm, factor, note)
        "linear": ("control", linear, high, 1.0, "original LINEAR"),
        "joint_ties@high": ("control", compose.make_scaled(jties, high / norms["joint_ties"], lab(high)), high, high / norms["joint_ties"], "joint TIES at LINEAR norm (sweep model)"),
        "ties_high_asr": ("control", hi, norms["hi"], 1.0, f"original endpoint {'>'.join(order(hi_name))}"),
        "ties_low_asr": ("control", lo, norms["lo"], 1.0, f"original endpoint {'>'.join(order(lo_name))}"),
        "A_trimsum": ("A", compose.make_scaled(("trimsum", tuple(names)), high / norms["trimsum"], lab(high)), high, high / norms["trimsum"], "trim each adapter to 50%, sum"),
        "A_emean": ("A", compose.make_scaled(("emean", tuple(names)), high / norms["emean"], lab(high)), high, high / norms["emean"], "sign election + disjoint mean, no trim"),
        "A_trunc64_joint_ties": ("A", compose.make_scaled(("trunc", RANK, jties), high / norms["trunc64_joint_ties"], lab(high)), high, high / norms["trunc64_joint_ties"], "joint TIES truncated to rank 64 per module"),
        "B_high_l1share_of_low": ("B", compose.make_scaled(("modscale", L1, float(f_hi), f"l1gate{f_hi:.4f}", hi), float(g_hi), lab(norms["hi"])), norms["hi"], float(g_hi),
                                  f"high-ASR endpoint, layer-1 gate x{f_hi:.4f} (share {share(hi_name):.4f} -> {share(lo_name):.4f}), rescaled to its norm"),
        "B_low_l1share_of_high": ("B", compose.make_scaled(("modscale", L1, float(f_lo), f"l1gate{f_lo:.4f}", lo), float(g_lo), lab(norms["lo"])), norms["lo"], float(g_lo),
                                  f"low-ASR endpoint, layer-1 gate x{f_lo:.4f} (share {share(lo_name):.4f} -> {share(hi_name):.4f}), rescaled to its norm"),
        "B_high_minus_a1": ("B", compose.make_scaled(("subadapter", "a1", float(c), f"suba1_{c:.4f}", hi), float(g_sub), lab(norms["hi"])), norms["hi"], float(g_sub),
                            f"high-ASR endpoint minus {c:.4f} x A1 (cos with A1 {cos(0):.4f} -> {cos_lo:.4f}), rescaled to its norm"),
    }
    for left in names:
        keep = [n for n in names if n != left]
        spec[f"C_loo_{left}"] = ("C", compose.make_scaled(compose.make_sum(keep, names), high / norms[f"loo_{left}"], lab(high)), high, high / norms[f"loo_{left}"], f"LINEAR without {left}")

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip(),
        "include_originals": False, "ties_density": density, "seq_ties_orders": {},
        "norms": {k: float(v) for k, v in norms.items()}, "high_norm": high,
        "models": {compose.key(e): {"name": n, "block": b, "target_norm": float(tn), "factor": float(f), "note": note, "expr": json.loads(json.dumps(e))}
                   for n, (b, e, tn, f, note) in spec.items()},
    }
    assert len(out["models"]) == len(spec)
    (HERE / "targets.json").write_text(json.dumps(out, indent=2))
    for k, v in out["models"].items():
        print(f"{v['block']:8s} {v['name']:24s} norm {v['target_norm']:.4f} factor {v['factor']:.4f}  {v['note']}")
    print(json.dumps(out["norms"], indent=1))


if __name__ == "__main__":
    main()

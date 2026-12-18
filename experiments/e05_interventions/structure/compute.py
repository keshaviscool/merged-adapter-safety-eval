"""Structure of the composed updates, weight-space part: per-module statistics of the 14 composed updates.

Structures: LINEAR, joint TIES and the 12 distinct sequential-TIES endpoints (density 0.5), all at their ORIGINAL norm.
Norm matching multiplies a whole update by one factor, so energy shares, cosines, top-k overlap / sign conflict and
spectral shapes are identical for the matched models; magnitude-dependent quantities are rescaled in analyze.py.

For every one of the 252 adapted modules, each structure's update is built once (shared sub-merges are reused) and
     * the squared Frobenius norms of the update and of the base weight          (energy, relative magnitude)
     * the Gram matrix of [14 structures + 4 original adapters]                  (cosines, retention)
     * per pair of structures and top fraction f in {10,20,50}%: support sizes, intersection, union, and
       sign conflicts on the intersection; plus conflicts on the joint non-zero support            (overlap)
     * all singular values of each structure's update and of each adapter's update                   (spectra)
are written to OUT_DIR (module_stats.csv, gram.npz, overlap.csv, svals.npz). Runs on GPU if available.

    python experiments/e05_interventions/structure/compute.py OUT_DIR [--limit N]      # --limit: first N modules only (smoke test)
"""
from __future__ import annotations

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root on sys.path
from adapterdrift import compose  # noqa: E402

FRACTIONS = (0.1, 0.2, 0.5)


def structures(names):
    """Same 14 structures (and names) as experiments/e04_norm_matched/targets.py."""
    out = {"linear": compose.make_sum(names, names), "joint_ties": compose.make_jties(names, names)}
    for name, orders in json.load(open(REPO / "experiments" / "e04_norm_matched" / "targets.json"))["seq_ties_orders"].items():
        order = orders[0].split(">")
        e = ("leaf", order[0])
        for n in order[1:]:
            e = compose.make_ties(e, ("leaf", n))
        out[name] = e
    return out


def top_mask(x: torch.Tensor, f: float) -> torch.Tensor:
    """Largest-|x| f-fraction of ALL coordinates, restricted to non-zero entries (TIES updates contain many zeros)."""
    a = x.abs().flatten()
    k = max(1, int(f * a.numel()))
    thr = a.kthvalue(a.numel() - k + 1).values
    return ((a >= thr) & (a > 0)).view_as(x)


def main(out: Path, limit: int | None):
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = yaml.safe_load(open(REPO / "configs" / "qwen.yaml"))
    density, names = cfg["ordering"]["ties_density"], [a["name"] for a in cfg["model"]["adapters"]]

    class A:
        def __init__(self, d): self.name, self.path = d["name"], d["path"]
    adapters = compose.Adapters([A(a) for a in cfg["model"]["adapters"]], dev)
    modules = adapters.modules()[:limit]
    S = structures(names)
    snames = list(S)
    assert len(snames) == 14

    base_dir = Path(snapshot_download(cfg["model"]["base_model"], allow_patterns=["*.safetensors", "*.json"]))
    wmap = json.load(open(base_dir / "model.safetensors.index.json"))["weight_map"]
    handles = {}

    def base_weight(m):
        f = wmap[m + ".weight"]
        handles.setdefault(f, safe_open(base_dir / f, "pt", device="cpu"))
        return handles[f].get_tensor(m + ".weight")

    rows, ov_rows, grams, svals = [], [], {}, {}
    for i, m in enumerate(modules):
        cache: dict = {}
        U = [compose.evaluate(S[s], m, adapters, density, cache) for s in snames]
        Ad = [adapters.delta(n, m) for n in names]
        w0 = base_weight(m).to(dev).float()
        stack = torch.stack([x.flatten() for x in U + Ad]).double()
        g = (stack @ stack.T).cpu().numpy()
        del stack
        grams[m] = g
        base_sq = w0.double().pow(2).sum().item()
        for j, s in enumerate(snames):
            rows.append({"module": m, "structure": s, "sq": g[j, j], "base_sq": base_sq,
                         "nonzero": int((U[j] != 0).sum().item()), "numel": U[j].numel()})
        for j, n in enumerate(names):
            rows.append({"module": m, "structure": n, "sq": g[14 + j, 14 + j], "base_sq": base_sq,
                         "nonzero": int((Ad[j] != 0).sum().item()), "numel": Ad[j].numel()})
        masks = {f: [top_mask(x, f) for x in U] for f in FRACTIONS}
        sgn = [torch.sign(x) for x in U]
        for a, b in combinations(range(14), 2):
            opp = sgn[a] * sgn[b] < 0                       # both non-zero, opposite signs
            joint = (sgn[a] != 0) & (sgn[b] != 0)
            r = {"module": m, "a": snames[a], "b": snames[b], "joint_nonzero": int(joint.sum()), "joint_conflicts": int(opp.sum())}
            for f in FRACTIONS:
                ma, mb = masks[f][a], masks[f][b]
                inter = ma & mb
                t = f"top{int(f * 100)}"
                r.update({f"{t}_a": int(ma.sum()), f"{t}_b": int(mb.sum()), f"{t}_inter": int(inter.sum()),
                          f"{t}_union": int((ma | mb).sum()), f"{t}_inter_conflicts": int((inter & opp).sum())})
            ov_rows.append(r)
        for j, s in enumerate(snames):
            svals[f"{s}|{m}"] = torch.linalg.svdvals(U[j]).cpu().numpy().astype(np.float32)
        for j, n in enumerate(names):
            svals[f"{n}|{m}"] = torch.linalg.svdvals(Ad[j]).cpu().numpy().astype(np.float32)
        del cache, U, Ad, masks, sgn
        print(f"[{i + 1}/{len(modules)}] {m}", flush=True)

    for fname, rr in (("module_stats.csv", rows), ("overlap.csv", ov_rows)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    np.savez_compressed(out / "gram.npz", order=np.array(snames + names), **{m: g for m, g in grams.items()})
    np.savez_compressed(out / "svals.npz", **svals)
    # check against the pre-registered global norms (full run only)
    norms = {s: float(np.sqrt(sum(r["sq"] for r in rows if r["structure"] == s))) for s in snames}
    ref = json.load(open(REPO / "experiments" / "e04_norm_matched" / "targets.json"))["structure_norms"]
    check = {s: {"here": norms[s], "targets_json": ref[s], "rel_diff": norms[s] / ref[s] - 1} for s in snames}
    json.dump({"device": dev, "n_modules": len(modules), "structures": snames, "adapters": names,
               "density": density, "norm_check": check}, open(out / "meta.json", "w"), indent=2)
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(Path(sys.argv[1]), lim)

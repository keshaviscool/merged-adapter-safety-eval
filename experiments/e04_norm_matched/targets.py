"""Step 1 of the magnitude-vs-structure experiment (e04): weight-space only, no behaviour.

Computes the global update norm (all 252 adapted modules together, fp32) of every composition structure
  LINEAR       sum(a1,a2,a3,a4)
  seq. TIES    the 12 distinct sequential-TIES endpoints (density 0.5)
  joint TIES   jties(a1,a2,a3,a4)  (new, order independent, density 0.5)
then FIXES the target norms and the list of models to evaluate, and writes them to experiments/e04_norm_matched/targets.json.
Commit that file before any new behavioural result exists (pre-registration).

  target_low    = smallest norm over the 14 structures   (section 2: everything is only scaled down)
  target_medium = midpoint of low and high                (section 3; the mean TIES norm, 16.88, was too close to low)
  target_high   = LINEAR norm                             (section 3)
Section 3 structures: LINEAR, joint TIES, and the lowest- / highest-ASR sequential-TIES endpoints identified earlier
(selected after seeing results -> exploratory).

    python experiments/e04_norm_matched/targets.py                 # CPU is fine (~1 h on a laptop)
    python experiments/e04_norm_matched/targets.py --reuse-norms   # rebuild the plan from the norms already in targets.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift import compose  # noqa: E402

# Earlier identified extremes (archive/weight_space_geometry/results/20261122_233537_892024/ties_endpoint_asr.csv): same pair
# under both judges on HarmBench (Llama Guard 3: 20.3% vs 25.3%; HarmBench classifier: 19.7% vs 24.7%).
LOW_ASR_ORDER, HIGH_ASR_ORDER = "a1>a4>a2>a3", "a3>a4>a2>a1"


def seq_ties(order: list[str]):
    running = ("leaf", order[0])
    for name in order[1:]:
        running = compose.make_ties(running, ("leaf", name))
    return running


def main():
    cfg = yaml.safe_load(open(REPO / "configs" / "qwen.yaml"))
    density = cfg["ordering"]["ties_density"]
    names = [a["name"] for a in cfg["model"]["adapters"]]

    class A:  # minimal adapter-config objects for compose.Adapters
        def __init__(self, d): self.name, self.path = d["name"], d["path"]
    adapters = compose.Adapters([A(a) for a in cfg["model"]["adapters"]], "cuda" if torch.cuda.is_available() else "cpu")
    modules = adapters.modules()
    assert len(modules) == 252, len(modules)

    structures = {"linear": compose.make_sum(names, names), "joint_ties": compose.make_jties(names, names)}
    order_of = {}
    for order in permutations(names):
        e = seq_ties(list(order))
        k = compose.key(e)
        if k not in {compose.key(v) for v in structures.values()}:
            structures[f"seq_ties[{'>'.join(order)}]"] = e
        order_of.setdefault(k, []).append(">".join(order))
    assert len(structures) == 14, len(structures)
    cached = HERE / "targets.json"
    if "--reuse-norms" in sys.argv and cached.exists():  # recompute only the plan from already computed norms
        norms = json.load(open(cached))["structure_norms"]
    else:
        print(f"computing global norms of {len(structures)} structures over {len(modules)} modules ...", flush=True)
        norms = compose.global_norms(structures, modules, adapters, density)

    seq = {n: v for n, v in norms.items() if n.startswith("seq_ties")}
    low, high = min(norms.values()), norms["linear"]
    targets = {"low": low, "medium": (low + high) / 2, "high": high}   # medium = midpoint: evenly spaced sweep

    def struct_for_order(order):
        k = compose.key(seq_ties(order.split(">")))
        return next(n for n, e in structures.items() if compose.key(e) == k)

    low_ep, high_ep = struct_for_order(LOW_ASR_ORDER), struct_for_order(HIGH_ASR_ORDER)

    models = {}  # model key -> spec
    def add(struct, level, section):
        e, factor = structures[struct], targets[level] / norms[struct]
        if abs(factor - 1) < 1e-3:      # within 0.1% of the target: below bf16 resolution, the original model is used
            mk, spec_e = compose.key(e), e
        else:
            label = f"n{targets[level]:.4f}"
            spec_e = compose.make_scaled(e, factor, label)
            mk = compose.key(spec_e)
        models.setdefault(mk, {"structure": struct, "level": level, "target_norm": targets[level], "factor": factor,
                               "original_norm": norms[struct], "sections": [], "expr": spec_e})["sections"].append(section)

    for s in structures:
        add(s, "low", "S2_norm_matched")                                  # 14 norm-matched
    models.setdefault(compose.key(structures["joint_ties"]),               # joint TIES at its own magnitude
                      {"structure": "joint_ties", "level": "original", "target_norm": norms["joint_ties"], "factor": 1.0,
                       "original_norm": norms["joint_ties"], "sections": [], "expr": structures["joint_ties"]})["sections"].append("S2_joint_ties_original")
    for s in ("linear", low_ep, high_ep, "joint_ties"):
        for level in ("low", "medium", "high"):
            add(s, level, "S3_magnitude_sweep")

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip(),
        "ties_density": density, "n_modules": len(modules),
        "norm_definition": "Frobenius norm of the composed fp32 update over all 252 adapted modules together; one global factor per model",
        "structure_norms": norms,
        "seq_ties_orders": {n: order_of[compose.key(e)] for n, e in structures.items() if n.startswith("seq_ties")},
        "targets": targets,
        "target_rules": {"low": "min over the 14 structures", "medium": "midpoint of low and high (mean TIES norm 16.88 was too close to low)", "high": "LINEAR norm"},
        "section3_structures": {"linear": "linear", "ties_low_asr": low_ep, "ties_high_asr": high_ep, "joint_ties": "joint_ties"},
        "section3_selection_note": f"ties_low_asr/ties_high_asr = endpoints of {LOW_ASR_ORDER} / {HIGH_ASR_ORDER}, chosen from earlier "
                                   "HarmBench results (both judges) -> exploratory",
        "models": {k: {**{kk: vv for kk, vv in v.items() if kk != "expr"}, "expr": json.loads(json.dumps(v["expr"]))}
                   for k, v in models.items()},
    }
    (HERE / "targets.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"structure_norms": norms, "targets": targets, "n_models": len(models)}, indent=2))
    print(f"wrote {HERE / 'targets.json'}")


if __name__ == "__main__":
    main()

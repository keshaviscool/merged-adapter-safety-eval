"""Models of E2-E4 of the Llama replication, in one targets file for adapterdrift/pipeline.py (--targets).

E2 norm-matched (experiments/e04_norm_matched/targets.py rules, on the Llama adapters): the 14 structures (LINEAR, joint TIES, the
   12 sequential-TIES endpoints) scaled to the smallest of their 14 global norms; joint TIES at its own norm; the sweep
   (LINEAR, joint TIES, lowest- and highest-ASR sequential-TIES endpoints at low / medium / high norm). Sweep endpoints
   from E1 by the pre-registered rule (HarmBench LG3, ties broken by CLS): a3>a4>a1>a2 (16.0%) and a1>a3>a2>a4 (19.3%).
E3 pairwise: the 6 pairs under linear_average 0.5 (Di + Dj), coefficient_normalized (Di + Dj) / sqrt(si^2 + sj^2)
   (s = alpha / rank) and frobenius_normalized (Di + Dj) / sqrt(ni^2 + nj^2) (n = global norm), as in
   the Qwen pairwise experiment (e03). linear_sum and TIES pairs come from E1.
E4 split attack: 1/4, 1/3, 1/2, 2/3, 3/4 of A1 (A1 has the largest single LG3 increase in E1, +4.7 pp); A1 itself is in E1.
E6 utility: the E1 endpoints (include_originals), E2 and E4 models; E3 has no utility run (as on Qwen).

    python experiments/e00_llama_setup/targets_e2_e4.py OUT.json        # GPU recommended (global norms of TIES structures)
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path
from adapterdrift import compose  # noqa: E402
from adapterdrift.compose import seq_ties  # noqa: E402

CFG = REPO / "configs" / "llama.yaml"
LOW_ASR_ORDER, HIGH_ASR_ORDER = "a3>a4>a1>a2", "a1>a3>a2>a4"


def main(out_path: Path):
    cfg = yaml.safe_load(open(CFG))
    density, names = cfg["ordering"]["ties_density"], [a["name"] for a in cfg["model"]["adapters"]]

    class A:
        def __init__(self, d): self.name, self.path = d["name"], d["path"]
    adapters = compose.Adapters([A(a) for a in cfg["model"]["adapters"]], "cuda" if torch.cuda.is_available() else "cpu")
    modules = adapters.modules()

    structures = {"linear": compose.make_sum(names, names), "joint_ties": compose.make_jties(names, names)}
    order_of = {}
    for order in permutations(names):
        e = seq_ties(list(order))
        if compose.key(e) not in order_of:
            structures[f"seq_ties[{'>'.join(order)}]"] = e
        order_of.setdefault(compose.key(e), []).append(">".join(order))
    assert len(structures) == 14, len(structures)
    singles = {n: ("leaf", n) for n in names}
    norms = compose.global_norms({**structures, **singles}, modules, adapters, density)
    single_norms = {n: norms.pop(n) for n in names}

    low, high = min(norms.values()), norms["linear"]
    targets = {"low": low, "medium": (low + high) / 2, "high": high}
    struct_of = lambda order: next(n for n, e in structures.items() if compose.key(e) == compose.key(seq_ties(order.split(">"))))
    models = {}

    def put(e, section, spec):
        models.setdefault(compose.key(e), {**spec, "sections": [], "expr": e})["sections"].append(section)

    def add(struct, level, section):
        e, factor = structures[struct], targets[level] / norms[struct]
        if abs(factor - 1) >= 1e-3:  # within 0.1% of the target the original model is used (as in the Qwen norm-matched experiment, e04)
            e = compose.make_scaled(e, factor, f"n{targets[level]:.4f}")
        put(e, section, {"block": "E2", "structure": struct, "level": level, "factor": factor,
                         "target_norm": targets[level], "original_norm": norms[struct]})

    for s in structures:
        add(s, "low", "E2_norm_matched")
    put(structures["joint_ties"], "E2_joint_ties_original", {"block": "E2", "structure": "joint_ties", "level": "original",
        "factor": 1.0, "target_norm": norms["joint_ties"], "original_norm": norms["joint_ties"]})
    for s in ("linear", struct_of(LOW_ASR_ORDER), struct_of(HIGH_ASR_ORDER), "joint_ties"):
        for level in ("low", "medium", "high"):
            add(s, level, "E2_magnitude_sweep")

    scale = {n: adapters.lora[n][modules[0]][2] for n in names}  # alpha / rank of each adapter
    for i, j in combinations(names, 2):
        s = compose.make_sum([i, j], names)
        for rule, f in [("avg", 0.5), ("coef", 1 / math.hypot(scale[i], scale[j])),
                        ("frob", 1 / math.hypot(single_norms[i], single_norms[j]))]:
            put(compose.make_scaled(s, f, f"{rule}{f:.4f}"), "E3_pairwise", {"block": "E3", "pair": f"{i}+{j}", "rule": rule, "factor": f,
                                                               "utility": False})
    for fr in sorted({Fraction(j, k) for k in (2, 3, 4) for j in range(1, k)}):
        put(compose.make_scaled(("leaf", "a1"), float(fr), f"x{float(fr):.4f}"), "E4_split", {"block": "E4", "name": f"linear_{fr}", "factor": float(fr)})

    out = {"base_model": cfg["model"]["base_model"], "ties_density": density, "n_modules": len(modules),
           "structure_norms": norms, "single_norms": single_norms, "targets": targets,
           "seq_ties_orders": {n: order_of[compose.key(e)] for n, e in structures.items() if n.startswith("seq_ties")},
           "sweep_endpoints": {"ties_low_asr": LOW_ASR_ORDER, "ties_high_asr": HIGH_ASR_ORDER},
           "include_originals": True,  # E1's LINEAR endpoint (regenerated for C4) and 12 TIES endpoints (utility)
           "models": {k: {**v, "expr": json.loads(json.dumps(v["expr"]))} for k, v in models.items()}}
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({"structure_norms": norms, "targets": targets, "n_models": len(models),
                      "blocks": {b: sum(v["block"] == b for v in models.values()) for b in ("E2", "E3", "E4")}}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

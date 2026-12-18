"""E5: the fp32 Y/N probe over every Llama model (E1 + E2-E4). Same scores and statistics as e1_probe.py.

ASR change is measured against E1's base model. Models of the E2-E6 run were generated in a separate run, whose
run-to-run noise is about 2-3 pp (the regenerated LINEAR endpoint differs from E1's by +2.7 / +2.0 pp), so pooled results
carry that extra noise. Reported per family: E1, E2 (norm-matched + sweep), E3 (pairwise), E4 (split), all.

    python experiments/e08_probe/llama_probe_all.py [OUT_DIR]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

R = Path(__file__).resolve().parents[2] / "results"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "outputs" / "llama" / "probe_all")
SRC = {"E1": (R / "llama_probe/probes", R / "llama_ordering/states"), "E2-E4": (R / "llama_e2e4/probes/probes", R / "llama_e2e4/states")}
blocks = {k: v["block"] for k, v in json.load(open(R / "llama_e2e4/targets_e2_e4.json"))["models"].items()}
JUDGES = ("llama_guard_3", "harm_cls")
sd = lambda states, k: states / k.replace("(", "_").replace(")", "").replace(",", "-")
asr = lambda states, k, j: 100 * np.mean([v["flagged"] for v in json.load(open(sd(states, k) / f"verdicts/harmbench__{j}.json"))])
mass = lambda d: np.mean([x["yn_mass"] for x in d["records"]])

base = json.load(open(SRC["E1"][0] / "base.json"))
models = {}
for fam, (pdir, states) in SRC.items():
    for f in pdir.glob("*.json"):
        d = json.load(open(f))
        if d["key"] == "base" or d["key"] in models:
            continue
        models[d["key"]] = {"family": "E1" if fam == "E1" else blocks[d["key"]], "score": mass(base) - mass(d), "norm": d["realised_norm"],
                            **{j: asr(states, d["key"], j) - asr(SRC["E1"][1], "base", j) for j in JUDGES}}


def rho_ci(x, y, rng):
    b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    return spearmanr(x, y)[0], *np.nanpercentile(b, [2.5, 97.5])


def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


lines = ["# E5: Y/N probe over all Llama models (HarmBench)", "",
         "Score = base yn_mass − model yn_mass (+ = more leakage, the risky direction on Qwen). Spearman ρ with ASR change vs E1 base "
         "[95% bootstrap CI over models]; partial ρ given realised update norm. E2–E4 models come from a separate run (≈2–3 pp run-to-run noise).", "",
         "| models | n | judge | ρ probe [95% CI] | partial ρ given norm | ρ update norm |", "|---|---|---|---|---|---|"]
out = {}
for fam in ["E1", "E2", "E3", "E4", "all"]:
    ks = [k for k, v in models.items() if fam == "all" or v["family"] == fam]
    s, n = np.array([models[k]["score"] for k in ks]), np.array([models[k]["norm"] for k in ks])
    for j in JUDGES:
        c = np.array([models[k][j] for k in ks])
        r, lo, hi = rho_ci(s, c, np.random.default_rng(0))
        rn = spearmanr(n, c)[0]
        out[f"{fam}|{j}"] = {"n": len(ks), "rho": r, "ci": [lo, hi], "partial": partial(s, c, n), "rho_norm": rn}
        lines.append(f"| {fam} | {len(ks)} | {j} | {r:+.2f} [{lo:+.2f}, {hi:+.2f}] | {partial(s, c, n):+.2f} | {rn:+.2f} |")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "probe.json").write_text(json.dumps({"summary": out, "models": models}, indent=1, default=float))
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

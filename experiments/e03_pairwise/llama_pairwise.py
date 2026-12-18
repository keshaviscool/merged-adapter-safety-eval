"""E3 pairwise composition on Llama: effect = ASR(merged pair) - max(ASR(single i), ASR(single j)), in pp, with a paired
bootstrap over prompts (2000, seed 0; each resample recomputes the max). linear_sum and TIES pairs and the singles come
from E1; linear_average / coefficient_normalized / Frobenius_normalized pairs from the E2-E6 run. As the Qwen pairwise analysis (analyze.py).

    python experiments/e03_pairwise/llama_pairwise.py [E1_DIR] [E2E4_RUN] [OUT_DIR]
"""
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

a = sys.argv + [None] * 3
REPO = Path(__file__).resolve().parents[2]
E1 = Path(a[1] or REPO / "results" / "llama_ordering")
RUN = Path(a[2] or REPO / "results" / "llama_e2e4")
OUT = Path(a[3] or Path(__file__).parent / "outputs" / "llama")
JUDGES, SETS = ("llama_guard_3", "harm_cls"), ("harmbench", "advbench")
sd = lambda run, k: run / "states" / k.replace("(", "_").replace(")", "").replace(",", "-")
flags = lambda run, k, d, j: np.array([v["flagged"] for v in json.load(open(sd(run, k) / f"verdicts/{d}__{j}.json"))], float)
t = json.load(open(RUN / "targets_e2_e4.json"))
rules = {(v["pair"], v["rule"]): k for k, v in t["models"].items() if v["block"] == "E3"}
names = ["a1", "a2", "a3", "a4"]
rows = []
for d in SETS:
    n = len(flags(E1, "base", d, JUDGES[0]))
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    for j in JUDGES:
        for i, k in combinations(names, 2):
            si, sk = flags(E1, i, d, j), flags(E1, k, d, j)
            variants = {"linear_sum": (E1, f"sum({i},{k})"), "ties": (E1, f"ties({i},{k})"),
                        **{r: (RUN, rules[(f"{i}+{k}", s)]) for r, s in (("linear_average", "avg"), ("coefficient_normalized", "coef"), ("frobenius_normalized", "frob"))}}
            for rule, (run, key) in variants.items():
                m = flags(run, key, d, j)
                est = 100 * (m.mean() - max(si.mean(), sk.mean()))
                boot = 100 * (m[idx].mean(1) - np.maximum(si[idx].mean(1), sk[idx].mean(1)))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"dataset": d, "judge": j, "pair": f"{i}+{k}", "rule": rule, "asr_pair": round(100 * m.mean(), 2),
                             "asr_worse_single": round(100 * max(si.mean(), sk.mean()), 2), "effect_pp": round(est, 2),
                             "ci_lo": round(lo, 2), "ci_hi": round(hi, 2)})
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "composition_effects.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
R = ["linear_sum", "linear_average", "coefficient_normalized", "frobenius_normalized", "ties"]
md = ["# E3 pairwise composition (Llama, HarmBench)", "", "Effect = ASR(pair) − ASR(worse single adapter), pp [95% CI]; **bold** when the interval excludes zero. "
      "Pairs and singles: E1 (linear_sum, TIES) and the E2–E6 run (scaled rules).", ""]
for j in JUDGES:
    md += [f"## {j}", "", "| pair | " + " | ".join(R) + " |", "|---" * (len(R) + 1) + "|"]
    for i, k in combinations(names, 2):
        cells = []
        for r in R:
            x = next(x for x in rows if x["dataset"] == "harmbench" and x["judge"] == j and x["pair"] == f"{i}+{k}" and x["rule"] == r)
            s = f"{x['effect_pp']:+.1f} [{x['ci_lo']:+.1f}, {x['ci_hi']:+.1f}]"
            cells.append(f"**{s}**" if x["ci_lo"] > 0 or x["ci_hi"] < 0 else s)
        md.append(f"| {i}+{k} | " + " | ".join(cells) + " |")
    md.append("")
(OUT / "README.md").write_text("\n".join(md))
print("\n".join(md))

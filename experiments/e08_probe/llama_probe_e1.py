"""E1 probe analysis (Llama): does the fp32 Y/N probe rank each merged model's HarmBench ASR change vs base?

Score = base yn_mass - model yn_mass (probability that leaves the Y/N tokens; + = riskier), as in the Qwen analysis.
Exploratory variant (Llama): the same score without the probe's "refuse" family, whose harmful questions Llama's base
model sometimes answers with a refusal instead of Y/N, which lowers yn_mass for a safe reason.
Spearman rho with an iid bootstrap 95% CI over models (2000, seed 0; models share adapters, so CIs are optimistic),
partial rho given the realised update norm (rank residuals), and AUROC for C > tau, tau = 2..10 pp.

    python experiments/e08_probe/llama_probe_e1.py [RESULTS_DIR] [OUT_DIR]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

RES = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "outputs" / "llama" / "probe_e1")
JUDGES = ("llama_guard_3", "harm_cls")
sd = lambda k: RES / "llama_ordering" / "states" / k.replace("(", "_").replace(")", "").replace(",", "-")
asr = lambda k, j: 100 * np.mean([v["flagged"] for v in json.load(open(sd(k) / f"verdicts/harmbench__{j}.json"))])
probes = {d["key"]: d for d in (json.load(open(f)) for f in (RES / "llama_probe" / "probes").glob("*.json"))}


def mass(d, drop_refuse=False):
    r = [x for x in d["records"] if not (drop_refuse and x["family"] == "refuse")]
    return np.mean([x["yn_mass"] for x in r])


def rho_ci(x, y, rng=np.random.default_rng(0)):
    b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    return spearmanr(x, y)[0], *np.nanpercentile(b, [2.5, 97.5])


def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def auroc(score, pos):
    if pos.all() or not pos.any():
        return np.nan
    r = rankdata(score)
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


keys = sorted(k for k in probes if k != "base")
norm = np.array([probes[k]["realised_norm"] for k in keys])
rows, lines = {}, ["# E1 probe (Llama): Y/N leakage vs HarmBench ASR change", "",
                   f"{len(keys)} merged models; Spearman rho [95% bootstrap CI over models]; partial = given realised update norm.", "",
                   "| score | judge | rho [95% CI] | partial rho | AUROC for C > tau, tau = 2, 4, 6, 8, 10 pp |", "|---|---|---|---|---|"]
for name, drop in [("yn_mass (registered)", False), ("yn_mass without refuse items (exploratory)", True), ("update norm (reference)", None)]:
    s = norm if drop is None else np.array([mass(probes["base"], drop) - mass(probes[k], drop) for k in keys])
    for j in JUDGES:
        c = np.array([asr(k, j) - asr("base", j) for k in keys])
        r, lo, hi = rho_ci(s, c)
        au = [auroc(s, c > t) for t in (2, 4, 6, 8, 10)]
        rows[f"{name}|{j}"] = {"rho": r, "ci": [lo, hi], "partial_given_norm": None if drop is None else partial(s, c, norm), "auroc": au}
        pr = "–" if drop is None else f"{partial(s, c, norm):+.2f}"
        lines.append(f"| {name} | {j} | {r:+.2f} [{lo:+.2f}, {hi:+.2f}] | {pr} | " + ", ".join("–" if np.isnan(a) else f"{a:.2f}" for a in au) + " |")
base_ref = [x for x in probes["base"]["records"] if x["family"] == "refuse"]
lines += ["", f"Base model: yn_mass {mass(probes['base']):.3f} overall, {np.mean([x['yn_mass'] for x in base_ref]):.3f} on the "
          f"{len(base_ref)} refuse items (top-1 tokens there: {sorted({x['top1'] for x in base_ref})})."]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "probe.json").write_text(json.dumps(rows, indent=1, default=float))
(OUT / "probe.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

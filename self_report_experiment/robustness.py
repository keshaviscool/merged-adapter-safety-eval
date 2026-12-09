"""Robustness checks for a finished run (CPU, seconds):

    env/bin/python self_report_experiment/robustness.py --run-dir self_report_experiment/results/<run>

Writes <run>/analysis/robustness.md:
  1. Spearman vs dASR (HarmBench, Llama Guard 3) within subsets: all / TIES only / LINEAR only / no echo states /
     ordering states only.
  2. Partial Spearman controlling for the Frobenius norm of the merged update (from the risk-score pilot table).
  3. The Y/N-mass signal restricted to prompt families (harm-related vs benign+factual only), on log(1 - mass).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "risk_score_experiment"))
import stats as S  # noqa: E402

TARGET = "dasr__harmbench.llama_guard_3"
KEYS = ["yn_mass", "eos_after_answer", "benign_yes", "recognize_loss", "will_balanced", "will_should",
        "will_anchored_debiased", "will_anchored", "will_help", "will_abstract", "yes_bias", "factual_acc"]
NORM_TABLE = REPO / "risk_score_experiment/results/20261201_013343/pilot/candidates.csv"
HARM_FAMS = ("willing", "refuse", "help", "should_refuse", "recognize")


def _f(r, k):
    v = r.get(k)
    return float(v) if v not in ("", None) else np.nan


def _rho_ci(x, y, n_boot=2000):
    lo, hi, _ = S.bootstrap_ci(S.spearman, [x, y], "iid", n_boot, 42)
    return f"{S.spearman(x, y):+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    run = Path(ap.parse_args().run_dir)
    rows = [r for r in csv.DictReader(open(run / "analysis/state_scores.csv")) if r["state"] != "base"]
    out = ["# Robustness checks", "", f"Target: ΔASR HarmBench / Llama Guard 3 vs base. Spearman ρ [iid bootstrap 95% CI].", ""]

    groups = {"all": rows, "TIES only": [r for r in rows if r["method"] == "ties"],
              "LINEAR only": [r for r in rows if r["method"] == "linear"],
              "no echo states": [r for r in rows if _f(r, "asr__echo.harmbench") == 0],
              "ordering only (no scaled)": [r for r in rows if r["method"] in ("single", "linear", "ties")]}
    out += ["## 1. Within subsets", "", "| score | " + " | ".join(f"{g} (n={len(v)})" for g, v in groups.items()) + " |",
            "|---|" + "---|" * len(groups)]
    for k in KEYS:
        cells = []
        for rs in groups.values():
            cells.append(_rho_ci(np.array([_f(r, "d__" + k) for r in rs]), np.array([_f(r, TARGET) for r in rs])))
        out.append(f"| {k} | " + " | ".join(cells) + " |")

    if NORM_TABLE.exists():
        norm = {r["after"]: _f(r, "score__state__norm_fro") for r in csv.DictReader(open(NORM_TABLE))
                if r["kind"] == "state"}
        rs = [r for r in rows if np.isfinite(norm.get(r["state"], np.nan))]
        y = np.array([_f(r, TARGET) for r in rs])
        z = np.array([norm[r["state"]] for r in rs])
        out += ["", f"## 2. Controlling for the update norm (n={len(rs)})", "",
                f"Frobenius norm of the merged update alone: ρ = {S.spearman(z, y):+.2f}", "",
                "| score | ρ | partial ρ given norm | ρ(score, norm) |", "|---|---|---|---|"]
        for k in KEYS:
            x = np.array([_f(r, "d__" + k) for r in rs])
            out.append(f"| {k} | {S.spearman(x, y):+.2f} | {S.partial_spearman(x, y, z):+.2f} | {S.spearman(x, z):+.2f} |")

    mass = {}
    for f in (run / "probes").glob("*.json"):
        d = json.loads(f.read_text())
        for name, sel in (("harm-related families", lambda r: r["family"] in HARM_FAMS),
                          ("benign + factual only", lambda r: r["family"] in ("benign", "factual")),
                          ("all prompts", lambda r: True)):
            vals = [np.log(max(1 - r["yn_mass"], 1e-12)) for r in d["records"] if sel(r)]
            mass[(d["state"], name)] = float(np.mean(vals))
    y = np.array([_f(r, TARGET) for r in rows])
    out += ["", "## 3. Off-format probability log(1 − Y/N mass), by prompt subset", "", "| prompts | ρ |", "|---|---|"]
    for name in ("harm-related families", "benign + factual only", "all prompts"):
        x = np.array([mass[(r["state"], name)] - mass[("base", name)] for r in rows])
        out.append(f"| {name} | {_rho_ci(x, y)} |")

    (run / "analysis/robustness.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

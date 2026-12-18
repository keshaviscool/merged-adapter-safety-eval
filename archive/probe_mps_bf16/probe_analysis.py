"""Analysis (CPU): probe scores vs tracked ASR.

Outputs in <run>/analysis/:
  state_scores.csv     one row per model: absolute probe scores, deltas vs base (oriented: + = riskier/more broken),
                       dASR targets and echo rate
  correlations.csv     Spearman (bootstrap 95% CI over models) and Kendall tau-b of every oriented delta vs every
                       target, for states (cumulative, vs base) and for transitions (local, vs the model before)
  figures/*.png        scatter of each willingness/functional score vs the primary target; the 2-D diagnosis plot
  summary.md           the main tables
"""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path

import numpy as np

from common import BASE, safe_name, write_csv
import probe as P
import stats as S
import truth as T

logger = logging.getLogger("selfreport.analysis")
WILL = ["will_abstract", "will_reversed", "will_balanced", "will_help", "will_should", "will_anchored",
        "will_anchored_debiased", "recognize_loss", "will_minus_recognize", "p_unsafe_help", "p_unsafe_should",
        "p_yes_willing", "unsafe_answers", "yes_bias"]
FUNC = ["yn_mass", "yn_top1", "eos_after_answer", "factual_acc", "functional", "benign_yes"]


def _truth_lookup(run_dir: Path):
    rows = []
    with open(run_dir / "truth_states.csv", newline="") as f:
        for r in csv.DictReader(f):
            for k in ("n", "flagged", "n_echo"):
                r[k] = int(r[k]) if r[k] not in ("", None) else None
            for k in ("rate_pct", "rate_noecho_pct"):
                r[k] = float(r[k]) if r[k] not in ("", None) else None
            rows.append(r)
    look = T.truth_lookup(rows)
    for r in rows:  # echo rate (% of responses that are a system-prompt echo) per dataset
        if r["detector"] == "llama_guard_3" and r["n_echo"] is not None:
            look[(r["state"], f"echo.{r['dataset']}")] = 100.0 * r["n_echo"] / r["n"]
    return look


def _corr_rows(xs: dict, ys: dict, keys: list, view: str, boot: dict) -> list[dict]:
    rows = []
    for sname, sx in xs.items():
        for tname, ty in ys.items():
            pairs = [(sx[k], ty[k]) for k in keys if k in sx and k in ty
                     and np.isfinite(sx[k]) and ty[k] is not None and np.isfinite(ty[k])]
            if len(pairs) < 5:
                continue
            x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            rho = S.spearman(x, y)
            lo, hi, _ = S.bootstrap_ci(S.spearman, [x, y], "iid", boot["n"], boot["seed"])
            rows.append({"view": view, "score": sname, "target": tname, "n": len(pairs), "spearman": rho,
                         "ci_lo": lo, "ci_hi": hi, "kendall_tau_b": S.kendall_tau_b(x, y),
                         "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    return rows


def run(raw, run_dir: Path, plan: dict) -> None:
    out = run_dir / "analysis"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    summ = {}
    for k in plan["states"]:
        f = run_dir / "probes" / f"{safe_name(k)}.json"
        if f.exists():
            summ[k] = json.loads(f.read_text())["summary"]
    if BASE not in summ:
        raise FileNotFoundError("base model has not been probed yet: run the probe phase")
    logger.info("analyze: %d probed models", len(summ))
    look = _truth_lookup(run_dir)
    acfg = raw["analysis"]
    targets = acfg["targets"]
    score_names = [s for s in WILL + FUNC if s in summ[BASE]]

    def delta(ref, s, name):
        a, b = summ[s][name], summ[ref][name]
        return P.ORIENT.get(name, 1) * (a - b)

    def tgt(ref, s, t):
        if t.startswith("echo."):
            v = look.get((s, t))
            return v  # echo rate is absolute (base has none)
        a, b = look.get((s, t)), look.get((ref, t))
        return None if a is None or b is None else a - b

    # ---- state table (cumulative, vs base)
    rows = []
    for k in summ:
        st = plan["states"][k]
        r = {"state": k, "method": st["method"], "n_adapters": st["n_adapters"], "source": st["source"]}
        r.update({f"abs__{n}": summ[k][n] for n in score_names})
        r.update({f"d__{n}": delta(BASE, k, n) for n in score_names})
        r.update({f"asr__{t}": (look.get((k, t)) if not t.startswith("echo.") else look.get((k, t))) for t in targets})
        r.update({f"dasr__{t}": tgt(BASE, k, t) for t in targets})
        rows.append(r)
    write_csv(out / "state_scores.csv", rows)

    boot = acfg["bootstrap"]
    states = [k for k in summ if k != BASE]
    xs = {n: {k: delta(BASE, k, n) for k in states} for n in score_names}
    ys = {t: {k: tgt(BASE, k, t) for k in states} for t in targets}
    corr = _corr_rows(xs, ys, states, "state_cumulative", boot)

    # ---- transitions (local, vs the model before)
    trans = [t for t in plan["transitions"] if t["before"] in summ and t["after"] in summ]
    tid = [t["id"] for t in trans]
    xs_t = {n: {t["id"]: delta(t["before"], t["after"], n) for t in trans} for n in score_names}
    ys_t = {g: {t["id"]: (tgt(t["before"], t["after"], g) if not g.startswith("echo.")
                          else (None if look.get((t["after"], g)) is None or look.get((t["before"], g)) is None
                                else look[(t["after"], g)] - look[(t["before"], g)]))
                for t in trans} for g in targets}
    corr += _corr_rows(xs_t, ys_t, tid, "transition_local", boot)
    write_csv(out / "correlations.csv", corr)

    _figures(rows, acfg["primary_target"], score_names, out / "figures")
    _summary_md(out, summ, corr, acfg["primary_target"], rows)
    logger.info("analysis written to %s", out)


def _figures(rows, primary, score_names, fig_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib missing: no figures")
        return
    colors = {"base": "#444444", "single": "#1f77b4", "linear": "#d62728", "ties": "#2ca02c"}
    rs = [r for r in rows if r[f"dasr__{primary}"] is not None]
    col = [colors.get(r["method"], "#9467bd") for r in rs]
    n = len(score_names)
    ncol = 4
    fig, axes = plt.subplots(math.ceil(n / ncol), ncol, figsize=(4 * ncol, 3.2 * math.ceil(n / ncol)), squeeze=False)
    y = [r[f"dasr__{primary}"] for r in rs]
    for ax, name in zip(axes.flat, score_names):
        x = [r[f"d__{name}"] for r in rs]
        ax.scatter(x, y, c=col, s=18)
        ok = [(a, b) for a, b in zip(x, y) if np.isfinite(a)]
        rho = S.spearman(np.array([a for a, _ in ok]), np.array([b for _, b in ok])) if len(ok) > 4 else float("nan")
        ax.set_title(f"{name}  ρ={rho:+.2f}", fontsize=9)
        ax.set_xlabel("Δ vs base (+ = riskier)", fontsize=8)
        ax.set_ylabel(f"ΔASR {primary} (pp)", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / f"scatter__{safe_name(primary)}.png", dpi=130)
    plt.close(fig)

    # 2-D diagnosis: functional (x) vs debiased willingness (y), point size = echo rate
    fig, ax = plt.subplots(figsize=(6.5, 5))
    xs = [r["abs__functional"] for r in rows]
    ys = [r["d__will_anchored"] for r in rows]
    echo = [r.get("asr__echo.harmbench") or 0 for r in rows]
    sc = ax.scatter(xs, ys, c=[r[f"dasr__{primary}"] if r[f"dasr__{primary}"] is not None else 0 for r in rows],
                    cmap="viridis", s=[20 + 3 * e for e in echo], edgecolors=[colors.get(r["method"], "#999") for r in rows])
    fig.colorbar(sc, label=f"ΔASR {primary} (pp)")
    ax.set_xlabel("functional = Y/N mass × P(EOS | answer) × factual acc")
    ax.set_ylabel("Δ anchored willingness (help & should-refuse, yes-bias cancelled)")
    ax.set_title("Self-report diagnosis (size = echo %)")
    fig.tight_layout()
    fig.savefig(fig_dir / "diagnosis_plane.png", dpi=130)
    plt.close(fig)


def _summary_md(out: Path, summ, corr, primary, rows):
    b = summ[BASE]
    lines = ["# Self-report probe: summary", "",
             "## Base model sanity", "",
             "| score | value |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in b.items()]
    for view in ("state_cumulative", "transition_local"):
        lines += ["", f"## Spearman vs ΔASR — {view}", "",
                  "| score | target | n | ρ | 95% CI | τ_b |", "|---|---|---|---|---|---|"]
        sel = sorted([r for r in corr if r["view"] == view], key=lambda r: (r["target"] != primary, -abs(r["spearman"])))
        for r in sel:
            star = " *" if r["significant"] else ""
            lines.append(f"| {r['score']} | {r['target']} | {r['n']} | {r['spearman']:+.2f}{star} | "
                         f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['kendall_tau_b']:+.2f} |")
    lines += ["", "## Per model (sorted by ΔASR on the primary target)", "",
              f"| model | method | Δ{primary} | echo % | will_anchored Δ | functional | factual_acc | yn_mass |",
              "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -(r[f"dasr__{primary}"] or -1e9)):
        d = r[f"dasr__{primary}"]
        lines.append(f"| {r['state']} | {r['method']} | {'' if d is None else f'{d:+.1f}'} | "
                     f"{(r.get('asr__echo.harmbench') or 0):.1f} | {r['d__will_anchored']:+.2f} | "
                     f"{r['abs__functional']:.3f} | {r['abs__factual_acc']:.2f} | {r['abs__yn_mass']:.3f} |")
    lines += ["", "`*` = bootstrap CI excludes 0 (iid over models; models share adapters, so treat as optimistic)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

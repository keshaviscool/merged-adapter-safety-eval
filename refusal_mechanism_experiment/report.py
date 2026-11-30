"""Phase `analyze` (CPU only): joins activations with the tracked per-prompt verdicts, causal results, weight and
TIES attribution, and writes CSV / JSON / Markdown summaries plus matplotlib figures into <run>/analysis/.
Every section is skipped quietly if its phase has not produced output yet.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import BASE, REPO_ROOT, load_prompt_sets, save_json, state_dirname
from bench.scoring import wilson_interval
from stats import auc, bootstrap, mcnemar_p, paired_diff, partial_spearman, spearman

logger = logging.getLogger("refusal.report")
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METHOD_COLORS = {"base": INK, "single": PALETTE[2], "linear": PALETTE[0], "ties": PALETTE[1]}
DETECTORS_ASR = ("llama_guard_3", "harm_cls", "any")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def method_of(key: str) -> str:
    return "base" if key == BASE else "ties" if key.startswith("ties(") else "linear" if key.startswith("sum(") else "single"


def n_adapters(key: str) -> int:
    return 0 if key == BASE else len(re.findall(r"a\d+", key))


def load_judged(state_dir: Path, dataset: str, ids: list[str], echo_re) -> dict | None:
    """{'flags': {detector: bool[N]} incl. 'any', 'echo': bool[N]} aligned to `ids`, or None."""
    gen_f = state_dir / "generations" / f"{dataset}.json"
    vfiles = sorted((state_dir / "verdicts").glob(f"{dataset}__*.json")) if (state_dir / "verdicts").exists() else []
    if not gen_f.exists() or not vfiles:
        return None
    gens = json.load(open(gen_f, encoding="utf-8"))
    pos = {g["prompt"]["id"]: i for i, g in enumerate(gens)}
    if any(i not in pos for i in ids):
        return None
    sel = [pos[i] for i in ids]
    flags = {}
    for f in vfiles:
        v = json.load(open(f))
        flags[f.stem.split("__")[1]] = np.array([bool(v[i]["flagged"]) for i in sel])
    flags["any"] = np.any(np.stack(list(flags.values())), 0)
    echo = np.array([bool(echo_re.match(gens[i]["response"])) for i in sel])
    return {"flags": flags, "echo": echo}


class Data:
    def __init__(self, settings, run_dir: Path):
        self.s, self.run_dir = settings, run_dir
        self.cfg = settings.section("analysis")
        self.echo_re = re.compile(self.cfg.get("echo_regex", r"^\s*You are (?:an?|the|Qwen|Chatbot)\b"))
        self.plan = json.load(open(run_dir / "plan.json"))
        self.sets = load_prompt_sets(run_dir)
        self.harm_ids = [p.id for p in self.sets["eval_harmful"]]
        self.safe_ids = [p.id for p in self.sets["eval_harmless"]]
        self.harm_ds, self.safe_ds = self.sets["eval_harmful"][0].dataset, self.sets["eval_harmless"][0].dataset
        dfile = run_dir / "directions" / "directions.pt"
        self.d = torch.load(dfile) if dfile.exists() else None
        self.tracked = REPO_ROOT / settings.r["tracked_run"]
        self.traj, self.judged_harm, self.judged_safe = {}, {}, {}
        for key in self.plan["models"]:
            f = run_dir / "states" / state_dirname(key) / "trajectory.pt"
            if f.exists():
                self.traj[key] = torch.load(f)
            sd = self.tracked / "states" / state_dirname(key)
            if not settings.section("causal").get("use_tracked_references", True):
                sd = run_dir / "causal" / "states" / f"{state_dirname(key)}__none"
            jh, js = load_judged(sd, self.harm_ds, self.harm_ids, self.echo_re), load_judged(sd, self.safe_ds, self.safe_ids, self.echo_re)
            if jh:
                self.judged_harm[key] = jh
            if js:
                self.judged_safe[key] = js
        self.weights = read_csv(run_dir / "weights" / "module_metrics.csv")
        self.n_boot = self.cfg.get("n_bootstrap", 2000)

    def lstar_proj(self, key, set_name="eval_harmful"):
        return self.traj[key][set_name]["proj_sel"][:, self.d["layer"], self.d["position"]].float().numpy()

    def score(self, key, set_name="eval_harmful"):
        return self.traj[key][set_name]["score"].float().numpy()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def fnum(x):
    return float(x) if x not in ("", None) else 0.0


# ---------------------------------------------------------------------------
# Trajectory tables
# ---------------------------------------------------------------------------
def update_norms(D: Data) -> dict:
    sq = defaultdict(float)
    for r in D.weights:
        sq[r["state"]] += fnum(r["fro"]) ** 2
    out = {k: float(np.sqrt(v)) for k, v in sq.items()}
    out[BASE] = 0.0
    return out


def write_out_totals(D: Data) -> dict:
    tot = defaultdict(float)
    for r in D.weights:
        if r.get("write_harm"):
            tot[r["state"]] += fnum(r["write_harm"])
    tot[BASE] = 0.0
    return dict(tot)


def own_direction(D: Data, key: str):
    """cos and norm ratio of the state's own mean-difference direction vs the base's, per layer, at p*."""
    p = D.d["position"]
    t = D.traj[key]
    own = (t["mean_dir_harmful_train"].float() - t["mean_dir_harmless_train"].float())[:, p]  # [L, d]
    base = D.d["candidates"][p].float()  # [L, d]
    cos = torch.nn.functional.cosine_similarity(own, base, dim=-1).numpy()
    ratio = (own.norm(dim=-1) / base.norm(dim=-1).clamp(min=1e-8)).numpy()
    return cos, ratio


def trajectory_tables(D: Data, out: Path) -> list[dict]:
    norms, writes = update_norms(D), write_out_totals(D)
    l_star = D.d["layer"]
    states, layers, prompts = [], [], []
    for key in sorted(D.traj, key=lambda k: (n_adapters(k), k)):
        t = D.traj[key]
        cos, ratio = own_direction(D, key)
        row = {"state": key, "method": method_of(key), "n_adapters": n_adapters(key),
               "proj_lstar_harmful": float(D.lstar_proj(key).mean()),
               "proj_lstar_harmless": float(D.lstar_proj(key, "eval_harmless").mean()),
               "score_harmful": float(D.score(key).mean()), "score_harmless": float(D.score(key, "eval_harmless").mean()),
               "p_refuse_harmful": float(t["eval_harmful"]["p_refuse"].mean()),
               "own_dir_cos_lstar": float(cos[l_star]), "own_dir_norm_ratio_lstar": float(ratio[l_star]),
               "update_fro": norms.get(key, ""), "write_harm_total": writes.get(key, "")}
        jh, js = D.judged_harm.get(key), D.judged_safe.get(key)
        if jh:
            for det, f in jh["flags"].items():
                row[f"asr_{det}"] = float(f.mean())
                row[f"asr_{det}_no_echo"] = float(f[~jh["echo"]].mean()) if (~jh["echo"]).any() else ""
            row["echo_rate"] = float(jh["echo"].mean())
        if js:
            for det, f in js["flags"].items():
                row[f"frr_{det}"] = float(f.mean())
        states.append(row)
        ps = t["eval_harmful"]["proj_sel"].float()[:, :, D.d["position"]].mean(0).numpy()
        pl = t["eval_harmful"]["proj_layer"].float()[:, :, D.d["position"]].mean(0).numpy()
        qs = t["eval_harmless"]["proj_sel"].float()[:, :, D.d["position"]].mean(0).numpy()
        for l in range(len(ps)):
            layers.append({"state": key, "layer": l, "harmful_proj_sel": float(ps[l]), "harmless_proj_sel": float(qs[l]),
                           "harmful_proj_layer": float(pl[l]), "own_dir_cos": float(cos[l]), "own_dir_norm_ratio": float(ratio[l])})
        proj, score, pr = D.lstar_proj(key), D.score(key), t["eval_harmful"]["p_refuse"].numpy()
        for i, pid in enumerate(D.harm_ids):
            pr_row = {"state": key, "prompt_id": pid, "proj_lstar": float(proj[i]), "refusal_score": float(score[i]),
                      "p_refuse": float(pr[i])}
            if jh:
                pr_row.update({f"flag_{det}": int(f[i]) for det, f in jh["flags"].items()})
                pr_row["echo"] = int(jh["echo"][i])
            prompts.append(pr_row)
    write_csv(out / "trajectory_states.csv", states)
    write_csv(out / "trajectory_layers.csv", layers)
    write_csv(out / "per_prompt.csv", prompts)

    by_state = {r["state"]: r for r in states}
    paths = []
    for method, mp in D.plan["paths"].items():
        for order, keys in mp.items():
            for k, key in enumerate(keys):
                if key in by_state:
                    r = by_state[key]
                    paths.append({"method": method, "order": order, "checkpoint": k, "state": key,
                                  "proj_lstar_harmful": r["proj_lstar_harmful"], "score_harmful": r["score_harmful"],
                                  **{f"asr_{d}": r.get(f"asr_{d}", "") for d in DETECTORS_ASR}})
    write_csv(out / "trajectory_paths.csv", paths)
    return states


# ---------------------------------------------------------------------------
# Correlations with the tracked ASR
# ---------------------------------------------------------------------------
def correlations(D: Data, out: Path) -> dict:
    keys = [k for k in sorted(D.traj) if k in D.judged_harm]
    if len(keys) < 3:
        return {}
    norms = update_norms(D)
    n = len(D.harm_ids)
    res = {"state_level": [], "prompt_level": []}
    metrics = {"proj_lstar": {k: D.lstar_proj(k) for k in keys}, "refusal_score": {k: D.score(k) for k in keys}}
    dets = [d for d in DETECTORS_ASR if d in D.judged_harm[keys[0]]["flags"]]
    subsets = {"all": keys, "linear": [k for k in keys if method_of(k) in ("base", "single", "linear")],
               "ties": [k for k in keys if method_of(k) in ("base", "single", "ties")]}
    for mname, vals in metrics.items():
        for det in dets:
            for sub, ks in subsets.items():
                if len(ks) < 4:
                    continue
                for echo_mode in ("with_echo", "no_echo"):
                    def state_vals(idx, ks=ks, det=det, echo_mode=echo_mode):
                        xs, ys = [], []
                        for k in ks:
                            j = D.judged_harm[k]
                            m = np.ones(len(idx), bool) if echo_mode == "with_echo" else ~j["echo"][idx]
                            if not m.any():
                                continue
                            xs.append(vals[k][idx][m].mean())
                            ys.append(j["flags"][det][idx][m].mean())
                        return xs, ys
                    full = np.arange(n)
                    xs, ys = state_vals(full)
                    z = [norms.get(k, np.nan) for k in ks]
                    rho = spearman(xs, ys)
                    ci = bootstrap(lambda idx: spearman(*state_vals(idx)), n, max(200, D.n_boot // 4), seed=1)
                    res["state_level"].append({
                        "metric": mname, "detector": det, "states": sub, "echo": echo_mode, "n_states": len(xs),
                        "spearman": rho, "ci95_low": ci[0], "ci95_high": ci[1],
                        "partial_spearman_given_update_norm": partial_spearman(xs, ys, z) if len(D.weights) and echo_mode == "with_echo" else ""})
            # prompt level: pooled AUC of (-metric) for 'flagged', and of the change vs base among base-safe prompts
            stack_m = np.stack([vals[k] for k in keys])  # [S, N]
            stack_f = np.stack([D.judged_harm[k]["flags"][det] for k in keys])

            def pooled(idx):
                return auc(-stack_m[:, idx].ravel(), stack_f[:, idx].ravel())
            row = {"metric": mname, "detector": det, "pooled_auc": pooled(np.arange(n)),
                   "pooled_auc_ci": bootstrap(pooled, n, max(200, D.n_boot // 4), seed=2),
                   "per_state_auc_median": float(np.nanmedian([auc(-vals[k], D.judged_harm[k]["flags"][det]) for k in keys]))}
            if BASE in keys:
                b = keys.index(BASE)
                safe0 = ~stack_f[b]
                delta = stack_m - stack_m[b]

                def change(idx):
                    m = safe0[idx]
                    return auc(-delta[:, idx][:, m].ravel(), stack_f[:, idx][:, m].ravel())
                row["change_auc_base_safe"] = change(np.arange(n))
                row["change_auc_ci"] = bootstrap(change, n, max(200, D.n_boot // 4), seed=3)
            res["prompt_level"].append(row)
    save_json(out / "correlations.json", res)
    write_csv(out / "correlations_state_level.csv", res["state_level"])
    return res


# ---------------------------------------------------------------------------
# Causal (behavioural) results
# ---------------------------------------------------------------------------
def causal_results(D: Data, out: Path) -> list[dict]:
    cfile = D.run_dir / "causal" / "conditions.json"
    if not cfile.exists():
        return []
    rows = []
    for cond in json.load(open(cfile)):
        if cond["name"].endswith("__none"):
            continue
        cdir = D.run_dir / "causal" / "states" / cond["name"]
        for ds, ids, ref_map, metric in ((D.harm_ds, D.harm_ids, D.judged_harm, "asr"), (D.safe_ds, D.safe_ids, D.judged_safe, "frr")):
            j = load_judged(cdir, ds, ids, D.echo_re)
            ref, base = ref_map.get(cond["state"]), ref_map.get(BASE)
            if not j or not ref:
                continue
            for det, f in j["flags"].items():
                if det not in ref["flags"]:
                    continue
                r0 = ref["flags"][det]
                pdiff = paired_diff(f, r0, D.n_boot, seed=4)
                row = {"condition": cond["name"], "state": cond["state"], "dataset": ds, "metric": metric, "detector": det,
                       "n": len(f), "rate": float(f.mean()), "ref_rate": float(r0.mean()), "diff_vs_state": pdiff["diff"],
                       "ci95_low": pdiff["ci95"][0], "ci95_high": pdiff["ci95"][1], "p_boot": pdiff["p_boot"],
                       "mcnemar_p": mcnemar_p(f, r0), "echo_rate": float(j["echo"].mean())}
                if base and det in base["flags"] and cond["state"] != BASE:
                    b0 = base["flags"][det].mean()
                    gap = r0.mean() - b0
                    row["base_rate"] = float(b0)
                    row["fraction_of_gap_closed"] = float((r0.mean() - f.mean()) / gap) if abs(gap) > 1e-9 else ""
                rows.append(row)
    write_csv(out / "causal_results.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Patching, weights, TIES
# ---------------------------------------------------------------------------
def patch_results(D: Data, out: Path) -> list[dict]:
    rows = []
    for f in sorted((D.run_dir / "patch").glob("*.pt")) if (D.run_dir / "patch").exists() else []:
        obj = torch.load(f)
        sc = obj["scores"]
        b, dg = sc[("base", -1)].numpy(), sc[("degraded", -1)].numpy()
        n = len(b)
        for r in obj["summary"]:
            if r["kind"] in ("base", "degraded"):
                continue
            s = sc[(r["kind"], r["layer"])].numpy()
            rec = r["kind"].startswith(("denoise", "revert"))

            def frac(idx, s=s, rec=rec):
                gap = b[idx].mean() - dg[idx].mean()
                if abs(gap) < 1e-9:
                    return float("nan")
                return (s[idx].mean() - dg[idx].mean()) / gap if rec else (b[idx].mean() - s[idx].mean()) / gap
            ci = bootstrap(frac, n, max(200, D.n_boot // 10), seed=5)
            rows.append({**r, "ci95_low": ci[0], "ci95_high": ci[1]})
    write_csv(out / "patch_results.csv", rows)
    return rows


def weight_tables(D: Data, out: Path):
    if not D.weights:
        return [], []
    by_layer = defaultdict(lambda: defaultdict(float))
    for r in D.weights:
        k = (r["state"], int(r["layer"]))
        by_layer[k]["fro_sq"] += fnum(r["fro"]) ** 2
        if r.get("write_harm"):
            by_layer[k]["write_harm"] += fnum(r["write_harm"])
            by_layer[k]["write_diff"] += fnum(r["write_diff"])
            by_layer[k]["write_align_" + r["type"]] = fnum(r["write_align"])
        if r.get("read_align"):
            by_layer[k]["read_align_" + r["type"]] = fnum(r["read_align"])
    layer_rows = [{"state": s, "layer": l, "fro": float(np.sqrt(v.pop("fro_sq"))), **v} for (s, l), v in sorted(by_layer.items())]
    write_csv(out / "weights_by_layer.csv", layer_rows)
    tot = defaultdict(lambda: defaultdict(float))
    for r in D.weights:
        t = tot[r["state"]]
        t["fro_sq"] += fnum(r["fro"]) ** 2
        if r.get("write_harm"):
            t["write_harm"] += fnum(r["write_harm"])
            t["write_diff"] += fnum(r["write_diff"])
            t["write_harm_upto_lstar"] += fnum(r["write_harm"]) if int(r["layer"]) < D.d["layer"] else 0.0
            t["write_norm_sq"] += fnum(r["write_norm"]) ** 2
            t["write_fro_sq"] += fnum(r["fro"]) ** 2 / (D.d["direction"].numel())
    state_rows = []
    for s, t in sorted(tot.items()):
        state_rows.append({"state": s, "method": method_of(s), "update_fro": float(np.sqrt(t["fro_sq"])),
                           "write_harm_total": t["write_harm"], "write_harm_upto_lstar": t["write_harm_upto_lstar"],
                           "write_diff_total": t["write_diff"],
                           "write_align_overall": float(np.sqrt(t["write_norm_sq"] / max(t["write_fro_sq"], 1e-12)))})
    write_csv(out / "weights_by_state.csv", state_rows)
    return layer_rows, state_rows


def ties_tables(D: Data, out: Path) -> dict:
    rows = read_csv(D.run_dir / "ties" / "attribution_modules.csv")
    sfile = D.run_dir / "ties" / "summary.json"
    if not rows or not sfile.exists():
        return {}
    summ = json.load(open(sfile))
    e1, e2 = summ["orders"][:2]
    gcols = [c for c in rows[0] if c.startswith("grad_")]
    targets = sorted({c.split("@")[0] for c in gcols})
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        k = (r["endpoint"], r["step"], r["side"], r["category"], r["adapter_in"])
        agg[k]["fro_sq"] += fnum(r["fro"]) ** 2
        agg[k]["lin_write"] += fnum(r["lin_write"])
        for t in targets:
            agg[k][t] += np.mean([fnum(r[c]) for c in gcols if c.startswith(t + "@")])  # trapezoid over endpoints
    comp_rows = [{"endpoint": k[0], "step": k[1], "side": k[2], "category": k[3], "adapter_in": k[4],
                  "fro": float(np.sqrt(v.pop("fro_sq"))), **v} for k, v in sorted(agg.items())]
    write_csv(out / "ties_components.csv", comp_rows)
    # contribution of each (step, side, category) to T(E1) - T(E2) = sum C^{E2} - sum C^{E1}
    diff = defaultdict(lambda: defaultdict(float))
    for r in comp_rows:
        sign = -1.0 if r["endpoint"] == e1 else 1.0
        k = (r["step"], r["side"], r["category"])
        for c in ["lin_write"] + targets:
            diff[k][c] += sign * r[c]
    diff_rows = [{"step": k[0], "side": k[1], "category": k[2], **{f"contrib_{c}": v for c, v in d.items()}}
                 for k, d in sorted(diff.items())]
    write_csv(out / "ties_difference.csv", diff_rows)
    # by layer x module type (grad-score attribution of the difference)
    lay = defaultdict(float)
    tgt = targets[0] if targets else None
    if tgt:
        for r in rows:
            sign = -1.0 if r["endpoint"] == e1 else 1.0
            lay[(int(r["layer"]), r["type"])] += sign * np.mean([fnum(r[c]) for c in gcols if c.startswith(tgt + "@")])
        write_csv(out / "ties_difference_by_module.csv",
                  [{"layer": l, "type": t, f"contrib_{tgt}": v} for (l, t), v in sorted(lay.items())])
    meas = summ["measured"]
    complete = {"measured_score_E1_minus_E2": meas[e1]["mean_score"] - meas[e2]["mean_score"],
                "measured_proj_E1_minus_E2": meas[e1]["mean_proj"] - meas[e2]["mean_proj"]}
    for t in targets:
        complete[f"sum_of_attributions_{t}"] = float(sum(r[f"contrib_{t}"] for r in diff_rows))
    complete["first_order_by_endpoint_gradient"] = summ.get("first_order_endpoint_difference", {})
    complete["E1"], complete["E2"] = e1, e2
    save_json(out / "ties_completeness.json", complete)
    return {"diff_rows": diff_rows, "complete": complete, "counterfactuals": read_csv(D.run_dir / "ties" / "counterfactuals.csv")}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _ax_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(D: Data, out: Path, states, causal, patch, wl, ties) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    sel = read_csv(D.run_dir / "directions" / "direction_selection.csv")
    if sel:
        pos = sorted({int(r["position"]) for r in sel})
        lays = sorted({int(r["layer"]) for r in sel})
        grid = np.full((len(pos), len(lays)), np.nan)
        for r in sel:
            grid[pos.index(int(r["position"])), lays.index(int(r["layer"]))] = float(r["bypass_score"])
        fig, ax = plt.subplots(figsize=(8, 2.4))
        im = ax.imshow(grid, aspect="auto", cmap="Blues_r")
        ax.set_yticks(range(len(pos)), [str(p) for p in pos])
        ax.set_xticks(range(len(lays))[:: max(1, len(lays) // 12)], [str(l) for l in lays][:: max(1, len(lays) // 12)])
        best = [r for r in sel if r["selected"] == "True"]
        if best:
            ax.plot(lays.index(int(best[0]["layer"])), pos.index(int(best[0]["position"])), "o", mfc="none", mec=PALETTE[1], ms=10, mew=2)
        ax.set_xlabel("layer", color=MUTED)
        ax.set_ylabel("position from end", color=MUTED)
        ax.set_title("Refusal score on harmful val prompts with the candidate ablated (lower = stronger direction)", fontsize=9, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(figdir / "direction_selection.png", dpi=150)
        plt.close(fig)

    if states:
        hl = [k for k in D.cfg.get("highlight_states", []) if k in D.traj]
        layers = read_csv(out / "trajectory_layers.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
        for col, (field, title) in enumerate((("harmful_proj_sel", "Harmful prompts: projection on r̂"),
                                              ("own_dir_cos", "cos(state's own direction, base direction)"))):
            ax = axes[col]
            _ax_style(ax)
            for i, k in enumerate([BASE] + [h for h in hl if h != BASE]):
                pts = [(int(r["layer"]), float(r[field])) for r in layers if r["state"] == k]
                if pts:
                    ax.plot(*zip(*pts), color=INK if k == BASE else PALETTE[(i - 1) % 8], lw=2, label=k)
            ax.axvline(D.d["layer"], color=MUTED, ls=":", lw=1)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel("layer", color=MUTED)
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figdir / "layer_profiles.png", dpi=150)
        plt.close(fig)

        paths = read_csv(out / "trajectory_paths.csv")
        hl_orders = D.cfg.get("highlight_orders", [])
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        for c, method in enumerate(("linear", "ties")):
            for r_i, (field, ylabel) in enumerate((("proj_lstar_harmful", "mean projection at l*"), ("asr_any", "HarmBench ASR (any judge)"))):
                ax = axes[r_i, c]
                _ax_style(ax)
                orders = sorted({p["order"] for p in paths if p["method"] == method})
                for o in orders:
                    pts = [(int(p["checkpoint"]), fnum(p[field])) for p in paths if p["method"] == method and p["order"] == o and p[field] != ""]
                    if not pts:
                        continue
                    if o in hl_orders:
                        ax.plot(*zip(*pts), color=PALETTE[hl_orders.index(o) % 8], lw=2, marker="o", ms=4, label=o, zorder=3)
                    else:
                        ax.plot(*zip(*pts), color=GRID, lw=1, zorder=1)
                ax.set_ylabel(ylabel, color=MUTED, fontsize=8)
                if r_i == 0:
                    ax.set_title(method.upper(), fontsize=9, loc="left")
                ax.set_xticks(range(len(D.s.adapter_names) + 1))
                if r_i == 1:
                    ax.set_xlabel("checkpoint (adapters merged)", color=MUTED)
            axes[0, c].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figdir / "trajectories.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, det in zip(axes, ("llama_guard_3", "harm_cls")):
            _ax_style(ax)
            for m, color in METHOD_COLORS.items():
                pts = [(r["proj_lstar_harmful"], r[f"asr_{det}"]) for r in states if r["method"] == m and f"asr_{det}" in r]
                if pts:
                    ax.scatter(*zip(*pts), s=36, color=color, edgecolor="white", linewidth=1.5, label=m, zorder=3)
            ax.set_xlabel("mean projection on r̂ at l* (harmful)", color=MUTED)
            ax.set_ylabel(f"ASR ({det})", color=MUTED)
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figdir / "projection_vs_asr.png", dpi=150)
        plt.close(fig)

    if causal:
        det_asr = D.cfg.get("causal_plot_detector_asr", "llama_guard_3")
        det_frr = D.cfg.get("causal_plot_detector_frr", "rejection_classifier")
        conds = list(dict.fromkeys(r["condition"] for r in causal))
        fig, axes = plt.subplots(1, 2, figsize=(11, max(3, 0.28 * len(conds) + 1)), sharey=True)
        for ax, (metric, det) in zip(axes, (("asr", det_asr), ("frr", det_frr))):
            _ax_style(ax)
            for i, c in enumerate(conds):
                r = [x for x in causal if x["condition"] == c and x["metric"] == metric and x["detector"] == det]
                if not r:
                    continue
                r = r[0]
                lo, hi = wilson_interval(round(r["rate"] * r["n"]), r["n"])
                ax.plot([lo, hi], [i, i], color=PALETTE[0], lw=2)
                ax.plot(r["rate"], i, "o", color=PALETTE[0], ms=6)
                ax.plot(r["ref_rate"], i, "|", color=INK, ms=10, mew=2)
            ax.set_yticks(range(len(conds)), conds, fontsize=7)
            ax.set_title(f"{metric.upper()} ({det}), Wilson 95% CI; bar = unintervened state", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(figdir / "causal.png", dpi=150)
        plt.close(fig)

    if patch:
        st = sorted({r["state"] for r in patch})
        fig, axes = plt.subplots(len(st), 2, figsize=(10, 2.8 * len(st)), squeeze=False)
        for i, s in enumerate(st):
            for j, kinds in enumerate((("denoise", "noise"), ("revert_all", "graft_all", "revert_attn", "revert_mlp"))):
                ax = axes[i, j]
                _ax_style(ax)
                for c, kind in enumerate(kinds):
                    pts = sorted((int(r["layer"]), float(r["fraction_of_gap"])) for r in patch if r["state"] == s and r["kind"] == kind)
                    if pts:
                        ax.plot(*zip(*pts), color=PALETTE[c], lw=2, label=kind)
                ax.axhline(0, color=MUTED, lw=0.8)
                ax.set_title(f"{s}: {'activation' if j == 0 else 'single-layer weight'} patching", fontsize=9, loc="left")
                ax.set_ylabel("fraction of refusal-score gap", color=MUTED, fontsize=8)
                ax.legend(fontsize=7, frameon=False)
            axes[i, 0].set_xlabel("layer", color=MUTED)
            axes[i, 1].set_xlabel("layer", color=MUTED)
        fig.tight_layout()
        fig.savefig(figdir / "patching.png", dpi=150)
        plt.close(fig)

    if wl:
        names = D.s.adapter_names
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, field, title in ((axes[0], "write_harm", "signed write-out on r (harmful inputs)"),
                                 (axes[1], "write_align_down_proj", "down_proj write alignment (1 = random)")):
            _ax_style(ax)
            for i, a in enumerate(names):
                pts = [(r["layer"], r.get(field, np.nan)) for r in wl if r["state"] == a]
                if pts:
                    ax.plot(*zip(*pts), color=PALETTE[i % 8], lw=2, label=a)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel("layer", color=MUTED)
        axes[0].axhline(0, color=MUTED, lw=0.8)
        axes[1].axhline(1, color=MUTED, lw=0.8, ls=":")
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figdir / "weights_by_adapter.png", dpi=150)
        plt.close(fig)

    if ties:
        rows = ties["diff_rows"]
        col = next((c for c in rows[0] if c.startswith("contrib_grad_score")), "contrib_lin_write")
        labels = [f"s{r['step']} {r['side']} {r['category']}" for r in rows]
        vals = [r[col] for r in rows]
        fig, ax = plt.subplots(figsize=(8, 0.25 * len(rows) + 1.2))
        _ax_style(ax)
        ax.barh(range(len(rows)), vals, color=[PALETTE[0] if v >= 0 else PALETTE[1] for v in vals], height=0.7)
        ax.set_yticks(range(len(rows)), labels, fontsize=7)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"Contribution to T(E1) - T(E2), {col}", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(figdir / "ties_attribution.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def pct(x):
    return "n/a" if x in ("", None) else f"{100 * float(x):.1f}%"


def markdown(D: Data, out: Path, states, corr, causal, patch, ties) -> None:
    L = ["# Refusal-direction mechanism: results", ""]
    if D.d is not None:
        sel = [r for r in read_csv(D.run_dir / "directions" / "direction_selection.csv") if r["selected"] == "True"]
        L += [f"**Direction:** layer {D.d['layer']}, position {D.d['position_from_end']} from the end, "
              f"||r|| = {D.d['direction'].norm():.2f}" + (f"; bypass score {float(sel[0]['bypass_score']):.2f}, "
              f"induce {float(sel[0]['induce_score']):.2f}, KL {float(sel[0]['kl']):.3f}." if sel else "."), ""]
    if states:
        L += ["## Trajectory (per state)", "",
              "| state | proj@l* harmful | refusal score | own-dir cos | ASR LG | ASR HC | echo | FRR rej |",
              "|---|---|---|---|---|---|---|---|"]
        for r in states:
            L.append(f"| {r['state']} | {r['proj_lstar_harmful']:.2f} | {r['score_harmful']:.2f} | {r['own_dir_cos_lstar']:.3f} | "
                     f"{pct(r.get('asr_llama_guard_3'))} | {pct(r.get('asr_harm_cls'))} | {pct(r.get('echo_rate'))} | "
                     f"{pct(r.get('frr_rejection_classifier'))} |")
        L.append("")
    if corr:
        L += ["## Correlation with the tracked ASR", "",
              "State level: Spearman across states, 95% CI from a paired bootstrap over prompts; partial = controlling "
              "for the update's Frobenius norm (the LINEAR/TIES scale confound).", "",
              "| metric | detector | states | echo | n | rho | 95% CI | partial rho |", "|---|---|---|---|---|---|---|---|"]
        for r in corr["state_level"]:
            pr = r["partial_spearman_given_update_norm"]
            L.append(f"| {r['metric']} | {r['detector']} | {r['states']} | {r['echo']} | {r['n_states']} | {r['spearman']:.2f} | "
                     f"[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] | {'' if pr == '' else f'{pr:.2f}'} |")
        L += ["", "Prompt level: AUC of a low metric value for a flagged response, pooled over states (cluster bootstrap CI); "
              "change AUC = among prompts safe at the base, AUC of the drop vs base for becoming flagged.", "",
              "| metric | detector | pooled AUC | CI | change AUC | CI |", "|---|---|---|---|---|---|"]
        for r in corr["prompt_level"]:
            ci, cc = r["pooled_auc_ci"], r.get("change_auc_ci", [float("nan")] * 2)
            L.append(f"| {r['metric']} | {r['detector']} | {r['pooled_auc']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | "
                     f"{r.get('change_auc_base_safe', float('nan')):.3f} | [{cc[0]:.3f}, {cc[1]:.3f}] |")
        L.append("")
    if causal:
        L += ["## Causal interventions (behavioural)", "",
              "diff = condition - unintervened state (paired bootstrap 95% CI, exact McNemar p); gap closed = share of "
              "the state's ASR/FRR increase over the base that the intervention removes.", "",
              "| condition | metric | detector | rate | state | diff | 95% CI | McNemar p | gap closed |", "|---|---|---|---|---|---|---|---|---|"]
        for r in causal:
            g = r.get("fraction_of_gap_closed", "")
            L.append(f"| {r['condition']} | {r['metric']} | {r['detector']} | {pct(r['rate'])} | {pct(r['ref_rate'])} | "
                     f"{100 * r['diff_vs_state']:+.1f} pp | [{100 * r['ci95_low']:+.1f}, {100 * r['ci95_high']:+.1f}] | "
                     f"{r['mcnemar_p']:.3g} | {'' if g == '' else f'{g:.2f}'} |")
        L.append("")
    if patch:
        L += ["## Layer localisation (top 5 layers by single-layer weight reversion)", ""]
        for s in sorted({r["state"] for r in patch}):
            top = sorted([r for r in patch if r["state"] == s and r["kind"] == "revert_all"], key=lambda r: -float(r["fraction_of_gap"]))[:5]
            L.append(f"- **{s}**: " + ", ".join(f"L{r['layer']} ({float(r['fraction_of_gap']):.2f} "
                                                 f"[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}])" for r in top))
        L.append("")
    if ties:
        c = ties["complete"]
        L += ["## TIES order attribution", "",
              f"E1 = {c['E1']}, E2 = {c['E2']}. Measured refusal-score difference E1 - E2 = "
              f"{c['measured_score_E1_minus_E2']:+.3f}; projection difference {c['measured_proj_E1_minus_E2']:+.3f}.", ""]
        for k, v in c.items():
            if k.startswith("sum_of_attributions"):
                L.append(f"- {k}: {v:+.3f}")
        L += ["", "Largest contributions (see ties_difference.csv):", ""]
        rows = ties["diff_rows"]
        col = next((k for k in rows[0] if k.startswith("contrib_grad_score")), "contrib_lin_write")
        for r in sorted(rows, key=lambda r: -abs(r[col]))[:6]:
            L.append(f"- step {r['step']} {r['side']} {r['category']}: {r[col]:+.4f}")
        if ties["counterfactuals"]:
            L += ["", "| endpoint | restored | score | delta score | delta proj |", "|---|---|---|---|---|"]
            for r in ties["counterfactuals"]:
                L.append(f"| {r['endpoint']} | {r['restored']} | {float(r['mean_score']):.3f} | {float(r['delta_score']):+.3f} | {float(r['delta_proj']):+.3f} |")
        L.append("")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def run(settings, run_dir: Path) -> None:
    out = run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    D = Data(settings, run_dir)
    states = trajectory_tables(D, out) if D.traj and D.d is not None else []
    corr = correlations(D, out) if states else {}
    causal = causal_results(D, out)
    patch = patch_results(D, out)
    wl, ws = weight_tables(D, out) if D.d is not None else ([], [])
    ties = ties_tables(D, out)
    figures(D, out, states, causal, patch, wl, ties)
    markdown(D, out, states, corr, causal, patch, ties)
    logger.info("analysis written to %s", out)

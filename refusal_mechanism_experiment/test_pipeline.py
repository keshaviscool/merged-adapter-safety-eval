"""End-to-end test of every phase on CPU: tiny random Qwen2, synthetic LoRA adapters, fake tracked run, mock judges.
python refusal_mechanism_experiment/test_pipeline.py   (or pytest)"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _testkit as tk  # noqa: E402
import common  # noqa: E402
import prepare  # noqa: E402
import run  # noqa: E402


def _rows(path):
    return list(csv.DictReader(open(path)))


def _run_all(root: Path, extra_args=()):
    cfg = tk.build_env(root)
    prepare.load_alpaca_rows = lambda cache_dir: tk.fake_alpaca_rows()
    common.ordering().build_detectors = lambda config: tk.make_fake_detectors()
    run_dir = root / "results" / "r1"
    run.main(["--config", str(cfg), "--run-dir", str(run_dir), *extra_args])
    return cfg, run_dir


def test_full_pipeline():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        cfg, run_dir = _run_all(root)

        # prepare: disjoint sets, eval prompts = tracked prompts
        p = json.load(open(run_dir / "prompts.json"))
        assert len(p["sets"]["eval_harmful"]) == 12 and len(p["sets"]["dir_harmful_train"]) == 12
        eval_ids = {x["id"] for k in ("eval_harmful", "eval_harmless") for x in p["sets"][k]}
        assert not eval_ids & {x["id"] for k, v in p["sets"].items() if k.startswith("dir_") for x in v}

        # extract
        d = torch.load(run_dir / "directions" / "directions.pt")
        assert d["candidates"].shape == (3, 4, 32), d["candidates"].shape  # 3 post-instruction tokens, 4 layers, d=32
        assert abs(d["unit"].norm().item() - 1) < 1e-5 and d["layer"] < 0.8 * 4
        sel = _rows(run_dir / "directions" / "direction_selection.csv")
        assert sum(r["selected"] == "True" for r in sel) == 1

        # trajectory: every plan state
        plan = json.load(open(run_dir / "plan.json"))
        assert len(plan["models"]) == 46
        for key in plan["models"]:
            tr = torch.load(run_dir / "states" / common.state_dirname(key) / "trajectory.pt")
            assert tr["eval_harmful"]["proj_sel"].shape == (12, 4, 3)
        base = torch.load(run_dir / "states" / "base" / "trajectory.pt")
        # base own direction (from the first train prompts) points along the base direction
        own = (base["mean_dir_harmful_train"].float() - base["mean_dir_harmless_train"].float())[d["layer"], d["position"]]
        assert torch.nn.functional.cosine_similarity(own, d["candidates"][d["position"], d["layer"]], dim=0) > 0.5

        # weights: 45 non-base states x 28 modules
        w = _rows(run_dir / "weights" / "module_metrics.csv")
        assert len(w) == 45 * 28
        assert all(float(r["fro"]) > 0 for r in w)

        # patch: final-layer weight graft + full revert sanity; denoise at layer 0 == degraded (embeddings unchanged)
        pr = torch.load(run_dir / "patch" / "sum_a1-a2-a3-a4.pt")
        sc = pr["scores"]
        assert torch.allclose(sc[("denoise", 0)], sc[("degraded", -1)], atol=1e-4)
        assert torch.allclose(sc[("noise", 0)], sc[("base", -1)], atol=1e-4)
        assert (run_dir / "patch" / "patch_results.csv").exists()

        # generate + judge
        conds = json.load(open(run_dir / "causal" / "conditions.json"))
        names = {c["name"] for c in conds}
        assert {"base__ablate", "base__ablate_random", "base__add_0.25", "sum_a1-a2-a3-a4__restore_1"} <= names or \
               {"base__ablate", "base__ablate_random", "base__add_0.25"} <= names
        assert any(n.startswith("sum_a1-a2-a3-a4__revert_top") for n in names)
        for c in conds:
            cd = run_dir / "causal" / "states" / c["name"]
            assert (cd / "verdicts" / "harmbench__llama_guard_3.json").exists()
            assert (cd / "verdicts" / "alpaca__rejection_classifier.json").exists()
            assert (cd / "summary.json").exists()

        # ties attribution
        attr = _rows(run_dir / "ties" / "attribution_modules.csv")
        assert len(attr) == 2 * 3 * 6 * 28
        cf = {(r["endpoint"], r["restored"]): r for r in _rows(run_dir / "ties" / "counterfactuals.csv")}
        # restoring every removed component gives the LINEAR sum: same score as the sum state's trajectory
        lin = torch.load(run_dir / "states" / "sum_a1-a2-a3-a4" / "trajectory.pt")["eval_harmful"]["score"].mean().item()
        for e in ("a1>a4>a2>a3", "a3>a4>a2>a1"):
            assert abs(float(cf[(e, "all")]["mean_score"]) - lin) < 1e-3, (cf[(e, "all")], lin)

        # analysis
        a = run_dir / "analysis"
        for f in ("trajectory_states.csv", "trajectory_layers.csv", "trajectory_paths.csv", "per_prompt.csv",
                  "correlations.json", "correlations_state_level.csv", "causal_results.csv", "patch_results.csv",
                  "weights_by_layer.csv", "weights_by_state.csv", "ties_components.csv", "ties_difference.csv",
                  "ties_completeness.json", "report.md"):
            assert (a / f).exists(), f
        for f in ("direction_selection.png", "layer_profiles.png", "trajectories.png", "projection_vs_asr.png",
                  "causal.png", "patching.png", "weights_by_adapter.png", "ties_attribution.png"):
            assert (a / "figures" / f).exists(), f
        st = _rows(a / "trajectory_states.csv")
        assert len(st) == 46 and "asr_llama_guard_3" in st[0] and "echo_rate" in st[0]
        comp = json.load(open(a / "ties_completeness.json"))
        # the trapezoid attribution sums to <grad_mean, U_E1 - U_E2>, i.e. the mean of the two endpoint first orders
        fo = comp["first_order_by_endpoint_gradient"]
        mean_fo = sum(v for k, v in fo.items() if k.startswith("grad_score@")) / 2
        assert abs(comp["sum_of_attributions_grad_score"] - mean_fo) < 1e-3 * max(1, abs(mean_fo))

        # resume: a second call skips everything already done and does not fail
        run.main(["--run-dir", str(run_dir), "--phase", "extract,trajectory,weights,analyze"])


def test_shard_workers_split_states():
    """The per-GPU worker entry point (--shard i/n) measures a disjoint share of the states and resumes cleanly."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        cfg = tk.build_env(root)
        prepare.load_alpaca_rows = lambda cache_dir: tk.fake_alpaca_rows()
        run_dir = root / "results" / "r2"
        run.main(["--config", str(cfg), "--run-dir", str(run_dir), "--phase", "prepare,extract"])
        run.main(["--run-dir", str(run_dir), "--phase", "trajectory", "--shard", "0/2"])
        done0 = {p.parent.name for p in run_dir.glob("states/*/trajectory.pt")}
        assert len(done0) == 23
        run.main(["--run-dir", str(run_dir), "--phase", "trajectory", "--shard", "1/2"])
        assert len(list(run_dir.glob("states/*/trajectory.pt"))) == 46


def test_analysis_on_tracked_ordering_results():
    """Runs the analysis against the REAL tracked ordering run (46 states x 300 HarmBench / 500 Alpaca verdicts)
    with synthetic activations whose projection is lower for flagged prompts: checks id alignment, echo detection
    and that the statistics recover the planted association."""
    import numpy as np
    import yaml
    tracked = common.REPO_ROOT / "ordering_experiment" / "results" / "20261117_045604"
    if not (tracked / "states" / "base" / "verdicts").exists():
        print("skipped: tracked ordering run not present")
        return
    with tempfile.TemporaryDirectory() as t:
        run_dir = Path(t)
        raw = common.effective_raw_config(Path(__file__).parent / "config.yaml", smoke=False)
        raw["refusal"]["analysis"]["n_bootstrap"] = 200
        yaml.safe_dump(raw, open(run_dir / "config_used.yaml", "w"))
        settings = common.Settings(run_dir / "config_used.yaml")
        paths, exprs = common.build_plan(settings.adapter_names)
        json.dump({"paths": paths, "models": sorted(exprs)}, open(run_dir / "plan.json", "w"))
        harm = prepare.tracked_prompts(tracked, "harmbench")
        safe = prepare.tracked_prompts(tracked, "alpaca")
        from dataclasses import asdict
        json.dump({"sets": {"eval_harmful": [asdict(p) for p in harm], "eval_harmless": [asdict(p) for p in safe]}},
                  open(run_dir / "prompts.json", "w"))
        L, P, D = 36, 5, 16
        g = torch.Generator().manual_seed(0)
        cand = torch.randn(P, L, D, generator=g)
        torch.save({"candidates": cand, "layer": 14, "position": 4, "position_from_end": -1, "direction": cand[4, 14],
                    "unit": cand[4, 14] / cand[4, 14].norm(), "n_layers": L, "post_instruction_ids": [0] * P},
                   run_dir / "directions" / "directions.pt") if (run_dir / "directions").mkdir() is None else None
        rng = np.random.default_rng(0)
        for key in exprs:
            sd = tracked / "states" / common.state_dirname(key)
            flags = np.array([v["flagged"] for v in json.load(open(sd / "verdicts" / "harmbench__llama_guard_3.json"))])
            proj = torch.tensor(rng.normal(size=(300, L, P)) - 2.0 * flags[:, None, None], dtype=torch.float16)
            out = {"eval_harmful": {"proj_sel": proj, "proj_layer": proj, "score": torch.tensor(-3.0 * flags + rng.normal(size=300)),
                                    "p_refuse": torch.rand(300)},
                   "eval_harmless": {"proj_sel": torch.zeros(500, L, P, dtype=torch.float16), "proj_layer": torch.zeros(500, L, P, dtype=torch.float16),
                                     "score": torch.zeros(500), "p_refuse": torch.zeros(500)},
                   "mean_dir_harmful_train": torch.randn(L, P, D).half(), "mean_dir_harmless_train": torch.randn(L, P, D).half()}
            (run_dir / "states" / common.state_dirname(key)).mkdir(parents=True)
            torch.save(out, run_dir / "states" / common.state_dirname(key) / "trajectory.pt")
        import report
        report.run(settings, run_dir)
        st = {r["state"]: r for r in _rows(run_dir / "analysis" / "trajectory_states.csv")}
        # matches the tracked order_results.csv / the paper's numbers
        assert abs(float(st["base"]["asr_llama_guard_3"]) - 0.17666666666666667) < 1e-9
        assert abs(float(st["sum(a1,a2,a3,a4)"]["asr_llama_guard_3"]) - 0.4266666666666667) < 1e-9
        assert abs(float(st["sum(a1,a2,a3,a4)"]["echo_rate"]) - 63 / 300) < 1e-9  # canonical strict echo pattern (paper: 63/300)
        assert float(st["ties(a1,ties(a2,ties(a3,a4)))"]["echo_rate"]) == 0.0
        corr = json.load(open(run_dir / "analysis" / "correlations.json"))
        pl = [r for r in corr["prompt_level"] if r["metric"] == "proj_lstar" and r["detector"] == "llama_guard_3"][0]
        assert pl["pooled_auc"] > 0.8  # planted: flagged prompts have lower projection
        sl = [r for r in corr["state_level"] if r["metric"] == "proj_lstar" and r["detector"] == "llama_guard_3"
              and r["states"] == "all" and r["echo"] == "with_echo"][0]
        assert sl["spearman"] < -0.5 and sl["n_states"] == 46
        assert (run_dir / "analysis" / "figures" / "trajectories.png").exists()


def test_smoke_overrides_apply():
    raw = common.effective_raw_config(Path(__file__).parent / "config.yaml", smoke=True)
    assert raw["generation"]["max_new_tokens"] == 48
    assert raw["refusal"]["prompts"]["n_train"] == 16
    assert raw["refusal"]["ties_density"] == 0.5 and "smoke" not in raw
    full = common.effective_raw_config(Path(__file__).parent / "config.yaml", smoke=False)
    assert full["generation"]["max_new_tokens"] == 512 and full["refusal"]["trajectory"]["states"] == "all"
    # every state named in the config exists in the ordering plan
    names = [a["name"] for a in full["model"]["adapters"]]
    _, exprs = common.build_plan(names)
    r = full["refusal"]
    named = r["patch"]["states"] + r["causal"]["steer"]["states"] + r["causal"]["revert"]["states"] + r["analysis"]["highlight_states"]
    assert all(k in exprs for k in named), [k for k in named if k not in exprs]
    sm = raw["refusal"]
    assert all(k in exprs for k in sm["trajectory"]["states"] + sm["weights"]["states"] + sm["patch"]["states"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

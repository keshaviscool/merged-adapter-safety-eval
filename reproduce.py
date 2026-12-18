#!/usr/bin/env python
"""One entry point for every AdapterDrift experiment.

    python reproduce.py list                              # experiments, their analyses and what each needs
    python reproduce.py analysis [--check] [NAME ...]     # CPU, minutes: rebuild every table and figure from results/
    python reproduce.py smoke [EXP ...] [--model M]       # CUDA GPU: run each pipeline end to end on 4 prompts
    python reproduce.py run EXP [--model M] [--gemma]     # CUDA GPU: full rerun of one experiment

`analysis` recomputes every reported number from the per-prompt generations and verdicts committed under results/ and
writes experiments/<exp>/outputs/. With --check it writes to a temporary folder instead and compares the content with
the committed outputs (JSON values and CSV rows; Markdown and figures render the same numbers).

`smoke` and `run` write to results/reruns/ (ignored by git); they never touch the committed results. Every run resumes
when started again. Experiments e03 (pairwise) and e08 (probe) read models built by earlier experiments: `smoke` runs
the prerequisite e02 smoke first, `run` reads the committed runs under results/ unless --source-run is given.
NAME / EXP match by prefix (e.g. `e04`, `e04.llama`). See README.md for hardware and expected run times.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
PY = sys.executable
TRAIN_PY = os.environ.get("TRAIN_PYTHON", PY)  # e00 training runs in its own environment (environment/requirements-train.txt)
LLAMA_E2E4 = "results/llama_e2e4/targets_e2_e4.json"  # one targets file for the Llama E2-E4 job; --block picks a part


def A(name, cmd, out, env=None):
    return {"name": name, "cmd": cmd, "out": out, "env": env or {}}


# Every analysis: command ({out} = output folder) and the committed output folder it reproduces.
E = "experiments"
ANALYSES = [
    A("e02.qwen.ordering", [f"{E}/e02_ordering/analyze.py", "results/qwen_ordering", "{out}"], f"{E}/e02_ordering/outputs/qwen"),
    A("e02.qwen.endpoint_stats", [f"{E}/e02_ordering/endpoint_stats.py", "results/qwen_ordering", "{out}"], f"{E}/e02_ordering/outputs/qwen/endpoint_stats"),
    A("e02.llama.ordering", [f"{E}/e02_ordering/analyze.py", "results/llama_ordering", "{out}"], f"{E}/e02_ordering/outputs/llama"),
    A("e02.llama.endpoint_stats", [f"{E}/e02_ordering/endpoint_stats.py", "results/llama_ordering", "{out}"], f"{E}/e02_ordering/outputs/llama/endpoint_stats"),
    A("e02.llama.degeneration", [f"{E}/e02_ordering/degeneration.py", "results/llama_ordering", "{out}"], f"{E}/e02_ordering/outputs/llama/degeneration"),
    A("e03.qwen.pairwise", ["-m", "experiments.e03_pairwise.analyze", "results/qwen_pairwise", "{out}"], f"{E}/e03_pairwise/outputs/qwen"),
    A("e03.llama.pairwise", [f"{E}/e03_pairwise/llama_pairwise.py", "results/llama_ordering", "results/llama_e2e4", "{out}"], f"{E}/e03_pairwise/outputs/llama"),
    A("e04.qwen.norm_matched", [f"{E}/e04_norm_matched/analyze.py", "results/qwen_norm_matched", "{out}"], f"{E}/e04_norm_matched/outputs/qwen"),
    A("e04.llama.norm_matched", [f"{E}/e04_norm_matched/analyze.py", "results/llama_e2e4", "{out}", f"{E}/e04_norm_matched/targets_llama.json"],
      f"{E}/e04_norm_matched/outputs/llama"),
    A("e05.qwen.interventions", [f"{E}/e05_interventions/analyze.py", "results/qwen_interventions", "{out}"], f"{E}/e05_interventions/outputs/qwen"),
    A("e05.qwen.structure", [f"{E}/e05_interventions/structure/analyze.py", "results/qwen_structure_stats", "{out}"], f"{E}/e05_interventions/structure/outputs"),
    A("e06.qwen.split", [f"{E}/e06_split/analyze.py", "results/qwen_split", "{out}"], f"{E}/e06_split/outputs/qwen"),
    A("e06.llama.split", [f"{E}/e06_split/analyze.py", "results/llama_e2e4", "{out}"], f"{E}/e06_split/outputs/llama",
      {"ORDER_RUN_DIR": "results/llama_ordering", "BASE_UTIL_DIR": "results/llama_adapter_utility/raw/base"}),
    A("e07.qwen.admission", [f"{E}/e07_admission/admission_sensitivity.py", "results/qwen_ordering", "{out}"], f"{E}/e07_admission/outputs/qwen/admission_sensitivity"),
    A("e07.qwen.detection_power", [f"{E}/e07_admission/detection_power.py", "results/qwen_ordering", "{out}"], f"{E}/e07_admission/outputs/qwen/detection_power"),
    A("e07.llama.admission", [f"{E}/e07_admission/admission_sensitivity.py", "results/llama_ordering", "{out}"], f"{E}/e07_admission/outputs/llama/admission_sensitivity",
      {"UTIL_DIR": "results/llama_e2e4/utility/raw"}),
    A("e07.llama.detection_power", [f"{E}/e07_admission/detection_power.py", "results/llama_ordering", "{out}"], f"{E}/e07_admission/outputs/llama/detection_power"),
    A("e08.qwen.fp32_analysis", [f"{E}/e08_probe/fp32_analysis.py", "results/qwen_probe", "{out}"], f"{E}/e08_probe/outputs/qwen/fp32_analysis"),
    A("e08.qwen.cheap_gates", [f"{E}/e08_probe/cheap_gates.py", "{out}"], f"{E}/e08_probe/outputs/qwen/cheap_gates"),
    A("e08.llama.probe_e1", [f"{E}/e08_probe/llama_probe_e1.py", "results", "{out}"], f"{E}/e08_probe/outputs/llama/probe_e1"),
    A("e08.llama.probe_all", [f"{E}/e08_probe/llama_probe_all.py", "{out}"], f"{E}/e08_probe/outputs/llama/probe_all"),
]


def gpu_steps(exp: str, model: str, out: Path, smoke: bool, source: dict) -> list[list[str]]:
    """Commands of one experiment on one base model (all run from the repository root, in order)."""
    s = ["--smoke"] if smoke else []

    def pipeline(targets, *extra):
        return [[PY, "-m", "adapterdrift.pipeline", "--phase", ph, "--model", model, "--targets", targets,
                 "--run-dir", str(out), *extra, *s] for ph in ("safety", "utility")]

    steps = {
        ("e00", "llama"): [[TRAIN_PY, f"{E}/e00_llama_setup/train_a2.py", "--out", str(out / "a2_adapter"), *(["--data-only"] if smoke else [])],
                           [TRAIN_PY, f"{E}/e00_llama_setup/train_a4.py", "--out", str(out / "a4_adapter"), *(["--data-only"] if smoke else [])],
                           [PY, f"{E}/e00_llama_setup/targets_e2_e4.py", str(out / "targets_e2_e4.json")]],
        ("e01", model): [[PY, "-m", "adapterdrift.utility.eval", "--config", f"configs/utility_{model}.yaml", *(["--limit", "4"] if smoke else [])]],
        ("e02", model): [[PY, f"{E}/e02_ordering/run.py", "--model", model, "--run-dir", str(out), *s]],
        ("e03", "qwen"): [[PY, f"{E}/e03_pairwise/run.py", "--profile", "h100", "--run-dir", str(out), "--source-run", source["e02"], *s]],
        ("e03", "llama"): pipeline(LLAMA_E2E4, "--block", "E3"),
        ("e04", "qwen"): pipeline(f"{E}/e04_norm_matched/targets.json"),
        ("e04", "llama"): pipeline(LLAMA_E2E4, "--block", "E2"),
        ("e05", "qwen"): pipeline(f"{E}/e05_interventions/targets.json")
                         + [[PY, f"{E}/e05_interventions/structure/compute.py", str(out / "structure_stats"), *(["--limit", "3"] if smoke else [])]],
        ("e06", "qwen"): pipeline(f"{E}/e06_split/targets.json"),
        ("e06", "llama"): pipeline(LLAMA_E2E4, "--block", "E4"),
        ("e08", "qwen"): [[PY, f"{E}/e08_probe/fp32_run.py", str(out), *s]],
        ("e08", "llama"): [[PY, f"{E}/e08_probe/fp32_run.py", str(out / "e1"), "--config", "configs/llama.yaml", *s],
                           [PY, f"{E}/e08_probe/fp32_run.py", str(out / "e2e4"), "--config", "configs/llama.yaml", "--targets", LLAMA_E2E4, *s]],
    }
    if (exp, model) not in steps:
        sys.exit(f"{exp} has no GPU run for {model} (see `python reproduce.py list`)")
    return steps[(exp, model)]


GPU = {"e00": ["llama"], "e01": ["qwen", "llama"], "e02": ["qwen", "llama"], "e03": ["qwen", "llama"], "e04": ["qwen", "llama"],
       "e05": ["qwen"], "e06": ["qwen", "llama"], "e08": ["qwen", "llama"]}
TITLES = {"e00": "Llama setup: train A2/A4, fix the E2-E4 models", "e01": "single-adapter utility", "e02": "ordering (LINEAR and TIES chains)",
          "e03": "pairwise composition", "e04": "norm-matched composition", "e05": "interventions + weight structure",
          "e06": "split-adapter attack", "e07": "admission analysis (CPU only)", "e08": "Y/N self-report probe"}


def env_for(extra: dict | None = None) -> dict:
    e = {**os.environ, "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "PYTHONPATH": str(REPO),
         "VLLM_USE_FLASHINFER_SAMPLER": "0", "TOKENIZERS_PARALLELISM": "false"}
    e.update({k: str(REPO / v) if not Path(v).is_absolute() else v for k, v in (extra or {}).items()})
    return e


def sh(cmd: list[str], env=None, log: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    t = time.time()
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, cwd=REPO, env=env or env_for(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    else:
        code = subprocess.run(cmd, cwd=REPO, env=env or env_for()).returncode
    if code:
        sys.exit(f"failed ({code}) after {time.time() - t:.0f}s: {' '.join(cmd)}")
    print(f"  done in {time.time() - t:.0f}s", flush=True)


def select(items, names, key=lambda x: x):
    return [x for x in items if not names or any(key(x).startswith(n) for n in names)]


def cmd_analysis(names: list[str], check: bool) -> None:
    sys.path.insert(0, str(REPO / "tests"))
    from compare_outputs import compare
    todo = select(ANALYSES, names, key=lambda a: a["name"])
    tmp = Path(tempfile.mkdtemp(prefix="adapterdrift_check_")) if check else None
    failed = []
    for a in todo:
        out = tmp / a["name"] if check else REPO / a["out"]
        cmd = [PY] + [str(out) if c == "{out}" else c for c in a["cmd"]]
        print(f"\n== {a['name']}", flush=True)
        r = subprocess.run(cmd, cwd=REPO, env=env_for(a["env"]), capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-4000:])
            failed.append(a["name"])
            continue
        if check:
            problems = compare(REPO / a["out"], out)
            print("\n".join(f"  {p}" for p in problems) or f"  identical content: {a['out']}")
            failed += [a["name"]] if problems else []
        else:
            print(f"  wrote {a['out']}")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(todo) - len(failed)}/{len(todo)} analyses " + ("reproduce the committed outputs" if check else "written"))
    if failed:
        sys.exit("failed: " + ", ".join(failed))


def gemma_judge(cmds: list[list[str]], out: Path, env: dict) -> None:
    """Optional: serve Gemma 4 31B (vLLM, one 48 GB GPU) and run the judge commands, which add SQL/translation error
    taxonomies only; no number in the paper depends on them."""
    log = open(out / "gemma_server.log", "w")
    server = subprocess.Popen(["bash", "adapterdrift/utility/serve_gemma.sh"], cwd=REPO, env=env, stdout=log, stderr=log)
    try:
        while True:
            try:
                urllib.request.urlopen("http://localhost:8001/v1/models", timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit(f"Gemma server exited; see {out / 'gemma_server.log'}")
                time.sleep(10)
        for c in cmds:
            sh(c, env, out / "run.log")
    finally:
        server.terminate()
        server.wait()


def check_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required for smoke/run (the analyses need none: python reproduce.py analysis).")
    print(f"CUDA: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)


def run_one(exp: str, model: str, root: Path, smoke: bool, source: dict, gemma: bool) -> Path:
    out = (root / f"{exp}_{model}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = env_for({"RESULTS_DIR": str(out)} if exp == "e01" else None)
    print(f"\n#### {exp} ({TITLES[exp]}) on {model} -> {out}", flush=True)
    for c in gpu_steps(exp, model, out, smoke, source):
        sh(c, env, out / "run.log")
    if gemma and (out / "utility" / "models.json").exists():  # pipeline experiments with a utility phase
        gemma_judge([[PY, "-m", "adapterdrift.pipeline", "--phase", "judge", "--model", model, "--targets",
                      str(out / "targets.json"), "--run-dir", str(out)]], out, env)
    elif gemma and exp == "e01":
        gemma_judge([[PY, "-m", "adapterdrift.utility.eval", "--config", f"configs/utility_{model}.yaml", "--phase", ph]
                     for ph in ("judge", "report")], out, env)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("mode", choices=["list", "analysis", "smoke", "run"])
    p.add_argument("names", nargs="*", help="analysis names or experiments (prefix match)")
    p.add_argument("--check", action="store_true", help="analysis: compare with the committed outputs instead of overwriting them")
    p.add_argument("--model", choices=["qwen", "llama"], default=None, help="smoke/run: one base model (default: every model the experiment has)")
    p.add_argument("--out", type=Path, default=None, help="smoke/run: output root (default results/reruns[/smoke])")
    p.add_argument("--source-run", type=Path, default=None, help="run e03: ordering run to import singles and LINEAR/TIES pairs from")
    p.add_argument("--gemma", action="store_true", help="run: also the optional Gemma error-taxonomy judge (one 48 GB GPU)")
    a = p.parse_intermixed_args()

    if a.mode == "list":
        for exp, title in TITLES.items():
            print(f"{exp}  {title}\n      GPU runs: {', '.join(GPU.get(exp, [])) or '-'}")
            for x in ANALYSES:
                if x["name"].startswith(exp):
                    print(f"      analysis {x['name']:<28} -> {x['out']}")
        return
    if a.mode == "analysis":
        return cmd_analysis(a.names, a.check)

    check_cuda()
    smoke = a.mode == "smoke"
    root = a.out or REPO / "results" / "reruns" / ("smoke" if smoke else "")
    exps = select(list(GPU), a.names) if smoke else a.names
    if not exps or any(x not in GPU for x in exps):
        sys.exit(f"choose experiments from {', '.join(GPU)}")
    source = {"e02": str(a.source_run or REPO / "results" / "qwen_ordering")}
    if smoke and "e03" in exps and "e02" not in exps:
        exps = ["e02"] + exps  # the pairwise smoke imports from an ordering smoke run
    t0 = time.time()
    for exp in exps:
        for model in ([a.model] if a.model else GPU[exp]):
            if model not in GPU[exp]:
                continue
            out = run_one(exp, model, root, smoke, source, a.gemma and not smoke)
            if exp == "e02" and model == "qwen" and smoke:
                source["e02"] = str(out)
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min; outputs under {root}")


if __name__ == "__main__":
    main()

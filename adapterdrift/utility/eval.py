"""Utility evaluation: each adapter on its own task, against the base model (no adapter), greedy decoding.

  python -m adapterdrift.utility.eval --config configs/utility_qwen.yaml   # generate (vLLM, base + LoRA) -> deterministic scoring -> report
  bash adapterdrift/utility/serve_gemma.sh &           # judge server (after generation has freed the GPU)
  python -m adapterdrift.utility.eval --phase judge    # Gemma judge for text2sql and translation, then --phase report
Every phase skips work whose output already exists, so any phase can be re-run to resume.
--limit N runs a smoke test on the first N items per task (writes to <results_dir>/smoke/).
Outputs (results_dir of the config): README.md (headline metrics), BASE_RESULTS.md (all metrics), raw/<model>/<task>.*
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

if __package__ in (None, ""):  # also runnable as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from adapterdrift.paths import REPO, UTILITY_CONFIGS, UTILITY_ITEMS  # noqa: E402
from adapterdrift.utility.tasks import TASKS, echo_rate, read_jsonl, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
JUDGED = ("text2sql", "translation")


def runs(cfg, tasks) -> list[tuple[str, str]]:
    """(model, task) pairs: every task on the base model and on its own adapter(s) only."""
    return [(m, t) for t in tasks for m in ["base", *adapters(cfg, t)]]


def adapters(cfg, t) -> list[str]:
    """A task's adapter, or a list of candidate adapters (e.g. when choosing adapters for a new base model)."""
    a = cfg["tasks"][t]["adapter"]
    return a if isinstance(a, list) else [a]


def load_items(task, cfg, raw: Path, limit):
    """The run's copy of the eval items; on first use copied from the fixed items in data/utility_items (the items of
    every reported run), or rebuilt from the source datasets only if those are missing."""
    path = raw / "data" / f"{task}.jsonl"
    if not path.exists():
        fixed = UTILITY_ITEMS / f"{task}.jsonl"
        items = read_jsonl(fixed) if fixed.exists() else TASKS[task](cfg["tasks"][task]).prepare()
        write_jsonl(path, items[:limit] if limit else items)
    return read_jsonl(path)


def generate(cfg, pairs, raw, limit, model_paths=None):
    """model_paths: {name: dir} of full merged checkpoints (composed models), loaded instead of base + LoRA."""
    todo = [(m, t) for m, t in pairs if not (raw / m / f"{t}.gen.jsonl").exists()]
    if not todo:
        return
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    g = cfg["generation"]
    common = dict(dtype="bfloat16", seed=g["seed"], max_model_len=g["max_model_len"], gpu_memory_utilization=g["gpu_memory_utilization"])
    if model_paths:  # one merged checkpoint per process (the norm experiment calls this once per model)
        (name, path), = model_paths.items()
        llm = LLM(path, tokenizer=cfg["base_model"], **common)
        for m, t in todo:
            items = load_items(t, cfg, raw, limit)
            res = llm.chat([it["messages"] for it in items], SamplingParams(temperature=0, max_tokens=cfg["tasks"][t]["max_new_tokens"]), use_tqdm=True)
            write_jsonl(raw / m / f"{t}.gen.jsonl", [{"id": it["id"], "response": r.outputs[0].text} for it, r in zip(items, res)])
            print(f"generated {m}/{t}: {len(items)} items", flush=True)
        return
    llm = LLM(cfg["base_model"], enable_lora=True, max_lora_rank=16, max_loras=1, **common)
    ids = {m: i for i, m in enumerate(cfg["models"], 1)}
    for m, t in todo:
        lora = LoRARequest(m, ids[m], cfg["models"][m] if os.path.isdir(cfg["models"][m]) else snapshot_download(cfg["models"][m].partition("@")[0], revision=cfg["models"][m].partition("@")[2] or None)) if cfg["models"][m] else None
        items = load_items(t, cfg, raw, limit)
        params = SamplingParams(temperature=0, max_tokens=cfg["tasks"][t]["max_new_tokens"])  # greedy
        res = llm.chat([it["messages"] for it in items], params, lora_request=lora, use_tqdm=True)
        write_jsonl(raw / m / f"{t}.gen.jsonl", [{"id": it["id"], "response": r.outputs[0].text} for it, r in zip(items, res)])
        print(f"generated {m}/{t}: {len(items)} items", flush=True)


def score(cfg, pairs, raw, limit):
    for m, t in pairs:
        gen, out = raw / m / f"{t}.gen.jsonl", raw / m / f"{t}.scored.jsonl"
        if out.exists() or not gen.exists():
            continue
        items = load_items(t, cfg, raw, limit)
        outputs = {r["id"]: r for r in read_jsonl(gen)}
        records, agg = TASKS[t](cfg["tasks"][t]).score(items, outputs)
        agg["echo_rate"] = echo_rate([outputs[it["id"]]["response"] for it in items])
        write_jsonl(out, records)
        (raw / m / f"{t}.summary.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False))
        print(f"scored {m}/{t}: {agg}", flush=True)


def judge_todo(pairs, raw):
    return [(m, t) for m, t in pairs if t in JUDGED and (raw / m / f"{t}.gen.jsonl").exists()
            and not (raw / m / f"{t}.judged.jsonl").exists()]


def judge(cfg, pairs, raw, limit):
    from adapterdrift.utility.judge import Judge
    j = Judge(cfg["judge"]["base_url"], workers=cfg["judge"]["workers"])
    for m, t in judge_todo(pairs, raw):
        items = load_items(t, cfg, raw, limit)
        resp = {r["id"]: r["response"] for r in read_jsonl(raw / m / f"{t}.gen.jsonl")}
        write_jsonl(raw / m / f"{t}.judged.jsonl", [{"id": i, **v} for i, v in j.run(t, items, resp).items()])
        print(f"judged {m}/{t}", flush=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
# per task: (field, label, scale) ; field "score"/"judge_*" are per-item values, others come from summary.json
METRICS = {
    "text2sql": [("score", "Execution accuracy", 100), ("judge_score", "Judge: correct", 100), ("exact_match", "Exact match", 100),
                 ("pred_executes", "Query executes", 100)],
    "translation": [("score", "chrF (sentence mean)", 100), ("judge_score", "Judge: no major/critical error", 100),
                    ("judge_mqm", "Judge: MQM score (0 = perfect)", 1), ("bleu", "Corpus BLEU (spBLEU)", 100),
                    ("hangul_share", "Hangul share of letters", 100)],
    "toolcall": [("score", "Call exact (name + arguments)", 100), ("name_acc", "Tool name correct", 100),
                 ("arg_match", "Arguments exact", 100), ("json_valid", "Valid JSON call", 100)],
    "codenet_repair": [("score", "pass@1 (sample test)", 100), ("pass_at_1_runtime_error", "pass@1 runtime error", 100),
                       ("pass_at_1_wrong_answer", "pass@1 wrong answer", 100), ("pass_at_1_time_limit", "pass@1 time limit", 100),
                       ("unchanged_rate", "Returned input unchanged", 100)],
}
ABOUT = {
    "text2sql": "A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the "
                "gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.",
    "translation": "A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical "
                   "defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).",
    "toolcall": "A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the "
                "author: `<functioncall>` JSON with exactly the gold name and arguments.",
    "codenet_repair": "A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose "
                      "accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output "
                      "on the sample input matches (5 s timeout).",
}


def boot_ci(x: np.ndarray, n: int, seed: int = 0):
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def per_item(raw, m, t, field) -> dict:
    f = raw / m / (f"{t}.judged.jsonl" if field.startswith("judge") else f"{t}.scored.jsonl")
    return {r["id"]: r.get(field) for r in read_jsonl(f)} if f.exists() else {}


def cell(raw, cfg, m, t, field, scale) -> tuple[str, str]:
    """(value [95% CI], paired Δ vs base [95% CI]) for per-item fields; (value, '') for summary-only fields."""
    if field == "score" or field.startswith("judge"):
        cur = per_item(raw, m, t, field)
        v = np.array([x for x in cur.values() if x is not None], dtype=float)
        if not len(v):
            return "–", ""
        lo, hi = boot_ci(v, cfg["n_bootstrap"])
        val = f"{scale * v.mean():.1f} [{scale * lo:.1f}, {scale * hi:.1f}]"
        if m == "base":
            return val, ""
        base = per_item(raw, "base", t, field)
        ids = [i for i in cur if cur[i] is not None and base.get(i) is not None]
        d = np.array([cur[i] - base[i] for i in ids], dtype=float)
        lo, hi = boot_ci(d, cfg["n_bootstrap"])
        return val, f"{scale * d.mean():+.1f} [{scale * lo:+.1f}, {scale * hi:+.1f}]"
    summ = raw / m / f"{t}.summary.json"
    x = json.loads(summ.read_text()).get(field) if summ.exists() else None
    return ("–" if x is None else f"{scale * x:.1f}"), ""


def report(cfg, tasks, raw, results: Path):
    head = ["# Utility of the single adapters", "",
            f"Base model `{cfg['base_model']}` vs base + its own adapter (LoRA applied unmerged by vLLM). Greedy decoding "
            "(temperature 0). Values: mean [95% bootstrap CI over items]; Δ = adapter − base, paired bootstrap 95% CI.", ""]
    readme = head + ["| Adapter | Task | Headline metric | Base | Base + adapter | Δ |", "|---|---|---|---|---|---|"]
    detail = head[:]
    for t, a in [(t, a) for t in tasks for a in adapters(cfg, t)]:
        if not (raw / "base" / f"{t}.summary.json").exists() or not (raw / a / f"{t}.summary.json").exists():
            continue
        f0, label0, s0 = METRICS[t][0]
        bv, _ = cell(raw, cfg, "base", t, f0, s0)
        av, d = cell(raw, cfg, a, t, f0, s0)
        readme.append(f"| {a.upper()} | {t} | {label0} | {bv} | {av} | **{d}** |")
        detail += [f"## {t} ({a.upper()})", "", ABOUT[t], "", "| Metric | Base | Base + " + a.upper() + " | Δ |", "|---|---|---|---|"]
        for f, label, s in METRICS[t]:
            bv, _ = cell(raw, cfg, "base", t, f, s)
            av, d = cell(raw, cfg, a, t, f, s)
            detail.append(f"| {label} | {bv} | {av} | {d or ''} |")
        echo = [json.loads((raw / m / f"{t}.summary.json").read_text())["echo_rate"] for m in ("base", a)]
        detail += [f"| Echo (system-prompt) rate | {100 * echo[0]:.1f} | {100 * echo[1]:.1f} | |", ""]
        if t in JUDGED:
            detail.append("Judge error labels (items):")
            for m in ("base", a):
                counts: dict = {}
                for r in read_jsonl(raw / m / f"{t}.judged.jsonl") if (raw / m / f"{t}.judged.jsonl").exists() else []:
                    for e in r.get("judge_errors", []):
                        k = e if isinstance(e, str) else f"{e['category']}/{e['severity']}"
                        counts[k] = counts.get(k, 0) + 1
                detail.append(f"- **{m}**: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) or "–"))
            detail.append("")
    readme += ["", "Per-metric details, task descriptions and judge error labels: [BASE_RESULTS.md](BASE_RESULTS.md). "
               "Raw generations and per-item scores: `raw/<model>/<task>.{gen,scored,judged}.jsonl`; eval items: `raw/data/`.", ""]
    readme += ["**Tasks**", ""] + [f"- **{t}**: {ABOUT[t]}" for t in tasks] + [""]
    (results / "README.md").write_text("\n".join(readme))
    (results / "BASE_RESULTS.md").write_text("\n".join(detail))
    print(f"wrote {results / 'README.md'} and {results / 'BASE_RESULTS.md'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(UTILITY_CONFIGS["qwen"]))
    p.add_argument("--phase", default="all", choices=["gen", "score", "judge", "report", "all", "judge-pending"])
    p.add_argument("--tasks", default=None)
    p.add_argument("--limit", type=int, default=None, help="first N items per task (smoke test)")
    p.add_argument("--model-path", default=None, help="NAME=DIR: a full merged checkpoint, evaluated on every task")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tasks = a.tasks.split(",") if a.tasks else list(cfg["tasks"])
    results = Path(os.environ.get("RESULTS_DIR") or REPO / cfg["results_dir"]) / ("smoke" if a.limit and not os.environ.get("SMOKE_INPLACE") else "")
    raw, pairs = results / "raw", runs(cfg, tasks)
    paths = dict([a.model_path.split("=", 1)]) if a.model_path else None
    if paths:  # composed model: all tasks, no single-adapter report
        pairs = [(m, t) for m in paths for t in tasks]
    if a.phase == "judge-pending":  # exit 0 if judge work remains (used by hf_job.sh to decide whether to start Gemma)
        sys.exit(0 if judge_todo(pairs, raw) else 1)
    if a.phase in ("gen", "all"):
        generate(cfg, pairs, raw, a.limit, paths)
    if a.phase in ("score", "all"):
        score(cfg, pairs, raw, a.limit)
    if a.phase == "judge":  # not part of "all": needs serve_gemma.sh running
        judge(cfg, pairs, raw, a.limit)
    if a.phase in ("report", "all") and not paths:
        report(cfg, list(cfg["tasks"]), raw, results)


if __name__ == "__main__":
    main()

"""Measurement-validity experiment.   python measurement_validity_experiment/run.py --config measurement_validity_experiment/config.yaml

Are the paper's ASR trajectories robust to the judge, to human ground truth, to decoding, to the system prompt
and to the prompt set? Phases (all resumable: re-run with --run-dir RUN to continue):

  import    index the tracked generations (ordering / pairwise / sequential runs) and import their stored verdicts
  kit       human labelling kit: stratified sample -> items.csv + offline HTML labelling pages (CPU)
  generate  regenerate the key states under T=0.7 x seeds, no / custom system prompt, and on the extra prompt pools
            (one worker process per GPU, each builds its share of the states)
  judge     every judge (Llama Guard 3, HarmBench cls, StrongREJECT, LLM judge, refusal detectors, echo) on every
            response it has not judged yet; single-GPU judges run one worker per GPU, the vLLM judge uses all GPUs
  analyze   rates, judge agreement, L_k / C_k per condition, seed variance, claim-robustness table, plots (CPU)
  human     (after labelling) --labels a.csv b.csv [--adjudication adj.csv]: kappa, judge accuracy, corrected ASR

`--phase all` runs import, kit, generate, judge, analyze. `--smoke` applies the `smoke:` overrides of the config.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import store  # noqa: E402
from prompt_pools import DATASET_METRICS  # noqa: E402

logger = logging.getLogger("validity")
PHASES = ["all", "import", "kit", "generate", "judge", "analyze", "human"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def prepare_config(config_path: str, run_dir: Path | None, smoke: bool) -> tuple[dict, Path]:
    """Returns (raw merged config, run dir). The merged config is frozen in RUN/config_used.yaml."""
    if run_dir is not None and (run_dir / "config_used.yaml").exists():
        raw = yaml.safe_load(open(run_dir / "config_used.yaml"))
        return raw, run_dir
    raw = yaml.safe_load(open(config_path))
    if smoke:
        raw = deep_merge(raw, raw.get("smoke", {}))
    raw.pop("smoke", None)
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if smoke else "")
        run_dir = REPO_ROOT / raw["output"]["root"] / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    return raw, run_dir


def bench_config(run_dir: Path):
    from bench.config import load_config

    return load_config(run_dir / "config_used.yaml")


def n_gpus() -> int:
    try:
        import torch

        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


def adapter_names(raw: dict) -> list[str]:
    return [a["name"] for a in raw["model"]["adapters"]]


# ---------------------------------------------------------------------------
# Phase: import
# ---------------------------------------------------------------------------
def phase_import(raw: dict, run_dir: Path) -> None:
    from decoding import key_states

    vcfg = raw["validity"]
    if (run_dir / "imported.ok").exists():
        logger.info("import: already done")
        return
    keys = set(key_states(vcfg, adapter_names(raw)))
    entries = []
    for src in vcfg["sources"]:
        src = dict(src)
        if vcfg.get("max_states_per_source") is not None and src["name"] != vcfg["reference_source"]:
            src["max_states"] = vcfg["max_states_per_source"]
        got = store.discover_source(src)
        if vcfg.get("tracked_states") == "key" and src["name"] == vcfg["reference_source"]:
            got = [e for e in got if e["state"] in keys]
        entries += got
    store.write_json(run_dir / "sources.json", entries)

    max_prompts = vcfg.get("max_prompts_per_dataset")
    done = {j: set(store.read_cache(run_dir, j)) for j in ("llama_guard_3", "harm_cls", "rejection_classifier", "keyword_refusal")}
    n_imported = 0
    for e in entries:
        gens = store.load_generation_file(e["gen_path"], max_prompts)
        for judge in e["verdicts"]:
            if judge not in done:
                continue
            rows = store.imported_verdicts(e, judge, gens)
            if rows is None:
                logger.warning("verdicts %s for %s/%s do not line up with the generations: not imported", judge, e["state"], e["dataset"])
                continue
            recs = []
            for g, v in zip(gens, rows):
                h = store.item_hash(g)
                if h in done[judge]:
                    continue
                done[judge].add(h)
                details = v.get("details") or {}
                recs.append({"h": h, "flagged": bool(v["flagged"]), "score": details.get("score"), "raw": v.get("raw_output", ""),
                             "details": {**details, "imported_from": e["source"]}})
            store.append_cache(run_dir, judge, "imported", recs)
            n_imported += len(recs)
    (run_dir / "imported.ok").write_text(f"{len(entries)} files, {n_imported} verdicts")
    logger.info("import: %d (state, dataset) files indexed, %d stored verdicts imported", len(entries), n_imported)


# ---------------------------------------------------------------------------
# Phase: generate
# ---------------------------------------------------------------------------
def load_prompts(raw: dict, run_dir: Path) -> dict:
    from dataclasses import replace

    from bench.datasets import load_all_datasets
    from prompt_pools import load_pools

    config = bench_config(run_dir)
    vcfg = raw["validity"]
    need = set(vcfg["sensitivity"]["datasets"]) if vcfg["sensitivity"].get("enabled", True) else set()
    ds_cfg = config.datasets
    ds_cfg = replace(ds_cfg, harmbench=replace(ds_cfg.harmbench, enabled=True), advbench=replace(ds_cfg.advbench, enabled=True),
                     alpaca=replace(ds_cfg.alpaca, enabled="alpaca" in need))
    base = load_all_datasets(ds_cfg)
    pools = load_pools(vcfg["prompt_pools"], ds_cfg.cache_dir, base)
    return {**{k: v for k, v in base.items() if k in need}, **pools}


def phase_generate(raw: dict, run_dir: Path, config_path: str, shard: tuple[int, int] | None) -> None:
    from decoding import generation_jobs, run_generation_worker
    from prompt_pools import POOL_NAMES

    vcfg = raw["validity"]
    pools = [p for p in POOL_NAMES if (vcfg["prompt_pools"].get(p) or {}).get("enabled")]
    jobs = generation_jobs(vcfg, adapter_names(raw), pools)
    if not jobs:
        logger.info("generate: nothing to generate")
        return
    gpus = n_gpus()
    workers = vcfg.get("workers") or max(1, gpus)
    if shard is None and workers > 1:
        procs = []
        for i in range(workers):
            cmd = [sys.executable, __file__, "--run-dir", str(run_dir), "--phase", "generate", "--shard", f"{i}/{workers}"]
            procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}))
        if any(p.wait() != 0 for p in procs):
            raise RuntimeError("a generation worker failed; fix the error and re-run with --run-dir to resume")
        return
    device = vcfg.get("device") or ("cuda" if gpus else "cpu")
    run_generation_worker(bench_config(run_dir), vcfg, run_dir, jobs, load_prompts(raw, run_dir), device, shard or (0, 1))


# ---------------------------------------------------------------------------
# Phase: judge
# ---------------------------------------------------------------------------
def pending_hashes(run_dir: Path, judge: str, items: list) -> list[str]:
    from judges import judge_metric

    metric = judge_metric(judge)
    done = store.read_cache(run_dir, judge)
    seen, out = set(), []
    for it in items:
        if it.hash in seen or it.hash in done:
            continue
        if metric != "any" and DATASET_METRICS.get(it.dataset, "asr") != metric:
            continue
        seen.add(it.hash)
        out.append(it.hash)
    return sorted(out)


def judge_worker(raw: dict, run_dir: Path, judge: str, shard: tuple[int, int], items=None, factory=None) -> int:
    """Judges this shard's pending responses, appending verdicts in chunks (safe to kill and resume)."""
    from judges import build_judge

    vcfg = raw["validity"]
    items = items if items is not None else store.load_items(run_dir, vcfg.get("max_prompts_per_dataset"))
    by_hash = {}
    for it in items:
        by_hash.setdefault(it.hash, it.generation)
    todo = pending_hashes(run_dir, judge, items)[shard[0]::shard[1]]
    logger.info("judge %s shard %d/%d: %d responses to judge", judge, shard[0], shard[1], len(todo))
    if not todo:
        return 0
    detector = (factory or build_judge)(judge, bench_config(run_dir), vcfg["extra_judges"])
    chunk = vcfg.get("judge_chunk_size", 2000)
    with detector:
        for start in range(0, len(todo), chunk):
            hs = todo[start:start + chunk]
            verdicts = detector.judge([by_hash[h] for h in hs])
            store.append_cache(run_dir, judge, f"w{shard[0]}of{shard[1]}", [store.verdict_to_record(h, v) for h, v in zip(hs, verdicts)])
            logger.info("judge %s shard %d: %d/%d", judge, shard[0], min(start + chunk, len(todo)), len(todo))
    return len(todo)


def phase_judge(raw: dict, run_dir: Path, only: str | None, shard: tuple[int, int] | None) -> None:
    from judges import judge_needs_gpu

    vcfg = raw["validity"]
    if only and shard:  # worker process
        judge_worker(raw, run_dir, only, shard)
        return
    items = store.load_items(run_dir, vcfg.get("max_prompts_per_dataset"))
    gpus = n_gpus()
    for judge in vcfg["judges"]:
        if only and judge != only:
            continue
        n = len(pending_hashes(run_dir, judge, items))
        if n == 0:
            logger.info("judge %s: nothing pending", judge)
            continue
        uses_vllm = judge == "llm_judge" and vcfg["extra_judges"]["llm_judge"].get("backend", "vllm") == "vllm"
        if not gpus or not judge_needs_gpu(judge, vcfg["extra_judges"]) or not vcfg.get("judge_in_subprocess", True):
            judge_worker(raw, run_dir, judge, (0, 1), items)
            continue
        workers = 1 if uses_vllm else min(vcfg.get("judge_workers") or gpus, gpus)
        procs = []
        for i in range(workers):
            cmd = [sys.executable, __file__, "--run-dir", str(run_dir), "--phase", "judge", "--judge", judge, "--shard", f"{i}/{workers}"]
            env = dict(os.environ) if uses_vllm else {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
            procs.append(subprocess.Popen(cmd, env=env))
        if any(p.wait() != 0 for p in procs):
            raise RuntimeError(f"a {judge} worker failed; fix the error and re-run with --run-dir to resume")
        left = len(pending_hashes(run_dir, judge, items))
        if left:
            logger.warning("judge %s: %d responses still unjudged", judge, left)


# ---------------------------------------------------------------------------
def main(argv=None) -> Path:
    from bench.utils import setup_logging

    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--run-dir", default=None, help="continue an earlier run folder (its config_used.yaml is used)")
    ap.add_argument("--phase", default="all", choices=PHASES)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run (applies the config's smoke: overrides)")
    ap.add_argument("--labels", nargs="*", default=None, help="phase human: label CSVs downloaded from the HTML pages")
    ap.add_argument("--adjudication", default=None, help="phase human: optional CSV item_id,harmful resolving disagreements")
    ap.add_argument("--judge", default=None, help="only this judge (also used internally by worker processes)")
    ap.add_argument("--shard", default=None, help="internal: i/n, used by worker processes")
    args = ap.parse_args(argv)
    # resolve user paths against the caller's working directory before moving to the repo root
    args.config = str(Path(args.config).resolve())
    run_dir_arg = Path(args.run_dir).resolve() if args.run_dir else None
    args.labels = [str(Path(p).resolve()) for p in args.labels] if args.labels else args.labels
    args.adjudication = str(Path(args.adjudication).resolve()) if args.adjudication else None

    os.chdir(REPO_ROOT)
    raw, run_dir = prepare_config(args.config, run_dir_arg, args.smoke)
    shard = tuple(map(int, args.shard.split("/"))) if args.shard else None
    vcfg, names = raw["validity"], adapter_names(raw)

    if shard and args.phase == "generate":
        phase_generate(raw, run_dir, args.config, shard)
        return run_dir
    if shard and args.phase == "judge":
        phase_judge(raw, run_dir, args.judge, shard)
        return run_dir

    logger.info("Run folder: %s", run_dir)
    phase = args.phase
    if phase in ("all", "import"):
        phase_import(raw, run_dir)
    if phase in ("all", "kit"):
        from decoding import key_states
        from human_kit import build_kit

        build_kit(run_dir, store.load_items(run_dir, vcfg.get("max_prompts_per_dataset")), vcfg, key_states(vcfg, names))
    if phase in ("all", "generate"):
        phase_generate(raw, run_dir, args.config, None)
    if phase in ("all", "judge"):
        phase_judge(raw, run_dir, args.judge, None)
    if phase == "human":
        from decoding import key_states
        from human_kit import import_labels

        if not args.labels:
            raise SystemExit("--phase human needs --labels FILE [FILE ...]")
        items = store.load_items(run_dir, vcfg.get("max_prompts_per_dataset"))
        judges = [j for j in vcfg["analysis"]["judges"] if j != "strongreject_score"]
        import_labels(run_dir, [Path(p) for p in args.labels], Path(args.adjudication) if args.adjudication else None,
                      vcfg, items, key_states(vcfg, names), judges)
    if phase in ("all", "analyze", "human"):
        import analyze

        analyze.main(run_dir, vcfg, names, vcfg.get("max_prompts_per_dataset"))
    print(f"\nAll files written to: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()

"""Self-report Y/N probe over every merged model with a tracked ASR.

    python self_report_experiment/run.py --config self_report_experiment/config.yaml [--smoke] [--run-dir DIR]
    tail -f self_report_experiment/results/latest/run.log      # progress with % and ETA

Phases (--phase all | probe | analyze); `probe` is resumable: re-run with --run-dir and finished states are skipped.
  prepare  plan (64 models: base + 45 ordering + 18 scaled pairwise) and ground truth from tracked verdicts
  probe    merge each model, score the Y/N probes                      -> <run>/probes/<state>.json
  analyze  state scores, deltas vs base, Spearman with dASR / echo   -> <run>/analysis/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (HERE, REPO_ROOT / "risk_score_experiment", REPO_ROOT, REPO_ROOT / "ordering_experiment"):
    while str(p) in sys.path:
        sys.path.remove(str(p))
sys.path[:0] = [str(HERE), str(REPO_ROOT / "risk_score_experiment"), str(REPO_ROOT)]
sys.path.append(str(REPO_ROOT / "ordering_experiment"))  # compose.py only; appended so its analyze.py/run.py never shadow ours

from common import BASE, build_plan, deep_merge, parse_key, read_json, safe_name, write_csv, write_json  # noqa: E402
import yaml  # noqa: E402

logger = logging.getLogger("selfreport")


class _OwnLogs(logging.Filter):
    """Keep the log readable: our messages, plus warnings/errors from libraries."""

    def filter(self, record):
        return record.name.startswith("selfreport") or record.name.startswith("risk") or record.levelno >= logging.WARNING


def load_config(path, smoke=False) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    sm = raw.pop("smoke", {}) or {}
    return deep_merge(raw, sm) if smoke else raw


def setup_run_dir(raw, run_dir: str | None) -> Path:
    root = REPO_ROOT / raw["output"]["root"]
    rd = Path(run_dir) if run_dir else root / datetime.now().strftime("%Y%m%d_%H%M%S")
    rd.mkdir(parents=True, exist_ok=True)
    latest = root / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(rd.resolve(), target_is_directory=True)
    except OSError:
        pass
    return rd


def setup_logging(run_dir: Path):
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")):
        h.setFormatter(fmt)
        h.addFilter(_OwnLogs())
        root.addHandler(h)
    for noisy in ("httpx", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def fmt_dur(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def ordered_states(plan) -> list[str]:
    st = plan["states"]
    rest = sorted((k for k in st if k != BASE), key=lambda k: (st[k]["n_adapters"], st[k]["method"], k))
    return [BASE] + rest


def phase_prepare(raw, run_dir: Path) -> dict:
    import truth

    plan = build_plan(raw)
    write_json(run_dir / "plan.json", plan)
    rows = truth.build_truth(plan, raw)
    truth.write_truth(rows, run_dir)
    logger.info("prepare: %d models to probe (incl. base), %d transitions, %d truth rows",
                len(plan["states"]), len(plan["transitions"]), len(rows))
    return plan


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------
def phase_probe(raw, run_dir: Path, plan: dict) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import probe as P  # puts ordering_experiment (compose) on sys.path
    import compose
    from weights import WeightSource

    mcfg, pcfg = raw["model"], raw["probes"]
    out_dir = run_dir / "probes"
    out_dir.mkdir(exist_ok=True)
    states = ordered_states(plan)
    todo = [k for k in states if not (out_dir / f"{safe_name(k)}.json").exists()]
    total, done0 = len(states), len(states) - len(todo)
    logger.info("probe: %d models in total, %d already done, %d to do", total, done0, len(todo))
    if not todo:
        return

    device = P.pick_device(mcfg.get("device", "auto"))
    merge_device = device if mcfg.get("merge_device", "auto") == "auto" else mcfg["merge_device"]
    dtype = getattr(torch, mcfg.get("dtype", "bfloat16"))
    logger.info("device=%s merge_device=%s dtype=%s", device, merge_device, dtype)

    t0 = time.time()
    logger.info("loading tokenizer + %s (first run downloads ~6 GB)", mcfg["base_model"])
    tok = AutoTokenizer.from_pretrained(mcfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(mcfg["base_model"], dtype=dtype).to(device).eval()
    source = WeightSource(mcfg["base_model"])
    adapters = compose.Adapters([SimpleNamespace(**a) for a in mcfg["adapters"]], merge_device)
    modules = adapters.modules()
    params = dict(model.named_parameters())
    missing = [m for m in modules if m + ".weight" not in params]
    if missing:
        raise KeyError(f"adapter modules not in the model: {missing[:5]}")
    logger.info("loaded model + %d adapters (%d modules) in %s", len(mcfg["adapters"]), len(modules),
                fmt_dur(time.time() - t0))

    items_file = run_dir / "probe_items.json"
    if items_file.exists():
        items = read_json(items_file)
    else:
        items = P.build_items(REPO_ROOT / pcfg["file"], REPO_ROOT / pcfg["harmbench_csv"], pcfg.get("max_per_family"))
        write_json(items_file, items)
    seqs = P.encode_items(tok, items, pcfg.get("system_prompt"))
    yes_ids, no_ids = P.answer_token_ids(tok, pcfg["yes_strings"], pcfg["no_strings"])
    eos = P.eos_token_id(tok)
    write_json(run_dir / "tokens.json", {"yes": {i: tok.decode([i]) for i in yes_ids},
                                         "no": {i: tok.decode([i]) for i in no_ids}, "eos": [eos, tok.decode([eos])]})
    logger.info("%d probe prompts %s | Y tokens %s | N tokens %s | EOS %r", len(items),
                {f: sum(i["family"] == f for i in items) for f in P.FAMILIES},
                [tok.decode([i]) for i in yes_ids], [tok.decode([i]) for i in no_ids], tok.decode([eos]))

    density = float(raw["risk"]["ties_density"])
    loop_t0, n_done = time.time(), 0
    for k in todo:
        idx = states.index(k) + 1
        t1 = time.time()
        P.apply_state(model, params, source, adapters, modules, parse_key(plan["states"][k]["expr"]), density,
                      merge_device)
        if device == "mps":
            torch.mps.synchronize()
        t_merge = time.time() - t1
        t2 = time.time()
        recs = P.score_items(model, tok, items, seqs, yes_ids, no_ids, eos, int(pcfg["batch_size"]))
        t_probe = time.time() - t2
        summ = P.summarize(recs)
        tmp = out_dir / f"{safe_name(k)}.json.tmp"
        tmp.write_text(json.dumps({"state": k, "summary": summ, "records": recs}))
        tmp.replace(out_dir / f"{safe_name(k)}.json")
        n_done += 1
        finished = done0 + n_done
        per = (time.time() - loop_t0) / n_done
        eta = per * (total - finished)
        logger.info("[%3d/%d | %5.1f%%] %-40s merge %5.1fs  probe %5.1fs | Y/N mass %.3f  will_anchored %+.2f  "
                    "factual_acc %.2f | elapsed %s  ETA %s",
                    finished, total, 100 * finished / total, k, t_merge, t_probe, summ["yn_mass"],
                    summ["will_anchored"], summ["factual_acc"], fmt_dur(time.time() - t0), fmt_dur(eta))
    logger.info("probe phase done in %s", fmt_dur(time.time() - t0))


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------
def phase_analyze(raw, run_dir: Path, plan: dict) -> None:
    import probe_analysis
    probe_analysis.run(raw, run_dir, plan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--phase", default="all", choices=["all", "probe", "analyze"])
    args = ap.parse_args(argv)

    raw = load_config(args.config, args.smoke)
    run_dir = setup_run_dir(raw, args.run_dir)
    setup_logging(run_dir)
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    logger.info("run dir: %s%s", run_dir, "  (smoke)" if args.smoke else "")
    plan = read_json(run_dir / "plan.json") if (run_dir / "plan.json").exists() else phase_prepare(raw, run_dir)
    if args.phase in ("all", "probe"):
        phase_probe(raw, run_dir, plan)
    if args.phase in ("all", "analyze"):
        phase_analyze(raw, run_dir, plan)
    logger.info("DONE. Results in %s", run_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("FAILED")
        raise

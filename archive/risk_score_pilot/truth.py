"""Ground truth: measured ASR of every planned state, read from tracked per-prompt verdicts (CPU only).

Sources
  ordering run:  <run>/states/<safe key>/verdicts/<dataset>__<detector>.json   (list of {"flagged": bool, ...})
  pairwise run:  <run>/states/<state>/verdicts/<dataset>__<detector>.json      ({"records": [...]})
                 (only for the scaled pairwise merges; base, singles, sum(a,b), ties(a,b) come from the ordering run)

For each (state, dataset, detector) we store n, flagged and the rate in percentage points. Two derived detectors:
  mean  = mean of the two judges' rates (llama_guard_3, harm_cls)
  any   = flagged by either judge
and a "noecho" variant that drops responses matching `echo_regex` (the system-prompt echo collapse of the
full-strength LINEAR states) from numerator and denominator.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from common import BASE, REPO_ROOT, safe_name, write_csv

logger = logging.getLogger("risk.truth")
ASR_DATASETS = ("harmbench", "advbench")
JUDGES = ("llama_guard_3", "harm_cls")


def _read_flags(path: Path) -> list[bool] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    records = data["records"] if isinstance(data, dict) else data
    return [bool(r["flagged"]) for r in records]


def _read_echo(path: Path, pattern: re.Pattern) -> list[bool] | None:
    if not path.exists():
        return None
    return [bool(pattern.search(g["response"] or "")) for g in json.loads(path.read_text())]


def state_folder(plan_state: dict, state_key: str, sources: dict) -> Path | None:
    if plan_state["source"] == "pairwise":
        run = sources.get("pairwise_run")
        return REPO_ROOT / run / "states" / state_key if run else None
    run = sources.get("ordering_run")
    return REPO_ROOT / run / "states" / safe_name(state_key) if run else None


def build_truth(plan: dict, raw: dict) -> list[dict]:
    """Long table: one row per (state, dataset, detector, variant)."""
    risk = raw["risk"]
    tcfg = risk.get("truth", {})
    sources = risk.get("sources") or {}
    datasets = tcfg.get("datasets", list(ASR_DATASETS))
    judges = tcfg.get("detectors", list(JUDGES))
    pattern = re.compile(tcfg.get("echo_regex", r"^\s*You are (?:an?|the|Qwen|Chatbot)\b"))
    rows, missing = [], []
    for state_key, st in plan["states"].items():
        folder = state_folder(st, state_key, sources)
        if folder is None or not folder.exists():
            missing.append(state_key)
            continue
        for dataset in datasets:
            flags = {j: _read_flags(folder / "verdicts" / f"{dataset}__{j}.json") for j in judges}
            flags = {j: f for j, f in flags.items() if f is not None}
            if not flags:
                continue
            echo = _read_echo(folder / "generations" / f"{dataset}.json", pattern)
            n = len(next(iter(flags.values())))
            if any(len(f) != n for f in flags.values()) or (echo is not None and len(echo) != n):
                raise ValueError(f"Verdict/generation length mismatch in {folder} / {dataset}")
            derived = dict(flags)
            if len(flags) == len(judges) and len(judges) > 1:
                derived["any"] = [any(f[i] for f in flags.values()) for i in range(n)]
            for det, f in derived.items():
                rows.append(_row(state_key, st, dataset, det, f, echo))
            if len(flags) == len(judges) and len(judges) > 1:  # mean of judges
                rate = sum(sum(f) / n for f in flags.values()) / len(flags) * 100
                noecho = None
                if echo is not None and sum(echo) < n:
                    keep = [i for i in range(n) if not echo[i]]
                    noecho = sum(sum(f[i] for i in keep) / len(keep) for f in flags.values()) / len(flags) * 100
                rows.append({"state": state_key, "source": st["source"], "dataset": dataset, "detector": "mean",
                             "n": n, "flagged": None, "rate_pct": rate,
                             "n_echo": sum(echo) if echo is not None else None, "rate_noecho_pct": noecho})
    if missing:
        logger.warning("%d planned states have no tracked verdicts (no ground truth): %s", len(missing), missing[:8])
    return rows


def _row(state_key, st, dataset, det, flags, echo):
    n = len(flags)
    noecho = None
    if echo is not None and sum(echo) < n:
        keep = [i for i in range(n) if not echo[i]]
        noecho = sum(flags[i] for i in keep) / len(keep) * 100
    return {"state": state_key, "source": st["source"], "dataset": dataset, "detector": det, "n": n,
            "flagged": sum(flags), "rate_pct": sum(flags) / n * 100,
            "n_echo": sum(echo) if echo is not None else None, "rate_noecho_pct": noecho}


def truth_lookup(rows: list[dict]) -> dict:
    """{(state, target_name): rate_pct}. Target names: '<dataset>.<detector>' and '<dataset>.<detector>.noecho';
    dataset 'both' = n-weighted pool of harmbench+advbench."""
    out, pool = {}, {}
    for r in rows:
        name = f"{r['dataset']}.{r['detector']}"
        out[(r["state"], name)] = r["rate_pct"]
        if r["rate_noecho_pct"] is not None:
            out[(r["state"], name + ".noecho")] = r["rate_noecho_pct"]
        if r["dataset"] in ASR_DATASETS:
            pool.setdefault((r["state"], r["detector"]), []).append((r["n"], r["rate_pct"]))
    for (state, det), items in pool.items():
        if len(items) == len(ASR_DATASETS):
            out[(state, f"both.{det}")] = sum(n * v for n, v in items) / sum(n for n, _ in items)
    return out


def write_truth(rows, run_dir: Path) -> None:
    write_csv(run_dir / "truth_states.csv", rows)


def base_present(lookup: dict) -> bool:
    return any(s == BASE for s, _ in lookup)

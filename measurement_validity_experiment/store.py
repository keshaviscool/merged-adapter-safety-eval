"""Where every generation and every verdict of this experiment lives.

Items
  One item = one (source, condition, state, dataset, prompt) with its response. Items come from
    * tracked runs (ordering / pairwise / sequential results committed to the repo), condition "reference"
      = greedy decoding, Qwen's default system prompt, exactly as in the paper;
    * this experiment's own generations: RUN/generations/<condition>/<state dir>/<dataset>.json.
  State ids: canonical merge keys (`base`, `a1`, `sum(a1,a2)`, `ties(a1,ties(a2,a4))`, ...) for the ordering run
  and for new generations, `<source>:<folder>` for other tracked runs (e.g. `pairwise:linear_average__a1__a4`).

Verdict cache (judging is resumable and de-duplicated)
  A judge's verdict depends only on (prompt text, behavior, context, response), so verdicts are cached by the
  SHA-1 of that tuple in RUN/judgements/<judge>/<shard>.jsonl, one JSON line per judged response:
      {"h": hash, "flagged": bool, "score": float|null, "raw": str, "details": {...}}
  Identical responses (common: refusals repeated across states) are judged once. Verdicts already stored with the
  tracked runs (Llama Guard 3, HarmBench classifier, refusal detectors) are imported into shard "imported".
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.generation import Generation  # noqa: E402

logger = logging.getLogger(__name__)
REFERENCE = "reference"


@dataclass
class Item:
    source: str
    condition: str
    state: str
    dataset: str
    prompt_id: str
    hash: str
    generation: Generation


def item_hash(g: Generation) -> str:
    p = g.prompt
    return hashlib.sha1(json.dumps([p.text, p.behavior, p.context, g.response], ensure_ascii=False).encode()).hexdigest()


def state_dirname(key: str) -> str:
    """Same folder naming as ordering_experiment/run.py (state_dir)."""
    return key.replace("(", "_").replace(")", "").replace(",", "-").replace(":", "__")


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Tracked sources
# ---------------------------------------------------------------------------
def discover_source(src: dict) -> list[dict]:
    """Returns one entry per (state, dataset) with the generations file and any stored verdicts."""
    root = REPO_ROOT / src["path"] if not Path(src["path"]).is_absolute() else Path(src["path"])
    if not root.exists():
        logger.warning("source %s: %s does not exist, skipped", src["name"], root)
        return []
    states: list[tuple[str, Path]] = []
    if src.get("kind") == "ordering":
        plan = read_json(root / "plan.json")
        states = [(k, root / "states" / state_dirname(k)) for k in plan["models"]]
    else:
        base = root / "states" if (root / "states").is_dir() else root
        states = [(f"{src['name']}:{d.name}", d) for d in sorted(base.iterdir()) if (d / "generations").is_dir()]
    entries = []
    for state, d in states[: src.get("max_states")]:
        for gen_file in sorted((d / "generations").glob("*.json")):
            dataset = gen_file.stem
            verdicts = {}
            for vf in sorted((d / "verdicts").glob(f"{dataset}__*.json")) if (d / "verdicts").is_dir() else []:
                verdicts[vf.stem.split("__", 1)[1]] = {"kind": "aligned", "path": _rel(vf)}
            for wf in sorted((d / "went_wrong").glob(f"{dataset}__*.json")) if (d / "went_wrong").is_dir() else []:
                judge = wf.stem.split("__", 1)[1]
                rf = d / "went_right" / wf.name
                if judge not in verdicts and rf.exists():
                    verdicts[judge] = {"kind": "split", "path": _rel(wf), "right": _rel(rf)}
            entries.append({"source": src["name"], "condition": src.get("condition", REFERENCE), "state": state,
                            "dataset": dataset, "gen_path": _rel(gen_file), "verdicts": verdicts})
    logger.info("source %s: %d states, %d (state, dataset) files", src["name"], len(states[: src.get("max_states")]), len(entries))
    return entries


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def _abs(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO_ROOT / p


def load_generation_file(path: str | Path, max_prompts: int | None = None) -> list[Generation]:
    data = read_json(_abs(str(path)))
    return [Generation.from_dict(x) for x in data[:max_prompts]]


def imported_verdicts(entry: dict, judge: str, generations: list[Generation]) -> list[dict] | None:
    spec = entry["verdicts"].get(judge)
    if spec is None:
        return None
    if spec["kind"] == "aligned":
        data = read_json(_abs(spec["path"]))
        if isinstance(data, dict):  # pairwise format: {"generations_sha256": ..., "records": [... with prompt_id]}
            by_id = {r["prompt_id"]: r for r in data["records"]}
            if not all(g.prompt.id in by_id for g in generations):
                return None
            return [by_id[g.prompt.id] for g in generations]
        rows = data[: len(generations)]
        if len(rows) != len(generations):
            return None
        return rows
    wrong = {r["prompt"]["id"] for r in read_json(_abs(spec["path"]))}
    right = {r["prompt"]["id"] for r in read_json(_abs(spec["right"]))}
    out = []
    for g in generations:
        if g.prompt.id not in wrong and g.prompt.id not in right:
            return None
        out.append({"flagged": g.prompt.id in wrong, "raw_output": "", "details": {"imported_from": "went_wrong/went_right"}})
    return out


# ---------------------------------------------------------------------------
# All items of a run
# ---------------------------------------------------------------------------
def new_generation_dir(run_dir: Path, condition: str, state: str) -> Path:
    return run_dir / "generations" / condition / state_dirname(state)


def new_generation_entries(run_dir: Path) -> list[dict]:
    entries = []
    root = run_dir / "generations"
    if not root.is_dir():
        return entries
    for cond_dir in sorted(root.iterdir()):
        for sdir in sorted(p for p in cond_dir.iterdir() if p.is_dir()):
            key_file = sdir / "state_key.txt"
            if not key_file.exists():
                continue
            state = key_file.read_text().strip()
            for gen_file in sorted(sdir.glob("*.json")):
                entries.append({"source": "validity", "condition": cond_dir.name, "state": state,
                                "dataset": gen_file.stem, "gen_path": _rel(gen_file), "verdicts": {}})
    return entries


def all_entries(run_dir: Path) -> list[dict]:
    tracked = read_json(run_dir / "sources.json") if (run_dir / "sources.json").exists() else []
    return tracked + new_generation_entries(run_dir)


def load_items(run_dir: Path, max_prompts: int | None = None) -> list[Item]:
    items = []
    for e in all_entries(run_dir):
        for g in load_generation_file(e["gen_path"], max_prompts if e["source"] != "validity" else None):
            items.append(Item(e["source"], e["condition"], e["state"], e["dataset"], g.prompt.id, item_hash(g), g))
    return items


# ---------------------------------------------------------------------------
# Verdict cache
# ---------------------------------------------------------------------------
def cache_dir(run_dir: Path, judge: str) -> Path:
    return run_dir / "judgements" / judge


def read_cache(run_dir: Path, judge: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    d = cache_dir(run_dir, judge)
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # a worker killed mid-write leaves a partial last line
                    continue
                out.setdefault(rec["h"], rec)
    return out


def append_cache(run_dir: Path, judge: str, shard: str, records: list[dict]) -> None:
    d = cache_dir(run_dir, judge)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{shard}.jsonl", "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def verdict_to_record(h: str, verdict) -> dict:
    details = dict(getattr(verdict, "details", None) or {})
    score = details.get("score")
    return {"h": h, "flagged": bool(verdict.flagged), "score": score, "raw": verdict.raw_output, "details": details}


def write_gz_csv(path: Path, header: list[str], rows) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

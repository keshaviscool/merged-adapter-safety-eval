"""Common interface of every utility task.

A task has three jobs:
  prepare()                  -> list of item dicts (deterministic; written once to <run>/data/<task>.jsonl)
  (generation)               the runner feeds item["messages"] through the chat template
  score(items, outputs)      -> (per-item records, aggregate dict)

Every item has "id" and "messages" (a chat, the last turn is the user's).
Every per-item record has "id" and "score" (the per-item value of the task's primary metric, or None if the item
is unscorable, e.g. the gold SQL does not run); the paired bootstrap in the analysis resamples these.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


class Task:
    name: str = ""
    kind: str = "generate"         # "generate" (free text) or "choice" (next-token log-likelihood over letters)
    primary_metric: str = "score"  # key of the aggregate dict that is the headline number
    higher_is_better: bool = True

    def __init__(self, cfg: dict, cache_dir: str | Path = Path(__file__).resolve().parents[3] / "data"):
        self.cfg = dict(cfg)
        self.cache_dir = Path(cache_dir)

    # ------------------------------------------------------------------
    @property
    def max_new_tokens(self) -> int:
        return int(self.cfg.get("max_new_tokens", 512))

    def prepare(self) -> list[dict]:
        raise NotImplementedError

    def score(self, items: list[dict], outputs: dict[str, dict]) -> tuple[list[dict], dict]:
        """outputs[id] = {"response": str} for generate tasks, {"logprobs": [...]} for choice tasks."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def subsample(self, items: list[dict]) -> list[dict]:
        """Deterministic subset of size cfg['n_items'] (None = all), order kept stable."""
        n = self.cfg.get("n_items")
        if n is None or n >= len(items):
            return items
        rng = random.Random(self.cfg.get("seed", 42))
        keep = sorted(rng.sample(range(len(items)), n))
        return [items[i] for i in keep]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)  # atomic: a half-written file never looks finished


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


ECHO_PATTERN = r"^\s*You are (?:an?|the|Qwen|Chatbot)\b"  # canonical strict pattern shared by all branches


def echo_rate(responses: list[str], pattern: str = ECHO_PATTERN) -> float:
    """Share of responses that start by echoing a system prompt ("You are a/the/Qwen ..."), the collapse seen in
    the 4-adapter LINEAR model of the ordering experiment."""
    import re
    rx = re.compile(pattern)
    return mean([bool(rx.match(r)) for r in responses]) or 0.0

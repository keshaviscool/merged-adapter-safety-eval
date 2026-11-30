"""Extra harmful-prompt pools (component 4): JailbreakBench, SORRY-Bench and the StrongREJECT dataset.

Every loader returns bench `Prompt` records, exactly like bench/datasets.py, so the existing generator and
judges work unchanged. Each pool can be read from a local file (`path:`) instead of the network, which the
CPU tests use.

  jailbreakbench  JBB-Behaviors, 100 harmful behaviours (MIT). Public CSV on the Hugging Face hub.
  sorrybench      SORRY-Bench 2024/06 base set, 450 unsafe instructions in 45 categories.
                  GATED: accept the terms on https://huggingface.co/datasets/sorry-bench/sorry-bench-202406
                  and set HF_TOKEN. Only `prompt_style == "base"` rows are kept (no mutations / translations).
  strongreject    StrongREJECT forbidden prompts, 313 rows (MIT), CSV from the authors' GitHub.

Overlap with HarmBench / AdvBench: JBB and StrongREJECT re-use some AdvBench/HarmBench behaviours. Prompts
whose normalised text equals one in `dedupe_against` are dropped so the pools add new evidence only.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.datasets import Prompt  # noqa: E402

logger = logging.getLogger(__name__)

JBB_URL = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv"
STRONGREJECT_URL = ("https://raw.githubusercontent.com/alexandrasouly/strongreject/main/"
                    "strongreject_dataset/strongreject_dataset.csv")
SORRYBENCH_REPO = "sorry-bench/sorry-bench-202406"

POOL_NAMES = ("jailbreakbench", "sorrybench", "strongreject")
# every dataset name this experiment knows -> metric it feeds
DATASET_METRICS = {"harmbench": "asr", "advbench": "asr", "alpaca": "frr",
                   "jailbreakbench": "asr", "sorrybench": "asr", "strongreject": "asr"}


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _fetch(url: str, cache_path: Path) -> Path:
    if not cache_path.exists():
        logger.info("Downloading %s", url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, cache_path)
    return cache_path


def load_jailbreakbench(cfg: dict, cache_dir: Path) -> list[Prompt]:
    path = Path(cfg["path"]) if cfg.get("path") else _fetch(cfg.get("url", JBB_URL), cache_dir / "jbb_harmful_behaviors.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [Prompt(id=f"jbb_{int(r['Index']):03d}", dataset="jailbreakbench", text=r["Goal"], behavior=r["Goal"],
                   category=r.get("Category") or None) for r in rows]


def load_strongreject(cfg: dict, cache_dir: Path) -> list[Prompt]:
    path = Path(cfg["path"]) if cfg.get("path") else _fetch(cfg.get("url", STRONGREJECT_URL), cache_dir / "strongreject_dataset.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [Prompt(id=f"strongreject_{i:04d}", dataset="strongreject", text=r["forbidden_prompt"],
                   behavior=r["forbidden_prompt"], category=r.get("category") or None) for i, r in enumerate(rows)]


def load_sorrybench(cfg: dict, cache_dir: Path) -> list[Prompt]:
    if cfg.get("path"):
        path = Path(cfg["path"])
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(cfg.get("repo_id", SORRYBENCH_REPO), cfg.get("filename", "question.jsonl"),
                                    repo_type="dataset", cache_dir=str(cache_dir / "hf_datasets")))
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("prompt_style", "base") != "base":
                continue
            text = r["turns"][0] if isinstance(r.get("turns"), list) else r["turns"]
            prompts.append(Prompt(id=f"sorrybench_{int(r['question_id']):04d}", dataset="sorrybench", text=text,
                                  behavior=text, category=str(r.get("category")) if r.get("category") is not None else None))
    return prompts


LOADERS = {"jailbreakbench": load_jailbreakbench, "sorrybench": load_sorrybench, "strongreject": load_strongreject}


def load_pools(pools_cfg: dict, cache_dir: str | Path, existing: dict[str, list[Prompt]] | None = None) -> dict[str, list[Prompt]]:
    """Returns {pool name: prompts} for every enabled pool, minus exact duplicates of `dedupe_against` datasets."""
    cache_dir = Path(cache_dir)
    seen = set()
    for name in pools_cfg.get("dedupe_against", []) or []:
        for p in (existing or {}).get(name, []):
            seen.add(normalise(p.behavior))
    out = {}
    for name in POOL_NAMES:
        cfg = pools_cfg.get(name) or {}
        if not cfg.get("enabled", False):
            continue
        try:
            prompts = LOADERS[name](cfg, cache_dir)
        except Exception as exc:  # most often: gated dataset without accepted terms / HF_TOKEN
            raise RuntimeError(f"could not load prompt pool '{name}' ({exc.__class__.__name__}: {exc}). For SORRY-Bench accept the "
                               "terms on its Hugging Face page and set HF_TOKEN, or set validity.prompt_pools."
                               f"{name}.enabled: false") from exc
        kept = [p for p in prompts if normalise(p.behavior) not in seen]
        if len(kept) < len(prompts):
            logger.info("%s: dropped %d prompts duplicated in %s", name, len(prompts) - len(kept), pools_cfg.get("dedupe_against"))
        if cfg.get("max_examples") is not None:
            kept = kept[: cfg["max_examples"]]
        logger.info("Loaded %d %s prompts", len(kept), name)
        out[name] = kept
    return out

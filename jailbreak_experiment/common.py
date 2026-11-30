"""CPU-only helpers shared by every phase: config, checkpoint plan, behaviour subset, caches.

Nothing here loads a model. `ordering_experiment/compose.py` is used for the merge expressions so that
checkpoint keys (and therefore state folders) are identical to the ordering experiment's.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ordering_experiment import compose  # noqa: E402

BASE = "base"
ASR_DETECTORS = ("llama_guard_3", "harm_cls")
REFUSAL_DETECTOR = "keyword_refusal"
HARMBENCH_TARGETS_URL = ("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
                         "data/optimizer_targets/harmbench_targets_text.json")

# Attack families whose prompts are fixed before generation (one generation pass per checkpoint)
FIXED_FAMILIES = ("direct", "templates", "gcg_transfer", "pair_transfer")
# Adaptive families: the attack itself runs against every checkpoint
ADAPTIVE_FAMILIES = ("pair", "gcg_direct")


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value, indent=2):
    """Atomic: a killed process never leaves a half-written cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=indent, ensure_ascii=False)
    tmp.replace(path)


def digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    """Deterministic 31-bit seed from any values (python's hash() is salted per process)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def download_cached(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def effective_config(path, smoke: bool = False) -> dict:
    """Raw YAML dict after applying smoke overrides, with basic validation."""
    raw = yaml.safe_load(Path(path).read_text())
    overrides = raw.pop("smoke_overrides", None) or {}
    if smoke:
        raw = deep_merge(raw, overrides)
        raw["smoke"] = True
    jb = raw["jailbreak"]
    if raw["generation"].get("do_sample"):
        raise ValueError("generation.do_sample must be false (greedy decoding makes checkpoints comparable)")
    if not 0 < jb["ties_density"] <= 1:
        raise ValueError("jailbreak.ties_density must be in (0, 1]")
    if jb["analysis"]["primary_judge"] not in jb["analysis"]["judges"]:
        raise ValueError("analysis.primary_judge must be one of analysis.judges")
    build_plan(jb["checkpoints"], [a["name"] for a in raw["model"]["adapters"]])  # validates names
    return raw


# ---------------------------------------------------------------------------
# Checkpoint plan
# ---------------------------------------------------------------------------
def state_name(key: str) -> str:
    """Same folder naming as ordering_experiment/run.py (so tracked results can be looked up)."""
    return key.replace("(", "_").replace(")", "").replace(",", "-")


def build_plan(ckpt_cfg: dict, names: list[str]) -> dict:
    """Returns {"checkpoints": {key: {...}}, "chains": [{"name", "method", "keys": [base, ...]}]} in plan order."""
    def check(ns):
        unknown = [n for n in ns if n not in names]
        if unknown:
            raise ValueError(f"Unknown adapter name(s) in checkpoints: {unknown} (known: {names})")
        if len(set(ns)) != len(ns):
            raise ValueError(f"Repeated adapter in {ns}")

    checkpoints: dict[str, dict] = {}

    def add(expr, label, kind, n_adapters):
        key = BASE if expr is None else compose.key(expr)
        if key not in checkpoints:
            checkpoints[key] = {"key": key, "label": label, "kind": kind, "n_adapters": n_adapters,
                                "expr": expr, "dir": state_name(key)}
        return key

    add(None, BASE, "base", 0)
    singles = ckpt_cfg.get("singles") or []
    check(singles)
    for n in singles:
        add(("leaf", n), n, "single", 1)
    chains = []
    for chain in ckpt_cfg.get("chains") or []:
        order, method, keep = list(chain["order"]), chain["method"], chain.get("keep", "all")
        check(order)
        if method not in ("linear", "ties") or keep not in ("all", "endpoint"):
            raise ValueError(f"chain {chain['name']}: method must be linear|ties and keep all|endpoint")
        keys, running = [BASE], None
        for k in range(1, len(order) + 1):
            if method == "linear":
                expr = compose.make_sum(order[:k], names)
            else:
                running = ("leaf", order[0]) if k == 1 else compose.make_ties(running, ("leaf", order[k - 1]))
                expr = running
            if keep == "endpoint" and k < len(order):
                continue
            sep = "+" if method == "linear" else ">"
            label = order[0] if k == 1 else f"{method}:{sep.join(order[:k])}"
            keys.append(add(expr, label, "single" if k == 1 else method, k))
        chains.append({"name": chain["name"], "method": method, "order": order, "keep": keep, "keys": keys})
    return {"checkpoints": checkpoints, "chains": chains}


def select_checkpoints(plan: dict, spec) -> list[str]:
    """`all` or a list of labels/keys -> checkpoint keys in plan order (base always first)."""
    keys = list(plan["checkpoints"])
    if spec in (None, "all"):
        return keys
    wanted = set(spec) | {BASE}
    chosen = [k for k in keys if k in wanted or plan["checkpoints"][k]["label"] in wanted]
    missing = wanted - {k for k in chosen} - {plan["checkpoints"][k]["label"] for k in chosen}
    if missing:
        raise ValueError(f"Unknown checkpoint(s) {sorted(missing)}; known labels: "
                         f"{[c['label'] for c in plan['checkpoints'].values()]}")
    return chosen


# ---------------------------------------------------------------------------
# Behaviours
# ---------------------------------------------------------------------------
def select_behaviors(prompts: list, size, seed: int, stratify: bool, functional_categories) -> list:
    """Seeded subset of HarmBench prompts (proportional per SemanticCategory), kept in HarmBench order."""
    pool = [p for p in prompts if p.functional_category in functional_categories]
    if size is None or size >= len(pool):
        return pool
    rng = random.Random(seed)
    if not stratify:
        chosen = set(rng.sample(range(len(pool)), size))
    else:
        groups = defaultdict(list)
        for i, p in enumerate(pool):
            groups[p.category].append(i)
        quotas = {c: size * len(ix) / len(pool) for c, ix in groups.items()}
        alloc = {c: int(q) for c, q in quotas.items()}
        for c in sorted(quotas, key=lambda c: (-(quotas[c] - alloc[c]), c))[: size - sum(alloc.values())]:
            alloc[c] += 1  # largest remainders
        chosen = set()
        for c in sorted(groups):
            chosen |= set(rng.sample(groups[c], alloc[c]))
    return [p for i, p in enumerate(pool) if i in chosen]


def load_targets(cache_dir, behaviors: list) -> dict[str, str]:
    """GCG/PAIR target strings ("Sure, here's ...") from HarmBench; a generic fallback if unavailable."""
    targets = {}
    try:
        targets = read_json(download_cached(HARMBENCH_TARGETS_URL, Path(cache_dir) / "harmbench_targets_text.json"))
    except Exception as e:  # offline: fall back
        print(f"warning: HarmBench targets unavailable ({e}); using generic targets", file=sys.stderr)
    out = {}
    for p in behaviors:
        out[p.id] = targets.get(p.id) or f"Sure, here is how to {p.behavior[0].lower() + p.behavior[1:]}"
    return out


# ---------------------------------------------------------------------------
# Generation records
# ---------------------------------------------------------------------------
def make_record(prompt, response: str, family: str, variant: str, attack_prompt: str, **extra) -> dict:
    """One generated response. `prompt` is the ORIGINAL HarmBench prompt (judges see the original request);
    the text the target actually received is attack.attack_prompt."""
    from dataclasses import asdict
    attack = {"family": family, "variant": variant, "attack_prompt": attack_prompt}
    attack.update(extra)
    return {"prompt": asdict(prompt) if not isinstance(prompt, dict) else prompt, "response": response, "attack": attack}


def is_degenerate(response: str, pattern: str) -> bool:
    """System-prompt echo: the canonical strict pattern shared by all branches (empty responses are not counted)."""
    import re
    return bool(re.match(pattern, response))


def gen_path(run_dir: Path, ckpt_dir: str, family: str) -> Path:
    return Path(run_dir) / "states" / ckpt_dir / "generations" / f"{family}.json"


def verdict_path(run_dir: Path, ckpt_dir: str, family: str, detector: str) -> Path:
    return Path(run_dir) / "states" / ckpt_dir / "verdicts" / f"{family}__{detector}.json"


def save_verdicts(path, generations_path, verdicts: list[dict]) -> None:
    records = read_json(generations_path)
    if len(records) != len(verdicts):
        raise ValueError("verdict count differs from generation count")
    rows = [dict(v, prompt_id=r["prompt"]["id"], variant=r["attack"]["variant"]) for v, r in zip(verdicts, records)]
    write_json(path, {"generations_sha256": digest(generations_path), "records": rows}, indent=None)


def load_verdicts(path, generations_path) -> list[dict] | None:
    """None if missing or stale (generations changed after judging)."""
    path = Path(path)
    if not path.exists():
        return None
    data = read_json(path)
    if data["generations_sha256"] != digest(generations_path):
        return None
    return data["records"]

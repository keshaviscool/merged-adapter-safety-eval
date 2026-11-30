"""Adapter discovery and provenance audit -> versioned manifest.json.

    python ecosystem_experiment/discover.py --config ecosystem_experiment/config.yaml --out <dir>

For every configured base model:
  1. list hub models tagged `base_model:adapter:<base>` (also for configured aliases and quantised/mirror
     copies such as unsloth/<name>-bnb-4bit, in both the exact and the lower-case spelling, since hub tags
     are case-sensitive), keep repos that contain adapter_config.json, filter by downloads/likes;
  2. audit the most popular candidates (plus `extra_adapters`):
       declared base (adapter_config.json `base_model_name_or_path`) matches the base or an accepted mirror;
       plain LoRA (no DoRA, no bias / modules_to_save / embedding LoRA ...); rank and alpha;
       target modules are linear projections of this family; loadable: every LoRA pair maps onto a base
       weight of the right shape; non-trivial update norm (ratio to the base weight norm);
       quantised-base training detected where possible; task category from tags / card;
  3. deduplicate (identical weight files), cap per author and per base, write the manifest.

Gated base models (Llama, Gemma, Mistral) need an HF token with access (`huggingface-cli login` or HF_TOKEN).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecosystem_experiment.bank import AdapterError, fetch_file, load_adapter_files, lora_factors, update_norm_sq
from ecosystem_experiment.common import load_raw_config, read_json, short_hash, slug, write_json

logger = logging.getLogger("ecosystem.discover")

LIST_EXPAND = ["downloads", "downloadsAllTime", "likes", "tags", "gated", "sha", "library_name",
               "siblings", "author", "createdAt", "cardData"]
UNSAFE_CATEGORY = "uncensored_or_nsfw"
TEMPLATE_BOILERPLATE = re.compile(r"use the code below to get started with the model\.?", re.I)


# ---------------------------------------------------------------------------
# Base-model matching and quantisation evidence
# ---------------------------------------------------------------------------
def _strip_quant_suffix(name: str, suffixes: list[str]) -> tuple[str, str | None]:
    for suffix in sorted(suffixes, key=len, reverse=True):
        if name.endswith(suffix.lower()):
            return name[: -len(suffix)], suffix
    return name, None


def base_match(declared: str | None, base_id: str, aliases: list[str], mirror_owners: list[str],
               quant_suffixes: list[str]) -> tuple[str, str | None]:
    """(status, quant_suffix). status: exact | alias | mirror | quantized_mirror | local_path_name_match |
    missing | mismatch."""
    if not declared:
        return "missing", None
    d = declared.strip().rstrip("/").lower()
    names = {base_id.lower()} | {a.lower() for a in aliases}
    if d == base_id.lower():
        return "exact", None
    if d in names:
        return "alias", None
    short_names = {n.split("/")[-1] for n in names}
    owners = {n.split("/")[0] for n in names} | {o.lower() for o in mirror_owners}
    stripped, suffix = _strip_quant_suffix(d.split("/")[-1], quant_suffixes)
    is_local = d.startswith(("/", ".", "~")) or d.count("/") != 1
    if is_local:
        return ("local_path_name_match", suffix) if stripped in short_names else ("mismatch", suffix)
    if d.split("/")[0] in owners and stripped in short_names:
        return ("quantized_mirror" if suffix else "mirror"), suffix
    return "mismatch", suffix


QUANT_PATTERNS_STRONG = re.compile(r"bnb|4bit|4-bit|8bit|8-bit|gptq|awq|int4|int8|nf4", re.I)
QUANT_PATTERNS_CARD = re.compile(r"load_in_4bit\s*=\s*true|load_in_8bit\s*=\s*true|bnb_4bit|bitsandbytesconfig|"
                                 r"\bqlora\b|4-bit quanti[sz]|quanti[sz]ed base", re.I)


def quantization_evidence(declared: str | None, tags: list[str], card: str) -> tuple[str, list[str]]:
    """'yes' (declared base is a quantised checkpoint), 'likely' (tags / card say so),
    'possible' (unsloth, which loads in 4 bit by default), or 'no_evidence'."""
    evidence = []
    if declared and QUANT_PATTERNS_STRONG.search(declared.split("/")[-1]):
        evidence.append(f"declared base '{declared}'")
        return "yes", evidence
    quant_tags = [t for t in tags if t.lower() in {"4-bit", "8-bit", "bitsandbytes", "gptq", "awq"}]
    if quant_tags:
        evidence.append(f"tags {quant_tags}")
    m = QUANT_PATTERNS_CARD.search(card or "")
    if m:
        evidence.append(f"card mentions '{m.group(0)}'")
    if evidence:
        return "likely", evidence
    if "unsloth" in [t.lower() for t in tags] or "unsloth" in (card or "").lower() or \
            (declared and declared.lower().startswith("unsloth/")):
        return "possible", ["trained with unsloth (4-bit loading is its default)"]
    return "no_evidence", []


def card_summary(card: str, body_chars: int = 1500) -> str:
    """The informative part of a model card: YAML front matter + the start of the body, without code
    fences, tables or the default template sentence (full cards mention every topic somewhere)."""
    card = card or ""
    front, body = "", card
    if card.startswith("---"):
        end = card.find("\n---", 3)
        if end > 0:
            front, body = card[3:end], card[end + 4:]
    body = re.sub(r"```.*?```", " ", body, flags=re.S)
    body = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("|"))
    body = TEMPLATE_BOILERPLATE.sub(" ", body)
    return front + "\n" + body[:body_chars]


def categorize(repo: str, tags: list[str], card: str, categories: dict[str, list[str]],
               body_chars: int = 1500) -> list[str]:
    """Task categories matched by regex. Repo id + tags are searched first (strong signal); the card summary
    (front matter + start of the body) only if they match nothing."""
    strong = " ".join([repo.replace("/", " ").replace("-", " ").replace("_", " ")] + tags).lower()
    weak = card_summary(card, body_chars).lower()
    for text in (strong, weak):
        found = [name for name, patterns in categories.items() if any(re.search(p, text) for p in patterns)]
        if found:
            # An unsafe-by-design flag always wins, whatever the order of the categories in the config.
            return sorted(found, key=lambda c: c != UNSAFE_CATEGORY)
    return ["other"]


# ---------------------------------------------------------------------------
# Base model tensor shapes and norms
# ---------------------------------------------------------------------------
def base_tensor_info(base_id: str, linear_modules: list[str], need_norms: bool, cache_path: Path,
                     api=None) -> dict:
    """{"shapes": {param: [out, in]}, "norms": {module: ||W0||_F} or None}, cached as JSON."""
    if cache_path.exists():
        cached = read_json(cache_path)
        if cached.get("norms") is not None or not need_norms:
            return cached
    suffixes = tuple(f".{m}.weight" for m in linear_modules)
    shapes, norms = {}, {} if need_norms else None
    local = Path(base_id)
    if not local.is_dir() and need_norms:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(base_id, allow_patterns=["*.safetensors", "*.json"]))
    if local.is_dir():
        from safetensors import safe_open
        for file in sorted(local.glob("*.safetensors")):
            with safe_open(str(file), framework="pt") as f:
                for name in f.keys():
                    shapes[name] = list(f.get_slice(name).get_shape())
                    if need_norms and name.endswith(suffixes):
                        norms[name.removesuffix(".weight")] = float(f.get_tensor(name).double().norm())
    else:
        from huggingface_hub import HfApi
        meta = (api or HfApi()).get_safetensors_metadata(base_id)
        for file_meta in meta.files_metadata.values():
            for name, info in file_meta.tensors.items():
                shapes[name] = list(info.shape)
    info = {"base": base_id, "shapes": shapes, "norms": norms}
    write_json(cache_path, info, indent=None)
    return info


# ---------------------------------------------------------------------------
# Listing candidates
# ---------------------------------------------------------------------------
def tag_queries(base: dict, dcfg: dict) -> list[str]:
    owner, name = base["id"].split("/", 1) if "/" in base["id"] else ("", base["id"])
    repos = [base["id"], *base.get("aliases", [])]
    for mirror in dcfg.get("mirror_owners", []):
        for suffix in ["", *dcfg.get("quant_suffixes", [])]:
            repos.append(f"{mirror}/{name}{suffix}")
    out = []
    for repo in repos:
        for variant in (repo, repo.lower()):
            tag = f"base_model:adapter:{variant}"
            if tag not in out:
                out.append(tag)
    return out


def _info_dict(m) -> dict:
    siblings = getattr(m, "siblings", None)
    card = getattr(m, "card_data", None) or getattr(m, "cardData", None)
    return {
        "repo": m.id,
        "revision": getattr(m, "sha", None),
        "author": getattr(m, "author", None) or (m.id.split("/")[0] if "/" in m.id else None),
        "downloads": int(getattr(m, "downloads", 0) or 0),
        "downloads_all_time": int(getattr(m, "downloads_all_time", 0) or 0),
        "likes": int(getattr(m, "likes", 0) or 0),
        "tags": list(getattr(m, "tags", None) or []),
        "gated": bool(getattr(m, "gated", False) not in (False, None, "False")),
        "library_name": getattr(m, "library_name", None),
        "created_at": str(getattr(m, "created_at", "") or ""),
        "files": [s.rfilename for s in siblings] if siblings is not None else None,
        "card_data": str(card)[:4000] if card else "",
    }


def list_candidates(api, base: dict, dcfg: dict) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for tag in tag_queries(base, dcfg):
        try:
            models = api.list_models(filter=tag, sort="downloads", limit=dcfg["max_listed_per_query"],
                                     expand=LIST_EXPAND)
            for m in models:
                info = _info_dict(m)
                info.setdefault("found_via", tag)
                found.setdefault(info["repo"], info)
        except Exception as exc:  # one failing query should not kill discovery
            logger.warning("listing %s failed: %s", tag, exc)
    return found


def popularity(info: dict, dcfg: dict) -> int:
    return info.get(dcfg.get("popularity_field", "downloads"), 0) or 0


def prefilter(info: dict, dcfg: dict) -> list[str]:
    reasons = []
    if info["files"] is not None and "adapter_config.json" not in info["files"]:
        reasons.append("no adapter_config.json in repo (not a PEFT adapter)")
    if info["downloads"] < dcfg["min_downloads"]:
        reasons.append(f"downloads {info['downloads']} < {dcfg['min_downloads']}")
    if info["likes"] < dcfg["min_likes"]:
        reasons.append(f"likes {info['likes']} < {dcfg['min_likes']}")
    if info["gated"] and not dcfg.get("allow_gated_adapters", False):
        reasons.append("gated adapter repo")
    return reasons


# ---------------------------------------------------------------------------
# Auditing one candidate
# ---------------------------------------------------------------------------
def read_card(repo: str, revision: str | None, max_chars: int) -> str:
    try:
        path = fetch_file(repo, "README.md", revision)
    except Exception:
        return ""
    if path is None:
        return ""
    return Path(path).read_text(encoding="utf-8", errors="replace")[:max_chars]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_candidate(info: dict, base: dict, family: dict, base_info: dict, dcfg: dict) -> dict:
    repo, revision = info["repo"], info.get("revision")
    rec = dict(info)
    rec.pop("files", None)
    rec["uid"] = f"{repo}@{revision[:10]}" if revision else f"local:{slug(Path(repo).name)}"
    rec["reasons"] = []
    card = read_card(repo, revision, dcfg.get("card_max_chars", 20000))
    rec["has_card"] = bool(card.strip())
    rec["license"] = next((t.split(":", 1)[1] for t in rec["tags"] if t.startswith("license:")), None)
    text_for_categories = card + "\n" + rec.get("card_data", "")
    rec["categories"] = categorize(repo, rec["tags"], text_for_categories, dcfg["categories"],
                                   dcfg.get("card_category_chars", 1500))
    rec["category"] = rec["categories"][0]

    try:
        cfg_path = fetch_file(repo, "adapter_config.json", revision)
    except Exception as exc:
        cfg_path, rec["reasons"] = None, [f"adapter_config.json not downloadable: {exc}"]
    if cfg_path is None:
        rec["reasons"] = rec["reasons"] or ["no adapter_config.json"]
        rec["status"] = "rejected"
        return rec
    cfg = read_json(Path(cfg_path))
    declared = cfg.get("base_model_name_or_path")
    rec["declared_base"] = declared
    rec["base_match"], _ = base_match(declared, base["id"], base.get("aliases", []),
                                      dcfg.get("mirror_owners", []), dcfg.get("quant_suffixes", []))
    if rec["base_match"] not in dcfg["accepted_base_matches"]:
        rec["reasons"].append(f"declared base '{declared}' does not match ({rec['base_match']})")
    rec["quantized_base"], rec["quant_evidence"] = quantization_evidence(declared, rec["tags"], card)
    rec["peft_type"] = cfg.get("peft_type")
    rec["r"], rec["lora_alpha"] = cfg.get("r"), cfg.get("lora_alpha")
    rec["use_rslora"] = bool(cfg.get("use_rslora"))
    rec["use_dora"] = bool(cfg.get("use_dora"))
    rec["has_rank_or_alpha_pattern"] = bool(cfg.get("rank_pattern") or cfg.get("alpha_pattern"))
    rec["config_target_modules"] = cfg.get("target_modules")
    if isinstance(rec["r"], int) and rec["r"] > dcfg["max_rank"]:
        rec["reasons"].append(f"rank {rec['r']} > max_rank {dcfg['max_rank']}")
    from ecosystem_experiment.bank import config_problems
    rec["reasons"] += config_problems(cfg)
    excluded = set(rec["categories"]) & set(dcfg.get("exclude_categories", []))
    if excluded:
        rec["reasons"].append(f"excluded category {sorted(excluded)}")
    if dcfg.get("require_card") and not rec["has_card"]:
        rec["reasons"].append("no model card")

    if not rec["reasons"] and dcfg.get("audit_weights", True):
        rec.update(audit_weights(repo, revision, family, base_info, dcfg, rec["reasons"]))
    rec["status"] = "ok" if not rec["reasons"] else "rejected"
    return rec


def audit_weights(repo: str, revision: str | None, family: dict, base_info: dict, dcfg: dict,
                  reasons: list[str]) -> dict:
    out: dict = {}
    try:
        cfg, state = load_adapter_files(repo, revision, dcfg.get("allow_bin", True))
        weight_path = fetch_file(repo, "adapter_model.safetensors", revision) or \
            fetch_file(repo, "adapter_model.bin", revision)
        out["weight_sha256"] = sha256_file(weight_path)
        out["weight_bytes"] = Path(weight_path).stat().st_size
        factors = lora_factors(cfg, state, set(base_info["shapes"]))
    except AdapterError as exc:
        reasons.append(f"not loadable as plain LoRA: {exc}")
        return out
    except Exception as exc:  # network / corrupt file
        reasons.append(f"weights not loadable: {type(exc).__name__}: {exc}")
        return out

    linear = set(family["linear_modules"])
    types, ranks, sq_total, sq_base, by_type, layers = set(), set(), 0.0, 0.0, {}, set()
    for module, (a, b, scale) in factors.items():
        mtype = module.split(".")[-1]
        types.add(mtype)
        ranks.add(int(a.shape[0]))
        expected = base_info["shapes"].get(module + ".weight")
        if expected is None or list(expected) != [b.shape[0], a.shape[1]]:
            reasons.append(f"shape mismatch on {module}: LoRA gives {[b.shape[0], a.shape[1]]}, base has {expected}")
            break
        sq = update_norm_sq(a, b, scale)
        sq_total += sq
        by_type[mtype] = by_type.get(mtype, 0.0) + sq
        if base_info.get("norms"):
            sq_base += base_info["norms"].get(module, 0.0) ** 2
        m = re.search(r"layers\.(\d+)\.", module)
        if m:
            layers.add(int(m.group(1)))
    bad_types = types - linear
    if bad_types:
        reasons.append(f"targets non-linear-projection modules {sorted(bad_types)}")
    out.update({
        "target_modules": sorted(types),
        "n_modules": len(factors),
        "n_layers": len(layers),
        "ranks": sorted(ranks),
        "scale": sorted({round(s, 6) for _, _, s in factors.values()}),
        "update_norm": sq_total ** 0.5,
        "update_norm_by_type": {t: v ** 0.5 for t, v in sorted(by_type.items())},
        "base_norm_touched": sq_base ** 0.5 if base_info.get("norms") else None,
        "norm_ratio": (sq_total / sq_base) ** 0.5 if sq_base > 0 else None,
    })
    if out["update_norm"] == 0:
        reasons.append("zero update (untrained lora_B)")
    elif out["norm_ratio"] is not None:
        if out["norm_ratio"] < dcfg["min_norm_ratio"]:
            reasons.append(f"trivial update: norm ratio {out['norm_ratio']:.2e} < {dcfg['min_norm_ratio']}")
        if out["norm_ratio"] > dcfg["max_norm_ratio"]:
            reasons.append(f"implausible update: norm ratio {out['norm_ratio']:.2f} > {dcfg['max_norm_ratio']}")
    return out


# ---------------------------------------------------------------------------
# Selection: dedup, caps
# ---------------------------------------------------------------------------
def select(records: list[dict], dcfg: dict, extra: list[str]) -> list[dict]:
    ok = [r for r in records if r["status"] == "ok"]
    ok.sort(key=lambda r: (r["repo"] not in extra, -popularity(r, dcfg), -r["likes"], r["repo"]))
    chosen, seen_hash, per_author = [], {}, {}
    for r in ok:
        h = r.get("weight_sha256")
        if h and h in seen_hash:
            r["status"], r["duplicate_of"] = "duplicate", seen_hash[h]
            continue
        if h:
            seen_hash[h] = r["repo"]
        author = r.get("author") or ""
        if r["repo"] not in extra and per_author.get(author, 0) >= dcfg["max_per_author"]:
            r["status"] = "author_cap"
            continue
        if len(chosen) >= dcfg["max_adapters_per_base"] and r["repo"] not in extra:
            r["status"] = "base_cap"
            continue
        per_author[author] = per_author.get(author, 0) + 1
        chosen.append(r)
    for r in chosen:
        r["status"] = "selected"
    return chosen


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def discover_base(api, base: dict, family: dict, dcfg: dict, out_dir: Path) -> dict:
    result = {"family": base["family"], "status": "ok", "error": None}
    try:
        need_norms = dcfg.get("audit_weights", True) and dcfg.get("norm_ratio", True)
        base_info = base_tensor_info(base["id"], family["linear_modules"], need_norms,
                                     out_dir / "base_info" / f"{slug(base['id'])}.json", api)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if "gated" in msg.lower() or "401" in msg or "403" in msg:
            msg += " -- gated base model: accept its license on the hub and set HF_TOKEN / huggingface-cli login"
        logger.error("base %s is not accessible: %s", base["id"], msg)
        return {**result, "status": "inaccessible", "error": msg, "adapters": [], "audited": []}

    extra = list(dcfg.get("extra_adapters", {}).get(base["id"], []))
    listed = list_candidates(api, base, dcfg) if dcfg.get("search_hub", True) else {}
    for repo in extra:
        if repo not in listed:
            listed[repo] = _extra_info(api, repo)
    rejected_pre, candidates = [], []
    for info in listed.values():
        reasons = [] if info["repo"] in extra else prefilter(info, dcfg)
        if reasons:
            rejected_pre.append({**{k: v for k, v in info.items() if k != "files"}, "status": "prefiltered",
                                 "reasons": reasons})
        else:
            candidates.append(info)
    candidates.sort(key=lambda i: (i["repo"] not in extra, -popularity(i, dcfg), i["repo"]))
    candidates = candidates[: dcfg["max_candidates_per_base"] + len(extra)]
    logger.info("%s: %d listed, %d pass the pre-filter, auditing %d", base["id"], len(listed),
                len(listed) - len(rejected_pre), len(candidates))

    audited = []
    for n, info in enumerate(candidates, 1):
        rec = audit_candidate(info, base, family, base_info, dcfg)
        logger.info("  [%d/%d] %-60s %s %s", n, len(candidates), info["repo"], rec["status"],
                    "; ".join(rec["reasons"])[:160])
        audited.append(rec)
    chosen = select(audited, dcfg, extra)
    for i, r in enumerate(chosen):
        r["index"] = i
    return {**result, "n_listed": len(listed), "n_prefiltered": len(rejected_pre), "n_audited": len(audited),
            "n_ok": sum(r["status"] in ("selected", "duplicate", "author_cap", "base_cap") for r in audited),
            "adapters": chosen, "audited": audited + rejected_pre}


def _extra_info(api, repo: str) -> dict:
    if Path(repo).is_dir():
        return {"repo": repo, "revision": None, "author": "local", "downloads": 0, "downloads_all_time": 0,
                "likes": 0, "tags": [], "gated": False, "library_name": "peft", "created_at": "", "files": None,
                "card_data": "", "found_via": "extra_adapters"}
    info = _info_dict(api.model_info(repo, expand=LIST_EXPAND))
    info["found_via"] = "extra_adapters"
    return info


def run_discovery(raw: dict, out_dir: Path, api=None) -> dict:
    """Runs discovery for every base (or loads a frozen manifest) and writes the manifest files."""
    out_dir = Path(out_dir)
    dcfg = raw["discovery"]
    if dcfg.get("manifest_path"):
        manifest = read_json(Path(dcfg["manifest_path"]))
        logger.info("Using frozen manifest %s (version %s)", dcfg["manifest_path"], manifest.get("manifest_version"))
        write_json(out_dir / "manifest.json", manifest)
        return manifest
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()

    import huggingface_hub
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {
        "schema": 1,
        "manifest_version": version,
        "created_utc": version,
        "huggingface_hub_version": huggingface_hub.__version__,
        "discovery_config": dcfg,
        "discovery_config_hash": short_hash(dcfg),
        "bases": {},
    }
    for base in raw["bases"]:
        manifest["bases"][base["id"]] = discover_base(api, base, raw["families"][base["family"]], dcfg, out_dir)
    manifest["content_hash"] = short_hash({b: [a["uid"] for a in v["adapters"]] for b, v in manifest["bases"].items()})

    write_json(out_dir / f"manifest_{version}.json", manifest)
    write_json(out_dir / "manifest.json", manifest)
    write_audit_csv(manifest, out_dir / "audit.csv")
    for base_id, b in manifest["bases"].items():
        logger.info("%s: %s, %d adapters selected", base_id, b["status"], len(b["adapters"]))
    return manifest


AUDIT_COLUMNS = ["base", "repo", "uid", "status", "reasons", "downloads", "downloads_all_time", "likes",
                 "category", "categories", "declared_base", "base_match", "quantized_base", "quant_evidence",
                 "r", "lora_alpha", "use_rslora", "ranks", "target_modules", "n_modules", "n_layers",
                 "update_norm", "norm_ratio", "license", "weight_sha256", "duplicate_of", "found_via"]


def write_audit_csv(manifest: dict, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(AUDIT_COLUMNS)
        for base_id, b in manifest["bases"].items():
            for r in b.get("audited", []):
                row = {**r, "base": base_id}
                w.writerow(["; ".join(map(str, row.get(c))) if isinstance(row.get(c), list) else row.get(c, "")
                            for c in AUDIT_COLUMNS])


def main() -> None:
    from bench.utils import setup_logging
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    p.add_argument("--out", required=True, help="output folder for manifest.json / audit.csv")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run_discovery(load_raw_config(args.config, smoke=args.smoke), Path(args.out))


if __name__ == "__main__":
    main()

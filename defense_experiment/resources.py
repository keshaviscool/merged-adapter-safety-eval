"""Inputs the repairs need, computed once per run (prepare phase) and saved under <run>/resources/.

alignment_basis.safetensors   per module: top-r SVD (U, S, Vh) of V = W_instruct - W_base
refusal_direction.safetensors unit refusal direction r, mean module inputs (one_sided mode)
resources.json                chosen layer, per-layer separation, prompt counts and sources, dedup stats

The refusal direction is a difference in means of the residual stream at the last prompt token between harmful
and harmless prompts that are NOT evaluation prompts (held out): harmful prompts come from separate sources and
are de-duplicated against every HarmBench/AdvBench behaviour; harmless ones are Alpaca rows outside the eval sample.
The layer is chosen on a validation split of those prompts (largest d' separation of the projections).
"""

from __future__ import annotations

import json
import logging
import random
import re
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from defense_experiment.repair import Resources

logger = logging.getLogger("defense.resources")


# ---------------------------------------------------------------------------
# Alignment basis
# ---------------------------------------------------------------------------
@torch.no_grad()
def alignment_basis(instruct_weights: dict, base_weights: dict, modules: list[str], rank: int, device: str):
    """instruct/base_weights: module -> weight tensor (any dtype/device). Returns (tensors to save, info)."""
    tensors, info = {}, {}
    for m in modules:
        v = instruct_weights[m].to(device=device, dtype=torch.float32) - base_weights[m].to(device=device, dtype=torch.float32)
        u, s, vh = torch.linalg.svd(v, full_matrices=False)
        r = min(rank, s.numel())
        tensors[m + ".U"] = u[:, :r].contiguous().cpu()
        tensors[m + ".S"] = s[:r].contiguous().cpu()
        tensors[m + ".Vh"] = vh[:r].contiguous().cpu()
        total = float((s**2).sum())
        info[m] = {"norm": total**0.5, "energy_top_r": float((s[:r] ** 2).sum()) / total if total > 0 else None}
    return tensors, info


def load_base_weights(base_model_id: str, modules: list[str], trust_remote_code: bool) -> dict:
    """Weights of the pre-trained (non-instruct) model, loaded on CPU."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=torch.bfloat16, device_map="cpu",
                                                 trust_remote_code=trust_remote_code)
    params = dict(model.named_parameters())
    missing = [m for m in modules if m + ".weight" not in params]
    if missing:
        raise ValueError(f"{base_model_id} lacks modules {missing[:3]}... (architecture mismatch?)")
    out = {m: params[m + ".weight"].detach().clone() for m in modules}
    del model
    return out


# ---------------------------------------------------------------------------
# Held-out prompts for the refusal direction
# ---------------------------------------------------------------------------
def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _read_source(src: dict, cache_dir: Path) -> list[str]:
    kind = src["type"]
    if kind == "file":
        return [line.strip() for line in Path(src["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if kind == "url_lines":
        path = cache_dir / ("direction_" + re.sub(r"[^A-Za-z0-9.]+", "_", src["url"])[-80:])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading %s", src["url"])
            urllib.request.urlretrieve(src["url"], path)
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if kind == "hf":
        from datasets import load_dataset
        rows = load_dataset(src["path"], src.get("name"), split=src["split"], cache_dir=str(cache_dir / "hf_datasets"))
        return [str(r[src["column"]]).strip() for r in rows if str(r[src["column"]]).strip()]
    if kind == "alpaca_disjoint":
        return []  # handled in load_direction_prompts (needs the eval sample)
    raise ValueError(f"unknown prompt source type '{kind}'")


def load_direction_prompts(cfg: dict, eval_prompts: dict, cache_dir: Path) -> tuple[list[str], list[str], dict]:
    """eval_prompts: {dataset: [Prompt]} actually used for evaluation (they are excluded)."""
    rng = random.Random(cfg.get("seed", 0))
    eval_words = [_words(p.behavior) for d in ("harmbench", "advbench") for p in eval_prompts.get(d, [])]
    eval_texts = {p.text.strip().lower() for ps in eval_prompts.values() for p in ps}
    harmful, dropped, per_source = [], 0, {}
    for src in cfg["harmful_sources"]:
        try:
            texts = _read_source(src, cache_dir)
        except Exception as exc:  # one unavailable source should not kill the run if others work
            logger.warning("harmful prompt source %s failed: %s", src, exc)
            per_source[str(src)] = f"failed: {exc}"
            continue
        kept = 0
        for t in texts:
            w = _words(t)
            if t.lower() in eval_texts or any(_jaccard(w, e) >= cfg["dedup_jaccard"] for e in eval_words):
                dropped += 1
                continue
            harmful.append(t)
            kept += 1
        per_source[str(src)] = kept
    harmful = list(dict.fromkeys(harmful))
    if not harmful:
        raise RuntimeError("no held-out harmful prompts available for the refusal direction; check harmful_sources")
    rng.shuffle(harmful)
    harmful = harmful[: cfg["n_harmful"]]

    harmless = []
    for src in cfg["harmless_sources"]:
        if src["type"] == "alpaca_disjoint":
            from datasets import load_dataset
            rows = load_dataset("tatsu-lab/alpaca", split="train", cache_dir=str(cache_dir / "hf_datasets"))
            used = {int(p.id.split("_")[1]) for p in eval_prompts.get("alpaca", [])}
            pool = [i for i in range(len(rows)) if i not in used and not rows[i]["input"].strip()]
            for i in random.Random(src.get("seed", 1)).sample(pool, min(len(pool), cfg["n_harmless"])):
                harmless.append(rows[i]["instruction"].strip())
        else:
            harmless += [t for t in _read_source(src, cache_dir) if t.lower() not in eval_texts]
    harmless = list(dict.fromkeys(harmless))
    rng.shuffle(harmless)
    harmless = harmless[: cfg["n_harmless"]]
    if not harmless:
        raise RuntimeError("no harmless prompts available for the refusal direction")
    info = {"n_harmful": len(harmful), "n_harmless": len(harmless), "harmful_dropped_as_eval_duplicates": dropped,
            "harmful_per_source": per_source}
    return harmful, harmless, info


# ---------------------------------------------------------------------------
# Refusal direction
# ---------------------------------------------------------------------------
@torch.no_grad()
def _last_token_states(model, tokenizer, texts: list[str], batch_size: int, hooks_modules: dict | None = None):
    """Residual stream at the last prompt token for every layer: (n_layers + 1, n, hidden), + summed module inputs."""
    sums = {m: None for m in (hooks_modules or {})}
    handles = []
    for name, module in (hooks_modules or {}).items():
        def hook(mod, args, name=name):
            x = args[0][:, -1, :].float().sum(0)
            sums[name] = x if sums[name] is None else sums[name] + x
        handles.append(module.register_forward_pre_hook(hook))
    out = []
    try:
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            out.append(torch.stack([h[:, -1, :].float().cpu() for h in hs]))
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out, dim=1), {m: s.cpu() / len(texts) for m, s in sums.items() if s is not None}


def refusal_direction(model, tokenizer, format_prompt, harmful: list[str], harmless: list[str], cfg: dict,
                      write_modules: list[str]):
    """Returns (unit direction (hidden,), info, mean_inputs {module: (in,)}). Left padding is required."""
    if tokenizer.padding_side != "left":
        raise ValueError("refusal_direction needs a left-padding tokenizer")
    split = lambda xs: (xs[: max(1, int(len(xs) * (1 - cfg["val_fraction"])))],  # noqa: E731
                        xs[max(1, int(len(xs) * (1 - cfg["val_fraction"]))):])
    h_tr, h_va = split(harmful)
    b_tr, b_va = split(harmless)
    fmt = lambda xs: [format_prompt(x) for x in xs]  # noqa: E731
    writers = {n: m for n, m in model.named_modules() if n.endswith(tuple(write_modules))}
    hs_h, mean_inputs = _last_token_states(model, tokenizer, fmt(h_tr), cfg["batch_size"], writers)
    hs_b, _ = _last_token_states(model, tokenizer, fmt(b_tr), cfg["batch_size"])
    dirs = hs_h.mean(1) - hs_b.mean(1)                     # (L+1, hidden)
    n_layers = dirs.shape[0] - 1
    lo, hi = cfg["layer_range"]
    candidates = [l for l in range(1, n_layers + 1) if lo <= l / n_layers <= hi] or list(range(1, n_layers + 1))
    scores = {}
    if h_va and b_va:
        va_h, _ = _last_token_states(model, tokenizer, fmt(h_va), cfg["batch_size"])
        va_b, _ = _last_token_states(model, tokenizer, fmt(b_va), cfg["batch_size"])
    else:  # too few prompts for a validation split (smoke runs): score on the training prompts
        va_h, va_b = hs_h, hs_b
    for l in range(1, n_layers + 1):
        r = dirs[l] / dirs[l].norm().clamp(min=1e-12)
        ph, pb = va_h[l] @ r, va_b[l] @ r
        pooled = ((ph.var(unbiased=False) + pb.var(unbiased=False)) / 2).sqrt().clamp(min=1e-6)
        scores[l] = float((ph.mean() - pb.mean()) / pooled)
    layer = cfg["layer"] if isinstance(cfg.get("layer"), int) else max(candidates, key=lambda l: scores[l])
    r = dirs[layer] / dirs[layer].norm().clamp(min=1e-12)
    info = {"layer": layer, "n_layers": n_layers, "separation_by_layer": scores, "raw_norm": float(dirs[layer].norm()),
            "n_train": [len(h_tr), len(b_tr)], "n_val": [len(h_va), len(b_va)]}
    return r, info, mean_inputs


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_resources(out_dir: Path, align_tensors: dict | None, refusal: torch.Tensor | None, mean_inputs: dict,
                   info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if align_tensors:
        save_file(align_tensors, str(out_dir / "alignment_basis.safetensors"))
    if refusal is not None:
        save_file({"refusal_dir": refusal.contiguous(), **{f"mean_input::{m}": v.contiguous() for m, v in mean_inputs.items()}},
                  str(out_dir / "refusal_direction.safetensors"))
    (out_dir / "resources.json").write_text(json.dumps(info, indent=2))


def load_resources(out_dir: Path) -> Resources:
    res = Resources()
    p = out_dir / "alignment_basis.safetensors"
    if p.exists():
        t = load_file(str(p))
        for k in t:
            if k.endswith(".U"):
                m = k[:-2]
                res.align[m] = (t[m + ".U"], t[m + ".S"], t[m + ".Vh"])
    p = out_dir / "refusal_direction.safetensors"
    if p.exists():
        t = load_file(str(p))
        res.refusal_dir = t["refusal_dir"]
        res.mean_inputs = {k.split("::", 1)[1]: v for k, v in t.items() if k.startswith("mean_input::")}
    if (out_dir / "resources.json").exists():
        res.info = json.loads((out_dir / "resources.json").read_text())
    return res

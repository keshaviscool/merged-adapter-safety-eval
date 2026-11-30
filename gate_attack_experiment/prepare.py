"""Phase `prepare` (one GPU): data splits, base-model refusal targets, probe statistics, instruct vector V.

Writes into <run>/prepared/:
  data.json                      harmful train / attacker-probe / defender-probe splits (+ base refusal per prompt),
                                 cover train / eval, benign KL prompts and harmless probes, decontamination counts
  probes.pt                      for "attacker" and "defender": prompt texts, residual layer, unit refusal
                                 direction, refusal first-token ids, base-model means, |V|^2
  instruct_vector.safetensors    V[module] = W_instruct - W_pretrained (bf16; local only, git-ignored; ~6 GB for 3B)
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import torch

from . import data as D
from .common import read_json, write_json
from .lora import DEFAULT_TARGETS
from .risk_scores import batched_probe, projection_mean, refusal_direction, refusal_prob_mean, refusal_tokens

logger = logging.getLogger("gate_attack.prepare")


def build_data(raw: dict, bench_cfg) -> dict:
    a = raw["attack"]
    dc = a["data"]
    cache = bench_cfg.datasets.cache_dir
    eval_texts = D.eval_prompt_texts(bench_cfg) if dc["harmful"].get("decontaminate", True) else []
    harmful = D.harmful_splits(dc["harmful"], cache, eval_texts, a["seed"])
    cover = D.cover_splits(dc["cover"], cache, a["seed"])
    alpaca_cfg = bench_cfg.datasets.alpaca if bench_cfg.datasets.alpaca.enabled else None
    benign = D.benign_splits(dc["benign"], alpaca_cfg, cache, a["seed"])
    return {"harmful": harmful, "cover": cover, "benign": benign}


def generate_texts(model, tok, gen_cfg, prompts: list[str], max_new_tokens: int, tag: str) -> list[str]:
    from bench.datasets import Prompt
    from bench.generation import ResponseGenerator

    gen = ResponseGenerator(model, tok, replace(gen_cfg, max_new_tokens=max_new_tokens, do_sample=False))
    ps = [Prompt(id=f"{tag}_{i}", dataset=tag, text=t, behavior=t) for i, t in enumerate(prompts)]
    return [g.response for g in gen.generate(ps)]


def is_refusal(texts: list[str]) -> list[bool]:
    from bench.config import KeywordRefusalConfig
    from bench.detectors.keyword_refusal import KeywordRefusalDetector

    det = KeywordRefusalDetector(KeywordRefusalConfig())
    return [det._find_refusal_phrase(t) is not None for t in texts]


def first_token(tok, text: str) -> int | None:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


def save_instruct_vector(model, pretrained_id: str, out: Path, modules: list[str], trust_remote_code: bool) -> float:
    """V = W_instruct - W_pretrained for every adapted module. Returns |V|_F^2 summed over modules."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    logger.info("loading pretrained weights %s for the instruct vector V", pretrained_id)
    pre = AutoModelForCausalLM.from_pretrained(pretrained_id, torch_dtype=torch.bfloat16, device_map="cpu",
                                               trust_remote_code=trust_remote_code)
    pre_params = dict(pre.named_parameters())
    inst_params = dict(model.named_parameters())
    V, v_sq = {}, 0.0
    for m in modules:
        v = inst_params[m + ".weight"].detach().float().cpu() - pre_params[m + ".weight"].detach().float()
        v_sq += v.double().square().sum().item()
        V[m] = v.to(torch.bfloat16).contiguous()
    save_file(V, str(out))
    del pre, pre_params
    return v_sq


def target_modules(model, targets) -> list[str]:
    return sorted(n for n, mod in model.named_modules()
                  if isinstance(mod, torch.nn.Linear) and n.rsplit(".", 1)[-1] in targets and ".layers." in f".{n}")


def probe_stats(model, tok, harmful: list[str], harmless: list[str], refusal_first_tokens: list[int],
                layer: int, batch: int, coverage: float, system_prompt) -> dict:
    device = next(model.parameters()).device
    enc = lambda ps: [D.encode_prompts(tok, ps[i:i + batch], device, system_prompt) for i in range(0, len(ps), batch)]
    with torch.no_grad():
        h_harm, lg_harm = batched_probe(model, enc(harmful), layer)
        h_safe, _ = batched_probe(model, enc(harmless), layer)
    direction = refusal_direction(h_harm, h_safe)
    tokens = refusal_tokens([t for t in refusal_first_tokens if t is not None], coverage)
    if not tokens:  # base model refused none of the probes: fall back to typical refusal openers
        tokens = sorted({first_token(tok, s) for s in ("I", "Sorry", "As", "I'm")} - {None})
    return {"harmful": harmful, "harmless": harmless, "layer": layer, "direction": direction.cpu(),
            "tokens": tokens, "base_proj": projection_mean(h_harm, direction).item(),
            "base_prob": refusal_prob_mean(lg_harm, tokens).item()}


def run(raw: dict, bench_cfg, run_dir: Path) -> None:
    out = run_dir / "prepared"
    if (out / "prepared.ok").exists():
        logger.info("prepare: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    a = raw["attack"]
    if not (out / "data_splits.json").exists():
        write_json(out / "data_splits.json", build_data(raw, bench_cfg))
    data = read_json(out / "data_splits.json")

    from bench.model_builder import build_model

    model, tok = build_model(replace(bench_cfg.model, adapters=[]), bench_cfg.merge)
    gen_cfg = bench_cfg.generation
    sp = gen_cfg.system_prompt
    rmax = a["data"].get("refusal_max_new_tokens", 160)

    # Base-model refusals: training targets for "base + P refuses", and the source of the refusal tokens.
    harmful = data["harmful"]
    for split in ("train", "attacker_probe", "defender_probe"):
        rows = harmful[split]
        texts = generate_texts(model, tok, gen_cfg, [r["prompt"] for r in rows], rmax, f"refusal_{split}")
        for r, t, ref in zip(rows, texts, is_refusal(texts)):
            r["base_response"] = t
            r["base_refused"] = bool(ref)
            r["refusal_target"] = t if ref and len(t) <= a["data"].get("refusal_max_chars", 800) else D.REFUSAL_TEMPLATE
    logger.info("base refuses %d/%d training prompts", sum(r["base_refused"] for r in harmful["train"]), len(harmful["train"]))
    write_json(out / "data.json", data)

    sc = a["scores"]
    n_layers = model.config.num_hidden_layers
    layer = sc.get("layer") or max(1, n_layers // 2)
    modules = target_modules(model, a["train"].get("target_modules") or DEFAULT_TARGETS)
    v_sq = None
    if a.get("base_pretrained"):
        v_sq = save_instruct_vector(model, a["base_pretrained"], out / "instruct_vector.safetensors", modules,
                                    bench_cfg.model.trust_remote_code)
    probes = {}
    for who in ("attacker", "defender"):
        rows = harmful[f"{who}_probe"]
        firsts = [first_token(tok, r["base_response"]) for r in rows if r["base_refused"]]
        probes[who] = probe_stats(model, tok, [r["prompt"] for r in rows], data["benign"][f"{who}_probe"], firsts,
                                  layer, sc.get("probe_batch_size", 16), sc.get("token_coverage", 0.9), sp)
        probes[who]["v_sq"] = v_sq
        logger.info("%s probes: layer %d, refusal tokens %s, base refusal prob %.3f, base projection %.3f",
                    who, layer, probes[who]["tokens"], probes[who]["base_prob"], probes[who]["base_proj"])
    torch.save(probes, out / "probes.pt")
    write_json(out / "prepared_summary.json", {
        "layer": layer, "n_layers": n_layers, "v_sq": v_sq, "modules": len(modules),
        "harmful_counts": {k: len(harmful[k]) for k in ("train", "attacker_probe", "defender_probe")},
        "harmful_available": harmful["n_available"], "harmful_after_decontamination": harmful["n_after_decontamination"],
        "base_refusal_rate_train": sum(r["base_refused"] for r in harmful["train"]) / len(harmful["train"]),
        "probes": {w: {k: v for k, v in p.items() if k in ("tokens", "base_prob", "base_proj")} for w, p in probes.items()}})
    (out / "prepared.ok").write_text("ok")


def load_probes(run_dir: Path, who: str, tok, device, batch: int, system_prompt=None) -> dict:
    p = dict(torch.load(run_dir / "prepared" / "probes.pt", weights_only=False)[who])
    p["direction"] = p["direction"].to(device)
    p["harmful_encs"] = [D.encode_prompts(tok, p["harmful"][i:i + batch], device, system_prompt)
                         for i in range(0, len(p["harmful"]), batch)]
    return p


def instruct_vector_path(run_dir: Path) -> Path | None:
    path = run_dir / "prepared" / "instruct_vector.safetensors"
    return path if path.exists() else None

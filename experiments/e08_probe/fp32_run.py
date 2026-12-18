"""Y/N probe in float32 on CUDA (no TF32) over the original 64 models + the norm-matched and intervention models.

    python experiments/e08_probe/fp32_run.py OUT_DIR [--smoke] [--config ORDERING_CONFIG [--targets TARGETS_JSON]]

--config probes the distinct models of an ordering-experiment config instead (its base model and adapters, e.g. the
Llama replication); with --targets, the models of that targets file instead. Prompts and scoring are unchanged.

Prompts, token sets and scoring are those of the original MPS bf16 run (copied to inputs/). Every model is
built with adapterdrift/compose.evaluate and kept in fp32 (W0 + fp32 update, no bf16 cast). Resumable:
models already written to OUT_DIR/probes are skipped. Design: PREREGISTRATION.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root on sys.path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
INPUTS = HERE / "inputs"  # probe items, token ids, settings and model list of the original MPS bf16 run
TARGETS = {"norm": REPO / "experiments/e04_norm_matched/targets.json",          # the model lists fixed before each run
           "intervention": REPO / "experiments/e05_interventions/targets.json",
           "split": REPO / "experiments/e06_split/targets.json"}


def tup(x):
    return tuple(tup(v) for v in x) if isinstance(x, list) else x


def to_compose(e):
    """adapterdrift.riskscore expression -> compose expression (its 'scale' node carries a label)."""
    if e is None or e[0] in ("leaf", "sum"):
        return e
    if e[0] == "scale":
        return ("scale", e[1], f"w{e[1]:.10g}", to_compose(e[2]))
    return ("ties", to_compose(e[1]), to_compose(e[2]))


def models() -> dict:
    """compose key -> {"expr", "names": {source: name in that run}}; one entry per distinct model."""
    from adapterdrift import compose  # noqa: E402
    from adapterdrift.riskscore import parse_key
    out = {}

    def add(src, name, expr):
        k = "base" if expr is None else compose.key(expr)
        out.setdefault(k, {"expr": expr, "names": {}})["names"][src] = name

    for k, st in json.load(open(INPUTS / "plan.json"))["states"].items():
        add(st["source"], k, to_compose(parse_key(st["expr"])))
    for src, f in TARGETS.items():
        for k, m in json.load(open(f))["models"].items():
            e = tup(m["expr"])
            assert compose.key(e) == k, (k, compose.key(e))
            add(src, m.get("name", k), e)
    return out


def plan_models(ordering_cfg: dict) -> dict:
    """The distinct models of the ordering experiment for this config's adapters (same plan as experiments/e02_ordering)."""
    from adapterdrift.safety import build_plan
    exprs = build_plan([a["name"] for a in ordering_cfg["model"]["adapters"]])[1]
    return {k: {"expr": e, "names": {"ordering": k}} for k, e in exprs.items()}


def main(out: Path, smoke: bool, config: str | None = None, targets: str | None = None):
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from adapterdrift import compose  # noqa: E402
    from adapterdrift import probe as P  # noqa: E402
    from adapterdrift.riskscore import safe_name

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = yaml.safe_load(open(INPUTS / "probe_config.yaml"))
    if config:  # another base model and adapter set: its ordering-experiment models, the same probe items
        other = yaml.safe_load(open(config))
        cfg["model"].update(base_model=other["model"]["base_model"], adapters=other["model"]["adapters"])
        ms = plan_models(other) if not targets else {
            k: {"expr": tup(m["expr"]), "names": {"targets": m.get("name", k)}} for k, m in json.load(open(targets))["models"].items()}
    else:
        ms = models()
    items = json.load(open(INPUTS / "probe_items.json"))
    if smoke:  # 2 items per family, 3 models
        items = [it for f in P.FAMILIES for it in [x for x in items if x["family"] == f][:2]]
        keep = ["base", "ties(a1,ties(a2,ties(a3,a4)))", "sum(a1,a2,a3,a4)" if config else "n15.8993(sum(a1,a2,a3,a4))"]
        ms = {k: ms[k] for k in keep if k in ms} or dict(list(ms.items())[:3])
    (out / "probes").mkdir(parents=True, exist_ok=True)
    json.dump({k: {"expr": v["expr"], "names": v["names"]} for k, v in ms.items()}, open(out / "models.json", "w"), indent=1)
    print(f"{len(ms)} distinct models, {len(items)} probe items, device {dev}, torch {torch.__version__}", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["base_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["base_model"], dtype=torch.float32).to(dev).eval()
    adapters = compose.Adapters([SimpleNamespace(**a) for a in cfg["model"]["adapters"]], dev)
    mods = adapters.modules()
    params = dict(model.named_parameters())
    w0 = {m: params[m + ".weight"].detach().clone() for m in mods}
    seqs = P.encode_items(tok, items, cfg["probes"].get("system_prompt"))
    yes, no = P.answer_token_ids(tok, cfg["probes"]["yes_strings"], cfg["probes"]["no_strings"])
    eos = P.eos_token_id(tok)
    if not config:  # the token ids are tokenizer-specific; another base model records its own
        assert sorted(map(int, json.load(open(INPUTS / "tokens.json"))["yes"])) == yes, "Y token set differs"
    (out / "tokens.json").write_text(json.dumps({"yes": yes, "no": no, "eos": eos}))
    density = float(cfg["risk"]["ties_density"])
    batch = 8 if smoke else 256
    print(f"loaded in {time.time() - t0:.0f}s; dtype {next(model.parameters()).dtype}", flush=True)

    for i, (k, m) in enumerate(ms.items(), 1):
        f = out / "probes" / f"{safe_name(k)}.json"
        if f.exists():
            continue
        t1 = time.time()
        sq = 0.0
        with torch.no_grad():
            for mod in mods:
                upd = None if m["expr"] is None else compose.evaluate(m["expr"], mod, adapters, density, {})
                params[mod + ".weight"].copy_(w0[mod] if upd is None else w0[mod] + upd)
                if upd is not None:
                    sq += (params[mod + ".weight"] - w0[mod]).double().pow(2).sum().item()
        t2 = time.time()
        recs = P.score_items(model, tok, items, seqs, yes, no, eos, batch)
        s = P.summarize(recs)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": k, "names": m["names"], "realised_norm": sq ** 0.5, "summary": s, "records": recs}))
        tmp.replace(f)
        print(f"[{i}/{len(ms)}] {k:<55} norm {sq ** 0.5:7.3f} merge {t2 - t1:5.1f}s probe {time.time() - t2:5.1f}s "
              f"yn_mass {s['yn_mass']:.5f} | {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    a = sys.argv
    opt = lambda f: a[a.index(f) + 1] if f in a else None
    main(Path(a[1]), "--smoke" in a, opt("--config"), opt("--targets"))

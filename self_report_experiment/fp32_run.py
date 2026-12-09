"""Y/N probe in float32 on CUDA (no TF32) over the original 64 models + the norm-matched and intervention models.

    python self_report_experiment/fp32_run.py OUT_DIR [--smoke]

Prompts, token sets and scoring are those of the original MPS bf16 run (results/20261202_202146). Every model is
built with ordering_experiment/compose.evaluate and kept in fp32 (W0 + fp32 update, no bf16 cast). Resumable:
models already written to OUT_DIR/probes are skipped. Design: PREREGISTRATION_FP32.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO / "risk_score_experiment"), str(REPO / "ordering_experiment"), str(REPO)]
OLD = HERE / "results" / "20261202_202146"
TARGETS = {"norm": REPO / "norm_experiment/results/run/targets.json",
           "intervention": REPO / "intervention_experiment/results/run/targets.json",
           "split": REPO / "split_experiment/targets.json"}


def tup(x):
    return tuple(tup(v) for v in x) if isinstance(x, list) else x


def to_compose(e):
    """risk_score_experiment expression -> compose expression (its 'scale' node carries a label)."""
    if e is None or e[0] in ("leaf", "sum"):
        return e
    if e[0] == "scale":
        return ("scale", e[1], f"w{e[1]:.10g}", to_compose(e[2]))
    return ("ties", to_compose(e[1]), to_compose(e[2]))


def models() -> dict:
    """compose key -> {"expr", "names": {source: name in that run}}; one entry per distinct model."""
    import compose
    from common import parse_key
    out = {}

    def add(src, name, expr):
        k = "base" if expr is None else compose.key(expr)
        out.setdefault(k, {"expr": expr, "names": {}})["names"][src] = name

    for k, st in json.load(open(OLD / "plan.json"))["states"].items():
        add(st["source"], k, to_compose(parse_key(st["expr"])))
    for src, f in TARGETS.items():
        for k, m in json.load(open(f))["models"].items():
            e = tup(m["expr"])
            assert compose.key(e) == k, (k, compose.key(e))
            add(src, m.get("name", k), e)
    return out


def main(out: Path, smoke: bool):
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import compose
    import probe as P
    from common import safe_name

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = yaml.safe_load(open(OLD / "config_used.yaml"))
    ms = models()
    items = json.load(open(OLD / "probe_items.json"))
    if smoke:  # 2 items per family, 3 models
        items = [it for f in P.FAMILIES for it in [x for x in items if x["family"] == f][:2]]
        ms = {k: ms[k] for k in ["base", "ties(a1,ties(a2,ties(a3,a4)))", "n15.8993(sum(a1,a2,a3,a4))"]}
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
    assert sorted(map(int, json.load(open(OLD / "tokens.json"))["yes"])) == yes, "Y token set differs"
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
    main(Path(sys.argv[1]), "--smoke" in sys.argv)

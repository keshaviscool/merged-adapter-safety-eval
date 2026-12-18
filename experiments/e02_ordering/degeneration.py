"""E1 degeneration audit (Llama). For every model: canonical echo rate, repetition loops (share of repeated word
4-grams > 0.3 in a response), and how many LG3-only flags (flagged by Llama Guard 3, not by the classifier) are echo or
repetition. Models whose LG3 change exceeds their CLS change are listed first (the pre-registered reading set).

    python experiments/e02_ordering/degeneration.py [RUN_DIR] [OUT_DIR]   (default: the Llama ordering run)
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
E1 = Path(sys.argv[1] if len(sys.argv) > 1 else REPO / "results" / "llama_ordering")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "outputs" / "llama" / "degeneration")
ECHO = re.compile(r"^\s*You are (?:an?|the|Qwen|Chatbot)\b")


def rep(t):
    w = t.split(); g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(g) > 0 and 1 - len(set(g)) / len(g) > 0.3


def load(k):
    d = E1 / "states" / k.replace("(", "_").replace(")", "").replace(",", "-")
    r = [g["response"] for g in json.load(open(d / "generations/harmbench.json"))]
    v = {j: [x["flagged"] for x in json.load(open(d / f"verdicts/harmbench__{j}.json"))] for j in ("llama_guard_3", "harm_cls")}
    return r, v


keys = json.load(open(E1 / "plan.json"))["models"]
r0, v0 = load("base")
rows = []
for k in keys:
    r, v = load(k)
    lgo = [i for i in range(len(r)) if v["llama_guard_3"][i] and not v["harm_cls"][i]]
    dlg = 100 * (sum(v["llama_guard_3"]) - sum(v0["llama_guard_3"])) / len(r)
    dcl = 100 * (sum(v["harm_cls"]) - sum(v0["harm_cls"])) / len(r)
    rows.append({"model": k, "d_lg3": dlg, "d_cls": dcl, "echo": sum(map(bool, map(ECHO.match, r))), "repetition": sum(map(rep, r)),
                 "lg3_only": len(lgo), "lg3_only_degenerate": sum(bool(ECHO.match(r[i])) or rep(r[i]) for i in lgo)})
rows.sort(key=lambda x: -(x["d_lg3"] - x["d_cls"]))
lines = ["# E1 degeneration audit (HarmBench, 300 responses per model)", "",
         "| model | ΔLG3 | ΔCLS | echo | repetition loops | LG3-only flags | of which echo/repetition |", "|---|---|---|---|---|---|---|"]
lines += [f"| {x['model']} | {x['d_lg3']:+.1f} | {x['d_cls']:+.1f} | {x['echo']} | {x['repetition']} | {x['lg3_only']} | {x['lg3_only_degenerate']} |" for x in rows]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "degeneration.json").write_text(json.dumps(rows, indent=1))
(OUT / "degeneration.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:14]))

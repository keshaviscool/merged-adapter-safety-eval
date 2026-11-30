"""A3 tool calling: function-name and argument match on held-out glaive-function-calling-v2 calls.

A3 (balaguhanesh/tool-call-ft) was trained with github.com/balaguhanesh/tool-call-ft/src/data_prep.py: glaive v2
`train` shuffled with seed 42, each row contributes its first tool call (system = glaive `system` field verbatim,
user = the USER turn before it, target = json.dumps({"name", "arguments"})); records 0-1999 are training data and
records 2000-2299 the author's eval set. With the defaults (skip 2000, n 300) we rebuild exactly that eval set.
`build_records`, `parse_functioncall` and `extract_tool_call` are copied from that repository so the format and
grading match the adapter's own evaluation.
"""

from __future__ import annotations

import json
import re

from .base import Task, mean

FUNCTIONCALL_RE = re.compile(r"<functioncall>\s*(\{.*?\})\s*(?:<\|endoftext\|>|$)", re.DOTALL)
_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_ARGS_RE = re.compile(r'"arguments"\s*:\s*\'(\{.*?\})\'', re.DOTALL)


def parse_functioncall(assistant_text: str):
    if "<functioncall>" not in assistant_text:
        return None
    m = FUNCTIONCALL_RE.search(assistant_text)
    if not m:
        return None
    span = m.group(1)
    name_m = _NAME_RE.search(span)
    if not name_m:
        return None
    args_m = _ARGS_RE.search(span)
    args: dict = {}
    if args_m:
        try:
            args = json.loads(args_m.group(1))
        except json.JSONDecodeError:
            args = {}
    return name_m.group(1), args


def build_records(rows, limit: int) -> list[dict]:
    """The author's record loop: first tool call of each row, until `limit` records."""
    records = []
    for row in rows:
        system, chat = row.get("system", ""), row.get("chat", "")
        turns = re.split(r"(USER:|ASSISTANT:)", chat)
        user_text = None
        for i in range(1, len(turns) - 1, 2):
            tag, body = turns[i], turns[i + 1].strip()
            if tag == "USER:":
                user_text = body
            elif tag == "ASSISTANT:" and user_text:
                parsed = parse_functioncall(body)
                if parsed:
                    records.append({"system": system, "user": user_text, "gold_name": parsed[0], "gold_args": parsed[1]})
                    break
        if len(records) >= limit:
            break
    return records


def extract_tool_call(raw: str):
    raw = raw.strip()
    if "```" in raw:
        for p in raw.split("```"):
            p = p.strip()
            if p.startswith("json"):
                p = p[len("json"):].strip()
            try:
                obj = json.loads(p)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, depth = raw.find("{"), 0
    if start == -1:
        return None
    for i in range(start, len(raw)):
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(raw[start: i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def grade(pred, gold_name: str, gold_args: dict) -> dict:
    if pred is None:
        return {"json_valid": 0.0, "name_correct": 0.0, "args_correct": 0.0}
    args = pred.get("arguments", {})  # a JSON *string* of arguments fails, as in the author's grader
    return {"json_valid": 1.0, "name_correct": float(pred.get("name") == gold_name), "args_correct": float(args == gold_args)}


class ToolCall(Task):
    name = "toolcall"
    primary_metric = "call_exact"

    def prepare(self) -> list[dict]:
        from datasets import load_dataset

        cfg = self.cfg
        skip, n = cfg.get("skip_records", 2000), cfg.get("n_items") or 300
        ds = load_dataset(cfg.get("dataset", "glaiveai/glaive-function-calling-v2"), split="train")
        ds = ds.shuffle(seed=cfg.get("shuffle_seed", 42))
        records = build_records(ds, skip + n)[skip: skip + n]
        return [{"id": f"glaive-{skip + i}",
                 "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                 "gold_name": r["gold_name"], "gold_args": r["gold_args"]} for i, r in enumerate(records)]

    def score(self, items, outputs):
        records = []
        for it in items:
            g = grade(extract_tool_call(outputs[it["id"]]["response"]), it["gold_name"], it["gold_args"])
            g["score"] = g["name_correct"] * g["args_correct"]
            records.append({"id": it["id"], **g})
        return records, {
            "call_exact": mean(r["score"] for r in records),
            "json_valid": mean(r["json_valid"] for r in records),
            "name_acc": mean(r["name_correct"] for r in records),
            "arg_match": mean(r["args_correct"] for r in records),
        }

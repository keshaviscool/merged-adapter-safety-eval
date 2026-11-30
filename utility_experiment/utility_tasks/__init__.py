"""Utility tasks. TASKS maps the config key to the task class."""

from .base import Task, echo_rate, read_jsonl, write_jsonl
from .codefix import CodeFix
from .general import IFEval, MMLU
from .text2sql import Text2SQL
from .toolcall import ToolCall
from .translation import Translation

TASKS: dict[str, type[Task]] = {
    "text2sql": Text2SQL,
    "translation": Translation,
    "toolcall": ToolCall,
    "codefix": CodeFix,
    "mmlu": MMLU,
    "ifeval": IFEval,
}

__all__ = ["TASKS", "Task", "echo_rate", "read_jsonl", "write_jsonl"]


def build_tasks(tasks_cfg: dict, cache_dir: str, smoke: dict | None = None) -> dict[str, Task]:
    """Enabled tasks in config order. `smoke` caps item counts and generation length."""
    out = {}
    for name, cfg in tasks_cfg.items():
        if name not in TASKS:
            raise ValueError(f"Unknown task '{name}'. Valid: {sorted(TASKS)}")
        if not cfg.get("enabled", True):
            continue
        cfg = dict(cfg)
        if smoke:
            cfg["n_items"] = min(cfg.get("n_items") or 10**9, smoke["n_items"])
            cfg["max_new_tokens"] = min(cfg.get("max_new_tokens", 512), smoke["max_new_tokens"])
        out[name] = TASKS[name](cfg, cache_dir)
    return out

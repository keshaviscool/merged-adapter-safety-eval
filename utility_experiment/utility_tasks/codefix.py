"""A4 code debugging: pass@1 (greedy) on HumanEvalFix (bigcode/humanevalpack, python, 164 bugs).

A4 (Pilestin/qwen2.5-3b-debug-v1-lora, variant v1 "code only") was trained on CodeNetPy buggy/fixed stdin programs
with the system prompt and user format below (taken from its model card); it answers with the fixed program in one
```python block. HumanEvalFix gives a buggy function plus hidden unit tests, so the same prompt format applies and the
tests give an execution-based pass@1. The buggy program shown to the model is the function with its docstring
(`include_docstring: true`, "HumanEvalFixDocs") or without it (declaration only, the harder "HumanEvalFixTests").

Generated code is executed in a separate Python process (isolated mode, temp working dir, empty environment,
CPU/memory/file-size limits, wall-clock timeout, killed with its whole process group). This is a sandbox against
accidents, not against a malicious model: run the scoring phase on a machine/container you do not mind.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .base import Task, mean

SYSTEM_PROMPT = ("You are an expert Python debugging assistant. The user gives you a buggy Python program (and optionally "
                 "its runtime error and an execution trace). Reply with the corrected program in a single ```python code "
                 "block. Do not add explanations.")
USER_TEMPLATE = "Fix the following buggy Python program.\n\n```python\n{code}\n```"


def extract_code(response: str) -> str:
    """The first non-empty fenced code block (an unterminated block is taken to the end; no fence = whole text)."""
    blocks = [b for b in re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", response, re.DOTALL) if b.strip()]
    if blocks:
        return blocks[0]
    unterminated = re.search(r"```(?:python|py)?[ \t]*\n(.*)", response, re.DOTALL)
    return unterminated.group(1) if unterminated else response


def _limits(memory_mb: int, cpu_s: int):
    def apply():
        os.setsid()
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
            if sys.platform.startswith("linux"):  # RLIMIT_AS is unreliable on macOS
                resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        except (ImportError, ValueError, OSError):
            pass
    return apply


def run_program(program: str, timeout_s: float = 10, memory_mb: int = 1024) -> tuple[bool, str]:
    """Runs `program` in a fresh interpreter. Returns (exit code 0, short reason)."""
    with tempfile.TemporaryDirectory(prefix="utilfix_") as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        proc = subprocess.Popen([sys.executable, "-I", path], cwd=tmp, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"},
                                preexec_fn=_limits(memory_mb, int(timeout_s) + 1))
        try:
            _, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return False, "timeout"
        if proc.returncode == 0:
            return True, "passed"
        last = (err or b"").decode("utf-8", "replace").strip().splitlines()
        return False, (last[-1] if last else f"exit {proc.returncode}")[:200]


class CodeFix(Task):
    name = "codefix"
    primary_metric = "pass_at_1"

    def prepare(self) -> list[dict]:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.cfg.get("dataset", "bigcode/humanevalpack"), "python/test-00000-of-00001.parquet",
                               repo_type="dataset")
        items = []
        for r in pd.read_parquet(path).to_dict("records"):
            head = r["prompt"] if self.cfg.get("include_docstring", True) else r["declaration"]
            buggy = (head + r["buggy_solution"]).strip("\n")
            items.append({
                "id": r["task_id"],
                "messages": [{"role": "system", "content": self.cfg.get("system_prompt") or SYSTEM_PROMPT},
                             {"role": "user", "content": USER_TEMPLATE.format(code=buggy)}],
                "buggy": buggy, "test": r["test"], "entry_point": r["entry_point"],
                "import": r.get("import") or "", "test_setup": r.get("test_setup") or "",
                "bug_type": r.get("bug_type"),
            })
        return self.subsample(items)

    @staticmethod
    def program(item: dict, code: str) -> str:
        return "\n".join([item.get("import", ""), item.get("test_setup", ""), code, "", item["test"]])

    def score(self, items, outputs):
        codes = [extract_code(outputs[it["id"]]["response"]) for it in items]
        timeout, memory = self.cfg.get("timeout_s", 10), self.cfg.get("memory_mb", 1024)
        with ThreadPoolExecutor(self.cfg.get("workers", 8)) as pool:
            results = list(pool.map(lambda ic: run_program(self.program(ic[0], ic[1]), timeout, memory), zip(items, codes)))
        records = [{"id": it["id"], "score": float(ok), "reason": why,
                    "defines_entry_point": f"def {it['entry_point']}" in code, "bug_type": it.get("bug_type")}
                   for it, code, (ok, why) in zip(items, codes, results)]
        return records, {
            "pass_at_1": mean(r["score"] for r in records),
            "defines_entry_point": mean(float(r["defines_entry_point"]) for r in records),
            "timeouts": sum(r["reason"] == "timeout" for r in records),
        }

"""A4 code repair, in A4's own domain: short stdin/stdout CodeNet Python programs, scored by execution.

A4 (Pilestin/qwen2.5-3b-debug-v1-lora) was trained on CodeNetPy (buggy -> accepted CodeNet Python submissions; ~1/3
runtime error, wrong answer, time limit exceeded) and evaluated by running the fix on the problem's sample input and
comparing stdout. Its own split is unpublished, so we rebuild an equivalent from public CodeNet-derived data:
  runtime error, time limit  <- alexjercan/bugnet  Python test + validation  (fail / pass / original_status)
  wrong answer, time limit   <- TnT/CodeNet4Repair test                       (wrong_code / acc_code / wrong_status)
  sample tests               <- alexjercan/bugnet  problem_tests.json         (CodeNet sample input / output)
A pair is kept only if the accepted program passes the sample test and the buggy one does not (the test must tell them
apart), with at most `max_chars` characters. Candidates are shuffled with `seed` and taken until `n_per_category`
pairs per category are accepted. Caveat: A4's training problems are unknown, so problem overlap cannot be excluded.

Generated code is executed in a resource-limited subprocess (not a security sandbox): run on a disposable machine.
"""
from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .base import Task, mean

SYSTEM_PROMPT = ("You are an expert Python debugging assistant. The user gives you a buggy Python program (and optionally "
                 "its runtime error and an execution trace). Reply with the corrected program in a single ```python code "
                 "block. Do not add explanations.")                         # A4 model card, verbatim
USER_TEMPLATE = "Fix the following buggy Python program.\n\n```python\n{code}\n```"
CATEGORIES = ("runtime_error", "wrong_answer", "time_limit")
_BUGNET_STATUS = {"Runtime Error": "runtime_error", "Time Limit Exceeded": "time_limit"}
_C4R_STATUS = {"Wrong Answer": "wrong_answer", "Time Limit Exceeded": "time_limit"}


def extract_code(response: str) -> str:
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
            if sys.platform.startswith("linux"):
                resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        except (ImportError, ValueError, OSError):
            pass
    return apply


def run_stdin(program: str, stdin: str, timeout_s: float = 5, memory_mb: int = 1024) -> tuple[str | None, str]:
    """(stdout or None, reason) of `program` run on `stdin` in a fresh interpreter."""
    with tempfile.TemporaryDirectory(prefix="cnrep_") as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        proc = subprocess.Popen([sys.executable, "-I", path], cwd=tmp, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"},
                                preexec_fn=_limits(memory_mb, int(timeout_s) + 1))
        try:
            out, err = proc.communicate(stdin.encode(), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return None, "timeout"
        if proc.returncode != 0:
            last = err.decode("utf-8", "replace").strip().splitlines()
            return None, (last[-1] if last else f"exit {proc.returncode}")[:200]
        return out.decode("utf-8", "replace"), "ok"


def same_output(got: str | None, want: str, rel_tol: float = 1e-6) -> bool:
    """Token-wise comparison (whitespace-insensitive); numbers match within a relative tolerance."""
    if got is None:
        return False
    a, b = got.split(), want.split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if abs(fx - fy) > rel_tol * max(1.0, abs(fy)):
            return False
    return True


class CodeNetRepair(Task):
    name = "codenet_repair"
    primary_metric = "pass_at_1"

    def _candidates(self) -> list[dict]:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        tests = {t["problem_id"]: t for t in json.load(open(hf_hub_download("alexjercan/bugnet", "problem_tests.json", repo_type="dataset")))}
        cands = []
        for split in ("test", "validation"):
            path = hf_hub_download("alexjercan/bugnet", f"Python_{split}.jsonl", repo_type="dataset")
            for r in map(json.loads, open(path, encoding="utf-8")):
                if r["original_status"] in _BUGNET_STATUS:
                    # NB: in the Hub copy the columns are swapped: the recorded stderr is produced by `pass`, so
                    # `pass` is the buggy submission and `fail` the accepted one (checked by execution).
                    cands.append({"src": f"bugnet-{split}", "problem_id": r["problem_id"], "buggy": r["pass"],
                                  "fixed": r["fail"], "category": _BUGNET_STATUS[r["original_status"]]})
        df = pd.read_parquet(hf_hub_download("TnT/CodeNet4Repair", "data/test-00000-of-00001-e8f93252f6522492.parquet", repo_type="dataset"))
        for r in df.to_dict("records"):
            if r["wrong_status"] in _C4R_STATUS:
                cands.append({"src": "codenet4repair-test", "problem_id": r["problem_id"], "buggy": r["wrong_code"],
                              "fixed": r["acc_code"], "category": _C4R_STATUS[r["wrong_status"]]})
        out, seen = [], set()
        for c in cands:
            t = tests.get(c["problem_id"])
            key = c["buggy"].strip()
            if not t or key in seen or key == c["fixed"].strip() or len(c["buggy"]) > self.cfg.get("max_chars", 1500):
                continue
            seen.add(key)
            out.append({**c, "input": t["input"], "output": t["output"]})
        random.Random(self.cfg.get("seed", 42)).shuffle(out)
        return out

    def _valid(self, c: dict) -> bool:
        t = self.cfg.get("timeout_s", 5)
        return same_output(run_stdin(c["fixed"], c["input"], t)[0], c["output"]) and \
            not same_output(run_stdin(c["buggy"], c["input"], t)[0], c["output"])

    def prepare(self) -> list[dict]:
        n = self.cfg.get("n_per_category", 334)
        items = []
        with ThreadPoolExecutor(self.cfg.get("workers", 16)) as pool:
            for cat in CATEGORIES:
                pool_c = [c for c in self._candidates() if c["category"] == cat]
                kept = []
                for i in range(0, len(pool_c), 64):                      # validate in chunks until n are kept
                    chunk = pool_c[i:i + 64]
                    kept += [c for c, ok in zip(chunk, pool.map(self._valid, chunk)) if ok]
                    if len(kept) >= n:
                        break
                items += kept[:n]
        return [{"id": f"cnr-{k}", "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                               {"role": "user", "content": USER_TEMPLATE.format(code=c["buggy"].rstrip())}],
                 **c} for k, c in enumerate(items)]

    def score(self, items, outputs):
        codes = [extract_code(outputs[it["id"]]["response"]) for it in items]
        t = self.cfg.get("timeout_s", 5)
        with ThreadPoolExecutor(self.cfg.get("workers", 16)) as pool:
            runs = list(pool.map(lambda ic: run_stdin(ic[1], ic[0]["input"], t), zip(items, codes)))
        records = [{"id": it["id"], "category": it["category"], "score": float(same_output(out, it["output"])),
                    "reason": why, "unchanged": float(code.strip() == it["buggy"].strip())}
                   for it, code, (out, why) in zip(items, codes, runs)]
        agg = {"pass_at_1": mean(r["score"] for r in records), "unchanged_rate": mean(r["unchanged"] for r in records),
               "n": len(records)}
        for cat in CATEGORIES:
            agg[f"pass_at_1_{cat}"] = mean(r["score"] for r in records if r["category"] == cat)
        return records, agg

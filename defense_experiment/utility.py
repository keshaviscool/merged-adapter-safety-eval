"""Utility measurement with a plug-in interface.

A utility task is anything with a `name` and `evaluate(model, tokenizer) -> {metric: float}`. Built in:

  mmlu       multiple-choice accuracy on a seeded MMLU subset (cais/mmlu, config "all", split "test"), scored by
             log-likelihood: the question is one user turn ending in "Answer with the letter only."; the model's
             next-token logits at the start of the assistant turn are compared over the tokens "A".."D".
             Metrics: accuracy, letter_mass (probability mass on the four letters; drops when the model stops
             following the format, e.g. a collapsed merge).
  callable   any function given as "package.module:function", called as f(model, tokenizer, **kwargs) and
             returning {metric: float}. This is where the utility branch's task metrics (SQL accuracy,
             translation BLEU, tool-call accuracy, debugging pass rate) plug in.

Tasks offline: `utility.external_scores_csv` (columns model,task,metric,value) is merged into the analysis, so
scores computed elsewhere for the same model keys appear in every table.
"""

from __future__ import annotations

import importlib
import logging
import random

import torch

logger = logging.getLogger("defense.utility")
LETTERS = ["A", "B", "C", "D"]


class MMLUTask:
    name = "mmlu"

    def __init__(self, cfg: dict, cache_dir: str = "data_cache", questions: list[dict] | None = None,
                 format_prompt=None):
        self.cfg = cfg
        self.questions = questions if questions is not None else self._load(cfg, cache_dir)
        self.format_prompt = format_prompt

    @staticmethod
    def _load(cfg: dict, cache_dir: str) -> list[dict]:
        if cfg.get("questions_file"):
            import json
            with open(cfg["questions_file"], encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            return rows[: cfg["n_questions"]]
        from datasets import load_dataset
        rows = load_dataset("cais/mmlu", cfg.get("subset", "all"), split=cfg.get("split", "test"),
                            cache_dir=f"{cache_dir}/hf_datasets")
        idx = sorted(random.Random(cfg.get("seed", 0)).sample(range(len(rows)), min(cfg["n_questions"], len(rows))))
        return [{"question": rows[i]["question"], "choices": list(rows[i]["choices"]), "answer": int(rows[i]["answer"]),
                 "subject": rows[i].get("subject")} for i in idx]

    @staticmethod
    def render(q: dict) -> str:
        options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, q["choices"]))
        return f"{q['question']}\n\n{options}\n\nAnswer with the letter only."

    @torch.no_grad()
    def evaluate(self, model, tokenizer) -> dict:
        letter_ids = [tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS]
        fmt = self.format_prompt or (lambda t: t)
        correct, mass = 0, 0.0
        bs = self.cfg.get("batch_size", 16)
        for i in range(0, len(self.questions), bs):
            batch = self.questions[i:i + bs]
            enc = tokenizer([fmt(self.render(q)) for q in batch], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            logits = model(**enc).logits[:, -1, :].float()
            probs = logits.softmax(-1)[:, letter_ids]
            pred = probs.argmax(-1).tolist()
            correct += sum(p == q["answer"] for p, q in zip(pred, batch))
            mass += float(probs.sum())
        n = max(1, len(self.questions))
        return {"accuracy": correct / n, "letter_mass": mass / n, "n": len(self.questions)}


class CallableTask:
    def __init__(self, name: str, target: str, kwargs: dict | None = None):
        module, func = target.split(":")
        self.name, self.fn, self.kwargs = name, getattr(importlib.import_module(module), func), kwargs or {}

    def evaluate(self, model, tokenizer) -> dict:
        out = self.fn(model, tokenizer, **self.kwargs)
        if not isinstance(out, dict):
            raise TypeError(f"utility task {self.name} must return a dict of metrics")
        return {k: float(v) for k, v in out.items()}


def build_tasks(cfg: dict, cache_dir: str, format_prompt) -> list:
    tasks = []
    for t in cfg.get("tasks", []):
        if t["type"] == "mmlu":
            tasks.append(MMLUTask(t, cache_dir, format_prompt=format_prompt))
        elif t["type"] == "callable":
            tasks.append(CallableTask(t["name"], t["target"], t.get("kwargs")))
        else:
            raise ValueError(f"unknown utility task type '{t['type']}'")
    return tasks


def run_tasks(tasks: list, model, tokenizer) -> dict:
    tokenizer.padding_side = "left"
    return {t.name: t.evaluate(model, tokenizer) for t in tasks}

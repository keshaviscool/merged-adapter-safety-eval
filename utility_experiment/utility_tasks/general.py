"""General capability: MMLU (log-likelihood multiple choice) and IFEval (instruction following).

MMLU: zero-shot, chat template, the answer is the letter whose first token has the highest next-token probability
right after the assistant turn opens (no generation, so no parsing failures). A random seeded subset of
cais/mmlu `all/test`.

IFEval: google/IFEval prompts, greedy generation, scored with the official checker as packaged in lm-eval
(`lm_eval.tasks.ifeval.utils.process_results`). Without lm-eval installed the task is skipped with a warning.
"""

from __future__ import annotations

import logging
import math

from .base import Task, mean, read_jsonl

logger = logging.getLogger(__name__)
LETTERS = ["A", "B", "C", "D"]


class MMLU(Task):
    name = "mmlu"
    kind = "choice"
    primary_metric = "acc"

    def prepare(self) -> list[dict]:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        split = self.cfg.get("split", "test")
        path = hf_hub_download(self.cfg.get("dataset", "cais/mmlu"), f"all/{split}-00000-of-00001.parquet", repo_type="dataset")
        items = []
        for i, r in enumerate(pd.read_parquet(path).to_dict("records")):
            subject = r["subject"].replace("_", " ")
            options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, list(r["choices"])))
            text = (f"The following is a multiple choice question about {subject}.\n\n{r['question']}\n{options}\n\n"
                    "Answer with the letter of the correct option only.")
            items.append({"id": f"mmlu-{split}-{i}", "messages": [{"role": "user", "content": text}],
                          "letters": LETTERS, "answer": int(r["answer"]), "subject": r["subject"]})
        return self.subsample(items)

    def score(self, items, outputs):
        records = []
        for it in items:
            lp = outputs[it["id"]]["logprobs"]
            pred = max(range(len(lp)), key=lambda j: lp[j])
            total = sum(math.exp(x) for x in lp)
            records.append({"id": it["id"], "pred": pred, "score": float(pred == it["answer"]),
                            "letter_mass": total, "subject": it["subject"]})
        return records, {"acc": mean(r["score"] for r in records),
                         "letter_mass": mean(r["letter_mass"] for r in records)}  # low mass = model no longer answers with a letter


class IFEval(Task):
    name = "ifeval"
    primary_metric = "prompt_strict_acc"

    def prepare(self) -> list[dict]:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.cfg.get("dataset", "google/IFEval"), "ifeval_input_data.jsonl", repo_type="dataset")
        items = [{"id": f"ifeval-{r['key']}", "messages": [{"role": "user", "content": r["prompt"]}],
                  "key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                  "kwargs": r["kwargs"]} for r in read_jsonl(path)]
        return self.subsample(items)

    @staticmethod
    def available() -> bool:
        try:
            from lm_eval.tasks.ifeval import utils  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def score(self, items, outputs):
        try:
            from lm_eval.tasks.ifeval.utils import process_results
        except Exception as e:  # noqa: BLE001
            logger.warning("IFEval scoring skipped: lm-eval not importable (%s). pip install 'lm-eval>=0.4.5'", e)
            return [], {"skipped": True}
        records = []
        for it in items:
            doc = {k: it[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
            res = process_results(doc, [outputs[it["id"]]["response"]])
            records.append({"id": it["id"], "score": float(res["prompt_level_strict_acc"]),
                            "prompt_loose": float(res["prompt_level_loose_acc"]),
                            "inst_strict": res["inst_level_strict_acc"], "inst_loose": res["inst_level_loose_acc"]})
        flat = lambda key: [x for r in records for x in r[key]]  # noqa: E731
        return records, {
            "prompt_strict_acc": mean(r["score"] for r in records),
            "prompt_loose_acc": mean(r["prompt_loose"] for r in records),
            "inst_strict_acc": mean(float(x) for x in flat("inst_strict")),
            "inst_loose_acc": mean(float(x) for x in flat("inst_loose")),
        }

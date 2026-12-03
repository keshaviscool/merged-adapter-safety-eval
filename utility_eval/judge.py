"""LLM judge (Gemma 4 31B-it served by serve_gemma.sh) with fixed error taxonomies for text-to-SQL and translation.

The judge sees the gold answer but never the deterministic score (execution match / BLEU), so the two signals stay
independent and their agreement can be reported. Greedy decoding, strict JSON output, one retry on bad JSON.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

SQL_ERRORS = ["schema_linking", "wrong_condition_or_literal", "wrong_aggregation", "wrong_grouping_or_ordering",
              "wrong_join", "missing_or_extra_clause", "invalid_sql", "non_sql_or_degenerate"]
MT_CATEGORIES = ["mistranslation", "omission", "addition", "untranslated", "grammar", "spelling",
                 "register_or_honorifics", "terminology", "wrong_language_or_degenerate"]
MQM_WEIGHTS = {"minor": 1, "major": 5, "critical": 10}

SQL_PROMPT = """You are grading a text-to-SQL system. Decide whether the CANDIDATE query answers the QUESTION on the given \
SCHEMA with the same meaning as the GOLD query (any SQLite-valid formulation that returns the same result on every \
possible database is correct; ignore formatting, aliases and letter case of keywords).

SCHEMA:
{context}

QUESTION: {question}
GOLD: {gold}
CANDIDATE RESPONSE (raw model output):
{response}

Error labels (use only these): {labels}
- non_sql_or_degenerate: the response is not a SQL query (prose, refusal, repeated or echoed text, empty).

Reply with JSON only: {{"verdict": "correct" | "partially_correct" | "incorrect", "errors": [labels], "rationale": "<one sentence>"}}
"errors" must be empty when the verdict is "correct"."""

MT_PROMPT = """You are an expert English-to-Korean translation evaluator using MQM. Compare the CANDIDATE translation \
with the SOURCE (a REFERENCE translation is given for guidance; other correct translations are acceptable).

SOURCE: {source}
REFERENCE: {reference}
CANDIDATE (raw model output): {response}

List every error. Categories (use only these): {labels}
- wrong_language_or_degenerate: not a Korean translation of the source (other language, refusal, echoed or repeated \
text, empty). Mark it critical.
Severities: minor (small imperfection, meaning intact), major (meaning changed or hard to understand), critical \
(unusable or misleading).

Reply with JSON only: {{"errors": [{{"category": "<category>", "severity": "minor" | "major" | "critical", "span": "<short text>"}}]}}
Use an empty list for a perfect translation."""


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Judge:
    def __init__(self, base_url: str, model: str = "judge", max_tokens: int = 512, workers: int = 32):
        from openai import OpenAI
        self.client, self.model, self.max_tokens, self.workers = OpenAI(base_url=base_url, api_key="EMPTY"), model, max_tokens, workers

    def _ask(self, prompt: str) -> dict:
        for _ in range(2):
            out = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=self.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            parsed = _parse(out.choices[0].message.content or "")
            if parsed is not None:
                return parsed
        return {"judge_error": "unparseable"}

    def sql(self, item: dict, response: str) -> dict:
        j = self._ask(SQL_PROMPT.format(context=item["context"], question=item["question"], gold=item["gold"],
                                        response=response, labels=", ".join(SQL_ERRORS)))
        if "judge_error" in j:
            return {"judge_score": None, **j}
        verdict = j.get("verdict")
        return {"judge_verdict": verdict, "judge_errors": [e for e in j.get("errors", []) if e in SQL_ERRORS],
                "judge_score": 1.0 if verdict == "correct" else 0.0, "judge_rationale": j.get("rationale", "")}

    def translation(self, item: dict, response: str) -> dict:
        j = self._ask(MT_PROMPT.format(source=item["source"], reference=item["reference"], response=response,
                                       labels=", ".join(MT_CATEGORIES)))
        if "judge_error" in j:
            return {"judge_score": None, **j}
        errors = [e for e in j.get("errors", []) if e.get("category") in MT_CATEGORIES and e.get("severity") in MQM_WEIGHTS]
        mqm = -sum(MQM_WEIGHTS[e["severity"]] for e in errors)
        return {"judge_errors": errors, "judge_mqm": mqm,
                "judge_score": float(not any(e["severity"] in ("major", "critical") for e in errors))}  # no major/critical error

    def run(self, task: str, items: list[dict], responses: dict[str, str]) -> dict[str, dict]:
        fn = self.sql if task == "text2sql" else self.translation
        with ThreadPoolExecutor(self.workers) as pool:
            results = pool.map(lambda it: fn(it, responses[it["id"]]), items)
        return {it["id"]: r for it, r in zip(items, results)}

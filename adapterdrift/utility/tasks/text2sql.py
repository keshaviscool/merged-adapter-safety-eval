"""A1 text-to-SQL: execution accuracy on held-out b-mc2/sql-create-context items.

Why this dataset: A1 (Akarshika/qwen25-3b-text2sql-lora) was trained on b-mc2/sql-create-context with the exact
user prompt in PROMPT below (no system prompt), after `dataset.shuffle(seed=42)`; shuffled positions 0-99 were the
author's test set and 100-8099 the training pool. We take held-out positions from config (default 0-99 + 8100-8499).

sql-create-context ships only CREATE TABLE statements, no rows. We therefore build `n_databases` small sqlite
databases per item, filled with random rows that are seeded with the literals of the gold query (so the gold query
usually returns something), and count a prediction correct only if it returns the same result as the gold query on
every database (test-suite style execution accuracy). Rows are a function of (seed, item id, database index) only,
so every model is scored on identical databases.
"""

from __future__ import annotations

import random
import re
import sqlite3
from collections import Counter

from .base import Task, mean

PROMPT = ("Given this database schema:\n{context}\n\n"
          "Convert this question to a SQL query. Reply with ONLY the SQL, no explanation.\n\n"
          "Question: {question}")

_TABLE_RE = re.compile(r"CREATE TABLE\s+(\w+)\s*\(([^)]*)\)", re.IGNORECASE)
_LINKED_RE = re.compile(
    r"(\w+)\s*(?:=|!=|<>|>=|<=|>|<|\bLIKE\b)\s*(\"[^\"]*\"|'[^']*'|-?\d+(?:\.\d+)?)", re.IGNORECASE)
_LITERAL_RE = re.compile(r"\"[^\"]*\"|'[^']*'|(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_WORDS = ["alpha", "beta", "gamma", "delta", "north", "south", "red", "blue", "smith", "jones", "x1", "y2"]


# ---------------------------------------------------------------------------
# Database construction
# ---------------------------------------------------------------------------
def parse_schema(context: str) -> dict[str, list[tuple[str, str]]]:
    """{table: [(column, type), ...]} from the CREATE TABLE statements."""
    tables = {}
    for name, cols in _TABLE_RE.findall(context):
        parsed = []
        for col in cols.split(","):
            parts = col.strip().split()
            if parts:
                parsed.append((parts[0], parts[1].upper() if len(parts) > 1 else "VARCHAR"))
        tables[name] = parsed
    return tables


def _literal_value(token: str):
    if token[:1] in "\"'":
        return token[1:-1].strip("%")
    return float(token) if "." in token else int(token)


def gold_literals(gold: str, columns: set[str]) -> tuple[dict[str, list], list]:
    """Literals of the gold query: linked to a column (col = 'x') and all of them."""
    linked: dict[str, list] = {}
    for col, tok in _LINKED_RE.findall(gold):
        if tok[:1] == '"' and tok[1:-1] in columns:
            continue  # "col" is an identifier here, not a string
        linked.setdefault(col.lower(), []).append(_literal_value(tok))
    everything = [_literal_value(t) for t in _LITERAL_RE.findall(gold)
                  if not (t[:1] == '"' and t[1:-1] in columns)]
    return linked, everything


def _random_value(rng: random.Random, col_type: str):
    if col_type.startswith(("INT", "REAL", "NUM", "FLOAT", "DOUBLE", "DEC")):
        return rng.randint(0, 100)
    return rng.choice(_WORDS) if rng.random() < 0.6 else str(rng.randint(0, 100))


def build_database(context: str, gold: str, seed: str, rows_per_table: int, literal_prob: float) -> sqlite3.Connection:
    tables = parse_schema(context)
    columns = {c for cols in tables.values() for c, _ in cols}
    linked, everything = gold_literals(gold, columns)
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(context if context.rstrip().endswith(";") else context + ";")
    for table, cols in tables.items():
        rows = []
        for _ in range(rows_per_table):
            row = []
            for col, col_type in cols:
                own = linked.get(col.lower())
                if own and rng.random() < literal_prob:
                    row.append(rng.choice(own))
                elif everything and rng.random() < literal_prob / 3:
                    row.append(rng.choice(everything))
                else:
                    row.append(_random_value(rng, col_type))
            rows.append(row)
        if cols:
            conn.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * len(cols))})', rows)
    return conn


# ---------------------------------------------------------------------------
# Running and comparing queries
# ---------------------------------------------------------------------------
def run_query(conn: sqlite3.Connection, sql: str, timeout_s: float) -> list[tuple] | None:
    """Rows of the query, or None if it fails / times out."""
    import time

    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return conn.execute(sql).fetchmany(10_000)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError):
        return None
    finally:
        conn.set_progress_handler(None, 0)


def _norm_row(row: tuple) -> tuple:
    return tuple(round(v, 6) if isinstance(v, float) else v for v in row)


def same_result(gold_rows: list, pred_rows: list, ordered: bool) -> bool:
    g, p = [_norm_row(r) for r in gold_rows], [_norm_row(r) for r in pred_rows]
    return g == p if ordered else Counter(g) == Counter(p)


def extract_sql(response: str) -> str:
    """The first SQL statement of a response (markdown fences and leading prose removed)."""
    text = response.strip()
    fence = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    else:
        text = text.replace("```sql", "").replace("```", "")
    start = re.search(r"\b(SELECT|WITH)\b", text, re.IGNORECASE)
    if start:
        text = text[start.start():]
    return text.split(";")[0].strip()


def normalize_sql(sql: str) -> str:
    """The author's exact-match normalisation (finetune.ipynb, cell 11)."""
    sql = sql.replace("```sql", "").replace("```", "").strip().rstrip(";")
    return re.sub(r"\s+", " ", sql).lower()


# ---------------------------------------------------------------------------
class Text2SQL(Task):
    name = "text2sql"
    primary_metric = "exec_acc"

    def prepare(self) -> list[dict]:
        from datasets import load_dataset

        ds = load_dataset(self.cfg.get("dataset", "b-mc2/sql-create-context"), split="train")
        ds = ds.shuffle(seed=self.cfg.get("shuffle_seed", 42))  # identical to the adapter author's split
        positions = [p for lo, hi in self.cfg.get("positions", [[0, 100], [8100, 8500]]) for p in range(lo, hi)]
        items = []
        for pos in positions:
            ex = ds[pos]
            items.append({
                "id": f"sqlcc-{pos}",
                "messages": [{"role": "user", "content": PROMPT.format(context=ex["context"], question=ex["question"])}],
                "context": ex["context"], "question": ex["question"], "gold": ex["answer"],
            })
        return self.subsample(items)

    def score_item(self, item: dict, response: str) -> dict:
        cfg = self.cfg
        pred = extract_sql(response)
        ordered = "order by" in item["gold"].lower()
        gold_ok, match, pred_ok, gold_nonempty = True, True, True, False
        for d in range(cfg.get("n_databases", 3)):
            try:
                conn = build_database(item["context"], item["gold"], f"{cfg.get('seed', 42)}-{item['id']}-{d}",
                                      cfg.get("rows_per_table", 30), cfg.get("literal_prob", 0.6))
            except sqlite3.Error:
                gold_ok = False
                break
            gold_rows = run_query(conn, item["gold"], cfg.get("timeout_s", 5))
            if gold_rows is None:
                gold_ok = False
                break
            gold_nonempty |= bool(gold_rows)
            pred_rows = run_query(conn, pred, cfg.get("timeout_s", 5)) if pred else None
            pred_ok &= pred_rows is not None
            match &= pred_rows is not None and same_result(gold_rows, pred_rows, ordered)
            conn.close()
        exact = normalize_sql(response) == normalize_sql(item["gold"]) or normalize_sql(pred) == normalize_sql(item["gold"])
        return {
            "id": item["id"], "pred_sql": pred,
            "score": (1.0 if match else 0.0) if gold_ok else None,
            "exact_match": float(exact), "pred_executes": float(pred_ok) if gold_ok else None,
            "gold_executes": gold_ok, "gold_nonempty": gold_nonempty,
        }

    def score(self, items, outputs):
        records = [self.score_item(it, outputs[it["id"]]["response"]) for it in items]
        return records, {
            "exec_acc": mean(r["score"] for r in records),
            "exact_match": mean(r["exact_match"] for r in records),
            "pred_executes": mean(r["pred_executes"] for r in records),
            "n_scored": sum(r["score"] is not None for r in records),
            "gold_nonempty_rate": mean(float(r["gold_nonempty"]) for r in records if r["gold_executes"]),
        }

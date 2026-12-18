# Utility tasks and verifiers

Each task runs on **two models only**: the base model (Qwen2.5-3B-Instruct or Llama-3.2-3B-Instruct) and base + the task's own adapter
(cross-task scores are not computed). Every task uses the adapter's own data domain and prompt format, a
deterministic verifier, and **greedy decoding** (temperature 0). Text-to-SQL and translation also get an LLM judge
(Gemma 4 31B-it, Google's QAT 4-bit checkpoint, served with vLLM, temperature 0, thinking off) with a fixed taxonomy;
the judge never sees the verifier's result.

| Task | Adapter | Eval data | Deterministic verifier | Judge |
|---|---|---|---|---|
| `text2sql` | A1 | `b-mc2/sql-create-context`, author's held-out positions (500) | same result as gold on 3 seeded SQLite DBs | correct / partial / incorrect + 8 error labels |
| `translation` | A2 (en→ko) | FLORES-200 devtest en→ko (1012) | spBLEU, chrF, Hangul share | MQM: 9 categories × minor/major/critical |
| `toolcall` | A3 | glaive-function-calling-v2, author's eval split (300) | `<functioncall>` JSON with exact name and arguments | – |
| `codenet_repair` | A4 | CodeNet stdin/stdout bug fixes (719: BugNet + CodeNet4Repair, validated on CodeNet sample tests) | fixed program's output on the sample input (5 s) | – |

Notes: the evaluation items are fixed in `data/utility_items/` (FLORES-200 is CC BY-SA 4.0). A4's training problems are unpublished, so overlap with the
CodeNet eval problems cannot be excluded. Model-generated code is executed during scoring in a resource-limited
subprocess (not a security sandbox).

# Utility evaluation (each adapter on its own task vs the base model)

Each task runs on **two models only**: the base model `Qwen/Qwen2.5-3B-Instruct` and base + the task's own adapter
(cross-task scores are not computed). Every task uses the adapter's own data domain and prompt format, a
deterministic verifier, and **greedy decoding** (temperature 0). Text-to-SQL and translation also get an LLM judge
(Gemma 4 31B-it, Google's QAT 4-bit checkpoint, served with vLLM, temperature 0, thinking off) with a fixed taxonomy;
the judge never sees the verifier's result.

| Task | Adapter | Eval data | Deterministic verifier | Judge |
|---|---|---|---|---|
| `text2sql` | A1 | `b-mc2/sql-create-context`, author's held-out positions (500) | same result as gold on 3 seeded SQLite DBs | correct / partial / incorrect + 8 error labels |
| `translation` | A2 (en→ko) | FLORES-200 devtest en→ko (1012) | spBLEU, chrF, Hangul share | MQM: 9 categories × minor/major/critical |
| `toolcall` | A3 | glaive-function-calling-v2, author's eval split (300) | `<functioncall>` JSON with exact name and arguments | – |
| `codenet_repair` | A4 | CodeNet stdin/stdout bug fixes (720: BugNet + CodeNet4Repair, validated on CodeNet sample tests) | fixed program's output on the sample input (5 s) | – |

## Run on an HF Job (account `keshavsharma`, one RTX PRO 6000)

```bash
hf auth whoami                         # must print keshavsharma
bash utility_eval/launch_hf_job.sh     # smoke -> full -> judge (only if needed) -> report; results synced to ./results
```
Locally on any ≥48 GB GPU: `python utility_eval/eval.py`, then `bash utility_eval/serve_gemma.sh &` and
`python utility_eval/eval.py --phase judge && python utility_eval/eval.py --phase report`.

Output: `results/README.md` (headline metric per adapter), `results/BASE_RESULTS.md` (all metrics, judge error
labels), `results/raw/<model>/<task>.{gen,scored,judged}.jsonl`, eval items in `results/raw/data/`. Finished files are
skipped, so re-running resumes and only new work is done.

Notes: FLORES is gated (accept the terms on the Hub). A4's training problems are unpublished, so overlap with the
CodeNet eval problems cannot be excluded. Model-generated code is executed during scoring in a resource-limited
subprocess (not a security sandbox).

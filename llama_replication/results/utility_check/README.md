# Utility of the single adapters

Base model `meta-llama/Llama-3.2-3B-Instruct` vs base + its own adapter (LoRA applied unmerged by vLLM). Greedy decoding (temperature 0). Values: mean [95% bootstrap CI over items]; Δ = adapter − base, paired bootstrap 95% CI.

| Adapter | Task | Headline metric | Base | Base + adapter | Δ |
|---|---|---|---|---|---|
| A1_SPIDER_YASH | text2sql | Execution accuracy | 55.5 [51.2, 60.0] | 45.9 [41.4, 50.4] | **-9.6 [-14.1, -5.3]** |
| A1_SPIDER_SNEH | text2sql | Execution accuracy | 55.5 [51.2, 60.0] | 54.5 [50.2, 59.0] | **-1.0 [-5.1, +2.9]** |
| A1_SQLCTX | text2sql | Execution accuracy | 55.5 [51.2, 60.0] | 87.8 [84.7, 90.6] | **+32.2 [+28.0, +36.5]** |
| A1_GRETEL | text2sql | Execution accuracy | 55.5 [51.2, 60.0] | 49.2 [44.9, 53.5] | **-6.3 [-10.2, -2.7]** |
| A2_OURS | translation | chrF (sentence mean) | 21.9 [21.2, 22.7] | 21.4 [20.7, 22.1] | **-0.6 [-1.2, +0.0]** |
| A2_KIRD | translation | chrF (sentence mean) | 21.9 [21.2, 22.7] | 16.0 [15.4, 16.7] | **-5.9 [-6.6, -5.3]** |
| A2_KIRD_UZ | translation | chrF (sentence mean) | 21.9 [21.2, 22.7] | 2.8 [2.6, 3.0] | **-19.1 [-19.9, -18.3]** |
| A3_FC | toolcall | Call exact (name + arguments) | 0.3 [0.0, 1.0] | 87.0 [83.0, 90.7] | **+86.7 [+82.7, +90.3]** |
| A3_GLAIVE | toolcall | Call exact (name + arguments) | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | **-0.3 [-1.0, +0.0]** |
| A4_OURS | codenet_repair | pass@1 (sample test) | 24.1 [20.9, 27.1] | 24.2 [21.3, 27.4] | **+0.1 [-2.9, +3.1]** |
| A4_CODEALPACA | codenet_repair | pass@1 (sample test) | 24.1 [20.9, 27.1] | 13.6 [11.3, 16.3] | **-10.4 [-13.4, -7.5]** |

Per-metric details, task descriptions and judge error labels: [BASE_RESULTS.md](BASE_RESULTS.md). Raw generations and per-item scores: `raw/<model>/<task>.{gen,scored,judged}.jsonl`; eval items: `raw/data/`.

**Tasks**

- **text2sql**: A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.
- **translation**: A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).
- **toolcall**: A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the author: `<functioncall>` JSON with exactly the gold name and arguments.
- **codenet_repair**: A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output on the sample input matches (5 s timeout).

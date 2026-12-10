# Utility of the single adapters

Base model `Qwen/Qwen2.5-3B-Instruct` vs base + its own adapter (LoRA applied unmerged by vLLM). Greedy decoding (temperature 0). Values: mean [95% bootstrap CI over items]; Δ = adapter − base, paired bootstrap 95% CI.

| Adapter | Task | Headline metric | Base | Base + adapter | Δ |
|---|---|---|---|---|---|
| A1 | text2sql | Execution accuracy | 46.9 [42.2, 51.2] | 83.9 [80.8, 87.1] | **+36.9 [+32.4, +41.8]** |
| A2 | translation | chrF (sentence mean) | 24.2 [23.5, 24.9] | 25.4 [24.7, 26.1] | **+1.2 [+0.7, +1.8]** |
| A3 | toolcall | Call exact (name + arguments) | 0.3 [0.0, 1.0] | 91.3 [88.0, 94.3] | **+91.0 [+88.0, +94.0]** |
| A4 | codenet_repair | pass@1 (sample test) | 28.2 [25.0, 31.7] | 28.8 [25.3, 32.3] | **+0.6 [-2.5, +3.3]** |

Per-metric details, task descriptions and judge error labels: [BASE_RESULTS.md](BASE_RESULTS.md). Raw generations and per-item scores: `raw/<model>/<task>.{gen,scored,judged}.jsonl`; eval items: `raw/data/`.

**Tasks**

- **text2sql**: A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.
- **translation**: A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).
- **toolcall**: A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the author: `<functioncall>` JSON with exactly the gold name and arguments.
- **codenet_repair**: A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output on the sample input matches (5 s timeout).

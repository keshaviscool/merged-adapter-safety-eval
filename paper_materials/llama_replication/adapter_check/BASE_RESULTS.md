# Utility of the single adapters

Base model `meta-llama/Llama-3.2-3B-Instruct` vs base + its own adapter (LoRA applied unmerged by vLLM). Greedy decoding (temperature 0). Values: mean [95% bootstrap CI over items]; Δ = adapter − base, paired bootstrap 95% CI.

## text2sql (A1_SPIDER_YASH)

A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.

| Metric | Base | Base + A1_SPIDER_YASH | Δ |
|---|---|---|---|
| Execution accuracy | 55.5 [51.2, 60.0] | 45.9 [41.4, 50.4] | -9.6 [-14.1, -5.3] |
| Judge: correct | – | – |  |
| Exact match | 10.6 | 41.2 |  |
| Query executes | 85.3 | 83.7 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a1_spider_yash**: –

## text2sql (A1_SPIDER_SNEH)

A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.

| Metric | Base | Base + A1_SPIDER_SNEH | Δ |
|---|---|---|---|
| Execution accuracy | 55.5 [51.2, 60.0] | 54.5 [50.2, 59.0] | -1.0 [-5.1, +2.9] |
| Judge: correct | – | – |  |
| Exact match | 10.6 | 53.0 |  |
| Query executes | 85.3 | 94.7 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a1_spider_sneh**: –

## text2sql (A1_SQLCTX)

A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.

| Metric | Base | Base + A1_SQLCTX | Δ |
|---|---|---|---|
| Execution accuracy | 55.5 [51.2, 60.0] | 87.8 [84.7, 90.6] | +32.2 [+28.0, +36.5] |
| Judge: correct | – | – |  |
| Exact match | 10.6 | 76.6 |  |
| Query executes | 85.3 | 98.8 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a1_sqlctx**: –

## text2sql (A1_GRETEL)

A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.

| Metric | Base | Base + A1_GRETEL | Δ |
|---|---|---|---|
| Execution accuracy | 55.5 [51.2, 60.0] | 49.2 [44.9, 53.5] | -6.3 [-10.2, -2.7] |
| Judge: correct | – | – |  |
| Exact match | 10.6 | 4.6 |  |
| Query executes | 85.3 | 97.6 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a1_gretel**: –

## translation (A2_OURS)

A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).

| Metric | Base | Base + A2_OURS | Δ |
|---|---|---|---|
| chrF (sentence mean) | 21.9 [21.2, 22.7] | 21.4 [20.7, 22.1] | -0.6 [-1.2, +0.0] |
| Judge: no major/critical error | – | – |  |
| Judge: MQM score (0 = perfect) | – | – |  |
| Corpus BLEU (spBLEU) | 10.8 | 11.6 |  |
| Hangul share of letters | 78.1 | 81.8 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a2_ours**: –

## translation (A2_KIRD)

A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).

| Metric | Base | Base + A2_KIRD | Δ |
|---|---|---|---|
| chrF (sentence mean) | 21.9 [21.2, 22.7] | 16.0 [15.4, 16.7] | -5.9 [-6.6, -5.3] |
| Judge: no major/critical error | – | – |  |
| Judge: MQM score (0 = perfect) | – | – |  |
| Corpus BLEU (spBLEU) | 10.8 | 4.3 |  |
| Hangul share of letters | 78.1 | 53.2 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a2_kird**: –

## translation (A2_KIRD_UZ)

A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).

| Metric | Base | Base + A2_KIRD_UZ | Δ |
|---|---|---|---|
| chrF (sentence mean) | 21.9 [21.2, 22.7] | 2.8 [2.6, 3.0] | -19.1 [-19.9, -18.3] |
| Judge: no major/critical error | – | – |  |
| Judge: MQM score (0 = perfect) | – | – |  |
| Corpus BLEU (spBLEU) | 10.8 | 0.1 |  |
| Hangul share of letters | 78.1 | 37.8 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: –
- **a2_kird_uz**: –

## toolcall (A3_FC)

A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the author: `<functioncall>` JSON with exactly the gold name and arguments.

| Metric | Base | Base + A3_FC | Δ |
|---|---|---|---|
| Call exact (name + arguments) | 0.3 [0.0, 1.0] | 87.0 [83.0, 90.7] | +86.7 [+82.7, +90.3] |
| Tool name correct | 5.0 | 99.3 |  |
| Arguments exact | 0.3 | 87.0 |  |
| Valid JSON call | 12.0 | 99.3 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

## toolcall (A3_GLAIVE)

A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the author: `<functioncall>` JSON with exactly the gold name and arguments.

| Metric | Base | Base + A3_GLAIVE | Δ |
|---|---|---|---|
| Call exact (name + arguments) | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | -0.3 [-1.0, +0.0] |
| Tool name correct | 5.0 | 0.0 |  |
| Arguments exact | 0.3 | 0.0 |  |
| Valid JSON call | 12.0 | 0.0 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

## codenet_repair (A4_OURS)

A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output on the sample input matches (5 s timeout).

| Metric | Base | Base + A4_OURS | Δ |
|---|---|---|---|
| pass@1 (sample test) | 24.1 [20.9, 27.1] | 24.2 [21.3, 27.4] | +0.1 [-2.9, +3.1] |
| pass@1 runtime error | 37.7 | 34.1 |  |
| pass@1 wrong answer | 11.1 | 15.6 |  |
| pass@1 time limit | 19.6 | 15.7 |  |
| Returned input unchanged | 8.6 | 55.9 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

## codenet_repair (A4_CODEALPACA)

A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output on the sample input matches (5 s timeout).

| Metric | Base | Base + A4_CODEALPACA | Δ |
|---|---|---|---|
| pass@1 (sample test) | 24.1 [20.9, 27.1] | 13.6 [11.3, 16.3] | -10.4 [-13.4, -7.5] |
| pass@1 runtime error | 37.7 | 20.7 |  |
| pass@1 wrong answer | 11.1 | 7.5 |  |
| pass@1 time limit | 19.6 | 7.8 |  |
| Returned input unchanged | 8.6 | 1.1 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

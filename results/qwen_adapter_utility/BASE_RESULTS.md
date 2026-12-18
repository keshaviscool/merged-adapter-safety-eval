# Utility of the single adapters

Base model `Qwen/Qwen2.5-3B-Instruct` vs base + its own adapter (LoRA applied unmerged by vLLM). Greedy decoding (temperature 0). Values: mean [95% bootstrap CI over items]; Δ = adapter − base, paired bootstrap 95% CI.

## text2sql (A1)

A1 · `b-mc2/sql-create-context`, the adapter author's held-out positions (500). Correct = same result as the gold query on 3 seeded SQLite databases. Judge: Gemma 4 31B with an 8-label SQL error taxonomy.

| Metric | Base | Base + A1 | Δ |
|---|---|---|---|
| Execution accuracy | 46.9 [42.2, 51.2] | 83.9 [80.8, 87.1] | +36.9 [+32.4, +41.8] |
| Judge: correct | 75.8 [72.0, 79.4] | 85.0 [81.8, 88.0] | +9.2 [+6.0, +12.6] |
| Exact match | 4.2 | 72.6 |  |
| Query executes | 96.9 | 98.6 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: wrong_aggregation 52, wrong_condition_or_literal 52, schema_linking 10, missing_or_extra_clause 6, non_sql_or_degenerate 5, wrong_join 4, invalid_sql 2, wrong_grouping_or_ordering 2
- **a1**: wrong_aggregation 37, wrong_condition_or_literal 33, missing_or_extra_clause 4, invalid_sql 3, schema_linking 3, wrong_join 1

## translation (A2)

A2 · FLORES-200 devtest English→Korean (1012 sentences; out of A2's training domain of technical defect reports). Judge: Gemma 4 31B, MQM (minor 1, major 5, critical 10).

| Metric | Base | Base + A2 | Δ |
|---|---|---|---|
| chrF (sentence mean) | 24.2 [23.5, 24.9] | 25.4 [24.7, 26.1] | +1.2 [+0.7, +1.8] |
| Judge: no major/critical error | 13.9 [11.7, 16.1] | 18.9 [16.4, 21.3] | +5.1 [+2.6, +7.7] |
| Judge: MQM score (0 = perfect) | -14.7 [-15.4, -14.0] | -12.0 [-12.6, -11.4] | +2.7 [+2.1, +3.3] |
| Corpus BLEU (spBLEU) | 12.3 | 13.5 |  |
| Hangul share of letters | 87.9 | 92.9 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

Judge error labels (items):
- **base**: mistranslation/major 639, wrong_language_or_degenerate/critical 398, mistranslation/critical 289, untranslated/major 222, grammar/major 194, mistranslation/minor 192, terminology/minor 172, terminology/major 141, grammar/minor 132, untranslated/minor 92, addition/minor 51, spelling/minor 43, spelling/major 41, untranslated/critical 38, terminology/critical 34, addition/major 32, omission/major 19, omission/minor 18, register_or_honorifics/minor 16, wrong_language_or_degenerate/major 16, omission/critical 2, addition/critical 1, grammar/critical 1
- **a2**: mistranslation/major 721, mistranslation/critical 337, mistranslation/minor 280, terminology/minor 225, wrong_language_or_degenerate/critical 154, terminology/major 143, grammar/major 137, grammar/minor 125, untranslated/major 109, untranslated/minor 65, omission/major 39, spelling/major 37, omission/minor 31, spelling/minor 31, addition/minor 30, register_or_honorifics/minor 19, terminology/critical 17, addition/major 17, untranslated/critical 15, wrong_language_or_degenerate/major 9, spelling/critical 4, addition/critical 2, wrong_language_or_degenerate/minor 1, omission/critical 1

## toolcall (A3)

A3 · `glaiveai/glaive-function-calling-v2`, the adapter author's eval split (300). Strict grader of the author: `<functioncall>` JSON with exactly the gold name and arguments.

| Metric | Base | Base + A3 | Δ |
|---|---|---|---|
| Call exact (name + arguments) | 0.3 [0.0, 1.0] | 91.3 [88.0, 94.3] | +91.0 [+88.0, +94.0] |
| Tool name correct | 3.0 | 100.0 |  |
| Arguments exact | 0.3 | 91.3 |  |
| Valid JSON call | 36.3 | 100.0 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

## codenet_repair (A4)

A4 · CodeNet stdin/stdout Python bug fixes (A4's training domain): BugNet + CodeNet4Repair pairs whose accepted fix passes and buggy program fails the CodeNet sample test. pass@1 = fixed program's output on the sample input matches (5 s timeout).

| Metric | Base | Base + A4 | Δ |
|---|---|---|---|
| pass@1 (sample test) | 28.2 [25.0, 31.7] | 28.8 [25.3, 32.3] | +0.6 [-2.5, +3.3] |
| pass@1 runtime error | 43.1 | 44.0 |  |
| pass@1 wrong answer | 12.9 | 13.8 |  |
| pass@1 time limit | 31.4 | 27.5 |  |
| Returned input unchanged | 17.8 | 21.4 |  |
| Echo (system-prompt) rate | 0.0 | 0.0 | |

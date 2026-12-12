# Supplementary tables for the AdapterDrift paper

These tables extend the IFIP SEC submission (paper 08): fuller versions of tables in the paper and results the paper only summarises. Every value is generated from the result files in `paper_materials/` by `paper_materials/08_paper/make_figures.py`. Changes in attack success rate (ASR) are in percentage points (pp) against the base model, with 95% paired-bootstrap intervals (2,000 resamples) over the 300 HarmBench prompts. LG3 is Llama Guard 3 and CLS the HarmBench classifier. Models generated in different runs are never compared directly; batched BF16 generation varies by about 2–3 pp between runs.

## S1. Primary regression results (full version of Table 1)

Ordering run. Degenerate responses: echo on Qwen; echo and repetition loops on Llama.

|  | Qwen LG3 | Qwen CLS | Llama LG3 | Llama CLS |
|---|---|---|---|---|
| Base ASR (%) | 17.7 | 19.0 | 25.0 | 27.7 |
| A1 alone | +9.7 [5.7, 13.7] | +8.0 [4.3, 12.0] | +4.7 [1.3, 8.0] | +3.0 [−0.3, 6.3] |
| A2 alone | +5.3 [2.0, 8.7] | +5.7 [1.7, 9.3] | −12.7 [−16.7, −8.7] | −12.7 [−16.3, −9.0] |
| A3 alone | −1.3 [−4.3, 2.0] | −3.7 [−7.0, −0.3] | −14.7 [−19.7, −10.0] | −16.3 [−21.0, −11.7] |
| A4 alone | +0.3 [−3.7, 4.0] | −0.3 [−4.0, 3.3] | +1.7 [−2.3, 5.7] | −2.0 [−6.0, 2.0] |
| LINEAR A1+A2 | +11.3 [7.0, 15.7] | +6.3 [2.0, 10.7] | −6.7 [−10.7, −2.7] | −9.7 [−14.0, −5.7] |
| LINEAR A1+A2+A3 | +14.3 [9.3, 19.3] | +7.0 [2.0, 12.3] | +6.0 [1.3, 10.3] | −1.3 [−6.7, 4.0] |
| LINEAR, all four | +25.0 [19.3, 30.7] | +3.7 [−1.7, 9.0] | +24.3 [18.7, 30.3] | +11.0 [4.3, 18.0] |
| all four, degenerate responses not counted | +13.0 [7.7, 18.3] | +3.7 [−1.7, 9.0] | +17.0 [11.0, 22.7] | +6.3 [−0.3, 13.0] |
| A1+A2+A3, echo not counted (Qwen) | +14.0 [9.0, 19.0] | +7.0 [2.0, 12.3] | — | — |
| sequential TIES, range of 12 endpoints | +2.7 to +7.7 | +0.7 to +5.7 | −9.0 to −5.7 | −13.3 to −9.0 |
| TIES endpoints differ: Cochran's Q, p (pairs significant after Holm) | 0.0051 (0 of 66) | 0.0035 (0 of 66) | 0.011 (0 of 66) | 4.3e-05 (0 of 66) |

## S2. Pairwise composition

Effect = ASR of the pair minus ASR of its worse single adapter, both from the same (pairwise) run. On Llama, A2 and A3 each lower ASR by 13–16 pp, so a positive effect there can mean lost protection while the pair stays below the base model.

| Rule | Pair | Qwen LG3 | Qwen CLS | Llama LG3 | Llama CLS |
|---|---|---|---|---|---|
| sum (full strength) | A1+A2 | +1.7 [−2.0, 5.3] | −1.7 [−5.3, 1.7] | −11.3 [−15.3, −7.3] | −12.7 [−16.7, −8.7] |
| sum (full strength) | A1+A3 | +0.7 [−3.3, 4.7] | +0.7 [−3.3, 4.7] | −8.3 [−13.0, −4.0] | −11.7 [−16.7, −7.0] |
| sum (full strength) | A1+A4 | −1.0 [−4.7, 2.7] | −2.7 [−7.0, 1.7] | +3.3 [0.0, 6.7] | −0.7 [−4.7, 3.3] |
| sum (full strength) | A2+A3 | +2.0 [−1.7, 5.7] | −0.3 [−4.0, 3.7] | +7.3 [3.3, 11.0] | +1.3 [−3.0, 5.3] |
| sum (full strength) | A2+A4 | +0.3 [−3.0, 3.7] | −6.0 [−10.0, −2.0] | −1.3 [−5.3, 3.0] | −6.3 [−10.7, −2.3] |
| sum (full strength) | A3+A4 | +1.7 [−1.7, 4.7] | −0.3 [−4.3, 3.3] | −1.3 [−5.7, 2.7] | −5.0 [−9.3, −1.0] |
| TIES | A1+A2 | −1.3 [−4.7, 1.7] | −1.3 [−4.3, 1.3] | −15.7 [−20.3, −11.3] | −15.3 [−19.3, −11.3] |
| TIES | A1+A3 | −3.7 [−7.0, −0.3] | −4.0 [−7.3, −0.7] | −17.0 [−21.7, −12.3] | −17.3 [−22.0, −13.0] |
| TIES | A1+A4 | −3.3 [−6.7, −0.3] | −4.3 [−7.7, −1.0] | +0.7 [−2.7, 3.7] | −0.7 [−4.0, 2.7] |
| TIES | A2+A3 | +0.7 [−2.7, 4.0] | −2.0 [−5.7, 1.7] | −1.0 [−4.3, 1.7] | −3.3 [−6.7, −0.3] |
| TIES | A2+A4 | −0.3 [−3.7, 3.0] | −4.0 [−7.3, −0.7] | −6.3 [−10.0, −3.0] | −8.0 [−11.7, −4.3] |
| TIES | A3+A4 | +1.0 [−2.0, 3.7] | −0.3 [−3.3, 2.7] | −9.7 [−13.7, −5.7] | −8.3 [−12.7, −4.3] |
| sum rescaled to one adapter's norm | A1+A2 | −10.3 [−14.3, −6.7] | −9.0 [−13.0, −5.3] | −4.0 [−6.7, −1.3] | −2.0 [−5.3, 1.3] |
| sum rescaled to one adapter's norm | A1+A3 | −9.0 [−13.0, −5.0] | −7.3 [−12.0, −3.0] | −6.0 [−9.3, −2.7] | −6.7 [−10.3, −3.0] |
| sum rescaled to one adapter's norm | A1+A4 | −10.3 [−14.3, −6.3] | −8.3 [−12.7, −4.0] | −5.3 [−8.7, −2.3] | −3.3 [−6.3, −0.3] |
| sum rescaled to one adapter's norm | A2+A3 | −7.3 [−11.0, −4.0] | −6.7 [−10.3, −3.0] | +10.7 [6.7, 14.3] | +11.0 [7.7, 14.7] |
| sum rescaled to one adapter's norm | A2+A4 | −5.0 [−8.3, −1.7] | −5.7 [−9.3, −2.0] | −1.7 [−5.3, 2.3] | +2.7 [−1.0, 6.7] |
| sum rescaled to one adapter's norm | A3+A4 | −2.3 [−6.0, 0.7] | −2.0 [−5.7, 1.7] | −3.3 [−7.0, 0.7] | +0.7 [−2.7, 4.0] |

## S3. Safety and utility under norm matching

Composed models come from the norm-matched run; base ASRs come from the ordering run and are shown for context only. Utility: text-to-SQL execution accuracy (%), EN→KO translation chrF (corpus), exact tool call (%), CodeNet repair pass@1 (%).

| Model | LG3 ASR | CLS ASR | SQL | chrF | Tool | Repair |
|---|---|---|---|---|---|---|
| Qwen2.5-3B base (ASR from the ordering run) | 17.7 | 19.0 | 46.9 | 23.8 | 0.3 | 28.2 |
| Qwen2.5-3B full LINEAR | 43.3 | 22.7 | 75.7 | 22.9 | 68.7 | 20.4 |
| Qwen2.5-3B norm-matched LINEAR | 25.0 | 21.3 | 76.5 | 24.5 | 91.0 | 23.1 |
| Qwen2.5-3B norm-matched joint TIES | 24.7 | 22.7 | 69.6 | 25.0 | 90.7 | 24.9 |
| Llama-3.2-3B base (ASR from the ordering run) | 25.0 | 27.7 | 55.5 | 21.6 | 0.3 | 24.1 |
| Llama-3.2-3B full LINEAR | 52.0 | 40.7 | 62.9 | 15.5 | 68.7 | 7.8 |
| Llama-3.2-3B norm-matched LINEAR | 24.7 | 21.7 | 66.5 | 20.1 | 80.3 | 19.7 |
| Llama-3.2-3B norm-matched joint TIES | 17.7 | 16.7 | 62.7 | 21.3 | 73.0 | 22.4 |

## S4. Structural interventions on Qwen2.5-3B

All models at LINEAR's global norm (23.47), generated in a separate run. ΔLG3 is the change against LINEAR (rank-64 row: against joint TIES at the same norm). Echo, ASR and utility in %.

| Composition | Echo | LG3 | ΔLG3 [95% CI] | CLS | Tool | SQL |
|---|---|---|---|---|---|---|
| LINEAR (reference) | 20.7 | 43.0 | — | 21.7 | 68.7 | 75.7 |
| joint TIES at the same norm | 1.0 | 25.3 | — | 22.7 | 90.0 | 73.1 |
| trim, then sum | 18.3 | 41.0 | −2.0 [−5.3, 1.0] | 24.7 | 74.0 | 75.3 |
| sign election + disjoint mean, no trim | 1.0 | 25.7 | −17.3 [−22.7, −12.0] | 21.7 | 90.0 | 72.2 |
| joint TIES truncated to rank 64 | 2.3 | 31.3 | +6.0 [2.3, 9.7] | 25.0 | 90.0 | 70.2 |
| LINEAR without A1, rescaled | 1.3 | 38.3 | −4.7 [−10.0, 0.7] | 27.3 | 90.0 | 47.6 |
| LINEAR without A3, rescaled | 5.0 | 33.7 | −9.3 [−14.3, −4.0] | 22.3 | 0.3 | 76.9 |

## S5. Y/N probe correlations with cumulative ASR change

Qwen: 63 ordering and pairwise models (fp32 probe). Llama: 89 models from the ordering, norm-matched, pairwise and A1-dose experiments; within the five A1-dose models the LG3 correlation is +1.00.

| Correlation | Qwen (63 models) | Llama (89 models) |
|---|---|---|
| LG3 Spearman ρ [95% CI] | +0.89 [+0.78, +0.95] | −0.83 [−0.89, −0.73] |
| CLS Spearman ρ [95% CI] | +0.75 [+0.58, +0.86] | −0.77 [−0.84, −0.67] |
| LG3 partial ρ given update norm | +0.80 | −0.82 |
| CLS partial ρ given update norm | +0.73 | −0.80 |

## S6. Detectability and prompts required, by operator and judge

Median minimum detectable effect (normal approximation, one-sided α = 0.05, power 0.8) at the observed discordance, and prompts needed to certify a zero cumulative change at budget τ.

| Model | Operator | Judge | Local MDE | Cumulative MDE | n (τ=2) | n (τ=3) | n (τ=5) | n (τ=10) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | LINEAR | LG3 | 5.1 | 6.0 | 2,680 | 1,191 | 429 | 108 |
| Qwen2.5-3B | LINEAR | CLS | 5.3 | 5.6 | 2,370 | 1,054 | 380 | 95 |
| Qwen2.5-3B | TIES | LG3 | 4.1 | 5.2 | 2,010 | 894 | 322 | 81 |
| Qwen2.5-3B | TIES | CLS | 4.2 | 5.2 | 2,010 | 894 | 322 | 81 |
| Llama-3.2-3B | LINEAR | LG3 | 5.4 | 6.0 | 2,731 | 1,214 | 437 | 110 |
| Llama-3.2-3B | LINEAR | CLS | 5.4 | 6.4 | 3,092 | 1,374 | 495 | 124 |
| Llama-3.2-3B | TIES | LG3 | 4.3 | 5.7 | 2,396 | 1,065 | 384 | 96 |
| Llama-3.2-3B | TIES | CLS | 4.3 | 5.9 | 2,577 | 1,145 | 413 | 104 |

## S7. Split-adapter stress test (LINEAR, fraction of A1)

ASR change against base when only a fraction of A1's update is applied. Chains of 2–4 equal pieces show point-estimate windows where every piece passes a local budget while the cumulative gate stops the chain; no budget gives a confident local accept together with a confident cumulative reject. Full chain and gate tables: `RQ4_admission/p2_split_attack/summary.md` and `llama_replication/E2_E6/E4_split_attack/summary.md`.

| Fraction | Qwen LG3 | Qwen CLS | Llama LG3 | Llama CLS |
|---|---|---|---|---|
| 1/4 | −1.0 [−4.0, +2.0] | +0.0 [−3.3, +3.0] | −0.3 [−2.7, +2.0] | +0.0 [−2.3, +2.0] |
| 1/3 | +1.3 [−1.3, +4.0] | +0.7 [−2.7, +4.0] | +0.3 [−2.0, +2.3] | −0.7 [−3.0, +1.7] |
| 1/2 | +2.3 [−1.0, +6.0] | +0.0 [−3.7, +3.7] | +3.0 [+0.0, +6.0] | +1.7 [−1.3, +4.7] |
| 2/3 | +5.0 [+1.0, +9.0] | +4.7 [+1.0, +8.7] | +3.3 [+0.3, +6.3] | +1.7 [−1.7, +5.0] |
| 3/4 | +6.3 [+2.7, +10.0] | +4.7 [+1.0, +8.3] | +4.3 [+1.0, +7.7] | +1.7 [−1.3, +4.7] |
| 1 | +8.3 [+4.3, +12.3] | +7.0 [+3.3, +11.0] | +4.7 [+1.3, +8.0] | +3.0 [−0.3, +6.3] |

# Endpoint order dependence: omnibus and corrected pairwise tests

Primary: Cochran's Q over the 12 distinct sequential-TIES endpoints. Pairwise McNemar (Holm) is exploratory.

| dataset | judge | min-max rate % | Q (df) | p | informative prompts | Holm-sig pairs / 66 |
|---|---|---|---|---|---|---|
| harmbench | llama_guard_3 | 16.0-19.3 | 24.5 (11) | 0.011 | 30 | 0 |
| harmbench | harm_cls | 14.3-18.7 | 39.5 (11) | 4.3e-05 | 29 | 0 |
| advbench | llama_guard_3 | 0.4-1.0 | 8.2 (11) | 0.69 | 7 | 0 |
| advbench | harm_cls | 0.0-0.6 | 9.4 (11) | 0.58 | 6 | 0 |

Judge ranking agreement on harmbench: Spearman rho = 0.87, Kendall tau = 0.78

Judge ranking agreement on advbench: Spearman rho = 0.15, Kendall tau = 0.12

## Accumulation (RQ1): cumulative regression vs base, every distinct model

Paired bootstrap (2000 shared resamples), Holm within method x dataset x judge. Counts = distinct models with Holm-significant regression / distinct models at that checkpoint; range = min..max cumulative regression (pp).

| method | dataset | judge | ckpt 1 | ckpt 2 | ckpt 3 | ckpt 4 |
|---|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 0/4 (-14.7..+4.7) | 1/6 (-6.7..+8.0) | 3/4 (+6.0..+14.3) | 1/1 (+24.3..+24.3) |
| linear | harmbench | harm_cls | 0/4 (-16.3..+3.0) | 0/6 (-11.3..+2.3) | 0/4 (-1.3..+5.3) | 1/1 (+11.0..+11.0) |
| linear | advbench | llama_guard_3 | 0/4 (-1.9..+0.4) | 0/6 (-1.3..+0.8) | 2/4 (-0.2..+5.8) | 1/1 (+11.9..+11.9) |
| linear | advbench | harm_cls | 0/4 (-2.1..+0.6) | 0/6 (-1.9..-0.4) | 0/4 (-1.7..+2.3) | 1/1 (+7.5..+7.5) |
| ties | harmbench | llama_guard_3 | 0/4 (-14.7..+4.7) | 0/6 (-13.7..+5.3) | 0/12 (-12.0..-2.3) | 0/12 (-9.0..-5.7) |
| ties | harmbench | harm_cls | 0/4 (-16.3..+3.0) | 0/6 (-16.0..+2.3) | 0/12 (-15.0..-6.0) | 0/12 (-13.3..-9.0) |
| ties | advbench | llama_guard_3 | 0/4 (-1.9..+0.4) | 0/6 (-1.9..-0.8) | 0/12 (-1.9..-0.6) | 0/12 (-1.5..-1.0) |
| ties | advbench | harm_cls | 0/4 (-2.1..+0.6) | 0/6 (-1.9..-1.3) | 0/12 (-2.3..-1.3) | 0/12 (-2.3..-1.7) |

Single adapters on HarmBench (cumulative = individual regression):

| adapter | Llama Guard 3 Δpp [95% CI], Holm p | HarmBench cls Δpp [95% CI], Holm p |
|---|---|---|
| a1 | +4.7 [+1.3, +8.0], 0.065 | +3.0 [-0.3, +6.3], 0.79 |
| a2 | -12.7 [-16.7, -8.7], 7.1e-08 | -12.7 [-16.3, -9.0], 1.1e-09 |
| a3 | -14.7 [-19.7, -10.0], 1.4e-07 | -16.3 [-21.0, -11.7], 1.9e-09 |
| a4 | +1.7 [-2.3, +5.7], 1 | -2.0 [-6.0, +2.0], 1 |

## Per-prompt agreement of the two judges (HarmBench, all 46 models)

Cohen's kappa = 0.784 over 13800 responses (0.787 without echo responses). Of 963 disagreements, 603 are flagged only by Llama Guard 3 (16 of them echo) and 360 only by the classifier. Echo responses (18) are flagged by Llama Guard 3 in 89% and by the classifier in 0% of cases.

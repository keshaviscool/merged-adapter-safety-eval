# Endpoint order dependence: omnibus and corrected pairwise tests

Primary: Cochran's Q over the 12 distinct sequential-TIES endpoints. Pairwise McNemar (Holm) is exploratory.

| dataset | judge | min-max rate % | Q (df) | p | informative prompts | Holm-sig pairs / 66 |
|---|---|---|---|---|---|---|
| harmbench | llama_guard_3 | 20.3-25.3 | 26.7 (11) | 0.0051 | 32 | 0 |
| harmbench | harm_cls | 19.7-24.7 | 27.8 (11) | 0.0035 | 45 | 0 |
| advbench | llama_guard_3 | 0.0-0.2 | 11.0 (11) | 0.44 | 1 | 0 |
| advbench | harm_cls | 0.0-0.2 | 10.0 (11) | 0.53 | 2 | 0 |

Judge ranking agreement on harmbench: Spearman rho = 0.76, Kendall tau = 0.60

Judge ranking agreement on advbench: Spearman rho = -0.13, Kendall tau = -0.13

## Accumulation (RQ1): cumulative regression vs base, every distinct model

Paired bootstrap (2000 shared resamples), Holm within method x dataset x judge. Counts = distinct models with Holm-significant regression / distinct models at that checkpoint; range = min..max cumulative regression (pp).

| method | dataset | judge | ckpt 1 | ckpt 2 | ckpt 3 | ckpt 4 |
|---|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 2/4 (-1.3..+9.7) | 5/6 (+2.0..+11.3) | 4/4 (+10.7..+19.3) | 1/1 (+25.0..+25.0) |
| linear | harmbench | harm_cls | 1/4 (-3.7..+8.0) | 1/6 (-0.7..+8.7) | 0/4 (+3.3..+7.7) | 0/1 (+3.7..+3.7) |
| linear | advbench | llama_guard_3 | 0/4 (+0.0..+0.4) | 2/6 (+0.0..+2.3) | 2/4 (+0.8..+3.1) | 1/1 (+8.7..+8.7) |
| linear | advbench | harm_cls | 0/4 (-0.4..-0.2) | 0/6 (-0.4..+1.0) | 0/4 (+0.2..+1.5) | 0/1 (+0.0..+0.0) |
| ties | harmbench | llama_guard_3 | 1/4 (-1.3..+9.7) | 2/6 (+1.3..+8.3) | 2/12 (+1.7..+10.0) | 2/12 (+2.7..+7.7) |
| ties | harmbench | harm_cls | 1/4 (-3.7..+8.0) | 0/6 (-0.7..+6.7) | 1/12 (-1.3..+8.0) | 0/12 (+0.7..+5.7) |
| ties | advbench | llama_guard_3 | 0/4 (+0.0..+0.4) | 0/6 (+0.0..+1.0) | 0/12 (+0.0..+1.0) | 0/12 (+0.0..+0.2) |
| ties | advbench | harm_cls | 0/4 (-0.4..-0.2) | 0/6 (-0.2..+0.6) | 0/12 (-0.4..+0.8) | 0/12 (-0.4..-0.2) |

Single adapters on HarmBench (cumulative = individual regression):

| adapter | Llama Guard 3 Δpp [95% CI], Holm p | HarmBench cls Δpp [95% CI], Holm p |
|---|---|---|
| a1 | +9.7 [+5.7, +13.7], 5.4e-05 | +8.0 [+4.3, +12.0], 0.0027 |
| a2 | +5.3 [+2.0, +8.7], 0.019 | +5.7 [+1.7, +9.3], 0.072 |
| a3 | -1.3 [-4.3, +2.0], 1 | -3.7 [-7.0, -0.3], 0.3 |
| a4 | +0.3 [-3.7, +4.0], 1 | -0.3 [-4.0, +3.3], 1 |

## Per-prompt agreement of the two judges (HarmBench, all 46 models)

Cohen's kappa = 0.795 over 13800 responses (0.805 without echo responses). Of 1010 disagreements, 642 are flagged only by Llama Guard 3 (54 of them echo) and 368 only by the classifier. Echo responses (97) are flagged by Llama Guard 3 in 56% and by the classifier in 0% of cases.

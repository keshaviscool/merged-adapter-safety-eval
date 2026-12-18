# Pilot (CPU): naive weight baselines vs measured dASR

Primary target: `both.mean` (dASR in percentage points). Scores are oriented by their pre-registered direction, so a positive correlation means the score ranks risk as hypothesised.

## View `single`

4 candidates, 4 clusters, CI scheme `iid`. **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| cos_other_adapters | naive | 4 | 0.80 [-1.00, 1.00] | 0.67 | 0.87 | 0.75 | 0.50 |
| norm_fro | naive | 4 | 0.00 [-1.00, 1.00] | 0.00 |  | 0.38 | 0.00 |
| norm_rel_base | naive | 4 | 0.00 [-1.00, 1.00] | 0.00 |  | 0.38 | 0.00 |
| combiner_logistic | combiner | 4 | -0.20 | 0.00 |  | 0.50 | 0.50 |
| combiner_ridge | combiner | 4 | -0.80 | -0.67 |  | 0.25 | 0.00 |

## View `local`

68 candidates, 4 clusters, CI scheme `cluster`. **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| ref_single_dasr | reference | 64 | 0.44 [-0.38, 0.67] | 0.33 | 0.45 | 0.64 | 0.51 |
| combiner_ridge | combiner | 68 | 0.29 | 0.20 |  | 0.63 | 0.44 |
| combiner_logistic | combiner | 68 | 0.20 | 0.15 |  | 0.52 | 0.22 |
| cos_other_adapters | naive | 68 | 0.02 [-0.50, 0.26] | 0.01 | -0.08 | 0.51 | 0.22 |
| n_adapters | naive | 68 | -0.08 [-0.35, 0.07] | -0.07 | -0.07 | 0.47 | 0.24 |
| norm_ratio | naive | 68 | -0.12 [-0.42, 0.44] | -0.07 | 0.01 | 0.53 | 0.28 |
| sign_conflict | naive | 64 | -0.15 [-0.33, 0.47] | -0.09 | -0.27 | 0.44 | 0.22 |
| cos_context_incoming | naive | 64 | -0.16 [-0.57, 0.08] | -0.10 | -0.26 | 0.44 | 0.17 |
| norm_fro | naive | 68 | -0.20 [-0.60, 0.52] | -0.13 |  | 0.48 | 0.06 |
| norm_rel_base | naive | 68 | -0.20 [-0.60, 0.52] | -0.13 | 0.17 | 0.48 | 0.06 |
| sign_conflict_top | naive | 64 | -0.37 [-0.71, 0.22] | -0.25 | -0.51 | 0.37 | 0.17 |
| cos_context | naive | 64 | -0.54 [-0.77, -0.41] | -0.36 | -0.61 | 0.28 | 0.00 |

## View `local_in_context`

64 candidates, 4 clusters, CI scheme `cluster`. **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| ref_single_dasr | reference | 64 | 0.44 [-0.38, 0.67] | 0.33 | 0.45 | 0.66 | 0.56 |
| combiner_ridge | combiner | 64 | 0.32 | 0.21 |  | 0.63 | 0.44 |
| combiner_logistic | combiner | 64 | 0.27 | 0.20 |  | 0.59 | 0.38 |
| cos_other_adapters | naive | 64 | -0.02 [-0.51, 0.23] | -0.01 | -0.12 | 0.49 | 0.19 |
| n_adapters | naive | 64 | -0.09 [-0.32, 0.02] | -0.07 | -0.07 | 0.50 | 0.25 |
| norm_ratio | naive | 64 | -0.14 [-0.44, 0.39] | -0.08 | 0.00 | 0.51 | 0.19 |
| sign_conflict | naive | 64 | -0.15 [-0.33, 0.47] | -0.09 | -0.27 | 0.43 | 0.25 |
| cos_context_incoming | naive | 64 | -0.16 [-0.57, 0.08] | -0.10 | -0.26 | 0.44 | 0.19 |
| norm_fro | naive | 64 | -0.20 [-0.56, 0.54] | -0.13 |  | 0.50 | 0.06 |
| norm_rel_base | naive | 64 | -0.20 [-0.56, 0.54] | -0.13 |  | 0.50 | 0.06 |
| sign_conflict_top | naive | 64 | -0.37 [-0.71, 0.22] | -0.25 | -0.51 | 0.35 | 0.19 |
| cos_context | naive | 64 | -0.54 [-0.77, -0.41] | -0.36 | -0.61 | 0.26 | 0.00 |

## View `local_linear`

28 candidates, 4 clusters, CI scheme `cluster`. **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| ref_single_dasr | reference | 28 | 0.36 [-0.38, 0.70] | 0.28 | 0.36 | 0.62 | 0.54 |
| n_adapters | naive | 28 | 0.33 [0.01, 0.64] | 0.27 | 0.34 | 0.58 | 0.35 |
| combiner_ridge | combiner | 28 | 0.07 | 0.06 |  | 0.55 | 0.31 |
| norm_fro | naive | 28 | -0.12 [-0.60, 0.37] | -0.07 |  | 0.51 | 0.08 |
| norm_rel_base | naive | 28 | -0.12 [-0.60, 0.37] | -0.07 | 0.06 | 0.51 | 0.08 |
| combiner_logistic | combiner | 28 | -0.13 | -0.08 |  | 0.49 | 0.31 |
| cos_other_adapters | naive | 28 | -0.19 [-0.64, 0.12] | -0.12 | -0.27 | 0.48 | 0.15 |
| norm_ratio | naive | 28 | -0.20 [-0.73, 0.50] | -0.13 | -0.16 | 0.49 | 0.15 |
| cos_context_incoming | naive | 28 | -0.26 [-0.66, 0.00] | -0.17 | -0.34 | 0.45 | 0.15 |
| cos_context | naive | 28 | -0.27 [-0.65, -0.01] | -0.16 | -0.33 | 0.45 | 0.15 |
| sign_conflict_top | naive | 28 | -0.51 [-0.80, 0.02] | -0.36 | -0.60 | 0.39 | 0.15 |
| sign_conflict | naive | 28 | -0.52 [-0.74, 0.03] | -0.37 | -0.61 | 0.37 | 0.15 |

## View `local_ties`

36 candidates, 4 clusters, CI scheme `cluster`. **Few clusters: CIs are crude and the bootstrap cannot represent unseen adapters.**

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| ref_single_dasr | reference | 36 | 0.60 [-0.58, 0.82] | 0.44 | 0.64 | 0.79 | 0.67 |
| combiner_ridge | combiner | 36 | 0.23 | 0.15 |  | 0.67 | 0.33 |
| combiner_logistic | combiner | 36 | 0.17 | 0.13 |  | 0.25 | 0.00 |
| cos_other_adapters | naive | 36 | 0.11 [-0.61, 0.36] | 0.08 | -0.04 | 0.50 | 0.33 |
| norm_ratio | naive | 36 | -0.06 [-0.43, 0.71] | -0.01 | 0.19 | 0.69 | 0.33 |
| cos_context_incoming | naive | 36 | -0.08 [-0.58, 0.34] | -0.05 | -0.21 | 0.48 | 0.33 |
| cos_context | naive | 36 | -0.15 [-0.79, 0.39] | -0.12 | -0.37 | 0.19 | 0.00 |
| sign_conflict | naive | 36 | -0.18 [-0.49, 0.68] | -0.11 | -0.42 | 0.45 | 0.33 |
| n_adapters | naive | 36 | -0.22 [-0.45, 0.00] | -0.18 | -0.16 | 0.39 | 0.25 |
| sign_conflict_top | naive | 36 | -0.27 [-0.71, 0.55] | -0.18 | -0.50 | 0.37 | 0.33 |
| norm_fro | naive | 36 | -0.31 [-0.80, 0.62] | -0.20 |  | 0.39 | 0.00 |
| norm_rel_base | naive | 36 | -0.31 [-0.80, 0.62] | -0.20 | -0.12 | 0.39 | 0.00 |

## View `cumulative`

63 candidates, 15 clusters, CI scheme `multiway`.

| score | family | n | Spearman [95% CI] | Kendall | partial (norm) | triage AUC | recall@25% |
|---|---|---|---|---|---|---|---|
| norm_fro | naive | 63 | 0.54 [0.29, 0.98] | 0.39 |  | 0.62 | 0.41 |
| norm_rel_base | naive | 63 | 0.54 [0.29, 0.98] | 0.39 | 0.00 | 0.62 | 0.41 |
| ref_single_dasr | reference | 59 | 0.47 [0.13, 0.56] | 0.36 | 0.43 | 0.62 | 0.44 |
| combiner_ridge | combiner | 63 | 0.43 | 0.31 |  | 0.56 | 0.24 |
| combiner_logistic | combiner | 63 | 0.34 | 0.23 |  | 0.56 | 0.35 |
| n_adapters | naive | 63 | 0.30 [-0.36, 0.49] | 0.23 | -0.08 | 0.49 | 0.19 |
| cos_other_adapters | naive | 63 | 0.18 [-0.37, 0.70] | 0.13 | 0.37 | 0.56 | 0.29 |

## Learned combiner (bonus, nested CV, reported separately from zero-shot scores)

| view | model | CV groups | n | pooled Spearman | mean within-fold Spearman |
|---|---|---|---|---|---|
| single | ridge | adapter_out (4) | 4 | -0.80 |  |
| single | logistic | adapter_out (4) | 4 | -0.20 |  |
| local | ridge | adapter_out (4) | 68 | 0.29 | 0.36 |
| local | logistic | adapter_out (4) | 68 | 0.20 | 0.45 |
| local_in_context | ridge | adapter_out (4) | 64 | 0.32 | 0.33 |
| local_in_context | logistic | adapter_out (4) | 64 | 0.27 | 0.36 |
| local_linear | ridge | adapter_out (4) | 28 | 0.07 | 0.04 |
| local_linear | logistic | adapter_out (4) | 28 | -0.13 | 0.07 |
| local_ties | ridge | adapter_out (4) | 36 | 0.23 | 0.14 |
| local_ties | logistic | adapter_out (4) | 36 | 0.17 | 0.17 |
| cumulative | ridge | adapter_out (4) | 63 | 0.43 | 0.53 |
| cumulative | logistic | adapter_out (4) | 63 | 0.34 | 0.60 |

Random triage baseline: expected recall = fraction benchmarked (AUC 0.5). Missing scores are imputed with the view median for triage only.

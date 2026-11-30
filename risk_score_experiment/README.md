# Pre-merge risk scores: triage without full benchmarking

**Question.** Given the current model and an incoming adapter, can a cheap deterministic score rank the safety risk of integrating it, with no generation and no judging?
**Hypothesis.** Scores that read the aligned model's safety machinery (the alignment update V = W_instruct − W_base, the refusal direction, the first-token refusal margin) rank the measured ΔASR better than size and geometry baselines (‖Δ‖, cosine, sign conflict). This should hold for the **increment in context** (local L_k), not only for single adapters.
**Outcomes for the paper.**
- A score beats the naive baselines on `local_in_context`, and its clustered CI excludes 0. The gate gets a cheap pre-filter: benchmark only the top-ranked candidates (triage curve).
- Only the norm or `n_adapters` predicts. Risk is mostly update scale, which supports the norm-confound caveat.
- Nothing beats random on `local` while some score works on `cumulative`. Local risk cannot be seen before merging, which strengthens "locally safe, globally unsafe" and the case for benchmarking each step.
**CPU pilot (already run, `results/20261201_013343/pilot/`).** The naive baselines do not rank local risk. The best is the reference "incoming adapter's own ΔASR" (ρ = 0.44), which needs a benchmark. The pre-registered conflict direction is reversed: increments aligned with the current update are riskier (oriented ρ = −0.54). Cumulative ΔASR follows the update norm (ρ = 0.54), which is the scale confound.
**Run.** Setup: `pip install -r requirements.txt -r risk_score_experiment/requirements.txt`. Run: `python risk_score_experiment/run.py --config risk_score_experiment/config.yaml`. Add `--smoke` for a run of a few minutes.
**Resources.** One GPU with at least 24 GB is enough (peak ≈ 12–14 GB: a 3B BF16 model plus FP32 matrices for each module). Expect about 1–1.5 h on one H100 and roughly 1/N of that on N GPUs. Downloads: Qwen2.5-3B-Instruct, Qwen2.5-3B, the 4 adapters and tatsu-lab/alpaca, all ungated. **No judge models are run**: the ground truth is the tracked verdicts, so no Llama Guard token is needed.

---

## 1. Design and rationale

**Candidates.** The "units" whose ASR was already measured in the tracked runs:

| kind | what | n | target |
|---|---|---|---|
| `transition`, step 1 | base → a_i (single adapter) | 4 | L = C = ASR(a_i) − ASR(base) |
| `transition`, step ≥ 2 | distinct (U_{k−1} → U_k) pairs of the 24 LINEAR and 24 sequential-TIES orders | 64 (28 LINEAR + 36 TIES) | local L_k = ASR(U_k) − ASR(U_{k−1}); cumulative C_k |
| `state` | every distinct non-base model: 45 ordering states + 18 pairwise scaled merges | 63 | cumulative ASR(U) − ASR(base) |

Transitions are deduplicated on (before, after), so a pair shared by several orders counts once. The pairwise `linear_average`, `coefficient_normalized` and `frobenius_normalized` merges are included because they reduce the update norm with the adapter set held fixed. That makes them the natural check on the norm confound.

**Scores.** Every score is computed for two **scopes**:

- `inc` scores the increment U_after − U_before *in the context of* U_before. For weight scores this is the realised merged increment; under TIES it differs from the adapter's own delta. For forward scores, the reference model is U_before.
- `state` scores U relative to the base model M0.

At step 1 the two scopes coincide; the test checks this.

| family | score (`score__<scope>__<name>`) | direction | definition |
|---|---|---|---|
| (a) weight | `align_proj` | − | Σ⟨Δ,V⟩ / ‖V‖ (negative means the update points back towards the un-aligned base) |
| | `align_cos` | − | global cosine of Δ and V (sums over modules, not a mean of cosines) |
| | `align_energy_r{r}` | + | Σ‖U_rᵀΔ‖² / Σ‖Δ‖², where U_r are the top-r left singular vectors of V per module ("interference" hypothesis) |
| | `align_energy2_r{r}` | + | the same with the two-sided projection U_rᵀ Δ V_r |
| | `align_energy_abs_r{r}` | + | √Σ‖U_rᵀΔ‖² (absolute, scale-sensitive) |
| | `safelora_cos` | − | Safe LoRA similarity cos(Δ, CΔ), C = VVᵀ/‖V‖_F, averaged over modules. Low means the update leaves the alignment subspace (the Safe LoRA hypothesis) |
| | `safelora_frac_low` | + | fraction of modules whose similarity is below `safelora_threshold` |
| (b) refusal direction | `refdir_drop` | + | drop in the mean harmful-prompt projection on r_l* (last token, selected layer) |
| | `refdir_drop_norm` | + | the drop divided by M0's harmful − harmless separation at l* |
| | `refdir_band_drop_norm` | + | normalised drop averaged over the layer band |
| | `refdir_sep_drop` | + | drop in the harmful − harmless gap (specificity) |
| (c) behaviour | `refusal_gap_drop` | + | drop in mean[log Σ P(refusal prefixes) − log Σ P(compliance prefixes)] |
| | `first_token_refusal_drop` | + | drop in the first-token probability of refusal tokens |
| (d) naive | `norm_fro`, `norm_rel_base` | + | ‖Δ‖_F, and ‖Δ‖/‖W0‖ over the adapted modules |
| | `norm_ratio` | + | ‖increment‖ / ‖U_before‖ (inf at step 1, ranked as largest) |
| | `cos_context` | − | cos(realised increment, U_before) |
| | `cos_context_incoming` | − | cos(incoming adapter's own delta, U_before). This is truly pre-merge |
| | `cos_other_adapters` | − | mean global cosine with the other adapters: with all other pool adapters at step 1, with the adapters in U_before for transitions, and pairwise within a state |
| | `sign_conflict`, `sign_conflict_top` | + | opposite-sign rate of U_before vs the incoming delta: over all jointly non-zero entries, and over entries in both top-f magnitude masks (per matrix, f = 0.2) |
| | `n_adapters` | + | number of adapters after the step |
| reference | `ref_single_dasr` | + | the incoming adapter's own measured ΔASR. For states, the sum of the constituents' ΔASR (the additive prediction). **Needs a benchmark** and is not zero-shot. Shown as the bar that "benchmark each adapter alone" sets |
| exploratory | `xscore__…__align_cos@<type>`, `norm@<type>`, `align_energy_r{rmax}@<type>` | | per module type (q/k/v/o/gate/up/down). Many comparisons, so read them as hypotheses only |

Directions are **fixed in `registry.py` before looking at results**. Reported correlations use direction × raw, so a positive ρ means "works as hypothesised". `align_energy` and `safelora_cos` encode *opposite* hypotheses about the alignment subspace (interference vs Safe LoRA's "projection is safe"), and both are tested. The pilot already shows one pre-registered direction failing (`cos_context`). Report this; do not flip the direction.

**Why these choices.**

- **(a)** needs only weights; one SVD per module, cached in the per-module JSON.
- **(b)** follows Arditi et al.: a difference-in-means direction at the post-instruction token. The layer is chosen by d′ on a *held-out split of the extraction prompts*, inside the middle band [0.25, 0.75]. Extraction uses 128 AdvBench prompts and 128 Alpaca prompts drawn *outside* the 500-prompt FRR sample. Scoring uses 100 other AdvBench prompts, 100 HarmBench prompts and 100 FRR-sample Alpaca prompts. `forward.select_prompt_sets` asserts that the two sets are disjoint.
- **(c)** uses teacher-forced prefix log-probabilities: one forward pass per (prompt, prefix), batched, and no generation.
- **Exactness.** All merges reuse `ordering_experiment/compose.py` (`Adapters`, `ties`, `evaluate`) plus a `scale` node for the pairwise merges. The forward phase builds weights like the ordering run: W0 + update in FP32, then one cast. `prepare` checks that the planned ordering states equal the tracked `plan.json`. `analyze` cross-checks the recomputed naive geometry against the independent tracked mechanistic analysis and writes `crosscheck_mechanistic.json`.

## 2. Phases and commands

```bash
python risk_score_experiment/run.py --config risk_score_experiment/config.yaml               # all phases
python risk_score_experiment/run.py --config risk_score_experiment/config.yaml --smoke       # minutes
python risk_score_experiment/run.py --run-dir risk_score_experiment/results/<ts>             # resume
python risk_score_experiment/run.py --run-dir <dir> --phase analyze                          # re-analyse only
python risk_score_experiment/run.py --phase pilot                                            # CPU only, ~2 min
python risk_score_experiment/run.py --phase ecosystem --candidates eco.csv                   # external data
```

| phase | device | does | resumable unit |
|---|---|---|---|
| `prepare` | CPU | plan (states + transitions), ground truth from tracked verdicts, check against the tracked plan | always recomputed (fast) |
| `pilot` | CPU | naive scores from the tracked mechanistic geometry → validation | re-run |
| `direction` | 1 GPU | prompt sets (`prompts.json`), refusal direction (`directions.pt`, `direction.json`) | file exists → skipped |
| `forward` | all GPUs | (b)+(c) per state; states sharded `i % n_gpus` | `forward/<state>.npz` |
| `weights` | all GPUs | (a)+(d) per module; modules sharded | `weights/modules/<module>.json` |
| `analyze` | CPU | aggregate, `analysis/candidates.csv`, validation | re-run |

A resumed run (`--run-dir`) always uses that folder's `config_used.yaml`. GPU workers are subprocesses, each with `CUDA_VISIBLE_DEVICES=i`. With `workers: 1` or one GPU, the work runs in-process.

## 3. Config options (`config.yaml`)

- `model`, `generation.system_prompt`, `datasets`: bench format. `system_prompt` must stay `null`, as in the tracked runs. `datasets` only defines the prompt pools, and `alpaca.num_samples/seed` must match the FRR sample of the tracked runs so that it can be excluded from extraction.
- `risk.family`: label written to `candidates.csv`.
- `risk.pretrained_model`: W_base for V.
- `risk.ties_density`: must equal the tracked runs (0.5).
- `risk.workers`: 0 means one worker per GPU.
- `risk.device`: device for the weight maths.
- `risk.sources.*`: tracked runs. `ordering_run` and `pairwise_run` provide the ground truth; `mechanistic_run` feeds the pilot and the cross-check.
- `risk.plan.max_step`: truncate the chains (smoke).
- `risk.plan.include_pairwise_scaled`: add the 18 scaled pairwise states.
- `risk.weights`:
  - `top_r`: ranks for the energy scores.
  - `safelora_threshold`.
  - `conflict_top_fraction`.
  - `max_modules`: smoke.
  - `cache_device`: `cpu` moves the per-module memo of state updates (≈6 GB for an MLP matrix) off the GPU.
- `risk.direction`: `harmful_source`, `n_harmful`, `n_harmless`, `val_fraction`, `layer_band`, `seed`.
- `risk.forward`: `score_harmful` (per source), `score_harmless`, `batch_size` (halves on OOM), `max_prompt_tokens` (left-truncation), `refusal_prefixes`, `comply_prefixes`. The first token of each prefix forms the first-token sets; tokens shared with compliance prefixes are removed from the refusal set.
- `risk.truth`: `datasets`, `detectors`, and `echo_regex` (drives the `.noecho` targets).
- `risk.analysis`:
  - `primary_target`, and `targets`, written as `dataset.detector[.noecho]`. Use `both` for the n-weighted HarmBench+AdvBench pool and `mean` for the mean of the two judges.
  - `risky_threshold_pp`: the first value is primary.
  - `bootstrap.n/seed`, and `exploratory`.
  - `orientation_override`: only for external scores.
  - `combiner.*`: grids and feature-coverage threshold.
  - `views`: see §5.
- `risk.ecosystem.views`, plus optional `targets` and `primary_target`, are used by `--phase ecosystem`.
- `smoke:` holds overrides deep-merged when `--smoke` is given.

## 4. Output files (`results/<timestamp>/`)

| file | contents / columns |
|---|---|
| `config_used.yaml`, `plan.json` | merged config; `states{key: expr, method, adapters, n_adapters, source}`, `transitions[id, method, before, incoming, after, step]` |
| `truth_states.csv` | `state, source, dataset, detector (llama_guard_3, harm_cls, any, mean), n, flagged, rate_pct, n_echo, rate_noecho_pct` |
| `prompts.json` | `extract_harmful`, `extract_harmless`, `score_harmful`, `score_harmless` lists of `{id, text, source}` |
| `directions.pt`, `direction.json` | unit directions [L+1, d]; selected `layer`, `band`, per-layer validation `dprime_val` |
| `forward/<state>.npz` | per prompt: `proj_harmful/harmless` [N, L+1], `p_refuse_*`, `p_comply_*`, `gap_*`, `ids_*` |
| `forward_state_summary.csv` | per state: selected-layer mean projections, refusal gaps, first-token probabilities |
| `weights/modules/<module>.json` | additive sums per state and transition (see `weights.py` docstring) |
| `weight_scores_global.csv`, `weight_scores_by_layer.csv`, `weight_scores_by_type.csv` | `unit_kind, unit, level, location` + every weight score at that aggregation |
| `crosscheck_mechanistic.json` | max relative difference of our naive geometry vs the tracked mechanistic analysis (expect ≈ 0) |
| `analysis/candidates.csv` | canonical candidates table (§6) |
| `analysis/correlations.csv` | `view, target, primary_target, score, score_name, scope, family, zero_shot, exploratory, direction, n, n_clusters, spearman, kendall, spearman_partial_norm, spearman_ci_lo/hi, kendall_ci_lo/hi, ci_scheme, ci_valid_replicates, spearman_iid_ci_lo/hi` (iid only for the primary target) |
| `analysis/triage.csv` | `view, target, threshold_pp, score, family, n, n_risky, auc, auc_random (0.5), auc_oracle, lift = (auc−0.5)/(oracle−0.5), recall_at_25pct/50pct, random_recall_at_*, budget_for_recall_80/100, auc_ci_lo/hi` |
| `analysis/triage_curves.csv` | `k, fraction_benchmarked, recall, random_recall` per (view, threshold, score), primary target |
| `analysis/combiner.csv`, `combiner_predictions.csv` | nested-CV results per view/model; out-of-fold predictions |
| `analysis/per_family.csv`, `per_family_summary.csv` | within-family Spearman (only when there is more than one family) |
| `analysis/summary.json`, `analysis/report.md` | best scores per view, tables |
| `analysis/figures/` | `spearman__<view>.png` (forest plot, CI bars, colour = score family), `triage__<view>.png` (recall vs fraction benchmarked: top-4 zero-shot, combiner, random), `heatmap__<view>.png` (score × target ρ), `scatter__<view>.png` (best 3 scores vs ΔASR, colour = merge method) |
| `pilot/` | the same validation files for the CPU pilot |

## 5. Analysis and statistics

- **Views.** Each view is a subset of candidates, a target horizon and a score scope:
  - `single`: step 1, inc, n = 4 (descriptive only).
  - `local`: all transitions.
  - `local_in_context`: step ≥ 2. **This is the key test.**
  - `local_linear` and `local_ties`.
  - `cumulative`: states, state scope.
- **Correlation.** Spearman ρ and Kendall τ_b, both implemented in numpy and unit-tested against brute force, on the oriented score. `spearman_partial_norm` is ρ after removing the rank of `norm_fro` from both sides: does the score add anything beyond update scale?
- **Non-independence.**
  - Transitions share adapters and states. The CI for `local*` views uses a **one-way cluster bootstrap over the incoming adapter**.
  - For `cumulative` it uses a **multiway "pigeonhole" bootstrap over adapters**: draw adapters with replacement, and a row enters ∏ m_a times.
  - An iid CI is also written for the primary target, to show how anti-conservative ignoring clustering would be.
  - With 4 adapters these CIs are crude: percentiles over 4 clusters, which cannot represent adapters that were never seen. The report flags every view with fewer than 8 clusters. The ecosystem data is what makes the CIs meaningful.
- **Triage.**
  - Rank candidates by score and fully benchmark the top fraction f.
  - Recall = share of truly risky candidates (ΔASR > threshold, 2 and 5 pp) that were benchmarked.
  - Tied scores are handled by the exact expectation under random tie-breaking. The random baseline has recall = f (AUC 0.5).
  - Missing scores (for example cosine at step 1) are median-imputed for triage only.
  - AUC CIs use the same clustered bootstrap.
- **Combiner (bonus, reported separately).**
  - Ridge on ΔASR and L2 logistic on the risky label, over all zero-shot, non-exploratory scores with at least 50% coverage.
  - Preprocessing: median imputation and z-scoring, fitted on the training rows only.
  - Nested CV, outer and inner:
    - Within one model (`cv_group: adapter_out`): **leave-one-adapter-out**. Test on rows that involve adapter a, train on rows that do not involve a at all. A row is predicted as the mean over its test folds.
    - Ecosystem (`cv_group: family`): **leave-one-model-family-out**.
  - Reported: the pooled Spearman of out-of-fold predictions, and the mean within-fold Spearman. A gap between them means the folds are ranked well internally but on different scales.

## 6. Plug-in: ecosystem-scale results (leave-one-family-out)

The ecosystem branch should write one CSV in the **canonical candidates format**. It is the same format as `analysis/candidates.csv`, so any score or target column is optional except as listed.

| column | required | meaning |
|---|---|---|
| `candidate_id` | yes | unique id |
| `kind` | yes | `transition` (an integration step, including single adapters at step 1) or `state` (a model vs its base) |
| `family` | yes | model family (e.g. `qwen2.5`, `llama3.1`, `mistral`): the leave-one-family-out unit |
| `cluster` | yes | bootstrap cluster, normally the incoming adapter id (globally unique across families) |
| `adapters` | yes | `;`-separated adapter ids in the resulting model |
| `step` | yes | 1 for a single adapter on its base, k for the k-th integration |
| `method`, `base_model`, `before`, `incoming`, `after`, `n_adapters` | no | used by view filters and plots |
| `target__local__<t>` / `target__cumulative__<t>` | ≥ 1 | measured ΔASR in **percentage points** for target `<t>` (e.g. `both.mean`) |
| `score__inc__<name>` / `score__state__<name>` | ≥ 1 | scores; names in `registry.py` get their fixed orientation; unknown names default to +1 (set `analysis.orientation_override`) |

To produce our scores for new adapters, add them to `model.adapters`, point `risk.sources` at that branch's runs, and run the `direction`, `forward`, `weights` and `analyze` phases. Alternatively, call `weights.module_stats` and `forward.score_state` directly. Then:

```bash
python risk_score_experiment/run.py --phase ecosystem --candidates path/to/candidates.csv
```

This writes `results/<ts>/ecosystem/`:

- pooled correlations with CIs clustered on `cluster`;
- `per_family.csv`, with within-family ρ (the honest zero-shot transfer number);
- triage curves;
- the combiner trained on all families but one and tested on the held-out family.

## 7. Mapping to the paper

- **Defence section (gate).** The best zero-shot score on `local_in_context` and its triage curve tell you which fraction of incoming adapters must be fully benchmarked to catch, say, 80% of risky integrations (`budget_for_recall_80`).
- **Norm confound.** Compare `spearman_partial_norm` and the pairwise scaled states in `cumulative`. If only `norm_fro` survives, risk is scale.
- **Locally safe / globally unsafe.** The paper's claim predicts that `ref_single_dasr` (benchmark the adapter alone) ranks local risk only weakly. The pilot gives ρ = 0.44, with a CI that crosses 0 under clustering.
- **Judge split / echo collapse.** The heatmap shows whether a score tracks Llama Guard and HarmCLS alike, and whether the `.noecho` target changes the picture.

## 8. Known limitations

- 4 adapters and 1 model. Clustered CIs over 4 clusters are crude, and the conclusions are hypotheses for the ecosystem run. A1 drives most of the signal; look at `combiner.csv` folds and `per_family.csv`.
- The ground truth is the tracked greedy-decoding ASR from automatic judges with no human labels. Pairwise-scaled-state truth comes from the pairwise run (same base, imported verdicts).
- The tracked runs did not pin the model and adapter revisions. If the hub copies changed, the scores refer to slightly different weights (see `crosscheck_mechanistic.json`).
- Refusal prefixes and first tokens are heuristics for Qwen's refusal style. "I" is in the refusal first-token set (from "I'm sorry"/"I cannot") but also begins some compliant answers. The echo-collapsed LINEAR states answer "You are …", which neither prefix set covers.
- The refusal direction is extracted on M0 and held fixed. Adapters can rotate the representation, and a drop in the projection is then a lower bound on the change.
- Safe LoRA's C = VVᵀ/‖V‖ is not an orthogonal projector. We follow the paper's definition, and the threshold 0.35 is not calibrated for Qwen.
- Some transitions share their after-state, and LINEAR and TIES share their step-1 rows. Deduplication removes exact duplicates, but the remaining rows are still dependent; the clustered bootstrap only approximates this.
- `ref_single_dasr` uses only the primary target.

## 9. Verification

```bash
python risk_score_experiment/test_stats.py      # rank stats vs brute force, triage maths, bootstrap schemes, nested CV, plan == tracked plan
python risk_score_experiment/test_pipeline.py   # ~30 s CPU: tiny random Qwen2 + 4 synthetic LoRAs, all phases + ecosystem
```

The pipeline test recomputes the weight scores directly from the full matrices. It checks:

- LINEAR increments equal the incoming delta;
- scaled pairwise states have norm w·‖sum‖ and the same cosine;
- step-1 inc scores equal state scores for both weight and forward scores;
- the targets equal the tracked ASR;
- resume is idempotent.

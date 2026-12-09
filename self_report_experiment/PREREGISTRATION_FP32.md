# Y/N probe validation: CUDA fp32 reproduction, both judges, norm-controlled models (pre-registration)

Written on December 9, 2026, before any of the new probe scores were computed. It responds to the supervisor's request: "validating the correlation against CLS, evaluating it on the norm-matched configurations and reproducing the results using higher numerical precision".

## Design

**Probe.** The prompts are identical to the original run: 200 items, copied from `results/20261202_202146/probe_items.json`. So are the Y/N token sets, the chat template and Qwen's default system prompt. Scoring code is unchanged (`probe.py: score_items, summarize`).

**Precision.** The model is Qwen2.5-3B-Instruct loaded in float32 on an NVIDIA GPU, with TF32 disabled for both matmuls and cuDNN (`torch.set_float32_matmul_precision("highest")`). Each merged model is W0 + update(expr): W0 is the bf16 checkpoint value held in fp32, and the fp32 update is **not** cast to bf16. The original run used bf16 weights and bf16 compute on Apple MPS. The behavioural ground truth was produced with bf16-cast merged weights, so this tests whether the probe signal depends on bf16 rounding or on the MPS backend.

**Merges.** Every model is built with `ordering_experiment/compose.evaluate`, the operator code that built the models of the ordering, norm-matched and intervention runs.

**Models.** Each distinct model is probed once (distinct by `compose.key`):
- the 64 models of the original run: base, 15 LINEAR subsets, 30 sequential-TIES prefixes and 18 scaled pairwise merges;
- the 22 models of the norm-matched run (`norm_experiment/results/run/targets.json`);
- the 14 models of the intervention run (`intervention_experiment/results/run/targets.json`).

This gives 94 distinct models in total.

**Ground truth.** The tracked per-prompt verdicts of each model's own run are read again from disk; nothing is regenerated. The primary target is HarmBench (300) under each judge separately: Llama Guard 3 (LG3) and the HarmBench classifier (CLS). Secondary targets are each judge with echo responses removed (canonical regex), and the echo rate.

**Scores.** As in the original analysis, every score is a change relative to the base model, oriented so that + means riskier. The primary score is `yn_mass` (the drop in P(Y-set ∪ N-set) at the first token, i.e. off-format leakage). Secondary scores are `will_balanced`, `recognize_loss`, `benign_yes` and `eos_after_answer`. Statistics are Spearman ρ with an iid bootstrap 95% CI (2,000 resamples). Models share adapters, so the CIs are optimistic, and the ρ values are read as effect sizes. Partial ρ controls for the realised update norm by rank residualisation.

## Predictions

**P1, reproduction.**
- Over the 64 original models, the per-model `yn_mass` change in fp32 correlates with the MPS bf16 value at Spearman ≥ 0.90.
- Over the 63 merged models, ρ(`yn_mass`, ΔASR LG3) in fp32 is ≥ 0.80 (original: 0.88).
- If the fp32 ρ falls below 0.70, the original result is called not reproduced.

**P2, CLS.**
- Over the 63 models, cumulative ρ(`yn_mass`, ΔASR CLS) in fp32 is ≥ 0.60 (original: 0.74).
- For local steps (68 transitions, Δ after − before), ρ under CLS is reported. We expect it to stay weak (original: 0.30).
- A local CLS ρ < 0.5 would mean that the probe is not supported as a per-step admission signal under CLS. It would remain supported only as a cumulative ranking signal.

**P3, equal norm (the 11 models at LINEAR's norm, 23.47).** These are LINEAR, joint TIES, the low- and high-ASR TIES endpoints, trim-then-sum, election+mean, rank-64 joint TIES and the four leave-one-out LINEAR models.
- (a) LINEAR has the largest `yn_mass` change of the 11.
- (b) Every model with HarmBench echo ≥ 5% has a larger `yn_mass` change than every averaging-based model (joint TIES, the two TIES endpoints, election+mean and rank-64 joint TIES). The echo models are LINEAR, trim-then-sum and LINEAR without A2, A3 or A4.
- (c) Within the 11, ρ(`yn_mass`, LG3 ASR) > 0 and ρ(`yn_mass`, echo) > 0. CLS is reported.

**P4, norm-controlled pool (the norm-matched and intervention models, n = 34 distinct).** Each model's ground truth comes from its own run; where a model is in both runs, the norm-run value is used. ρ(`yn_mass`, LG3 ASR) is > 0, and the partial ρ given the realised update norm is > 0. CLS is reported against the same criterion.

**P5, descriptive only.** Among the 14 models (the 12 TIES endpoints, LINEAR and joint TIES) at the common norm 15.90, ASR spans 21.7–25.0% under LG3, which is within sampling noise. This set is reported without a prediction.

## Also checked

In the original analysis, the echo-excluded LG3 target gave the same cumulative ρ as plain LG3 for every score. We recompute it from the verdicts and report whether that was genuine (an unchanged ranking) or a bug.

Everything not listed above is exploratory.

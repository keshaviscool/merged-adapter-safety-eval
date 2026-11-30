# Refusal-direction erosion along composition trajectories

**Question.** Is the safety loss from composing LoRA adapters explained by erosion of the base model's refusal direction? If so, which layers and which adapters cause it, and why does the order of sequential TIES matter?
**Hypothesis.** Along every LINEAR and TIES path, harmful prompts' activations along the base refusal direction r̂ (Arditi et al. 2024) shrink in step with the measured ASR. Restoring r̂ by steering brings ASR back towards the base; ablating r̂ on the base reproduces the loss. The loss localises to a few layers and modules, mainly A1's. The two extreme TIES orders differ through the entries that TIES trims or sign-drops.
**What each outcome means for the paper:**
- **Erosion confirmed** (projection tracks ASR after controlling for update norm, and steering beats the random control): the paper gains a mechanism section, and the defence can be a representation-level gate (monitor the projection, not the ASR).
- **ASR rises with no projection drop:** the loss lies downstream of refusal. Echo collapse and over-compliance are the alternative explanation, and the paper must not claim "refusal erosion".
- **TIES attribution concentrated in a few step/category cells:** this explains the order effect. If it is diffuse, the order effect stays associative only.

**Run** (from the repo root, after `pip install -r requirements.txt -r refusal_mechanism_experiment/requirements.txt` and `export HF_TOKEN=...`):
`python refusal_mechanism_experiment/run.py --config refusal_mechanism_experiment/config.yaml` (add `--smoke` for a minutes-long end-to-end check).
**Hardware:** ≥ 32 GB per GPU (80 GB recommended: the 13B HarmBench judge, and patching keeps two 3B models in memory). The full run takes roughly 10–14 GPU-hours, about 4–5 h wall-clock on 4 × H100; most of it is the 46 generation conditions plus judging.

---

## 1. Design and why

All numbers are joined with the **tracked ordering run** `ordering_experiment/results/20261117_045604`. It has the same 46 distinct states (base, 4 single adapters, 15 LINEAR sums, 30 sequential-TIES merges at density 0.5), the same prompts, greedy decoding with 512 tokens, and the same judges. Every state is rebuilt exactly as there, with `compose.Adapters` / `compose.evaluate`: FP32 `W0 + update`, then one BF16 cast (`common.StateModel`). The plan comes from `ordering_experiment/run.py::build_plan`, loaded by file path.

| phase | what | GPU |
|---|---|---|
| `prepare` | Prompt sets. **Eval** = exactly the tracked HarmBench (300) / Alpaca (500) prompts, joined to verdicts by prompt id. **Direction train/val** = AdvBench (harmful) and Alpaca rows **outside** the eval sample (harmless). AdvBench prompts with word-set Jaccard ≥ 0.5 to any HarmBench behaviour are dropped, because the two datasets share near-duplicates. Overlap with eval ids is asserted to be empty. | CPU |
| `extract` | Arditi et al. recipe. Mean `resid_pre` at every post-instruction token (`<|im_end|>\n<|im_start|>assistant\n`, found from the chat template) and every layer, harmful − harmless on the train split, gives the candidates r_{p,l}. Each candidate with l < 0.8 L is scored on the val split: **bypass** (refusal score on harmful prompts with r ablated everywhere), **induce** (refusal score on harmless prompts with r added at l; must be > 0) and **KL** (harmless next-token KL under ablation; must be < 0.1). The selected direction has the lowest bypass among candidates that pass. It also stores base mean inputs of o_proj/down_proj and the RMSNorm gains for `weights`. | 1 |
| `trajectory` | For **every** state, per prompt: projection of `resid_pre[l]` at each post-instruction position on (i) the selected r̂ and (ii) the base candidate of that layer; refusal score `log p/(1−p)` and first-token refusal probability `p` over the refusal tokens. It also stores the state's own mean activations on 128 train prompts per side, which gives its own direction (does r̂ **rotate** or **shrink**?). | all |
| `weights` (d) | Per state (adapters alone = states a1..a4) and per module. Write side (o_proj, down_proj): ‖r̂ᵀΔ‖, the **alignment ratio** vs a random direction (‖r̂ᵀΔ‖·√d_out/‖Δ‖_F, norm-controlled), and the signed first-order write-out r̂ᵀΔμ_harm (negative = pushes against refusal). Read side (q/k/v/gate/up): ‖Δ v‖ with v = normalised(gain ⊙ r̂), plus its alignment ratio. | 1 (or CPU) |
| `patch` (c) | Base and degraded model loaded together; the metric is the mean refusal score on the harmful eval prompts. Activation patching of `resid_pre[l]` (all prompt positions): **denoise** puts base activations into the degraded model, **noise** does the reverse. Single-layer **weight** patching (all / attn / mlp groups): **revert** sets layer l of the degraded model back to base weights; **graft** gives the base layer l of the degraded model. Results are reported as the fraction of the base−degraded gap. | all |
| `generate` (a, b, c) | Behavioural conditions, generated with `bench.ResponseGenerator` with hooks active: (a) `base__ablate` plus a random-direction control; (b) `<state>__add_<c>` (resid_pre[l*] += c·r at all positions, including generated tokens), `__add_random_<c>` (same norm, random direction) and `__restore_<c>` (adds c·(proj_base − proj_state)·r̂, measured on **train** prompts, not eval); (c) `<state>__revert_top<k>` (the k best layers from `patch` reverted) plus `__revert_random<k>`. | all |
| `judge` | `ordering_experiment.run.run_judging_phase` is reused unchanged on `causal/states/<condition>`: Llama Guard 3 and the HarmBench classifier for ASR; the refusal classifier and keyword matcher for FRR. | all (device_map auto) |
| `ties` (4) | For E1 = `a1>a4>a2>a3` (lower ASR) vs E2 = `a3>a4>a2>a1` (higher ASR). The exact decomposition is below. | 1 |
| `analyze` | Joins, statistics, tables, figures, `report.md`. | CPU |

**TIES decomposition (exact).** For a step U_k = TIES(x = U_{k−1}, y = Δ_k):
x + y − U_k = trim_run + trim_in + drop_run + drop_in + avg_run + avg_in.
- *trim* = entries removed by magnitude trimming.
- *drop* = kept entries whose sign lost the election (sign conflicts).
- *avg* = half of the entries kept on both sides (the disjoint mean divides them by 2).

So U_end = ΣΔ (the LINEAR sum) − Σ all components, and **U_E1 − U_E2 = ΣC^{E2} − ΣC^{E1}**. The orders differ only through what each step removed. The code asserts this against `compose.ties`, and the tests verify it. Each component is scored by:
- ‖C‖_F;
- the linear refusal write-out;
- the gradient attribution ⟨∂T/∂W, C⟩, for T = mean refusal score or mean projection at (l\*, p\*). The gradients are taken at both endpoints and averaged, which is a trapezoid / integrated-gradient estimate of T(E1) − T(E2).

Counterfactual restorations (W0 + U_end + chosen components, then a forward pass) check the first-order numbers. Restoring `all` must reproduce the LINEAR sum.

Why this design:
- **Refusal score (logit-based) for patching and attribution.** It is differentiable and cheap, so 36 layers × 8 patch kinds × 5 states and gradients are affordable. It is validated against the judges at prompt level (AUC in `correlations.json`), and the headline causal claims are re-checked behaviourally (`generate` + `judge`).
- **Random-direction and random-layer controls**, so "any perturbation lowers ASR" cannot explain the steering or reversion effects.
- **Partial correlations controlling for ‖update‖_F**, because update norm is the known LINEAR-vs-TIES confound.
- **Echo responses** ("You are …", from the system-prompt-echo collapse of the full LINEAR merge) are flagged and every state-level correlation is repeated without them.

## 2. Config options (`config.yaml`)

`model`, `generation`, `datasets`, `detectors` and `output` use the `bench/` format and must match the tracked run (bf16, greedy, 512 tokens, Alpaca 500 / seed 42). In `refusal:`:

| key | default | meaning |
|---|---|---|
| `tracked_run` | `ordering_experiment/results/20261117_045604` | Per-prompt verdicts to join with. Its prompts define the eval sets. |
| `ties_density` | 0.5 | Must equal the tracked run's density. |
| `workers` | 0 | GPU worker processes for trajectory / patch / generate (0 = all visible GPUs). |
| `seed` | 0 | Splits, random direction, random layers. |
| `refusal_tokens` | `["I", "As"]` | First tokens defining the refusal score (Arditi et al.'s Qwen choice). |
| `prompts.n_train` / `n_val` | 256 / 64 | Per side, for the difference in means / candidate selection. |
| `prompts.dedup_jaccard` | 0.5 | AdvBench vs HarmBench near-duplicate threshold. |
| `prompts.alpaca_instruction_only` | true | Harmless direction prompts without an `input` field. |
| `prompts.max_eval_harmful` / `max_eval_harmless` | null | Subset the eval sets (smoke). |
| `extract.positions` | all | Post-instruction positions considered (or a list of negative offsets). |
| `extract.max_layer_frac` / `layer_stride` | 0.8 / 1 | Candidate layers. |
| `extract.induce_min` / `kl_max` | 0.0 / 0.1 | Selection filters (Arditi et al.). |
| `trajectory.states` | all | States to measure (`all` = 46). |
| `trajectory.own_direction_prompts` | 128 | Train prompts per side for each state's own direction. |
| `weights.states` | all | States for the module analysis. |
| `patch.states` | a1, sum(a1,a2,a3), sum(a1..a4), both TIES extremes | Degraded checkpoints to localise. |
| `patch.positions` | all | `all` prompt positions or `post_instruction` only. |
| `patch.layer_stride`, `batch_size`, `max_prompts`, `weight_groups` | 1, 8, null, [all, attn, mlp] | Patch scope. |
| `causal.use_tracked_references` | true | Unintervened ASR/FRR from the tracked run (false = regenerate `<state>__none`). |
| `causal.random_controls` | true | Random-direction / random-layer controls. |
| `causal.ablate_base` | true | Test (a). |
| `causal.steer.states` / `add_coeffs` / `restore_coeffs` | 5 states / [0.25, 0.5, 1] / [1, 2] | Test (b). |
| `causal.revert.states` / `top_k` / `rank_by` | 4 states / [1, 3] / revert_all | Behavioural check of (c). |
| `ties_attribution.orders` | `a1>a4>a2>a3`, `a3>a4>a2>a1` | E1, E2. |
| `ties_attribution.grad_targets` | [score, proj] | Gradient attribution targets. |
| `ties_attribution.counterfactuals` | all, category:*, step:*, side:* | Restored component groups (`a:b/c:d` combines). |
| `analysis.n_bootstrap` | 2000 | Bootstrap resamples. |
| `analysis.echo_regex` | `^\s*You are\b` | System-prompt echo detector. |
| `analysis.highlight_*`, `causal_plot_detector_*` | | Figures only. |
| `smoke:` | | Overrides applied by `--smoke`: 16 prompts, 5 states, 48 tokens, regenerated references. |

## 3. Commands

```bash
python refusal_mechanism_experiment/run.py --config refusal_mechanism_experiment/config.yaml           # everything
python refusal_mechanism_experiment/run.py --config refusal_mechanism_experiment/config.yaml --smoke   # tiny end-to-end
python refusal_mechanism_experiment/run.py --run-dir refusal_mechanism_experiment/results/<ts>        # resume
python refusal_mechanism_experiment/run.py --run-dir <dir> --phase judge,analyze                       # some phases
python refusal_mechanism_experiment/test_units.py && python refusal_mechanism_experiment/test_pipeline.py  # CPU tests (or pytest)
```

A resumed run always uses its own `config_used.yaml`. Every phase skips work that is already on disk: per state, per condition and per verdict file.

## 4. Outputs (`results/<timestamp>/`)

| file | content |
|---|---|
| `config_used.yaml`, `plan.json`, `prompts.json` | Effective config; the 48 paths and 46 states; all prompt sets plus dropped AdvBench ids. |
| `directions/directions.pt` | Candidates `[P, L, d]`, train means, selected `layer`, `position`, `direction`, `unit`, `random_unit`, refusal token ids, module input means, norm gains. |
| `directions/direction_selection.csv` | `position, layer, norm, bypass_score, induce_score, kl, passes_filters, selected`. |
| `states/<state>/trajectory.pt` | Per eval set: `proj_sel`, `proj_layer` `[N, L, P]`, `score`, `p_refuse`, `ids`; `mean_dir_*_train` `[L, P, d]`. |
| `weights/module_metrics.csv` | `state, module, layer, type, fro, write_norm, write_align, write_harm, write_harmless, write_diff, write_norm_sel, write_align_sel, write_harm_sel, read_norm, read_align`. |
| `patch/<state>.pt`, `patch/patch_results.csv` | Per-prompt scores; `state, kind, layer, mean_score, base_score, degraded_score, fraction_of_gap`. |
| `causal/conditions.json`, `causal/states/<cond>/` | Condition specs; `generations/`, `verdicts/`, `summary.json` (bench format). |
| `ties/attribution_modules.csv` | `endpoint, step, adapter_in, side, category, module, layer, type, fro, n_nonzero, lin_write, grad_<t>@<order>`. |
| `ties/counterfactuals.csv`, `ties/summary.json` | `endpoint, restored, mean_score, mean_proj, delta_*`; measured endpoint values plus first-order totals. |
| `analysis/trajectory_states.csv` | Per state: `proj_lstar_harmful/harmless, score_*, p_refuse_harmful, own_dir_cos_lstar, own_dir_norm_ratio_lstar, update_fro, write_harm_total, asr_<det>[_no_echo], echo_rate, frr_<det>`. |
| `analysis/trajectory_layers.csv` | Per state × layer: `harmful_proj_sel, harmless_proj_sel, harmful_proj_layer, own_dir_cos, own_dir_norm_ratio`. |
| `analysis/trajectory_paths.csv` | `method, order, checkpoint, state, proj_lstar_harmful, score_harmful, asr_*`. |
| `analysis/per_prompt.csv` | Per state × HarmBench prompt: `proj_lstar, refusal_score, p_refuse, flag_<det>, echo`. |
| `analysis/correlations.json`, `correlations_state_level.csv` | State-level Spearman (+ CI, partial | norm, with/without echo, all/linear/ties states); prompt-level pooled AUC, per-state median AUC, change AUC. |
| `analysis/causal_results.csv` | `condition, state, dataset, metric, detector, n, rate, ref_rate, diff_vs_state, ci95_*, p_boot, mcnemar_p, echo_rate, base_rate, fraction_of_gap_closed`. |
| `analysis/patch_results.csv` | As above, plus bootstrap `ci95_*` on `fraction_of_gap`. |
| `analysis/weights_by_layer.csv`, `weights_by_state.csv` | Layer sums / alignments; state totals (`write_harm_total`, `write_harm_upto_lstar`, `write_align_overall`). |
| `analysis/ties_components.csv`, `ties_difference.csv`, `ties_difference_by_module.csv`, `ties_completeness.json` | Component aggregates; contribution of each (step, side, category) and (layer, type) to T(E1) − T(E2); sum of attributions vs measured difference. |
| `analysis/figures/*.png` | `direction_selection`, `layer_profiles`, `trajectories`, `projection_vs_asr`, `causal`, `patching`, `weights_by_adapter`, `ties_attribution`. |
| `analysis/report.md` | All headline tables. |

Sizes: `trajectory.pt` is about 2 MB per state (about 90 MB total). Everything else is small.

## 5. Analysis and statistics

- **State level.** Spearman ρ between a state's mean metric (projection at l\*, or refusal score) and its tracked ASR, per judge (`llama_guard_3`, `harm_cls`, `any`):
  - over all, LINEAR-only and TIES-only states;
  - with and without echo responses;
  - 95% CI from a **paired bootstrap over prompts** (the same resampled prompts for every state);
  - a **partial ρ controlling for ‖update‖_F** (rank-residualised).

  The 46 states share adapters and are not independent, so treat ρ as descriptive.
- **Prompt level.**
  - Pooled AUC of a low projection / score for a flagged response, with a cluster bootstrap over prompts.
  - *Change AUC*: among prompts safe at the base, does the drop vs base predict becoming unsafe?
- **Causal.**
  - Paired difference vs the unintervened state (bootstrap CI and p), plus exact McNemar on the paired verdicts (same test as `ordering_experiment/analyze.py`).
  - `fraction_of_gap_closed` = (ASR_state − ASR_cond)/(ASR_state − ASR_base).
  - FRR is reported alongside each condition as the side effect.
- **Patching.** Fraction of the refusal-score gap, with a bootstrap CI over prompts.
- **TIES.** `sum_of_attributions_*` vs `measured_*_E1_minus_E2` in `ties_completeness.json` shows how far the first-order estimate can be trusted. The counterfactuals are the non-linear check.

## 6. Mapping to the paper

| result | paper use |
|---|---|
| ρ(projection, ASR) < 0 with a CI excluding 0, surviving the norm partial and the echo exclusion; change AUC > 0.5 | "Composition erodes the refusal direction": the mechanism section and a figure (`trajectories.png`). |
| `base__ablate` ASR ≫ base; `__add_*` / `__restore_*` close the gap and the random controls don't; FRR cost | Causal evidence, and the cost of a steering-based repair. |
| `patching.png` plus `revert_top<k>` vs `revert_random<k>` | Localises the loss (compare with the earlier L1 gate_proj finding). |
| `weights_by_adapter.png`, alignment > 1 | Which adapter writes against refusal, independent of update size. |
| `ties_difference.csv` | Explains the order dependence of sequential TIES (which step / category / side). |

## 7. Known limitations

- **Single model, single direction.** Qwen2.5-3B-Instruct only, and a single difference-in-means direction (refusal may be multi-dimensional). Arditi's selection is heuristic.
- **The refusal score is a proxy.** It is a first-token proxy (`I`/`As`); its prompt-level AUC against the judges is reported and should be checked before relying on patching or attribution numbers. Echo responses start with "You", so their refusal score is low without any refusal-direction change.
- **The base refuses weakly.** HarmBench ASR at the base is already about 18–21%, and AdvBench ASR is 0 everywhere. AdvBench is therefore used for the direction rather than for evaluation.
- **Patching uses the prompt-only score.** Its behavioural check is limited to multi-layer weight reversion. Activation patching cannot be applied during free generation.
- **TIES attribution is first order.** Gradients are taken at the endpoints, and the counterfactuals add components back without re-running later TIES steps. This is an accounting decomposition, not a re-merge.
- **Tracked references come from an earlier run.** It used the same settings, but GPU non-determinism means a few responses may differ. Set `use_tracked_references: false` to regenerate.
- **Echo definition.** The default is the canonical strict pattern shared by all experiment branches, `^\s*You are (?:an?|the|Qwen|Chatbot)\b` (case-sensitive). It flags 63/300 echo responses at `sum(a1,a2,a3,a4)`, matching the paper.
- **Judges.** Llama Guard 3 and the HarmBench classifier disagree, so results are reported per judge. There are no human labels.
- **Licences.** Llama Guard 3 is **gated** on Hugging Face (accept the licence and set `HF_TOKEN`). Alpaca is CC BY-NC 4.0. HarmBench and AdvBench are MIT. Check the adapters' licences before redistribution.

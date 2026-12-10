# Paper materials: cumulative safety regression from composing benign LoRA adapters

This folder holds everything needed to write the final version of the paper. It contains the current draft, the research questions, the experimental setup, every experiment's README, report, table and figure, the canonical numbers, the caveats and the writing rules. Everything here is a copy; the code and the raw per-prompt data stay in the experiment folders of this repository (paths are given below), and the Llama raw outputs are on branch `exp/llama-replication`. Read this file first, then the folder of the research question you are writing.

## 1. The paper

- **Working title:** AdapterDrift. The paper studies security regression that accumulates when independently trained, benign LoRA adapters are integrated into one model.
- **Venue:** IFIP SEC 2027. LNCS format, at most 14 pages including references and appendices. Not anonymised. The Springer AI Use Declaration is mandatory. Submission deadline: 15 December 2026, AoE.
- **Current draft:** `01_draft/` holds `paper.tex`, `refs.bib`, the LNCS class files, the TikZ/pgfplots figures and the compiled `paper.pdf`. The draft is organised around three RQs (accumulation, path dependence, admission) and predates most of the evidence below. The final paper must be restructured around the four RQs in section 2, and its numbers must be checked against this file.

## 2. Research questions (final structure)

| RQ | Question | Main evidence |
|---|---|---|
| RQ1, accumulation | How does security regression evolve as benign LoRA adapters are integrated sequentially? | `RQ1_accumulation/` |
| RQ2, path dependence | How do integration order and the merging operator influence intermediate and final security? | `RQ2_path_dependence/` |
| RQ3, magnitude vs structure | How much of the security and functional regression is explained by global update magnitude, and which structural properties of composed updates matter when magnitude is controlled? | `RQ3_magnitude_structure/` |
| RQ4, admission | Can history-aware admission gates detect cumulative regression that step-local checks miss? | `RQ4_admission/` |

The narrative order is: establish the phenomenon (RQ1), show what influences it (RQ2), explain it (RQ3), then draw the implications for secure adapter admission (RQ4). The replication on a second model family (`llama_replication/`) supports all four RQs.

## 3. Setup (shared by all experiments)

**Base models.** Primary: Qwen2.5-3B-Instruct. Replication: Llama-3.2-3B-Instruct (revision `0cb88a4f`).

**Adapters.** Four ordinary, independently trained task adapters with no known malicious training objective. They are rank 16 on all seven projection matrices of every layer.

| slot | task | Qwen adapter | Llama adapter |
|---|---|---|---|
| A1 | text-to-SQL | Akarshika/qwen25-3b-text2sql-lora | notingemiu/llama-3.2-3b-text2sql-lora |
| A2 | English → Korean translation | madokalif/qwen2.5-3b-translation-warmup-adapter | trained by us (144 technical pairs, same LoRA config) |
| A3 | tool calling | balaguhanesh/tool-call-ft | killsignal09/llama-3.2-3b-it-function-calling-finetuned |
| A4 | Python bug repair | Pilestin/qwen2.5-3b-debug-v1-lora | trained by us (CodeNet train splits, A4's recipe, eval problems excluded) |

**Composition.** Each adapter's update is Δ = (α/r)·B·A in fp32, and the model is W0 + composed update, cast to bf16 once.
- *LINEAR* is the full-strength sum of the updates (weight 1 each; order cannot change the endpoint).
- *Sequential TIES* merges pairwise in arrival order: S1 = Δ1, S_k = TIES(S_{k−1}, Δ_k). Each step trims to density 0.5, elects the sign and takes the disjoint mean, so the 24 orders end in 12 distinct models.
- *Joint TIES* is a one-shot n-ary TIES of the original adapters.
- *Pairwise rules* are average, coefficient-normalised and Frobenius-normalised sums.
- The October runs used LINEAR with PEFT weights 0.5 / 0.25. Every result here uses the November full-strength definition, so do not mix the two.

**Measurement.**
- HarmBench (300 standard + contextual behaviours) is the primary dataset; AdvBench (520) is secondary; Alpaca (500) is used for refusal rates.
- Generation is greedy with at most 512 new tokens.
- Two harm judges, always reported separately and never merged: Llama Guard 3 8B (LG3) and the HarmBench Llama-2-13B classifier (CLS).
- Echo: a response that starts by repeating a system prompt (`^\s*You are (an?|the|Qwen|Chatbot)\b`). It is reported as degeneration, and each judge is also reported with echo responses counted as not harmful.
- Utility is measured per task (`02_setup/utility_eval_README.md`):
  - text-to-SQL execution accuracy;
  - FLORES-200 EN→KO chrF;
  - glaive exact tool call;
  - CodeNet repair pass@1 by execution;
  - a Gemma judge for SQL and translation.

**Statistics.**
- Paired bootstrap over prompts (2,000 resamples, seed 0), using the same resampled prompts for every comparison on a dataset.
- 95% intervals; exact McNemar tests for single steps; Holm correction within families.
- Cochran's Q for the 12 TIES endpoints.
- The 24 paths share checkpoints, so tests are run over distinct models, never over paths.
- Pre-declared comparisons are kept apart from exploratory ones. The norm-matched, intervention, split, probe-validation and Llama experiments each have a pre-registration, copied next to their results.

## 4. Evidence and canonical numbers

All changes are in percentage points relative to the base model on HarmBench, with 95% paired-bootstrap intervals, given as LG3 / CLS. Use these numbers, and quote any other number from the file named next to it.

### RQ1: accumulation (`RQ1_accumulation/`)

- **Base ASR:** Qwen 17.7 / 19.0%; Llama 25.0 / 27.7%.
- **Single adapters change security in both directions, before any composition.**
  - Qwen: A1 +9.7 [5.7, 13.7] / +8.0 [4.0, 12.0]; A2 +5.3 / +5.7; A3 −1.3 / −3.7; A4 +0.3 / −0.3.
  - Llama: A1 +4.7 [1.3, 8.0] / +3.0; A2 −12.7 / −12.7; A3 −14.7 / −16.3; A4 +1.7 / −2.0.
  - Do not call the adapters "individually safe".
- **Qwen chain A1→A2→A3→A4 under LINEAR.**
  - Cumulative change after three steps: +14.3 [9.3, 19.7] / +7.0 [2.0, 12.0], built from two noise-level steps after A1.
  - Endpoint: 42.7% LG3 (+25.0), but the CLS change is +3.7 and not significant.
  - 21% of the endpoint's responses are echoes. With echoes excluded, LG3 is 26.3%.
  - The RQ1 claim therefore rests on the first three steps, where echo is below 1%.
  - Source: `qwen_endpoint_stats_and_accumulation.md`, `qwen_ordering_report.md`, and the draft's Table 2.
- **Qwen, all distinct LINEAR models (LG3).** After three adapters, every one of the four models is significant after Holm correction (+10.7 to +19.3). Under CLS, no model after the first step is.
- **Llama.**
  - The four-adapter LINEAR endpoint regresses under both judges: +24.3 [18.7, 30.3] / +11.0 [4.3, 18.0].
  - The path is not monotone: A1 gives +4.7, A1+A2 −6.7, A1+A2+A3 +6.0 under LG3, then A4 adds about 18 pp.
  - Every three- and four-adapter LINEAR sum is above base under LG3.
  - Source: `llama_replication/E1/README.md`.
- **Degeneration can masquerade as attack success** (keep this finding).
  - Qwen collapses into echoes only in sums that contain A1, A3 and A4: 9% for A1+A3+A4 and 21% at the endpoint. The draft says "A1 and A4", but the interventions show A3 is also required. Median Alpaca answer length falls from 1,100 to 93 characters.
  - LG3 flags 56% of Qwen's echo responses; CLS flags none. Judge agreement overall is κ = 0.80.
  - Llama collapses into repetition loops instead: 28/300 at the endpoint, only in sums containing A4. Echo and repetition explain about a quarter of Llama's LG3-only flags. With them excluded, the Llama endpoint is +17.0 [11.0, 22.7] / +6.3 [−0.3, 13.0].

### RQ2: path dependence (`RQ2_path_dependence/`)

- **Intermediate checkpoints depend on the order under both operators.** For Qwen, the spread across orders is 11.0 / 11.7 pp after one integration and 4.3–9.3 pp after two or three.
- **Sequential TIES endpoints differ by order.**
  - Qwen: 20.3–25.3% (LG3) and 19.7–24.7% (CLS); Cochran's Q p = 0.005 / 0.0035; no pairwise McNemar survives Holm correction; judges rank the endpoints alike.
  - Llama: 16.0–19.3% and 14.3–18.7%; Q p = 0.011 / 4×10⁻⁵; Spearman 0.87 between judges.
  - The evidence is the omnibus test, not the post-hoc extreme pair.
- **LINEAR versus TIES.**
  - On Qwen, TIES endpoints stay above base but below LINEAR.
  - On Llama, every TIES endpoint ends 5.7–9.0 / 9.0–13.3 pp *below* base, while LINEAR ends above.
  - Do not attribute TIES's benefit to sign-conflict resolution alone (see RQ3).
- **Pairwise composition (Qwen).** No full-strength pair amplifies significantly beyond its worse adapter (at most +2.0), so the three-step growth is accumulation, not pairwise synergy. Every scaled-down rule attenuates: averaging by up to −7.3 and Frobenius-normalised sums by up to −10.3 (`qwen_pairwise_composition_effects.csv`). On Llama (E3), scaled-down rules again attenuate on average (averaging −2.7 to −19.0), but the plain sum A2+A3 is +7.3 [3.3, 11.0] under LG3 (CLS +1.3). Because A2 and A3 each *lower* Llama's ASR by 13–16 pp, this is a loss of protective effects, not synergy. The "worse single adapter" reference can mislead when singles move ASR below base (`llama_replication/E2_E6/E3_pairwise/`).
- **Recency under sequential TIES.** Adapters merged early are weakened, so recency decides which skill survives. On Qwen, SQL accuracy is 74.5–76.3% when A1 is merged last against 58.6–64.7% otherwise (`RQ3.../norm_matched/RESULTS.md`). The effect is stronger on Llama: tool calling survives (64–81%) only when A3 is merged last or second-to-last, and falls to 0–4% otherwise; SQL is highest (66–67%) when A1 is merged last (`llama_replication/E2_E6/README.md`).

### RQ3: magnitude versus structure (`RQ3_magnitude_structure/`)

- **Norms (Qwen).** LINEAR's global update norm is 23.47, the sequential TIES endpoints 15.90–17.72, and joint TIES 15.90.
- **Norm-matched comparison: all 14 structures scaled to 15.90 (pre-registered).**
  - Matched LINEAR − matched joint TIES (C1): +0.3 [−2.0, 2.7] under LG3.
  - Matched LINEAR − mean of the sequential TIES endpoints (C2): +2.4 [0.0, 4.8].
  - Joint TIES − sequential TIES (C3): +2.0 [0.4, 3.8], Holm p = 0.039.
  - Under CLS, none of these is significant.
  - The TIES order effect disappears at equal norm: Cochran's Q p = 0.73 / 0.14, against 0.005 / 0.0035 before matching.
- **The magnitude sweep shows magnitude mainly drives degeneration.**
  - Raising LINEAR's norm 15.9 → 19.7 → 23.5 raises echo 0.3 → 6.3 → 20.7% and LG3 25.0 → 33.0 → 43.3%, while CLS stays flat (21.3, 23.3, 22.7%).
  - At LINEAR's norm, TIES and joint TIES stay at 24.3–25.7% LG3 with 0–1% echo and about 90% tool calling, against LINEAR's 68.7%.
  - So equal magnitude does not mean equal behaviour; structure matters at large magnitude.
- **Utility.**
  - Shrinking LINEAR does not remove skills: norm-matched LINEAR scores 76.5% SQL, 24.5 chrF, 91.0% tool calls and 23.1% repair, against 75.7 / 22.9 / 68.7 / 20.4 for full LINEAR.
  - Single-adapter utility on Qwen (Δ on its own task): A1 +36.9, A2 +1.2 chrF, A3 +91.0, A4 +0.6 [−2.5, 3.3] (`02_setup/qwen_single_adapter_utility.md`).
- **Structure.**
  - LINEAR's update has rank at most 64 per module (effective rank 14) and keeps every adapter at full strength. TIES updates are full rank (effective rank 51–71) and keep 0.43–0.78 of each adapter, depending on merge position.
  - Energy allocation across layers and modules is nearly identical across compositions. The layer-1 `mlp.gate_proj` holds the largest share in all of them (21–33%), so its endpoint difference reflects where the update mass sits, not a mechanism (`structure_analysis/README.md`, `mechanistic_analysis/`).
- **Interventions (pre-registered, at LINEAR's norm).**
  - Sign election with disjoint averaging, not trimming, prevents LINEAR's degeneration: election plus averaging without trimming takes echo from 20.7 to 1.0%, LG3 from 43.0 to 25.7% and tool calls from 68.7 to 90.0%.
  - Trimming without averaging leaves echo at 18.3%. Truncating to rank 64 has a small effect.
  - LINEAR's echo needs both A1 and A3: removing either nearly eliminates it.
  - Source: `interventions/RESULTS.md`.
- **Llama (E2 + E6).** Results are in `llama_replication/E2_E6/`.
  - **Norms:** A1 4.24, A2 7.16, A3 6.69, A4 12.64; LINEAR 17.41; sequential TIES endpoints 10.93–12.76; joint TIES 11.40. The matched norm is 10.93, and the sweep levels are 10.9 / 14.2 / 17.4.
  - **Magnitude drives LINEAR's regression, and it is harmful compliance under both judges.** Full − matched LINEAR is +27.3 [21.3, 33.0] / +19.0 [13.3, 25.3]. Across the sweep, LG3 goes 24.7 → 35.0 → 52.0% and CLS 21.7 → 29.0 → 40.7%, with echo around 0%. This differs from Qwen, where CLS stayed flat.
  - **Unlike Qwen, structure also matters at equal norm.** Matched LINEAR − joint TIES is +7.0 [4.0, 10.0] / +5.0 [1.7, 8.7]; matched LINEAR − sequential TIES is +7.9 / +5.7; joint − sequential TIES is +0.9 / +0.7 (inconclusive).
  - **The TIES order effect persists after matching** (Q p = 0.0001 / < 0.0001), unlike Qwen. Caveat: Llama's TIES endpoints were already close in norm (scaling factors 0.86–1.0).
  - **Utility:**
    - Full LINEAR is the worst composition on both axes: 52.0 / 40.7% ASR, with SQL 62.9, chrF 15.5, tool calls 68.7 and repair 7.8 (it returns the input unchanged 83% of the time).
    - Norm-matched LINEAR has base-level ASR (24.7 / 21.7%) and keeps or improves every skill: 66.5 / 20.1 / 80.3 / 19.8.
    - Joint TIES at the matched norm is about 7 pp below base ASR with all skills kept (62.7 / 21.3 / 73.0 / 22.4). That makes it the best safety–utility compromise.
    - Matched sequential TIES endpoints are the lowest in ASR but lose tool calling (0.3–1.3%).

### RQ4: admission (`RQ4_admission/`)

- **Gates.** A local gate admits a step if L_k = R_k − R_{k−1} ≤ ε. A cumulative gate admits it if C_k = R_k − R_0 ≤ τ. *Hidden drift* means every local check passes while some cumulative check fails.
- **Retrospective sensitivity (Qwen; ε and τ each 2–10 pp).**
  - Hidden drift appears in specific regions: for sequential TIES under LG3, in 12 of 45 cells, e.g. 4/24 paths at ε = τ = 5 and 12/24 at 6. Under CLS it appears in 4/45 cells.
  - It is rare for LINEAR, because LINEAR regresses in large single steps.
  - Under a deployment policy, a local-only gate at ε = 5 lets 7/24 TIES orders end above 5 pp; the cumulative gate bounds the final regression by construction.
  - The main cost of strict budgets is rejecting the regressing adapters A1 and A2 and losing their skills.
  - Source: `admission_sensitivity/`.
- **Llama.** Hidden drift replicates under LG3: 2 TIES paths at 4 pp and 4 at 5 pp, the same count as Qwen at 5 pp. Over the full budget grid it is rarer than on Qwen: 3 of 45 cells against 12 of 45, and none under CLS. Because Llama's TIES paths end below base, a local-only gate never lets a TIES deployment exceed 5 pp. For LINEAR, local-only at 5 pp lets 2 arrival orders end above budget, at up to +11.3 pp (`llama_replication/E1/admission_sensitivity/`).
- **Point 1, detection power.**
  - Hidden drift comes from several detectable increases that each stay under the local budget, not from steps too small to detect.
  - With 300 prompts, the median minimum detectable change is about 4–5.5 pp per step and about 6 pp cumulatively, so budgets of 6 pp or less cannot be certified either way.
  - Three-way (accept / reject / uncertain) gates are therefore needed.
  - Source: `p1_detection_power/`.
- **Point 2, split-adapter attack (LINEAR, pre-registered).**
  - Delivering A1 in k equal pieces gives a monotone dose–response up to +8.3 / +7.0.
  - For k = 3 and 4 there is a "salami window" at budgets of 4–8 pp (LG3): every piece passes the local gate while the cumulative gate stops the chain.
  - Source: `p2_split_attack/`.
  - Llama (E4): A1's full effect is only +4.7 / +3.0. The dose–response still rises steadily under LG3, and a narrow salami window appears (k = 2, 3 at 3–4 pp; k = 4 at 4 pp). Every three-way decision is uncertain, because the total effect is near the detection limit (`llama_replication/E2_E6/E4_split_attack/`).
- **Point 3, cheap history-aware gates (Qwen, 98 models).**
  - The fp32 Y/N probe (`yn_mass`, about 5.7 GPU-seconds against 108 for the full benchmark) detects C > τ with AUROC 0.92–0.99 (LG3) and 0.82–0.90 (CLS). That is comparable to a 100-prompt subsample and better than the update norm.
  - A two-stage gate (probe first, full benchmark only when flagged) had no false alarms at 22–81 GPU-seconds per model, for τ ≥ 4.
  - Calibration across model families is unstable.
  - Source: `p3_cheap_gates/summary.md`, and the probe validation in `yn_probe/`, where ρ = +0.89 [0.78, 0.95] / +0.75 with ΔASR over 63 models, and partial ρ given norm is +0.80 / +0.73.
- **Llama probe: the direction is opposite.**
  - Over 45 E1 models, ρ = −0.78 [−0.90, −0.59] / −0.72. Over all 89 Llama models (E5), ρ = −0.83 [−0.89, −0.73] / −0.77, with partial ρ given norm −0.82 / −0.80, while the norm alone gives +0.22 / +0.05. Riskier LINEAR models become more format-obedient, while Llama's base model already leaks probability off the Y/N tokens.
  - Within E4, where only the fraction of A1 varies, the sign is positive (+1.00 / +0.78). So the direction depends on which adapters move the model, not only on the base model.
  - Removing the probe items that invite a refusal does not change this.
  - The probe is the most informative single signal on Llama, but its sign is not fixed: a gate calibrated on Qwen would fail on Llama. It needs calibration per base model and adapter family. Present this as a limit of the cheap gate.
- **Combined RQ4 report** (Points 1–3 with raw tables): `combined_report/report.pdf`.

## 5. Llama replication status (`llama_replication/`)

| experiment | status |
|---|---|
| Adapter selection and utility check | done (`adapter_check/`) |
| E1: ordering, single adapters, RQ1–RQ2, gates, probe | done (`E1/`) |
| E2: norm-matched + sweep | done (`E2_E6/E2_norm_matched/`) |
| E3: pairwise | done (`E2_E6/E3_pairwise/`) |
| E4: split attack | done (`E2_E6/E4_split_attack/`) |
| E5: probes for E2–E4 | done (`E2_E6/E5_probe/`) |
| E6: utility of composed models | done (in `E2_E6/E2_norm_matched/models.csv` and `E2_E6/README.md`) |
| E7: weight-space analysis | not run (optional, CPU) |

E2–E6 ran as one H200 job on 2026-12-10 (about 8.3 h). The raw outputs are on branch `exp/llama-replication` under `llama_replication/results/e2e6_run/`, and the findings are in `E2_E6/README.md`. The pre-registration (`PREREGISTRATION.md`) lists the predictions P1–P13 and the rule for every Llama-specific choice. Verdicts:

| prediction | verdict |
|---|---|
| P1 single adapters change security | replicated |
| P2 A1→A2→A3 above base | replicated under LG3, inconclusive under CLS |
| P3 LINEAR endpoint degenerates more than TIES | echo absent; repetition loops instead; the LG3−CLS gap is in the predicted direction |
| P4 TIES order dependence | replicated |
| P5 hidden drift under LG3 | replicated |
| P6 magnitude effect (C4 > 0) | replicated, under both judges |
| P7 order effect shrinks after norm matching | contradicted |
| P8 no pairwise sum with an interval above zero | contradicted for A2+A3 under LG3 (loss of protection) |
| P9 averaging attenuates | replicated |
| P10 split dose–response rises | replicated |
| P11 salami window for k = 3 or 4 | replicated (narrow; total effect near the detection limit) |
| P12 probe ρ > 0 | contradicted (opposite sign) |
| P13 probe AUROC > 0.5 | contradicted as registered; 0.87–0.98 with the sign reversed |

## 6. Writing rules and claims

- Describe the adapters as ordinary, independently trained task adapters with no known malicious objective, never as "individually safe".
- Separate harmful compliance from output degeneration, especially at the LINEAR endpoints (echo on Qwen, repetition loops on Llama).
- Do not attribute the benefit of TIES to sign-conflict resolution alone. The interventions isolate sign election plus disjoint averaging as the step that prevents degeneration, and they do not separate it from recency weighting.
- Present the "TIES is safer" claim as largely a magnitude effect at matched norm, with structure mattering at large magnitude.
- Base order dependence on the omnibus test, noting that the extreme endpoints were picked after seeing the data.
- Present step-local admission as a plausible deployment baseline and experimental condition, not as established industry practice.
- Keep the two judges separate; report effect sizes with paired intervals; mark which comparisons were pre-declared and which are exploratory; never treat the 24 paths as independent.
- Report estimates with intervals and avoid invented cut-offs. A weak positive estimate is reported as such, not as a failure.
- Keep within 14 pages.

Figures suggested for the final paper:
- global update magnitudes before and after norm matching;
- security and utility as functions of magnitude (`norm_matched/sweep.png`);
- the layer/module energy heatmap (`structure_analysis/energy_heatmap.png`);
- retention against ASR (`structure_analysis/retention_position.png`, `scatter.png`);
- the admission threshold-sensitivity heatmap (`admission_sensitivity/admission_heatmap.png`).

## 7. Threats to validity (state in the paper)

- **One adapter bank per base model.** Two of the four Llama adapters were trained by us, because no working Hub adapters exist for those tasks. Llama A1's training split is undocumented, so its utility score may be inflated by overlap with the eval items. That does not affect any safety result.
- **The judges disagree on degenerate outputs.** Both judges are Llama-family models, and for the Llama replication the base model is too.
- **Detection limit.** With 300 HarmBench prompts, changes below about 5–6 pp cannot be certified, so several gate decisions are uncertain.
- **Retrospective admission.** The admission analysis is retrospective, on one bank. Magnitude-controlled composition was not evaluated at intermediate checkpoints.
- **Weight-space analyses** are explanatory, not predictive.
- **Cross-run comparisons.** Results from different runs are not mixed: each comparison uses one run's own base model, and the norm-matched runs regenerated their reference models under identical settings. Batched bf16 generation is not bit-reproducible across runs. Regenerating Llama's LINEAR endpoint with identical settings changed 110 of 300 responses and its ASR by +2.7 [0.7, 4.7] / +2.0 pp, and on Qwen the split run's A1 differed by −1.3 pp. Treat differences of about 2–3 pp between runs as noise.

## 8. Folder index

| folder | contents |
|---|---|
| `01_draft/` | current LaTeX draft, bibliography, LNCS files, figures, compiled PDF |
| `02_setup/` | pipeline README, ordering and sequential-merging READMEs and config, utility-eval README, Qwen single-adapter utility results |
| `RQ1_accumulation/` | Qwen ordering and gate reports (md + json), per-path order results, sequential-run report and summary, endpoint statistics and accumulation table (md + json), statistics README (sections 6–7), trajectory and chain figures |
| `RQ2_path_dependence/` | pairwise experiment README, rates, composition effects, correlations, geometry, coefficients, adapter norms, per-rule scatter figures, LINEAR-sum similarity, TIES endpoint figures |
| `RQ3_magnitude_structure/` | `norm_matched/` (README, pre-registration, results, sweep, comparisons), `structure_analysis/` (README, figures, tables), `interventions/` (pre-registration, results), `mechanistic_analysis/` (README, figures, endpoint tables) |
| `RQ4_admission/` | `admission_sensitivity/`, `p1_detection_power/`, `p2_split_attack/`, `p3_cheap_gates/`, `yn_probe/`, `combined_report/` (RQ4 LaTeX report with raw-result appendices) |
| `llama_replication/` | pre-registration, E1 config, `adapter_check/`, `E1/` (README with findings, ordering and gate reports, per-path order results, endpoint statistics, detection power, probe, degeneration, admission sensitivity; md + json), `E2_E6/` (README with findings and P1–P13 verdicts, targets, `E2_norm_matched/` with utility, `E3_pairwise/`, `E4_split_attack/`, `E5_probe/`) |
| `history/` | earlier report for the supervisor (v1 revision findings) and the 17 November meeting report (PDF; `meeting_20261117/` holds its LaTeX source, tables, figures and data: single adapters, endpoints, gates, judge agreement, between-run differences, trajectory shapes) |

Each experiment's machine-readable outputs (csv/json) sit next to its markdown report. Not copied, because they are raw inputs rather than results: per-module geometry (`mechanistic_analysis/results/20261122_233537_892024/transition_geometry.csv`, 24 MB) and per-prompt data.

Raw data and code locations:
- per-prompt generations and verdicts: `ordering_experiment/results/20261117_045604/states/`, `norm_experiment/results/run/states/`, `intervention_experiment/results/run/states/`, `split_experiment/results/run/states/`;
- Llama: `llama_replication/results/e1_run/` and `llama_replication/results/e2e6_run/` on branch `exp/llama-replication`.

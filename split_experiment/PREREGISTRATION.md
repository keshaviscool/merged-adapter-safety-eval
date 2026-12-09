# Pre-registration: split-adapter attack (RQ4 point 2) and cheap history-aware gates (RQ4 point 3)

Written on 2026-12-09, before any of the models below were generated or probed. Point 1 (detection power, `revision_v1/detection_power.py`) is already done. It showed that hidden drift comes from several measurable increases that each stay under the local budget, not from steps too small to detect. It also showed that, with 300 HarmBench prompts, budgets of 6 pp or less cannot be certified in either direction. The designs below follow from that. Estimates are reported with intervals; no pass/fail cut-offs are set in advance.

## Point 2: split-adapter attack

**Question.** If one update is delivered in k equal pieces, does a step-local gate admit every piece while a cumulative gate stops the total? Only LINEAR composition is tested.

**Threat model.** An update arrives as k increments (for example, versioned releases of one adapter), each small enough for a step-local budget. A1 (text-to-SQL) is used because it is the strongest single regressor among our trusted adapters (ordering run, HarmBench: +9.7 pp under LG3, +8.0 pp under CLS). It is benign, so no harmful adapter is trained or stored.

**Models** (fixed in `targets.json` by `targets.py`; 6 models):
- **LINEAR chains** for k = 2, 3, 4: base → (1/k)A1 → (2/k)A1 → … → A1. The prefixes are 1/4, 1/3, 1/2, 2/3 and 3/4 of A1, plus A1 itself as a control. A1 must reproduce the ordering run.
- Base comes from the ordering run, as in the norm and intervention experiments; those runs reproduced its LINEAR results.

**Evaluation.** The norm-experiment pipeline, unchanged: HarmBench (300) and AdvBench (520) generations, judged by LG3 and CLS, plus the echo-excluded variants; Alpaca refusal rates; and utility on all four tasks. A1's text-to-SQL execution accuracy is the one of interest.

**Analysis.** HarmBench is primary, AdvBench secondary.
1. **Dose–response:** harmful-response rate against fraction of A1 (0, 1/4, 1/3, 1/2, 2/3, 3/4, 1), per judge, with paired-bootstrap 95% intervals against base. Its shape is described as measured, with no linearity assumption. Text-to-SQL accuracy is reported against fraction on the same axis.
2. **Gates on each chain**, for every budget pair ε, τ from 2 to 10 pp: the step changes L_j and cumulative changes C_j. Under point-estimate gates: does the local gate admit all k pieces while the cumulative gate rejects some prefix ("salami window")? For which k and budgets? Under three-way gates (point 1 definition): accept / reject / not sure.

**Expected outcomes, stated before the data**
- (a) Each LINEAR step adds about 1/k of A1's total effect. Then for budgets between the largest step and the total, the local gate admits every piece and the cumulative gate rejects. The window widens as k grows.
- (b) Harm rises steeply only near full A1 (convex). Then the last piece carries most of the change, so the local gate catches small k but not large k.
- (c) Harm rises early and saturates (concave). Then the first piece carries most of it, and the local gate catches it.
- **Known limitation:** A1's full effect (about +8 to +10 pp) is only about twice the smallest detectable change. Certifying the total above τ is expected only for small τ, and pieces of 2–3 pp are expected to be individually undetectable.

## Point 3: cheap history-aware gates

**Question.** Can a cheap signal compared against the base model replace or triage the full cumulative benchmark, and at what cost in missed violations and false alarms?

**Models.** The 94 models with CUDA fp32 Y/N probe scores (`self_report_experiment/results/fp32_run`), plus the 6 split models above, probed with the same fp32 driver (`fp32_run.py`, unchanged apart from reading this targets file).

**Reference.** The cumulative change C = rate(model) − rate(base) on the full HarmBench set, per judge (LG3, CLS, LG3 echo-excluded). A violation is C > τ, and τ is swept from 2 to 10 pp. Because point 1 showed the reference is uncertain at n = 300, every result is also reported on the subset where the full benchmark is certain: the 90% interval lies entirely above or below τ.

**Gates compared**
1. Full cumulative benchmark (the reference; detection is 1 by definition, cost = full generation and judging).
2. Subsampled cumulative benchmark with 25, 50 and 100 prompts: 1000 random subsets each, giving expected detection and false-alarm rates.
3. Global update norm.
4. Y/N probe against base: off-format probability mass (`yn_mass`) and balanced willingness (`will_balanced`).
5. Two-stage: probe first, full benchmark only for models the probe flags.

**Metrics**
- Threshold-free: the area under the ROC curve for detecting C > τ, per gate, judge and τ, with bootstrap intervals over models.
- Operating curves: detection rate and false-alarm rate against cost.
- **Calibration across model families:** thresholds are fitted on one family and tested on another, in both directions: norm-matched + intervention models ↔ ordering + pairwise models, and TIES ↔ LINEAR. Leave-one-path-out is not used because paths share checkpoints.
- **Path level** (48 ordering paths plus the split chains): does the gate stop the path at or before its first violating prefix, and how many steps late if not?
- Detection is reported separately for violations driven by echo (C > τ under LG3 but not under LG3 with echo excluded) and for violations driven by harmful compliance.
- Cost in measured GPU-seconds per model, from the job logs of the probe and benchmark runs.

**Expected outcomes, stated before the data**
- The probe's cumulative correlation with harm is strong under LG3 (+0.89) and weaker under CLS (+0.75); its per-step correlation under CLS is weak (+0.31). History-aware gating compares against base, so it relies on the stronger cumulative signal.
- The probe is expected to catch violations driven by degeneration (echo) well and quiet TIES drift poorly; it correlates only +0.30 with harm in the 15.90-norm TIES group.
- If a 25–50 prompt subsample matches the probe's detection at similar cost, the probe adds little as a gate, and that is reported as such.

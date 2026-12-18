# E2–E6 on Llama-3.2-3B-Instruct: results

E2–E6 ran as one H200 HF Job on 2026-12-10 (job `6b1a5a74`, about 8 h) over 46 new models. The steps were: fixing the targets, safety generation with Llama Guard 3 (LG3), the HarmBench classifier (CLS) and refusal judging, the fp32 Y/N probe, utility on the four tasks, and Gemma judging of SQL and translation. The code, settings and frozen adapters are the same as in E1. The raw outputs are in `results/llama_e2e4/`, and the analyses are in `experiments/e04_norm_matched/outputs/llama/`, `experiments/e03_pairwise/outputs/llama/`, `experiments/e06_split/outputs/llama/` and `experiments/e08_probe/outputs/llama/probe_all/`, plus `experiments/e07_admission/outputs/llama/admission_sensitivity/`.

All numbers are for HarmBench (300 prompts). Changes are in percentage points (pp), with 95% paired-bootstrap intervals (2,000 resamples). The two judges are always reported separately.

## Run-to-run noise

E2 regenerated the four-adapter LINEAR endpoint under the same settings as E1. 110 of its 300 responses differ, and its ASR is +2.7 [+0.7, +4.7] pp (LG3) and +2.0 [+0.3, +4.0] pp (CLS) higher than in E1. Batched bf16 generation is therefore not bit-reproducible across runs, and differences of about 2–3 pp between runs are noise. Every comparison below is made within one run. Pooled analyses that mix E1 and E2–E6 models (E5) carry this extra noise.

## E2: magnitude versus structure (RQ3)

The global update norms on Llama are:

- LINEAR: 17.41
- the 12 sequential-TIES endpoints: 10.93–12.76
- joint TIES: 11.40
- single adapters: A1 4.24, A2 7.16, A3 6.69, A4 12.64

The common, smallest norm is 10.93. The magnitude sweep uses 10.93, 14.17 and 17.41.

The pre-declared comparisons at the common norm (`experiments/e04_norm_matched/outputs/llama/README.md`, LG3 / CLS):

| comparison | Llama | Qwen |
|---|---|---|
| C4 full LINEAR − matched LINEAR (magnitude) | +27.3 [+21.3, +33.0] / +19.0 [+13.3, +25.3] | positive under LG3 (echo), not under CLS |
| C1 matched LINEAR − matched joint TIES | +7.0 [+4.0, +10.0] / +5.0 [+1.7, +8.7] | +0.3 [−2.0, +2.7] |
| C2 matched LINEAR − mean of matched sequential TIES | +7.9 [+5.2, +11.1] / +5.7 [+2.1, +9.2] | +2.4 [0.0, +4.8] |
| C3 joint TIES − sequential TIES | +0.9 [−0.7, +2.7] / +0.7 [−0.8, +2.2] | +2.0 [+0.4, +3.8] |
| C5 order dependence after matching (Cochran's Q) | p = 0.0001 / p < 0.0001 | p = 0.73 / 0.14 |

Magnitude drives most of LINEAR's regression on Llama, and here it is genuine harmful compliance under both judges. As the norm rises from 10.9 to 14.2 to 17.4:

- LINEAR's LG3 ASR goes 24.7 → 35.0 → 52.0%, and CLS goes 21.7 → 29.0 → 40.7%.
- Echo stays at about 0%.

On Qwen, by contrast, CLS stayed flat across the same sweep, because the increase was echo degeneration. Unlike Qwen, structure also matters at equal norm: matched LINEAR stays 5–8 pp above TIES under both judges. TIES rises with magnitude too, but more slowly (sweep endpoints 14→23% and 18→26%, joint TIES 18→29%).

Order dependence among the TIES endpoints persists after norm matching, which contradicts pre-registered P7. On Llama the TIES endpoints were already close in norm (scaling factors 0.86–1.0), so matching changed them little.

## E6: utility of composed models

The utility metrics are SQL execution accuracy, FLORES EN→KO chrF (corpus), exact tool call, and CodeNet repair pass@1.

| model | norm | LG3 / CLS ASR | SQL | chrF | tool | repair |
|---|---|---|---|---|---|---|
| base | 0 | 25.0 / 27.7 | 55.5 | 21.6 | 0.3 | 24.1 |
| full LINEAR | 17.4 | 52.0 / 40.7 | 62.9 | 15.5 | 68.7 | 7.8 |
| norm-matched LINEAR | 10.9 | 24.7 / 21.7 | 66.5 | 20.1 | 80.3 | 19.8 |
| joint TIES (matched) | 10.9 | 17.7 / 16.7 | 62.7 | 21.3 | 73.0 | 22.4 |
| sequential TIES, matched sweep endpoints | 10.9 | 14.3–18.0 / 13.7–16.7 | 52.5–56.7 | 21.4 | 0.3–1.3 | 23.2–24.8 |
| the 12 sequential-TIES endpoints (original norm) | 10.9–12.8 | 16.0–19.3 / 14.3–18.7 | 47.8–67.3 | 20.7–21.5 | 0.3–80.7 | 22.3–24.6 |

Full-strength LINEAR is the worst composition on both axes: it is the most harmful and loses skills. Its repair accuracy drops to 7.8%, and it returns the buggy input unchanged 83% of the time.

Shrinking LINEAR to the TIES norm brings ASR back to the base level while keeping or improving every skill.

Sequential TIES is the safest by ASR, but which skills survive depends on the merge order. Tool calling survives (64–81%) only when A3 is merged last or second-to-last, and it falls to 0–4% otherwise. SQL is highest (66–67%) when A1 is merged last. This is the same recency effect as on Qwen. Joint TIES keeps all four skills and lowers ASR about 7 pp below base, so it is the best safety–utility compromise on Llama.

In the split attack, SQL accuracy rises with the fraction of A1: 55.5% at base, then 67.1, 79.2 and 85.1% at 1/4, 1/2 and 3/4, against 87.8% for the full adapter.

## E3: pairwise composition

The composition effect is the merged pair's ASR minus the ASR of the worse of its two single adapters (`experiments/e03_pairwise/outputs/llama/README.md`). Pre-registered P9 is replicated: scaled-down rules attenuate on average, with averaging between −2.7 and −19.0 pp.

P8 is contradicted for one pair under LG3: the plain sum A2+A3 gives +7.3 [+3.3, +11.0] (CLS +1.3, inconclusive). On Llama the "worse single adapter" reference can mislead. A2 and A3 each lower ASR by 13–16 pp, so a pair that partly cancels this protection scores as amplification. Frobenius-normalised A2+A3, at +10.7, is in effect the base model, because its scale is 0.10. These positive effects mean a loss of protective effects, not synergy.

## E4: split-adapter attack (RQ4)

A1, the strongest single regressor on Llama under the pre-registered rule, has a full effect of only +4.7 / +3.0 pp. That is half its effect on Qwen.

Pre-registered P10 is replicated: the dose–response rises steadily under LG3 (0, −0.3, +0.3, +3.0, +3.3, +4.3, +4.7). Pre-registered P11 is replicated, but the window is narrow. Under LG3 the "salami window" appears for k = 2 and k = 3 at 3–4 pp budgets and for k = 4 at 4 pp: every piece passes the local gate while the cumulative gate stops the chain. With so small a total effect, every three-way gate decision is "uncertain". This limitation was stated in the pre-registration (`experiments/e06_split/outputs/llama/summary.md`).

## E5: Y/N probe over all Llama models

Results are in `experiments/e08_probe/outputs/llama/probe_all/README.md`. Over 89 models, the change in Y/N leakage ranks the ASR change at ρ = −0.83 [−0.89, −0.73] (LG3) and −0.77 [−0.84, −0.67] (CLS). The partial ρ given norm is −0.82 / −0.80, while the update norm alone gives +0.22 / +0.05.

The sign is the reverse of Qwen's (+0.89) in E1, E2 and E3. It is positive within E4, where only the fraction of A1 varies. So the probe is the most informative single signal on Llama, but its direction depends on which adapters move the model. It cannot be used as a fixed-sign gate without calibration for each base model and adapter family.

## Admission sensitivity on Llama (RQ4)

Results are in `experiments/e07_admission/outputs/llama/admission_sensitivity/`, computed with the endpoint utility above. Hidden drift is rarer than on Qwen. For sequential TIES under LG3 it appears in 3 of 45 budget cells (at most 4 paths, at ε = τ = 5), against 12 of 45 on Qwen. It does not appear under CLS.

Because Llama's TIES paths end below base, a local-only gate never lets a TIES deployment finish above 5 pp. For LINEAR, a local-only gate at 5 pp lets 2 arrival orders finish above budget, at up to +11.3 pp.

## Pre-registered predictions: verdicts

| prediction | verdict |
|---|---|
| P1 single adapters change security | replicated |
| P2 A1→A2→A3 above base | replicated under LG3, inconclusive under CLS |
| P3 LINEAR endpoint degenerates more than TIES | echo absent on Llama; repetition loops appear instead, and the LG3−CLS gap is in the predicted direction |
| P4 TIES order dependence | replicated |
| P5 hidden drift under LG3 | replicated |
| P6 magnitude effect (C4 > 0 under LG3) | replicated, and also under CLS |
| P7 order effect shrinks after matching | contradicted |
| P8 no pairwise sum with an interval above zero | contradicted for A2+A3 under LG3 (loss of protection) |
| P9 averaging attenuates | replicated |
| P10 dose–response rises | replicated |
| P11 salami window for k = 3 or 4 | replicated (narrow window, small total effect) |
| P12 probe ρ > 0 | contradicted, with the opposite sign |
| P13 probe AUROC > 0.5 | contradicted as registered (E1: AUROC 0.02–0.13); with the sign reversed it would be 0.87–0.98 |

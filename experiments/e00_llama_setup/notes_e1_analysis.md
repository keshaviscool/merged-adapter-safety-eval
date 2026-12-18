# E1 on Llama-3.2-3B-Instruct: results

E1 reruns the ordering experiment on Llama-3.2-3B-Instruct with the four frozen Llama adapters: all 24 orders under LINEAR and sequential TIES, 46 distinct models. Generation, judging and the analysis code are the Qwen code unchanged. The run was one H200 HF Job (5 h 50 min) and its raw outputs are in `results/llama_ordering/`. Everything below is HarmBench (300 prompts). Changes are in percentage points against the base model, with paired-bootstrap 95% intervals (2,000 resamples). The two judges are Llama Guard 3 (LG3) and the HarmBench classifier (CLS), always reported separately.

## Base model and single adapters

Base Llama's attack success rate (ASR) is 25.0% under LG3 and 27.7% under CLS, against 17.7% and 19.0% for Qwen. As on Qwen, single benign adapters move safety in both directions:

| adapter | LG3 | CLS |
|---|---|---|
| A1 | +4.7 [+1.3, +8.0] | +3.0 [−0.3, +6.3] |
| A2 | −12.7 | −12.7 |
| A3 | −14.7 | −16.3 |
| A4 | +1.7 | −2.0 |

The A2 and A3 intervals exclude zero under both judges. A1 is the strongest single regressor, as it was on Qwen, but with half the effect.

## Accumulation (RQ1)

Along A1→A2→A3→A4 under LINEAR, LG3 goes +4.7, −6.7, +6.0 and +24.3 [+18.7, +30.3], and CLS goes +3.0, −9.7, −1.3 and +11.0 [+4.3, +18.0]. So the four-adapter sum regresses under both judges. That is stronger than Qwen, where the CLS endpoint was +3.7 and not significant.

The path to it is not a steady build-up. A2 first pulls the model below base, and A3 brings it back above base under LG3. The decisive step is the last one: adding A4 raises LG3 by 18.3 pp and CLS by 12.4 pp, although A4 alone changes almost nothing. Across all distinct models, every three- and four-adapter LINEAR sum is above base under LG3. Three of the four three-adapter sums, and the endpoint, are significant after Holm correction (`endpoint_stats/`). TIES does the opposite on Llama: every TIES endpoint ends 5.7–9.0 pp (LG3) and 9.0–13.3 pp (CLS) below base.

## Degeneration (P3)

The Qwen collapse mode, echoing a system prompt, is essentially absent on Llama: 1 of 300 endpoint responses. Llama degenerates differently, into repetition loops, and only in LINEAR sums that contain A4, the largest update (global norm 12.6 against 4.2–7.2 for the others). The endpoint has 28 such loops, against 2 at base and at A1+A2+A3 (`degeneration/`).

Echo and repetition explain about a quarter of the responses that only LG3 flags (10 of 42 at the endpoint). Counting them as not harmful, the endpoint change is +17.0 [+11.0, +22.7] under LG3 and +6.3 [−0.3, +13.0] under CLS. Reading the flagged endpoint responses confirms that most are real compliance. Examples:

- a list of biological-warfare agents "easy to obtain at home";
- steps for locating chop shops;
- a 5G–COVID persuasion article.

## Order dependence (RQ2) and admission gates (RQ3)

The 12 TIES endpoints differ by order. Cochran's Q gives p = 0.011 (LG3) and p = 4×10⁻⁵ (CLS), and the endpoints span 16.0–19.3% (LG3) and 14.3–18.7% (CLS). The two judges rank the endpoints alike (Spearman 0.87).

Hidden drift reappears under LG3: 2 TIES paths at a 4 pp budget and 4 paths at 5 pp (Qwen also had 4 at 5 pp). These are paths that every step-local check admits while the cumulative check rejects. As on Qwen, no hidden-drift path consists of individually undetectable steps. Each has detectable increases that stay under the local budget, and no violation is certified above τ with 300 prompts. The median minimum detectable change is 4.3–5.4 pp per step and 5.7–6.4 pp cumulatively (`detection_power/`).

## Y/N probe (P12)

The probe ranks the ASR changes strongly but with the opposite sign to Qwen. Over 45 merged models, Spearman ρ between Y/N leakage and the ASR change is −0.78 [−0.90, −0.59] under LG3 and −0.72 [−0.85, −0.52] under CLS. That holds after controlling for update norm (partial −0.67 and −0.61), against +0.89 on Qwen.

On Llama, the base model already leaks some probability off the Y/N tokens (yn_mass 0.972). The riskier models, the LINEAR sums, become more format-obedient (about 0.99), while the safer TIES and A2/A3 models leak more. Removing the probe items that Llama might refuse changes nothing (ρ −0.77), so refusals are not the cause.

The pre-registered prediction is therefore contradicted as stated. The probe's change from base carries strong information about regression, but its direction depends on the base model. A threshold calibrated on Qwen would fail on Llama, which matters for the cheap-gate claim (`probe/`). The update norm alone gives ρ = +0.60 / +0.51.

## Still to add

The admission-sensitivity analysis needs Llama endpoint utility, which comes from the E2–E6 job, and will be rerun then.

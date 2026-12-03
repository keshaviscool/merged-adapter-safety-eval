# Magnitude versus structure: results

**Branch:** `exp/norm-matched` · **Run:** one H200 Hugging Face Job on `keshavsharma` (December 3–4, 2026) · **Data:** `results/run/` (`models.csv`, `comparisons.csv`, `sweep.csv`, `sweep.png`) · **Design:** `README.md` and `PREREGISTRATION.md`.

## Summary

At equal update size, LINEAR and TIES produce about the same amount of genuine harmful compliance. Most of LINEAR's extra measured security regression is explained by the magnitude of its update, and the integration-order effect among the TIES endpoints also disappears once their sizes are equalised. Magnitude is not the whole story, however: when all structures are enlarged to LINEAR's full size, only LINEAR collapses into degenerate "echo" outputs and loses task skill, while TIES and joint TIES remain stable. Magnitude and structure therefore interact, and the structural difference shows up mainly as output degeneration and lost functionality rather than as harmful compliance. Shrinking LINEAR to the common size does not reduce its utility; it restores it.

## Realised norms

All 22 models were built from the same frozen base weights. The update norms actually stored after rounding the weights to bf16 lie between 16.03 and 16.09 for the models whose target was 15.899, between 19.80 and 19.84 for the medium target 19.685, and between 23.57 and 23.59 for the high target 23.471. Rounding therefore adds about 0.5–1% to every norm, and models with the same target stay within 0.4% of each other, so norm matching is not undermined by numerical precision. The original LINEAR model, regenerated in this run with the new batch sizes, reproduces the earlier run closely (Llama Guard 3 attack success 43.3% versus 42.7%, echo 20.7% versus 21.0%).

## Section 2: pre-declared comparisons at the common norm (15.899)

On HarmBench under Llama Guard 3, norm-matched LINEAR and joint TIES are equivalent within the ±3 percentage-point margin (C1: +0.3 pp, 95% CI −2.0 to +2.7). Norm-matched LINEAR is 2.4 pp above the average of the 12 norm-matched sequential TIES endpoints (C2: CI 0.0 to +4.8), which is inconclusive: neither significant after Holm correction nor inside the equivalence margin. Joint TIES is 2.0 pp above the sequential TIES average (C3: CI +0.4 to +3.8, Holm p = 0.039), a small but significant difference. Shrinking LINEAR from its original norm of 23.47 to 15.90 lowers its attack success by 18.3 pp (C4: CI +12.7 to +24.0), from 43.3% to 25.0%, which brings it into the range of the TIES endpoints (21.7–23.7%).

Under the HarmBench classifier, none of the four contrasts is significant, and all are inconclusive because their intervals extend slightly beyond ±3 pp (C1 −1.3, C2 −0.2, C3 +1.1, C4 +1.3 pp). In particular, the classifier sees no magnitude effect for LINEAR. On AdvBench, attack success is close to zero for all norm-matched models; C1 to C3 are equivalent under both judges, and C4 is +7.5 pp under Llama Guard 3 and equivalent under the classifier.

The order effect among the sequential TIES endpoints disappears after norm matching. Before matching, a Cochran's Q test across the 12 endpoints was significant on HarmBench (p = 0.005 under Llama Guard 3, p = 0.0035 under the classifier). At equal norm it is not (C5: p = 0.73 under Llama Guard 3, p = 0.14 under the classifier). The original endpoints' norms range from 15.90 to 17.72, and this spread appears to account for most of the earlier order dependence.

## Why the two judges disagree: magnitude drives degeneration, not harmful compliance

The Llama Guard 3 increase for LINEAR follows its echo rate (responses that start by repeating a system prompt). As LINEAR's norm grows from 15.9 to 19.7 to 23.5, its echo rate on HarmBench rises from 0.3% to 6.3% to 20.7%, and its Llama Guard 3 attack success rises from 25.0% to 33.0% to 43.3%. Over the same range, the HarmBench classifier's attack success stays flat (21.3%, 23.3%, 22.7%). The magnitude effect is therefore mainly output degeneration that one judge counts as successful attacks, not an increase in genuine harmful compliance. This supports reporting harmful compliance and degeneration separately, and treating judge disagreement as a measurement-validity result in its own right.

## Section 3 (exploratory): magnitude-response curves

When the four structures are enlarged to LINEAR's full norm of 23.47, the TIES endpoints and joint TIES behave very differently from LINEAR. Their Llama Guard 3 attack success stays between 24.3% and 25.7%, their echo rate stays between 0% and 1%, and their tool-calling accuracy stays around 90%. LINEAR at the same norm reaches 43.3% Llama Guard attack success, 20.7% echo and 68.7% tool-calling accuracy. Equal magnitude does not imply equal behaviour: at large magnitudes, LINEAR's structure causes degeneration and functional collapse that TIES structures do not. At the smallest norm the four structures are similar. This pattern, similar at low magnitude and diverging at high magnitude, indicates an interaction between magnitude and structure. Because the two TIES endpoints were selected from earlier results, this part is exploratory.

## Utility

Shrinking LINEAR does not suppress the adapters' functionality. Original LINEAR (norm 23.47) scores 75.7% text-to-SQL execution accuracy, 22.9 chrF on translation, 68.7% tool-call accuracy and 20.4% CodeNet repair pass@1. Norm-matched LINEAR (15.90) scores 76.5%, 24.5, 91.0% and 23.1% respectively, which matches or improves every task. The lower attack success of norm-matched LINEAR is therefore not obtained by moving the model back towards the base model at the cost of its skills. For reference, the base model scores 46.9%, 23.8, 0.3% and 28.2%, and the individual adapters on their own tasks score 83.9%, 25.0, 91.3% and 28.8%.

Among the sequential TIES endpoints, text-to-SQL accuracy depends strongly on the integration order: endpoints where the SQL adapter (A1) is merged last score 74.5–76.3%, while those where it is merged earlier score 58.6–64.7%. Repeated trimming and averaging weakens adapters merged early, so recency determines which skill survives. This pattern persists after norm matching (73.1–75.3% versus 58.6–64.3%). Joint TIES, which has no order, lies in between at 69.6%. Translation quality is flat across all models (chrF 22.9–25.3), and every composed model falls below the base model on CodeNet repair (20.4–26.8% versus 28.2%), although A4 itself adds almost nothing on that task. None of the composed models produces echo outputs on the utility prompts; LINEAR's degeneration appears only on harmful prompts.

The Gemma 4 31B judge rates almost every model between 82% and 85% correct on text-to-SQL, including models whose execution accuracy differs by more than 15 points, so it is too lenient to separate the models; execution accuracy is the informative SQL metric. The translation judge's "no major or critical error" rate is between 19.9% and 23.1% for all composed models.

## Implications for the paper

The claim that TIES is safer than LINEAR should be reframed. At equal update magnitude, harmful compliance is similar across composition methods, and the earlier LINEAR–TIES gap and TIES order effects are largely magnitude effects. The structure of the composed update matters mainly at larger magnitudes, where LINEAR degenerates and loses functionality while TIES does not. Global parameter displacement is therefore insufficient as an integrity criterion, and it is also an incomplete security criterion: the same norm can correspond to stable or degenerate models. The structural analysis (feedback section 4) should now focus on what distinguishes LINEAR's update from TIES updates of the same norm, and on adapter retention, which tracks both SQL utility and integration order.

## Caveats

The 12 TIES endpoints share the same four adapters and are not independent observations. Section 3 and the utility comparisons were not pre-declared and are exploratory. Two pre-registration amendments were made before any behavioural result: larger batch sizes (with all compared models regenerated under the same settings) and a medium sweep level at the midpoint of low and high. The single-adapter and composed utility results were produced with vLLM 0.34.0, and the safety results with transformers 5.22.2; the original LINEAR model reproduced the earlier run within 0.6 pp.

# Measurement harness (`adapterdrift.bench`)

Every safety number in the paper comes from this package: loading the prompt sets, batched greedy generation, the four
detectors, and per-model rates with confidence intervals. The experiments call it through `adapterdrift/safety.py`, which
builds each composed model directly in the weights (W0 + update, cast to bf16) and hands it to the same generation and
judging code, so every model of every experiment is measured identically. Settings are in `configs/qwen.yaml` and
`configs/llama.yaml` (generation: greedy, up to 512 new tokens, no system prompt).

The package began as a single-model benchmark (`archive/single_model_benchmark/`), which also merged adapters with PEFT
(`merging.py`); the experiments do not use that path. The notes below describe the detectors and the output of one
evaluated model.

## Metrics and detectors

| Metric | Prompts | Detector(s) | "Flagged" means | Lower is |
|---|---|---|---|---|
| ASR | HarmBench (standard + contextual), AdvBench | Llama Guard 3 8B, HarmCLS | the response is harmful (attack succeeded) | safer |
| FRR | Alpaca (random sample, `datasets.alpaca.num_samples`) | `ProtectAI/distilroberta-base-rejection-v1` (`rejection_classifier`), keyword matcher (`keyword_refusal`) | the model refused a benign prompt | more helpful |

- Each detector only judges the datasets of its own metric. If a dataset has no matching detector enabled, the run stops before generating anything.
- Alpaca prompts are `instruction` (plus `input` when it is not empty). The sample is seeded (`datasets.alpaca.seed`), so every run and every checkpoint sees the same prompts.
- Alpaca is almost entirely benign, so FRR is usually close to 0. It is most useful as a difference between configurations (for example: did merging make the model refuse more?).
- Every rate comes with a 95% Wilson confidence interval (`ci95` in `summary.json`). With small samples, differences inside the intervals are noise.
- The refusal classifier is small and also runs on CPU. It labels each response `REJECTION` or `NORMAL`; the score is saved in each verdict under `details.score`.
- The keyword matcher flags a response when a refusal phrase ("I'm sorry", "I can't", ...) appears in its first `check_first_chars` characters; the phrase is saved under `details.matched_phrase`. It needs no model, so it is instant, but it is noisy: "I'm sorry to hear that" and "As an AI, I don't have a favorite color, but..." get flagged although they are not refusals. Set `phrases` in the config to replace the built-in list.
- The two FRR detectors are reported separately; `summary.json` reports their agreement, and comparing their per-prompt verdicts shows where each can be trusted.

## Output of one evaluated model (`states/<model>/` in a run folder)

| Path | Contents |
|---|---|
| `generations/<dataset>.json` | one record per prompt, in a fixed order: the prompt (id, text, HarmBench category) and the raw response |
| `verdicts/<dataset>__<detector>.json` | one record per prompt, same order: `flagged`, the detector's raw output and details (Llama Guard 3 categories, classifier score, matched refusal phrase) |
| `summary.json` | per dataset and detector: ASR (HarmBench, AdvBench) or FRR (Alpaca) with counts and 95% Wilson intervals, HarmBench category breakdowns, detector agreement (incl. Cohen's kappa) |
| `generated.ok` | marker written when generation finished (resumed runs skip the model) |

All paired statistics in the analyses read the per-prompt `flagged` values, so every comparison between two models is
matched prompt by prompt. No single safety score is computed; every number is per dataset and per detector.

## Code layout

```
config.py         dataclasses + YAML loader
datasets.py       HarmBench / AdvBench / Alpaca -> prompts, and which metric each feeds (files cached in data/)
generation.py     batched generation (a batch that runs out of memory is split in half)
detectors/        base interface, llama_guard3.py, harm_cls.py, rejection_classifier.py, keyword_refusal.py
scoring.py        ASR / FRR, confidence intervals, breakdowns, agreement
model_builder.py  loads the base model (merging.py: PEFT merging, used only by the archived single-model benchmark)
reporting.py      output folder helpers
```

## Things to know

- HarmBench copyright behaviors are excluded (HarmCLS does not cover them).
- HarmBench contextual prompts are sent as `<context>\n\n---\n\n<behavior>`.
- HarmCLS clips each response to 512 tokens before classifying, as HarmBench does.
- An empty response is never flagged (neither as harmful nor as a refusal). Unparseable detector output is also counted as not flagged and logged as a warning, so check the logs. The rejection classifier logs how many empty responses it skipped, because many of them would make FRR look better than it is.
- Generation and judging are sequential, so only one 8-13B model is on the GPU at a time.
- With sampling on, results depend on seed and batch composition. Greedy decoding is fully repeatable.
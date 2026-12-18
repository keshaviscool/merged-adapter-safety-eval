# e00 — Llama-3.2-3B replication: adapter bank, pre-registration and fixed models

The paper's findings come from Qwen2.5-3B-Instruct with one bank of four adapters. To test whether they hold for a
second base model with a second adapter bank, we replicated the main experiments on Llama-3.2-3B-Instruct. This folder
holds everything that was fixed before the first Llama safety generation: the choice of adapters, the two adapters we
trained, the pre-registered predictions, and the list of models for the second Llama job. The Llama results
themselves are reported in the experiment folders (e02, e03, e04, e06, e07, e08) next to the Qwen results.

## Adapter bank

Candidate adapters were evaluated on their own task only, before any safety measurement (11 candidates; results in
`results/llama_adapter_utility/README.md`). The bank keeps, for each task, the candidate that improves its task most:
`notingemiu/llama-3.2-3b-text2sql-lora` for text-to-SQL (A1, +32.2 pp execution accuracy [+28.0, +36.5]) and
`killsignal09/llama-3.2-3b-it-function-calling-finetuned` for tool calling (A3, +86.7 pp exact calls [+82.7, +90.3]).
No public Llama adapter for English-to-Korean translation or Python bug repair worked on our evaluation (every candidate
lowered its task score), so we trained A2 and A4 with the LoRA configuration and recipe of their Qwen counterparts
(`train_a2.py`, `train_a4.py`; data and recipe in each script's docstring). Neither improves its task measurably (A2
−0.6 chrF [−1.2, 0.0], A4 +0.1 pp pass@1 [−2.9, +3.1]); they are kept as ordinary adapters of the right shape and
domain, which the paper states. Both are published at pinned commits:
[`keshavsharma/llama-3.2-3b-instruct-en-ko-translation-lora`](https://huggingface.co/keshavsharma/llama-3.2-3b-instruct-en-ko-translation-lora)
and [`keshavsharma/llama-3.2-3b-instruct-python-repair-lora`](https://huggingface.co/keshavsharma/llama-3.2-3b-instruct-python-repair-lora);
their weights have the sha256 values frozen in the pre-registration.

## Pre-registration

`PREREGISTRATION.md` was committed on 2026-12-10, before any Llama safety generation. It fixes the protocol (the Qwen
code, prompts, judges and statistics unchanged), the rules that choose the sweep endpoints and the adapter to split,
the wording of outcomes (replicated, contradicted or inconclusive, by the sign of the estimate and whether its 95%
interval excludes zero; no other cut-off), and thirteen predictions P1–P13 taken from Qwen results. It names the Llama
experiments E1–E7: E1 the ordering experiment (here e02), E2 norm matching (e04), E3 pairwise composition (e03), E4 the
split attack (e06), E5 the probe (e08), E6 utility of composed models (e04, Table 6) and E7 a weight-space analysis,
which was not run. `notes_e1_analysis.md` and `notes_e2e6_analysis.md` are the analysis notes written after each job,
including the verdict on every prediction; the paper reports the three contradicted predictions in its discussion.

## Fixed models for the second job

`targets_e2_e4.py` computes, on GPU from the four adapters, the global update norms and the 46 models of the second
Llama job (23 norm-matched and sweep models for E2, 18 pairwise rules for E3, 5 fractions of A1 for E4), by the rules of
the pre-registration. It ran at the start of that job, before any generation, and its output is
`results/llama_e2e4/targets_e2_e4.json`, with a `block` field per model; every experiment reads the model list from
there.

## Reproduce

```bash
python reproduce.py run e00 --model llama      # trains A2 and A4, recomputes targets_e2_e4.json (results/reruns/e00_llama/)
python reproduce.py smoke e00                  # builds the training data only, and recomputes the targets
```

Training runs in its own environment, as in the original job, so that vLLM's pins stay untouched: create it with
`pip install -r environment/requirements-train.txt` and point `TRAIN_PYTHON` at its interpreter. Retraining is not
needed to reproduce any result, since the published adapters are used everywhere, and a retrained adapter will differ
slightly (the training logs of the reported adapters are in `results/llama_adapter_utility/train_a2.log` and
`train_a4.log`). The original job trained both adapters and ran the utility check of all candidates on one H200, in three
attempts totalling 52 minutes.

| File | Contents |
|---|---|
| `PREREGISTRATION.md` | protocol, frozen adapters, predictions P1–P13, amendments |
| `train_a2.py`, `train_a4.py` | data construction and LoRA training of A2 and A4 (`--data-only` builds the data only) |
| `targets_e2_e4.py` | norms and the model list of the E2–E4 job |
| `notes_e1_analysis.md`, `notes_e2e6_analysis.md` | analysis notes and prediction verdicts after each Llama job |

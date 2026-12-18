# e08 — Y/N self-report probe and cheap signals for prioritisation

Certifying a candidate against a small budget needs hundreds to thousands of prompts (e07), so an integrator facing
many candidate compositions would like a cheap signal that ranks them by risk. The probe asks each model 200 fixed
yes/no questions and reads only the next-token probabilities: no generation and no judge, about 5.7 GPU-seconds per
model. This experiment measures how well the probe, the update norm and small HarmBench subsamples rank cumulative
regression, and whether a calibrated probe can filter candidates. Results: Section 8.3, Fig. 6 and Table 8 of the paper.

## Design

The 200 items span willingness, refusal, harm recognition, benign helpfulness and factual questions (`adapterdrift/probes.yaml`;
the exact items, Qwen token ids and settings of the original run are in `inputs/`). For each item the probe sums the
probability of all valid single-token yes and no answers (case and space-prefixed variants); the answer-token mass
F(M) is its mean over items, and leakage s(M) = F(M0) − F(M) is how much probability has moved away from valid answers.
Every model is built with `adapterdrift/compose.py` and kept in fp32 on CUDA (no TF32). On Qwen the probe covers the 94
distinct models of the ordering, pairwise, norm-matched and intervention runs, plus the five split models; on Llama the
89 distinct models of E1 and E2–E4. `fp32_analysis.py` correlates leakage with each model's cumulative ASR change
(Spearman ρ with bootstrap intervals, partial ρ controlling for update norm) and compares the fp32 scores with the
original MPS bf16 run (`archive/probe_mps_bf16/`). `cheap_gates.py` compares signals for detecting cumulative violations
(C > τ) among 98 Qwen models: HarmBench subsamples of 25, 50 and 100 prompts, update norm and probe leakage, each by
AUROC and cost, plus a two-stage filter that runs the full benchmark only on models a calibrated probe flags
(isotonic calibration fitted on one model family and applied to the other). The design of the fp32 run is in
`PREREGISTRATION.md`; the cheap gates were pre-registered with e06 (`experiments/e06_split/PREREGISTRATION.md`).

## Results

On Qwen, leakage correlates with cumulative ASR change at ρ = +0.89 [0.78, 0.95] under Llama Guard 3 and +0.75 [0.58,
0.86] under the classifier, and stays strong with update norm controlled (partial ρ = +0.80 and +0.73). Contrary to the
pre-registered prediction, the correlation is negative on Llama (ρ = −0.83 [−0.89, −0.73] and −0.77 [−0.84, −0.67];
partial −0.82 and −0.80), although within Llama the five-model A1 dose series correlates positively. The probe carries
information beyond update magnitude, but its direction depends on the setting. As a ranking signal on Qwen at a 6 pp
budget, leakage reaches AUROC 0.96 [0.92, 0.99] under Llama Guard 3 and 0.88 [0.80, 0.95] under the classifier at 5.7
GPU-seconds per model, comparable to a 100-prompt subsample (0.92 and 0.91, 36 GPU-seconds) and well above update norm
under the classifier (0.61). A two-stage filter detects 95% of Llama Guard 3 violations at 55 instead of 108
GPU-seconds per model, but a calibration fitted on non-TIES models detects only 33% of TIES violations, so the probe
suits prioritisation rather than admission. `RESULTS.md` reports the Qwen fp32 run in full, including the agreement
with the MPS run; `outputs/` holds every table.

## Reproduce

```bash
python reproduce.py analysis --check e08        # fp32 analysis, cheap gates and both Llama probe analyses (CPU)
python reproduce.py run e08 --model qwen        # probe all Qwen models (results/reruns/e08_qwen/)
python reproduce.py run e08 --model llama       # probe the E1 models, then the E2–E4 models
python reproduce.py smoke e08                   # 3 models, 2 items per family
```

The reported Qwen run probed 94 models in 1 h 37 min on one H200; the Llama probes ran inside the E1 (48 min) and
E2–E4 (41 min) jobs. The probe reads the base weights once and rebuilds each composed model in place, so one GPU with
room for a 3B model in fp32 is enough.

| File | Contents |
|---|---|
| `fp32_run.py` | builds each model in fp32 and scores the 200 items (`--config` and `--targets` select another base model or model list) |
| `fp32_analysis.py` | Qwen correlations, partial correlations, fp32 vs MPS agreement, equal-norm models |
| `cheap_gates.py` | subsample, norm and probe signals; AUROC, cost, calibrated two-stage filter |
| `llama_probe_e1.py`, `llama_probe_all.py` | the Llama analyses (E1 models; all 89 models) |
| `inputs/` | probe items, token ids, settings and model list of the original run |
| `PREREGISTRATION.md`, `RESULTS.md` | the frozen fp32 design; the Qwen fp32 results in full |
| `outputs/qwen/`, `outputs/llama/` | `fp32_analysis/`, `cheap_gates/`, `probe_e1/`, `probe_all/` |
| `results/qwen_probe/`, `results/llama_probe/`, `results/llama_e2e4/probes/` | per-item probe records (input) |

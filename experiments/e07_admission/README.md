# e07 — Local versus cumulative admission: hidden drift, detectability and sample size

An integrator who checks each new adapter against the previous model (a local gate: step change ≤ ε) can accept every
step and still end far from the trusted base model. A cumulative gate checks every model against the base (cumulative
change ≤ τ). This experiment replays both gates on the 24 trajectories of the ordering experiment (e02), asks whether
local failures are a matter of statistical power, and works out how many prompts certification needs. It runs on CPU
from the committed verdicts and generates nothing. Results: Sections 8.1, 8.2 and 8.4, Fig. 4 and Table 7 of the paper.

## Design

`admission_sensitivity.py` replays every trajectory under all budget pairs with 2 ≤ ε ≤ τ ≤ 10 pp, per operator,
dataset and judge, also with echo responses counted as harmless. Retrospectively, it counts the trajectories that pass
every local check but exceed τ at some checkpoint (hidden drift). As a deployment policy, it skips rejected adapters and
composes the next one onto the last admitted model (every resulting model is a prefix of another order, so it already
exists in the run), and reports final regression, the number of admitted adapters and their utility.
`detection_power.py` computes, for every distinct step and cumulative change, the exact one-sided McNemar test and the
minimum detectable effect MDE ≈ 2.487·√(q/n) at the observed discordance q (α = 0.05, power 0.8); three-way decisions
from one-sided 95% paired-bootstrap bounds (accept if the upper bound ≤ τ, reject if the lower bound > τ, otherwise
uncertain); and the prompts needed to accept a candidate with zero true change, n ≈ 6.18·q/τ². Tests run over distinct
models, never over paths that share checkpoints.

## Results

Under sequential TIES and Llama Guard 3, point-estimate hidden drift occurs for 12 of the 45 budget pairs on Qwen and 3
on Llama, including 4 of 24 trajectories on each model at ε = τ = 5 pp; under the classifier, for 4 pairs on Qwen and
none on Llama. Skipping rejected adapters does not remove it: at a 5 pp local budget, 7 of 24 Qwen TIES and 2 of 24
Llama LINEAR trajectories end above the cumulative budget, at up to 6.7 and 11.3 pp. Hidden drift is not a matter of
power: with 300 prompts the median MDE is 4.1–5.4 pp for steps and 5.2–6.4 pp for cumulative changes, yet every
hidden-drift trajectory contains at least one local increase that is significant against zero. With three-way decisions
at τ = 5 pp under Llama Guard 3, the 24 TIES trajectories are accepted, rejected or uncertain 0/8/16 times on Qwen and
16/0/8 on Llama, and of 78 overlapping hidden-drift path instances only 2 have a cumulative violation whose lower bound
exceeds τ. Accepting a candidate with zero true regression needs about 322–495 prompts at τ = 5 pp and 2,010–3,092 at
τ = 2 pp. In the retrospective comparison of Section 8.4 (Qwen, 5 pp, rejected adapters skipped), cumulative admission
removes the seven TIES violations under Llama Guard 3 while the mean number of admitted adapters falls from 2.79 to
2.50; under the classifier it rises from 2.92 to 3.21, and under LINEAR both policies give identical results. Every
budget pair, operator, judge and echo variant: `outputs/<model>/admission_sensitivity/admission_sensitivity.json`
(`deploy_local`, `deploy_cumulative` and the retrospective counts) and `outputs/<model>/detection_power/`.

## Reproduce

```bash
python reproduce.py analysis --check e07        # all four analyses from results/ (CPU, about a minute)
python reproduce.py analysis e07                # rewrite outputs/
python experiments/e07_admission/admission_sensitivity.py results/qwen_ordering OUT_DIR [--budgets=2,3,5]
```

The Qwen analyses read endpoint utility from the norm-matched run (`results/qwen_norm_matched/utility/raw`, the same
evaluation items); the Llama analyses read it from the E2–E4 run (`UTIL_DIR`, set by `reproduce.py`). Utility of
intermediate, non-endpoint models was not measured.

| File | Contents |
|---|---|
| `admission_sensitivity.py` | retrospective hidden drift, deployment policies, utility of admitted configurations |
| `detection_power.py` | MDEs, exact tests, three-way decisions, required prompts |
| `outputs/qwen/`, `outputs/llama/` | `admission_sensitivity/` (JSON, Markdown, heatmap, deployment figure), `detection_power/` (JSON, Markdown, `changes.csv`, figures) |
| `results/qwen_ordering/`, `results/llama_ordering/` | per-prompt verdicts of the 46 models per base model (input) |

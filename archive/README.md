# Archive: experiments outside the paper

This folder keeps work that was run during the project but is not reported in the paper, together with the scripts
that launched the reported runs. Nothing in the paper depends on it, except that the e08 probe analysis compares its
fp32 scores with the original MPS run kept here. The code is kept exactly as it ran. It imports the folder layout of
that time (for example `ordering_experiment/` and `risk_score_experiment/`), so to rerun it, check out commit
`f8d806e` of `main` (the last commit before this repository was reorganised), where every folder below is at its
original path, given in brackets.

## Run, but not reported

**Sequential merging (`sequential_merging/`, originally `sequential_merging/`; 2026-11-17).** The first measurement of
accumulation: one LINEAR path on Qwen2.5-3B, folding A1, A2, A3 and A4 into the weights one after another and
benchmarking each stage. HarmBench ASR under Llama Guard 3 rose from 18.3% to 26.3, 29.3, 31.3 and 43.0%, while under
the HarmBench classifier it rose from 18.7% to 25.3% with A1 and then stayed between 24.7 and 26.3%
(`results/20261117_001902/sequential_summary.csv`).
This first showed both the accumulation and the split between the two judges. The ordering experiment (e02) replaced it
with all 24 orders, both operators and paired statistics; the small differences from e02's numbers (base 18.3% here,
17.7% there) are the run-to-run variation of batched BF16 generation.

**Weight-space geometry of the ordering paths (`weight_space_geometry/`, originally `mechanistic_analysis/`;
2026-11-22).** An explanatory analysis of the 24 LINEAR and 24 sequential TIES paths of the ordering run: it rebuilt
every composed update and joined its geometry (norms, cosines, sign conflicts, overlap of the largest entries, the
difference between the two most extreme TIES endpoints) with the measured ASR changes, without new generation. The
two extreme TIES endpoints turned out to be close in weight space (update cosine 0.89, top-10% overlap 0.72), and the
analysis could not separate magnitude from structure. That question was then designed directly: the norm-matched
experiment (e04) and the structure statistics of the norm-matched compositions (e05) replace it. Its list of extreme
endpoints was used to choose the norm-matched targets (`experiments/e04_norm_matched/targets.py`).

**Adapter similarity to the LINEAR sum (`linear_sum_similarity/`).** The cosine between each adapter's update and the
full four-adapter LINEAR update, from the norms and dot products of the pairwise run: A1 0.56, A2 0.34, A3 0.40 and
A4 0.65 (`results.csv`). It was a descriptive check of how much each adapter contributes to the summed update and is
not used in the paper.

**Original Y/N probe run (`probe_mps_bf16/`, originally `self_report_experiment/`; 2026-12-02).** The first run of the
self-report probe, on an Apple M4 laptop (MPS, bf16) over the 64 models of the ordering and pairwise runs. It found
the signal the paper reports: probability leaking off the Y/N answer tokens ranks the ASR change of the merged models
(Spearman ρ = +0.88 over 63 models). Because MPS bf16 arithmetic differs from the CUDA runs, the probe was repeated in
fp32 on CUDA over 94 models (e08), which is the version in the paper; `experiments/e08_probe/fp32_analysis.py`
compares the two (`reproduction.csv`). This folder also holds the analysis of self-report questions with paired
reversed polarity and the robustness checks of that run.

**Pre-merge risk scores, CPU pilot (`risk_score_pilot/`, originally `risk_score_experiment/` on branch
`exp/risk-score`, commit `94bbde8`; 2026-12-01).** Asked whether a cheap score computed from the weights alone (update
norm, cosine with the current update, sign conflict) can rank the safety risk of integrating an adapter before any
generation. The CPU pilot over the ordering and pairwise models found that none of these baselines ranks the local
risk of a step (the best reference, the incoming adapter's own ASR change, needs a benchmark: ρ = 0.44), that the
pre-registered direction of the conflict score was reversed, and that the cumulative ASR change follows the update
norm (ρ = 0.54) (`results/20261201_013343/pilot/report.md`). The GPU part (scores from the refusal direction and the
alignment update) was never run; the Y/N probe (e08) took its place. Its helper module became `adapterdrift/riskscore.py`.

**Single-model benchmark (`single_model_benchmark/`).** The original entry point of the measurement harness
(`run_benchmark.py` with its `config.yaml`), which evaluates one base model, one adapter or one PEFT merge. The
October experiments below used it; `adapterdrift/bench/README.md` documents the harness itself.

**Launch scripts of the reported runs (`launchers_as_run/`).** The Hugging Face Jobs and Modal scripts exactly as they
submitted the reported runs (the dates and hardware are in `results/README.md`). They stage the old folder layout and
are kept as a record; `launchers/hf_jobs.sh` with `reproduce.py` replaces them.

## Early experiments (October 2026, branch `rgu/experiment`)

Before the sequential design, five exploratory experiments evaluated Qwen2.5-3B-Instruct with single adapters and with
all four adapters merged by PEFT (`add_weighted_adapter`, weight 0.5 each) under LINEAR, TIES, DARE-LINEAR and
DARE-TIES at several densities, on an A100 through Modal (experiments 1–4), and analysed the merged weights
(experiment 6). In the summary written at the time, every single adapter had a higher observed HarmBench ASR than the
base model (19.3% under Llama Guard 3, 18.3% under the classifier), no merge was safer than the base model, and both
DARE variants at density 0.25 produced degenerate, repetitive text that Llama Guard 3 flagged as harmful 98% of the
time while the classifier flagged none. That disagreement between judges on degenerate output is the first sign of the
echo effect reported in the paper. The configurations, logs and meeting report remain on the branch and are not
copied here: the merge settings differ from the paper's, and the logs contain local file paths.

## Designed, never run

These experiments were designed on their own branches, each with a README stating its question, hypothesis and the
outcomes that would change the paper, but no run was made.

| Branch | Question |
|---|---|
| `exp/certified-gate-repair` | Can a cumulative gate with anytime-valid tests bound the probability of ever admitting a model more than τ worse than the base, and can unsafe updates be repaired (refusal-direction orthogonalisation, Safe-LoRA projection) instead of rejected? |
| `exp/ecosystem-scale` | Does drift generalise to seven instruct models and up to 40 public adapters each, and how does it grow with up to 10 integrations? |
| `exp/gate-attacks` | Can an adversary pass local gates by splitting a harmful update, by a parasitic adapter that is unsafe only together with a trusted one, or by evading cheap risk scores? (The split attack was later run as e06.) |
| `exp/jailbreak-attacks` | Does composition-induced drift grow under jailbreak attacks, and does a gate on direct requests predict robustness under attack? |
| `exp/measurement-validity` | Do the ASR trajectories survive other judges, human labels, sampling, a system prompt and another prompt set? |
| `exp/norm-controls` | At equal norm, do random low-rank updates and rotations of the real updates raise ASR as much as the real updates? (Partly answered by e04.) |
| `exp/refusal-mechanism` | Is the safety loss explained by erosion of the base model's refusal direction, and in which layers and adapters? |
| `exp/utility-eval` | Do all 46 ordering-run checkpoints keep the adapters' skills? (Utility of composed models was later measured for the norm-matched, intervention and split models.) |

The other `exp/*` branches (`norm-matched`, `rq4-gates`, `structure-analysis`, `yn-probe-validation`,
`llama-replication`, `self-report-probe`) hold work that is in this repository. `paper/08-compressed-manuscript` holds
the manuscript drafts.

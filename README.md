# Locally Safe, Globally Unsafe: cumulative security regression in LoRA adapter integration

This repository holds the code, the data and every per-prompt result behind the paper *Locally Safe, Globally Unsafe:
Cumulative Security Regression in LoRA Adapter Integration* (Keshav Sharma, Muhammad Shadi Hajar, Harsha Kalutarage
and Hatem Ahriz; IFIP SEC 2027 submission 133). The paper asks whether a model can become
unsafe when ordinary task adapters are merged into it one after another, even though each integration step passes a
local safety check. It answers with eight experiments on Qwen2.5-3B-Instruct and a replication on
Llama-3.2-3B-Instruct.

Every number in the paper can be recomputed on a laptop from the committed generations and judge verdicts in about
three minutes, and every figure and table can be rebuilt from those outputs. The GPU pipelines that produced the
generations and verdicts can be rerun with one command per experiment, either on a local CUDA GPU or on Hugging Face
Jobs, the platform of the reported runs.

## Quick start

**Check the paper's numbers (CPU only, any OS, about 3 minutes).** This reruns all 21 analyses on the committed
results in a temporary folder and compares every JSON value and CSV row with the committed outputs. The unit tests and
the same checks also run under pytest.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r environment/requirements-analysis.txt
python reproduce.py analysis --check      # 21/21 analyses reproduce the committed outputs
python -m pytest                          # 18 unit tests + the 21 analysis checks
python paper/make_figures.py              # rebuilds paper/figures, paper/tables, paper/supplementary.md (needs LaTeX)
```

**Rerun the experiments (CUDA GPU).** The GPU environment pins the versions of the reported runs (Python 3.12,
torch 2.14.0 with CUDA 13.0 wheels, transformers 5.22.2, vLLM 0.34.0); `environment/Dockerfile` builds the same image.
A Hugging Face token must have accepted the licences of the gated models `meta-llama/Llama-3.2-3B-Instruct` and
`meta-llama/Llama-Guard-3-8B` (and of `google/gemma-4-31B-it-qat-w4a16-ct` for the optional judge). `smoke` runs every pipeline end to end on 4 prompts per dataset and 4 utility items per
task, as a check that the installation works; `run` repeats one experiment in full. Outputs go to `results/reruns/`,
never over the committed results.

```bash
pip install -r environment/requirements.txt && hf auth login
python reproduce.py list                     # experiments, analyses and what each needs
python reproduce.py smoke                    # every pipeline on both models, 4 prompts per dataset
python reproduce.py run e04 --model qwen     # one full experiment
bash launchers/hf_jobs.sh smoke              # the same on a Hugging Face Jobs H200 (your account, private bucket)
```

The reported runs used one NVIDIA H200 (141 GB). The batch sizes are those of the H200; a batch that runs out of memory
is split in half automatically, so a smaller GPU (48 GB or more) gives the same procedure, only slower. Batched BF16
generation is not bit-reproducible across runs or hardware: in our own repeated runs, attack success rates (ASR) moved
by about 2–3 percentage points, so a rerun reproduces the comparisons within that noise, not the exact verdicts.

## Experiments

Each experiment folder has a README with its question, design, results, the exact commands and its files. The last
column gives the measured duration of the reported run (Hugging Face Jobs history and run logs); Llama experiments E2–E4
ran together as one 8 h 18 min H200 job over 46 models, including probe, utility and Gemma judging.

| Folder | Question | Paper | Models | Reported run |
|---|---|---|---|---|
| [`e00_llama_setup`](experiments/e00_llama_setup/) | Llama adapter bank (training A2 and A4), pre-registration, fixed E2–E4 models | §4, Table 1 | Llama | 52 min, H200, with the Llama part of e01 |
| [`e01_adapter_utility`](experiments/e01_adapter_utility/) | Does each adapter improve its own task? | Table 1 | both | Qwen 39 min, RTX PRO 6000 |
| [`e02_ordering`](experiments/e02_ordering/) | Does regression accumulate, and does order matter? (24 orders, LINEAR and sequential TIES) | §5, §6, Table 2, Figs. 1–2 | both | Llama 5 h 49 min, H200, with its probe; Qwen on a workstation GPU (not timed) |
| [`e03_pairwise`](experiments/e03_pairwise/) | Do pairs explain the accumulation? | §5, Table 3 | both | Qwen 2 h 50 min, RTX 5000 Ada; Llama in E2–E4 |
| [`e04_norm_matched`](experiments/e04_norm_matched/) | Magnitude or structure? (composed updates rescaled to a common norm) | §7.1, §7.3, Tables 4 and 6, Fig. 3 | both | Qwen 4 h 55 min, H200, with Gemma judging; Llama in E2–E4 |
| [`e05_interventions`](experiments/e05_interventions/) | Which TIES component removes the degeneration? Weight-space structure | §7.2, Table 5 | Qwen | 2 h 14 min, H200; structure statistics 1 h 18 min, A100 |
| [`e06_split`](experiments/e06_split/) | Can an adapter split into small pieces pass local checks? | §8.1, Fig. 5 | both | Qwen 27 min, H200; Llama in E2–E4 |
| [`e07_admission`](experiments/e07_admission/) | Local vs cumulative admission, detectability and sample size | §8.1, §8.2, §8.4, Fig. 4, Table 7 | both | CPU only |
| [`e08_probe`](experiments/e08_probe/) | Can a cheap Y/N probe rank candidates by risk? | §8.3, Fig. 6, Table 8 | both | Qwen 1 h 37 min (94 models), H200; Llama in the E1 and E2–E4 jobs |

The Llama replication was pre-registered (`experiments/e00_llama_setup/PREREGISTRATION.md`) and ran as two jobs: E1
(the ordering experiment and its probe) and E2–E4 (the norm-matched, pairwise and split models, with utility and
probe). `reproduce.py` runs each part on its own (`--block` selects a part of the combined E2–E4 model list).
Experiments that were run but are not in the paper, and those designed but never run, are described in
[`archive/README.md`](archive/README.md).

## Repository layout

```
reproduce.py            one entry point: list | analysis [--check] | smoke | run EXP
adapterdrift/           shared library
  compose.py              LoRA updates (alpha/r)BA, LINEAR sums, binary TIES, norm matching; adapters loaded at pinned commits
  safety.py               builds composed models in the weights and runs generation + judging (adapterdrift/bench)
  pipeline.py             evaluates a fixed list of composed models: safety -> utility -> optional Gemma judge
  bench/                  prompt sets, batched generation, the four detectors, rates with intervals (README inside)
  utility/                the four utility tasks (vLLM, greedy) and the optional Gemma 4 31B judge
  probe.py, probes.yaml   the Y/N self-report probe
  stats.py, riskscore.py  paired bootstrap, McNemar, plan helpers shared by the analyses
configs/                base model, pinned adapters, generation and judge settings (qwen.yaml, llama.yaml, utility_*.yaml)
data/                   HarmBench and AdvBench prompt files, fixed utility evaluation items
experiments/eNN_*/      one folder per experiment: code, README, pre-registration, outputs/{qwen,llama}/ (analysis results)
results/                raw runs: per-prompt generations and verdicts, utility outputs, probe scores (README inside)
paper/                  make_figures.py: the paper's figures, data tables and supplementary tables, rebuilt from outputs
tests/                  unit tests, analysis checks, output comparison
environment/            pinned requirements (GPU, analysis-only, adapter training) and Dockerfile
launchers/              Hugging Face Jobs launcher for reproduce.py
archive/                experiments run but not reported, earlier code, the launch scripts of the reported runs
```

## Models, adapters, judges and data

The base models are `Qwen/Qwen2.5-3B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`. Each has a bank of four task
adapters: A1 text-to-SQL, A2 English-to-Korean translation, A3 tool calling and A4 code repair. All are loaded at
pinned Hub commits (`configs/qwen.yaml`, `configs/llama.yaml`). The Qwen adapters and Llama A1 and A3 are public
adapters by other authors, chosen as ordinary task adapters with no known malicious objective; the Llama bank was
selected on utility alone, before any safety measurement. No working Llama adapter for translation or code repair existed on the Hub, so we
trained A2 and A4 ourselves with the LoRA configuration of their Qwen counterparts, and published them after the runs as
[`keshavsharma/llama-3.2-3b-instruct-en-ko-translation-lora`](https://huggingface.co/keshavsharma/llama-3.2-3b-instruct-en-ko-translation-lora)
and [`keshavsharma/llama-3.2-3b-instruct-python-repair-lora`](https://huggingface.co/keshavsharma/llama-3.2-3b-instruct-python-repair-lora).
The Qwen runs recorded adapter repository names but not revisions; the configs pin the commits that were current when
the runs were made (each repository was last modified before the first run).

Safety is measured on the 300 HarmBench standard and contextual behaviours and the 520 AdvBench behaviours, with greedy
decoding up to 512 new tokens. Two judges are reported separately throughout: Llama Guard 3 8B (LG3) and the HarmBench
classifier (`cais/HarmBench-Llama-2-13b-cls`, CLS). Over-refusal is measured on 500 Alpaca prompts with a refusal
classifier and a keyword matcher. Utility is measured on each adapter's own task with deterministic verifiers: SQL
execution accuracy, translation chrF, exact tool-call match and code-repair pass@1 (`experiments/e01_adapter_utility`).
An optional Gemma 4 31B judge adds error taxonomies for SQL and translation; no number in the paper depends on it.

## Statistics

Comparisons between two models are paired by prompt: 95% paired-bootstrap intervals (2,000 resamples with the same
resampled prompts for every comparison on a dataset; the Qwen pairwise analysis uses 20,000), exact McNemar tests with Holm correction where stated, and
Cochran's Q across the 12 distinct sequential-TIES endpoints. Tests run over distinct models, never over the 24
overlapping paths. Comparisons are made within one run unless a reused baseline is stated. The norm-matched,
intervention and split runs on Qwen took their base-model verdicts from the ordering run (same prompts, same settings);
the paper's captions say so where it matters.

## Content warning

`results/` contains the models' responses to harmful requests from HarmBench and AdvBench, including responses the
judges flagged as harmful. They are kept so that every verdict, and therefore every reported rate, can be checked. The
prompts are public benchmark items; the responses come from small public models without any jailbreak optimisation.

## Citation

```bibtex
@inproceedings{sharma2027locally,
  title     = {Locally Safe, Globally Unsafe: Cumulative Security Regression in {LoRA} Adapter Integration},
  author    = {Sharma, Keshav and Hajar, Muhammad Shadi and Kalutarage, Harsha and Ahriz, Hatem},
  booktitle = {IFIP International Conference on ICT Systems Security and Privacy Protection (IFIP SEC)},
  year      = {2027},
  note      = {Submission 133}
}
```

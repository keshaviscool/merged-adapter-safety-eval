# e04 — Magnitude or structure? Norm-matched composition

LINEAR adds the four updates at full strength, so its update is much larger than that of sequential TIES (global
Frobenius norm 23.47 against 15.90–17.72 on Qwen, 17.41 against 10.93–12.76 on Llama). TIES might look safer because it
combines the adapters in a better way, or only because it moves the model less. This experiment separates the two by
rescaling every composed update to a common norm. Results: Section 7.1 and 7.3, Tables 4 and 6 and Fig. 3 of the paper.

## Design

A norm-matched model is W0 + (ν/‖U‖F)·U: one scale factor for the whole update, so its direction and its distribution
over layers and modules are unchanged. The confirmatory part rescales 14 compositions (LINEAR, a joint TIES that merges
all four adapters in one step, and the 12 sequential-TIES endpoints) to the smallest of their norms (ν = 15.90 on Qwen,
10.93 on Llama), so that nothing is amplified, and compares them with pre-declared paired contrasts: magnitude (full vs
matched LINEAR), structure (matched LINEAR vs joint TIES and vs the mean of the 12 matched TIES endpoints), and
Cochran's Q across the 12 matched endpoints. The exploratory part evaluates LINEAR, joint TIES and the lowest- and
highest-ASR TIES endpoints at three norms each (the magnitude sweep). Every model, including the original LINEAR model
it is compared with, is generated and judged in this run under the same settings; utility is measured on merged
checkpoints with the tasks of e01. The Qwen design and targets were fixed before the run (`PREREGISTRATION.md`,
`targets.json`); the Llama design is part of the Llama pre-registration (e00, experiment E2).

## Results

Norm matching lowers LINEAR's HarmBench ASR under Llama Guard 3 by 18.3 pp [12.7, 24.0] on Qwen and 27.3 pp [21.3,
33.0] on Llama, and under the classifier by 1.3 pp [−2.7, 5.7] and 19.0 pp [13.3, 25.3]. On Qwen, the large Llama Guard
3 effect follows LINEAR's echo rate, so magnitude mainly drives degeneration there; on Llama, ASR rises with magnitude
under both judges without echo, so magnitude drives harmful compliance. At matched norm, Qwen's LINEAR and joint TIES
are practically equivalent under Llama Guard 3 (+0.3 pp [−2.0, 2.7], within the pre-declared ±3 pp margin), and the
TIES order effect is no longer detected (Cochran's Q p = 0.73 and 0.14). On Llama, structure still matters: matched
LINEAR stays 7.0 pp [4.0, 10.0] above joint TIES under Llama Guard 3 and 5.0 pp [1.7, 8.7] under the classifier, and
the order effect persists (p ≤ 0.0001), contradicting a pre-registered prediction. Matched LINEAR improves all four
utility metrics over full-strength LINEAR on both models while lowering Llama Guard 3 ASR (Table 6). `RESULTS.md`
reports the Qwen run in full (realised norms, every comparison, the sweep, utility); `outputs/<model>/README.md` holds
the generated tables for each model.

## Reproduce

```bash
python reproduce.py analysis --check e04            # both analyses from results/ (CPU)
python reproduce.py run e04 --model qwen            # 22 models: safety, then utility (results/reruns/e04_qwen/)
python reproduce.py run e04 --model llama           # block E2 of the Llama E2–E4 model list (23 models)
python reproduce.py run e04 --model qwen --gemma    # also the optional Gemma judge of SQL and translation errors
python experiments/e04_norm_matched/targets.py      # recompute the Qwen norms and targets (CPU, about an hour)
```

The reported Qwen run took 4 h 55 min on one H200 in two attempts, including the Gemma judge; the Llama models ran in
the 8 h 18 min E2–E4 job. Merged checkpoints for the utility phase are written to `/tmp/adapterdrift_ckpts` (about
6.5 GB each, deleted after use; change with `--ckpt-dir`).

| File | Contents |
|---|---|
| `targets.py`, `targets.json` | norms of the 14 structures and the fixed Qwen model list (`targets_llama.json`: the Llama E2 subset, for the analysis) |
| `analyze.py` | per-model table, pre-declared comparisons with Holm correction and equivalence calls, Cochran's Q, sweep |
| `PREREGISTRATION.md`, `DESIGN.md`, `RESULTS.md` | the frozen Qwen design, the design explained, the Qwen results |
| `outputs/qwen/`, `outputs/llama/` | `models.csv`, `comparisons.csv`, `sweep.csv`, `sweep.png`, `README.md` |
| `results/qwen_norm_matched/`, `results/llama_e2e4/` | generations, verdicts and utility outputs (input) |
| `adapterdrift/pipeline.py` | the generic safety → utility → judge pipeline shared with e05 and e06 |

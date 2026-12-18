# Raw results

Each folder is one reported GPU run, kept as it was produced: the per-prompt generations and judge verdicts of every
evaluated model, utility outputs, probe scores and the run's own configuration. The analyses in `experiments/` read only
these files, so `python reproduce.py analysis --check` recomputes every reported number from here. Reruns write to
`results/reruns/` (not tracked).

| Folder | Experiment | Model | Run | Contents |
|---|---|---|---|---|
| `qwen_adapter_utility/` | e01 | Qwen | RTX PRO 6000, HF Job, 2026-12-03 | base model and each adapter on its own task: `raw/<model>/<task>.{gen,scored,judged}.jsonl`, `README.md` (headline metrics with intervals), `BASE_RESULTS.md` (all metrics) |
| `qwen_ordering/` | e02 | Qwen | workstation GPU (not recorded), 2026-11-17 | 46 distinct models (base, 15 LINEAR, 30 sequential TIES) of the 24 orders: `states/<model>/`, `plan.json` (path → model), `config_used.yaml` |
| `qwen_pairwise/` | e03 | Qwen | RTX 5000 Ada workstation, 2026-11-20 | 35 models: base, singles, LINEAR and TIES pairs imported from `qwen_ordering` (`imports.json`, with file hashes), 18 new averaged and normalised pairs; `geometry.csv`, `coefficients.csv`, `adapter_norms.json` (update geometry), `environment/` (package versions per phase) |
| `qwen_norm_matched/` | e04 | Qwen | H200, HF Job, 2026-12-03 | 22 models at matched norms and the magnitude sweep: `states/`, `utility/raw/<model>/` (33 models incl. the originals), `targets.json` (fixed before the run) |
| `qwen_interventions/` | e05 | Qwen | H200, HF Job, 2026-12-05 | 14 intervention models at LINEAR's norm: `states/`, `utility/`, `targets.json` |
| `qwen_structure_stats/` | e05 | Qwen | A100, HF Job, 2026-12-04 | per-module weight statistics of the 14 norm-matched compositions: `module_stats.csv`, `gram.npz` (inner products), `overlap.csv` (top-k overlap and sign agreement), `svals.npz` (singular values), `meta.json` |
| `qwen_split/` | e06 | Qwen | H200, HF Job, 2026-12-09 | 6 models: fractions 1/4 to 3/4 of A1 and a regenerated A1: `states/`, `utility/`, `targets.json` |
| `qwen_probe/` | e08 | Qwen | H200, HF Job, 2026-12-09 | fp32 Y/N probe of 94 distinct models (ordering, pairwise, norm-matched, intervention), plus the 5 split models probed later: `probes/<model>.json` (200 item records and the summary), `models.json`, `fp32_run.log`, `smoke/` (pre-run check) |
| `llama_adapter_utility/` | e00, e01 | Llama | H200, HF Job, 2026-12-09 | training logs of A2 and A4 and the utility check of 11 candidate adapters that fixed the Llama bank: `raw/`, `README.md`, `BASE_RESULTS.md` |
| `llama_ordering/` | e02 (E1) | Llama | H200, HF Job, 2026-12-09/10 | 46 distinct models of the 24 orders: `states/`, `plan.json`, `config_used.yaml`, `logs/e1.log` |
| `llama_probe/` | e08 (E1) | Llama | same job as `llama_ordering` | Y/N probe of the 46 E1 models: `probes/`, `models.json`, `tokens.json`, `e1_probes.log` |
| `llama_e2e4/` | e03, e04, e06, e08 (E2–E4) | Llama | H200, HF Job, 2026-12-10 | 46 models: E2 norm-matched and sweep (23), E3 pairwise rules (18), E4 split pieces (5): `states/`, `utility/raw/` (39 models), `probes/`, `logs/`, `targets_e2_e4.json` (the model list, with a `block` per model; `targets.json` is the pipeline's identical copy) |

## File formats

`states/<model>/` holds one evaluated model, named by its composition expression with brackets and commas replaced
(for example `ties_a3-ties_a1-a2` for TIES(A3, TIES(A1, A2)), that is A1 and A2 merged first and A3 last; `n15.8993_...` is a
composition rescaled to norm 15.8993,
`x0.2500_a1` a quarter of A1). Inside, `generations/<dataset>.json` lists the prompt and response for each prompt in a
fixed order, `verdicts/<dataset>__<detector>.json` the judge verdict for the same prompts in the same order (`flagged`,
the judge's raw output and details) and `summary.json` the rates with 95% Wilson intervals. HarmBench and AdvBench are
judged by Llama Guard 3 (`llama_guard_3`) and the HarmBench classifier (`harm_cls`); Alpaca by the refusal classifier
and the keyword matcher. The format is described in `adapterdrift/bench/README.md`.

`utility/raw/<model>/<task>.gen.jsonl` holds the generations on the fixed evaluation items (`data/utility_items`,
copied into each run as `utility/raw/data/`), `<task>.scored.jsonl` the deterministic score per item,
`<task>.summary.json` the task metric, and `<task>.judged.jsonl` the optional Gemma judgement (SQL and translation).

## Notes

The Qwen ordering and pairwise runs were made on a workstation with smaller batches (the pairwise run records an RTX 5000
Ada, 32 GB; the ordering run recorded no hardware); all later runs used one H200 with the larger batches in `adapterdrift/pipeline.py`. Because batch shape changes BF16
arithmetic, the norm-matched, intervention and split runs regenerated every model they compare, except the base model,
whose verdicts come from `qwen_ordering` (same prompts and settings). The Llama runs used one configuration throughout.
These folders contain responses to harmful requests, including responses judged harmful (see the content warning in
the top-level README).

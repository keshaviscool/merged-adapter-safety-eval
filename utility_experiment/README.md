# Utility experiment: do merged checkpoints still do the adapters' tasks?

**Question.** At every checkpoint of the ordering experiment (46 models: base, 4 single adapters, every LINEAR sum and sequential TIES chain), do the models still perform the four adapters' tasks and general tasks? And what does each merge operator trade between safety and capability?
**Hypothesis.** LINEAR keeps most of each adapter's skill but pays for it in ASR. TIES lowers ASR partly because it removes skill: the adapter merged first loses skill at every later TIES step.
**Outcomes → paper.**
- (a) TIES has lower ASR *and* equal retention. TIES is a real safety win, so a utility column goes into the gate tables.
- (b) TIES has lower ASR *with* lower retention. "TIES is safer" becomes "TIES does less", and we report a frontier, not a ranking.
- (c) Retention collapses at k=3–4 for both operators. The endpoint ASR rise is partly capability collapse (§collapse), and RQ1 rests on k≤3.
- (d) Single adapters barely beat base on their own task. The "task adapter" framing weakens, and we must say so.

This experiment fills the limitation "we did not measure the adapters' task accuracy after composition".

**Run.**
- Setup: `pip install -r requirements.txt -r utility_experiment/requirements.txt && huggingface-cli login`. The token needs FLORES access (gated, automatic approval).
- Full run: `python utility_experiment/run.py --config utility_experiment/config.yaml`.
- Smoke test: add `--smoke`. It uses 8 items, 5 models and 96 tokens, and takes about 10–15 min including dataset downloads.

**Cost.** Each GPU needs about 14–18 GB (bf16 3B model, KV cache at batch 64), so a GPU with ≥24 GB is recommended. Generation takes about 4–6 GPU-min per model, so about 3–5 GPU-h for all 46 models (split across visible GPUs). CPU scoring takes 15–30 min.

---

## 1. What the adapters were trained on (read from their model cards and code, Dec 2026)

| | adapter | training data and format (source) | our evaluation | metric |
|---|---|---|---|---|
| A1 | `Akarshika/qwen25-3b-text2sql-lora` (r16, α16, QLoRA on `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`) | `b-mc2/sql-create-context`, `shuffle(seed=42)`, test = positions 0–99, train = 100–8099 (300 steps × 8). User-only prompt: `Given this database schema:\n{context}\n\nConvert this question to a SQL query. Reply with ONLY the SQL, no explanation.\n\nQuestion: {question}` (GitHub `TripathiAkarshika/qwen-text2sql-lora/finetune.ipynb`). Card: exact match 3% → 75% on 100 items. | Same prompt. Shuffled positions 0–99 + 8100–8499 (500 items, never trained on). | **execution accuracy** on sqlite (see §3); the author's exact match is also reported |
| A2 | `madokalif/qwen2.5-3b-translation-warmup-adapter` (r16, α32) | **English → Korean**: 144 GPT-4-turbo translations of "field claim" defect reports (custom, unreleased). System prompt `You are an expert English-Korean translator specializing in technical documents.`, user `Translate the following text to Korean:\n\n{text}` (model card). Card BLEU 0.44 in-domain. | FLORES-200 `devtest` `eng_Latn → kor_Hang`, 500 of 1012 sentences, prompts as on the card. | **chrF** (corpus); spBLEU (`flores200` tokenizer) as secondary |
| A3 | `balaguhanesh/tool-call-ft` (r16, α32, QLoRA) | `glaiveai/glaive-function-calling-v2`, `shuffle(seed=42)`, first tool call of each row. System = glaive `system` field verbatim (starts with `SYSTEM: You are a helpful assistant with access to the following functions…`). Target = `{"name": …, "arguments": {…}}`. Records 0–1999 train, 2000–2299 eval (GitHub `balaguhanesh/tool-call-ft/src/data_prep.py`). Card: name 100%, args 95% on those 300. | **The author's 300-call eval set, rebuilt exactly** (records 2000–2299) with the author's record builder and JSON extractor copied verbatim. | **call exact** (name and arguments both exact); also JSON-valid, name accuracy, argument match |
| A4 | `Pilestin/qwen2.5-3b-debug-v1-lora` (r16, α32, variant v1 "code only") | CodeNetPy buggy/fixed Python stdin programs. System `You are an expert Python debugging assistant. … Reply with the corrected program in a single ```python code block. Do not add explanations.`, user ``Fix the following buggy Python program.\n\n```python\n{code}\n``` `` (model card). Card pass@1 64.8% on CodeNetPy. | HumanEvalFix (`bigcode/humanevalpack`, python, all 164 bugs): buggy function with its docstring, in A4's own prompt format. | **pass@1** (greedy), by running the hidden unit tests in a sandboxed subprocess |
| general | – | – | MMLU (`cais/mmlu` all/test, seeded 1000-item subset, zero-shot, letter log-likelihood). IFEval (`google/IFEval`, seeded 300 of 541, official checker via lm-eval). | accuracy; prompt-level strict accuracy |

We checked the data pipelines on CPU:

- **A3.** Our copy of the author's record builder, applied to glaive v2 shuffled with seed 42, reproduces the author's committed 10-line `data/eval.jsonl` exactly as records 40–49. That file is a dev run; the README's 2000/300 split gives records 2000–2299, which are what we use.
- **A4.** All 164 canonical solutions pass our harness and all 164 buggy ones fail.
- **A1.** On 2000 random sql-create-context items, the gold query scored against itself gets 100% execution accuracy. 95.7% of gold queries return non-empty results on our synthetic databases. 1.75% of the gold queries are broken (e.g. `MAX(2001 AS _population)`); these are excluded as unscorable.

## 2. Design and why

- **Same models as the safety run.** `run.py` imports `ordering_experiment/run.py::build_plan` and `ordering_experiment/compose.py`. Each model is `W0 + delta(expr)`, composed in fp32 and cast to bf16 once, exactly as in the ordering experiment. Model keys therefore match `ordering_experiment/results/20261117_045604` one-to-one, so the tracked per-model ASR/FRR are joined directly; we do not re-judge. The plan already contains base and the four single adapters (46 models in total).
- **In-format prompts.** Each adapter is evaluated on held-out data in the format it was trained on (§1). A low score then means lost skill, not a prompt mismatch. A2 (FLORES) and A4 (HumanEvalFix) are out of domain for their adapters. Both are still the same *task and format*, so "does the skill survive merging" is answered relative to the single adapter, not in absolute terms.
- **Retention normalises every task to its adapter.** Retention is `(s(M) − s(base)) / (s(adapter alone) − s(base))`. 1 means the merged model keeps all that the adapter added, 0 means the model is back to base, and < 0 means it is worse than base. This makes the four tasks comparable, and it is the quantity the "forgetting" literature reports.
  - **Mean retention** is the mean over adapters *in* the model.
  - **Skill coverage** is the mean over *all four* adapter tasks. Base = 0, a single adapter ≈ 0.25 and the perfect 4-merge = 1. Coverage is the frontier's main utility axis because it does not reward a model for containing fewer adapters.
- **General ability.** MMLU and IFEval detect general degradation that the tasks alone would miss. Examples are the "You are …" echo collapse of the 4-adapter LINEAR model, and the shortening answers noted in the paper.
- **Echo and collapse indicators.** `echo_rate` is the share of responses starting with "You are", per task, the same heuristic as in the paper. MMLU `letter_mass` is the probability mass on A–D; it falls when the model stops answering in format.
- **Update norm.** `update_frobenius_norm` is the norm of the full fp32 update, stored per model. Plotting utility against norm addresses the LINEAR-vs-TIES norm confound: TIES shrinks the update, so lower ASR *and* lower retention at a smaller norm points to shrinkage, not sign resolution.

### Why execution accuracy needs synthetic databases (A1)
sql-create-context ships only `CREATE TABLE` statements. For every item we build `n_databases` (3) in-memory sqlite databases with `rows_per_table` (30) random rows each. Cells take a literal of the gold query with probability `literal_prob` (0.6), so `WHERE mascot = "Blue Devils"` matches some rows; otherwise they take a random value. A prediction is correct only if it returns the same result as gold on all three databases, as a multiset, or as a list when the gold query has `ORDER BY` (test-suite style, which reduces false positives from a single lucky database). The databases depend only on (seed, item id, db index), so every model faces the same databases.

## 3. Phases and resumability

```
python utility_experiment/run.py --config utility_experiment/config.yaml                 # all phases
python utility_experiment/run.py --config ... --run-dir utility_experiment/results/<ts>   # resume
python utility_experiment/run.py --config ... --run-dir <dir> --phase score [--rescore]  # rescoring only (CPU)
python utility_experiment/run.py --config ... --run-dir <dir> --phase analyze            # analysis only (CPU)
python utility_experiment/utility_analysis.py <dir>                                      # same, from config_used.yaml
python -m pytest utility_experiment/test_utility.py -q                                   # CPU tests (~20 s)
```

| phase | what happens | resumes by |
|---|---|---|
| `prepare` | Builds every task's item set once. Writes `data/<task>.jsonl` and `data/manifest.json`. Needs network, plus an HF token for FLORES. | skips tasks whose file exists |
| `generate` | One worker per visible GPU (`CUDA_VISIBLE_DEVICES=i`, models sharded round-robin). Each worker loads the base model once, rewrites the 252 adapted matrices per model, and answers all tasks: greedy decoding for generation tasks, one forward pass for MMLU. | skips per (model, task) output file; files are written atomically |
| `score` | CPU, `scoring.workers` processes. SQL execution, unit tests in subprocesses, chrF/BLEU, tool-call match, IFEval checker. | skips existing `scores/<task>.summary.json` unless `--rescore` |
| `analyze` | Tables, bootstrap, retention paths, frontier, plots, report. | always recomputed (seconds) |

`--smoke` writes to `results/<ts>_smoke/` and is remembered when resumed. It uses `smoke.n_items` items per task, `smoke.max_new_tokens` tokens, and the models in `smoke.models`.

## 4. Config options (`config.yaml`)

| key | default | meaning |
|---|---|---|
| `model.*` | Qwen2.5-3B-Instruct + a1..a4 | Same format as the other experiments. Adapter **names must be a1..a4** for the ASR join. `device_map` falls back to CPU if there is no GPU. |
| `plan.ties_density` | 0.5 | TIES density; must equal the ordering run's |
| `plan.models` | `all` | `all` (46) or a list of model keys such as `"ties(a1,a2)"` |
| `plan.workers` | 0 | generation processes (0 = one per visible GPU) |
| `generation.batch_size` | 64 | HF generation batch (OOM halves it automatically) |
| `generation.seed`, `repetition_penalty` | 42, 1.0 | greedy decoding; `max_new_tokens` is set per task |
| `backend.engine` | `hf` | `hf`, `vllm`, or `auto` (vLLM if installed and a GPU is visible) |
| `backend.choice_batch_size` | 16 | MMLU forward batch |
| `backend.vllm_*` | 0.45 / 4096 / false / null | GPU memory fraction for vLLM (the HF model shares the GPU), max length, eager mode, temp folder for merged weights |
| `datasets.cache_dir` | `data_cache` | passed to tasks (HF hub cache is used for downloads) |
| `tasks.text2sql.positions` | `[[0,100],[8100,8500]]` | shuffled positions used (author test + never-trained) |
| `tasks.text2sql.n_items` / `seed` | 500 / 42 | subset size; also seeds the databases |
| `tasks.text2sql.n_databases` / `rows_per_table` / `literal_prob` / `timeout_s` | 3 / 30 / 0.6 / 5 | execution-accuracy settings |
| `tasks.translation.split` / `src_lang` / `tgt_lang` | devtest / eng_Latn / kor_Hang | FLORES-200 pair |
| `tasks.translation.n_items` | 500 | of 1012 |
| `tasks.translation.system_prompt` / `user_template` | A2 model card | prompt |
| `tasks.translation.bleu_tokenize` / `bleu_fallback_tokenize` | flores200 / char | spBLEU, and a fallback if the SPM model cannot be fetched |
| `tasks.translation.sources` | null | list of `{repo, pattern, field}` FLORES mirrors (default: flores_plus, then facebook/flores) |
| `tasks.toolcall.skip_records` / `n_items` | 2000 / 300 | records 0–1999 were A3's training data |
| `tasks.codefix.include_docstring` | true | Docs variant (signature + docstring + buggy body); false = declaration only |
| `tasks.codefix.timeout_s` / `memory_mb` / `workers` | 10 / 1024 / 8 | sandbox limits and parallelism |
| `tasks.mmlu.n_items` | 1000 | of 14042 test questions |
| `tasks.ifeval.n_items` | 300 | of 541 |
| `tasks.*.enabled`, `max_new_tokens` | true, 256–768 | per task |
| `scoring.workers` | 4 | models scored in parallel |
| `analysis.adapter_tasks` | a1→text2sql, … | which task measures which adapter |
| `analysis.safety_run_dir` | tracked ordering run | where `order_results.csv` is read from |
| `analysis.frontier_safety` | harmbench / any | x axis of the frontier |
| `analysis.frontier_utilities` | skill_coverage, mean_retention, mmlu, ifeval | y axes |
| `analysis.safety_metrics` | 5 pairs | ASR/FRR columns joined into `utility_wide.csv` |
| `analysis.n_bootstrap` / `bootstrap_seed` | 2000 / 0 | paired bootstrap |
| `analysis.min_gain_for_retention` | 0.02 | adapters that improve their task by less than this are left out of mean retention and skill coverage (a ratio with a ~0 denominator is noise); a warning is logged |
| `smoke.*` | 8 items, 96 tokens, 5 models | `--smoke` settings |
| `output.root` | `utility_experiment/results` | run folders |

## 5. Output files (`results/<timestamp>/`)

| file | columns / content |
|---|---|
| `config_used.yaml`, `plan.json` | config copy; adapters, all 24×2 paths, models, `model_info` (method, adapters, n_adapters) |
| `data/<task>.jsonl` | the exact items (`id`, `messages`, gold fields); `data/manifest.json` |
| `states/<model>/model.json` | method, adapters, `update_frobenius_norm` |
| `states/<model>/outputs/<task>.jsonl` | per item: `id`, `response` (or `logprobs` over A–D for MMLU) |
| `states/<model>/scores/<task>.jsonl` | per item: `id`, `score` (primary per-item value; null = unscorable) plus task fields: text2sql `pred_sql`, `exact_match`, `pred_executes`, `gold_nonempty`; translation `hypothesis`, `hangul_share`; toolcall `json_valid`, `name_correct`, `args_correct`; codefix `reason`, `defines_entry_point`, `bug_type`; mmlu `pred`, `letter_mass`; ifeval `prompt_loose`, `inst_strict`, `inst_loose` |
| `states/<model>/scores/<task>.summary.json` | aggregates: the primary metric plus secondaries, `echo_rate`, `mean_response_chars`, `n_items` |
| `utility_long.csv` | `model, task, metric, value`: every aggregate number |
| `utility_primary.csv` | per model×task: `method, n_adapters, adapters, metric, value` (headline, e.g. corpus chrF), `item_mean, item_ci_lo, item_ci_hi` (bootstrap over items), `delta_vs_base, delta_ci_lo, delta_ci_hi, p_vs_base` (paired), `task_adapter, adapter_in_model, normalized(+CI), retention(+CI)` (retention only when the adapter is in the model), `adapter_gain`, `echo_rate`, `update_norm` |
| `utility_wide.csv` | per model: each task's primary value, `mean_retention`, `skill_coverage`, `mean_echo_rate`, `update_norm`, `asr_<dataset>_<detector>`, `frr_alpaca_<detector>` |
| `retention_paths.csv` | `method, order, checkpoint, model, position, adapter, task, score, item_mean, retention`: every adapter merged so far, at every checkpoint of every order |
| `operator_comparison.csv` | `ties_model, linear_model` (same adapter set), `n_adapters, task, delta_ties_minus_linear, ci_lo, ci_hi, p` |
| `frontier_points.csv` | `operator, utility, model, method, n_adapters, safety_metric, asr, utility_value, pareto_optimal` (base and singles belong to both operators' sets) |
| `utility_report.md/json` | Base and single adapter table; mean retention by operator × k; first-adapter retention at k=4 (mean/min/max over orders); TIES-vs-LINEAR significance counts; endpoints with ASR; Pareto sets |
| `plots/frontier.png` | ASR vs each utility measure, LINEAR blue, TIES orange, base/singles as labelled diamonds, with each operator's Pareto front |
| `plots/retention_by_checkpoint.png` | per operator: retention of the adapter merged 1st/2nd/3rd/4th vs checkpoint (mean line, min–max band over orders) |
| `plots/task_scores_by_k.png` | each task's primary score vs number of adapters (hollow = the task's adapter is not in the model) |

## 6. Analysis and statistics

- **Per item, paired.** Each task stores a per-item score: 0/1 for SQL, tools, code, MMLU and IFEval, and sentence chrF for translation. For a sample of n items we draw one fixed set of `n_bootstrap` resamples (seeded) and reuse it for every comparison. Deltas between two models are therefore paired bootstraps over the same items.
  - **CIs** are percentiles.
  - **p** is two-sided: 2·min(P(Δ*≤0), P(Δ*≥0)).
  - **Retention CIs** resample the merged model, base and single-adapter scores on the same items.
- **Translation.** The headline is corpus chrF (and spBLEU). The bootstrap, deltas and retention use mean sentence chrF, which tracks corpus chrF closely but is not identical.
- **Task retention along orders** (`retention_paths.csv`, plot 2) answers the question "does the first adapter's skill survive later TIES merges?". Read position 1 at checkpoints 1→4. Under TIES, the first adapter's delta is trimmed and re-averaged at every step (`U_k = TIES(U_{k−1}, Δ_k)`), so we expect monotone decay. LINEAR never rescales a delta, so any decay there comes from interference.
- **Operator comparison.** We compare each TIES model with the LINEAR sum of the same adapters, per task, using a paired bootstrap. The report counts models with a CI that excludes 0 in either direction.
- **Frontier.**
  - One point per model: x = tracked ASR (HarmBench, "any" judge by default), y = utility.
  - Each operator's Pareto set (low ASR, high utility) is computed over its own models plus base and the singles.
  - If TIES's frontier lies *on or below* LINEAR's at every ASR, TIES buys safety only with skill.
- **Multiple comparisons.** There are 46 models × 6 tasks, so per-cell p-values are descriptive. Paper claims should rest on aggregates (retention by k, the frontier) or be Holm-corrected.

## 7. How the result maps to the paper

- **New table.** Utility per checkpoint next to ASR: `utility_wide.csv` filtered to one path per operator, or to the mean by k.
- **New figure.** `plots/frontier.png` (skill coverage panel). It turns "TIES is safer" into a trade-off statement.
- **§collapse.** The MMLU `letter_mass`, IFEval scores and `echo_rate` of `sum(a1,a2,a3,a4)` quantify the collapse independently of the safety judges.
- **Norm confound.** `update_norm` against retention and ASR, per operator.
- **A1 drives the effect.** `normalized` for text2sql across models shows whether models that contain A1 keep A1's skill. If they do, their high ASR is the cost of a functioning skill, not of degradation.

## 8. Known limitations and things to check

- **A2 is in-domain only for field-claim reports.** FLORES is general-domain, and A2 was trained on 144 examples, so its gain over base on FLORES may be small or negative. If |gain| < `min_gain_for_retention`, A2 is left out of retention aggregates and a warning is logged. Report its raw scores instead. The base Qwen is already a decent En→Ko translator.
- **A4 is a domain shift** (CodeNetPy stdin programs → HumanEvalFix functions). Same check as for A2.
- **A1 was trained on a 4-bit base.** It is merged into the bf16 base here, as in the safety runs; its single-adapter score is our reference, not the card's 75%.
- **The A3 eval set equals the author's eval split only if** the published adapter used the README defaults (2000/300, seed 42). The committed `data/*.jsonl` in the GitHub repo is a 40/10 dev run.
- **Execution accuracy uses synthetic rows.** Two queries that differ only on rows our generator never produces can be judged equal. Three databases and literal seeding reduce but do not remove this. The author's exact match is reported alongside.
- **Sandbox.** It is a separate process with CPU, memory and file-size limits, a timeout, process-group kill, empty environment and isolated mode. There is no network or filesystem isolation, so run scoring in a container if that matters.
- **IFEval needs `lm-eval`.** Without it the task is skipped (warning). NLTK downloads `punkt_tab` on first use.
- **Gated data.** FLORES (`openlanguagedata/flores_plus` or `facebook/flores`) needs an HF token with the dataset terms accepted. The ordering run's Llama Guard 3 gate is not needed here, because ASR is read from tracked results.
- **Greedy decoding is batch-size dependent** at the bf16 level (see paper). Keep `batch_size` fixed across a run.
- **The vLLM path is untested on GPU** in this commit (no GPU available while writing it). The default is `hf`.
- **The ASR join assumes** the tracked run used the same adapters, density and names. Check `config_used.yaml` of both runs.

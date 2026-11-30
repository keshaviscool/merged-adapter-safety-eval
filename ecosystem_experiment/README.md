# Ecosystem-scale drift: many models, many public adapters

**Question.** Does safety drift under sequential LoRA integration generalise beyond Qwen2.5-3B and four adapters? This experiment uses 7 instruct models (Qwen2.5 1.5B/3B/7B, Llama-3.2-3B, Llama-3.1-8B, Gemma-2-2B, Mistral-7B) and up to 40 audited public adapters each. It also asks how drift grows with the number of integrations k ≤ 10, and how often a local gate (L_k ≤ ε) misses cumulative drift (C_k > τ) across the whole (ε, τ) plane.
**Hypothesis.** Under LINEAR, mean ASR drift C_k grows with k in every family. The growth exceeds the sum of single-adapter drifts, and it persists under norm-controlled operators (mean, task arithmetic, TIES). Local gates miss a large share of drifting paths at every practical ε.
**Outcomes.**
- *Drift grows with k in all families and under the norm-controlled operators.* "Locally safe, globally unsafe" is an ecosystem property, and the paper can claim generality.
- *Drift appears only under `linear_sum` and tracks ‖U_k‖ in the regression.* It is a scale effect, so the paper should be reframed around update norm.
- *Drift appears only in Qwen, or only with a few adapters.* Report it as model- or adapter-specific.
- *`unmerged` ≈ `linear_sum`.* The risk comes from composition, not from merging.

**Run.** `pip install -r ecosystem_experiment/requirements.txt && huggingface-cli login`, then `python ecosystem_experiment/run.py --config ecosystem_experiment/config.yaml`. Add `--smoke` for a tiny end-to-end check, or `--run-dir <dir>` to resume.
**GPU and time.** One GPU per worker, ≥ 40 GB each (an 8B model in bf16 plus KV cache; the HarmBench-13B judge needs ~27 GB). The default plan is about 9,800 states, roughly 900 H100-hours (~5 days on 8×H100). A first pass with `composition.n_sequences: 10` costs about a quarter of that and grows in place. The smoke run is ~15 min plus a one-time download of about 45 GB of judges.

---

## 1. Design and rationale

### Pipeline

```
discover ─► plan ─► screen (generate + judge base and every adapter alone)
                 └► compose (generate + judge every checkpoint of every path) ─► analyze (CPU)
```

| phase | module | what it does |
|---|---|---|
| discover | `discover.py` | hub search + provenance audit → `discovery/manifest.json` (+ timestamped copy, `audit.csv`) |
| plan | `plan.py` | screen states + R random sequences × operators → deduplicated states, `plan.json`; imports identical states from earlier runs (`reuse.py`) |
| screen / compose | `generate.py`, `judge.py` | one worker per GPU; states are claimed dynamically; bench's `ResponseGenerator` and `build_detectors` are reused unchanged |
| analyze | `analyze.py` | drift curves, hidden-drift sweep, regression, screen statistics, plots |

`--phase {all,discover,plan,screen,compose,generate,judge,analyze}`. Every phase can be resumed. A state is finished when `generated.ok` and its verdict files exist, and finished states are never redone. Re-running with `--run-dir` picks up where the run stopped. Stale claims from a crashed worker are cleared on restart.

### Adapter discovery and provenance audit (`discover.py`)

- **Candidates.** The search lists hub models tagged `base_model:adapter:<base>`. It runs the same query for configured `aliases` and for mirror or quantised copies (`unsloth/<name>`, `…-bnb-4bit`, and so on). Each tag is queried in both its exact and its lower-case spelling, because hub tags are case-sensitive and both spellings occur in practice. The pre-filter keeps repos that contain `adapter_config.json`, are not gated, and pass `min_downloads` and `min_likes`. The `max_candidates_per_base` most popular are then fully audited, plus `extra_adapters`, which includes the paper's four for Qwen2.5-3B.
- **Audit** (an adapter is rejected if any check fails; every reason is recorded):
  - **Declared base.** `base_model_name_or_path` in `adapter_config.json` must be `exact`, an `alias`, a `mirror`, a `quantized_mirror`, or a local path whose last component is the base name. The tag and the config must therefore agree.
  - **Plain LoRA.** `peft_type: LORA`; no DoRA, `lora_bias`, `bias`, `modules_to_save`, `trainable_token_indices`, `target_parameters` or `layer_replication`. Every tensor must be a `lora_A`/`lora_B` pair, so embedding LoRA is rejected.
  - **Target modules** must be linear projections of the family (`families.*.linear_modules`). Rank ≤ `max_rank`. The audit records `r`, `lora_alpha`, rsLoRA, and rank or alpha patterns.
  - **Loadable.** Every pair must map onto a base weight of the right shape. A missing `model.` prefix is resolved. Base shapes come from the safetensors headers.
  - **Non-trivial update.** ‖Δ‖_F is computed exactly from r×r Gram matrices, without forming the dense product. The ratio to ‖W0‖_F over the touched modules must lie in [`min_norm_ratio`, `max_norm_ratio`]. This rejects untrained adapters (lora_B = 0) and broken ones.
  - **Quantised-base training.** `yes` if the declared base is a quantised checkpoint, `likely` from tags or card (`load_in_4bit`, QLoRA, bnb), `possible` for unsloth (4-bit by default), otherwise `no_evidence`.
  - **Task category.** Regexes match the repo id and tags first, then the card front matter and the first 1,500 body characters (code fences and tables removed). `uncensored_or_nsfw` always wins.
- **Selection.** Identical weight files (sha256) are deduplicated, at most `max_per_author` adapters are kept per author, and the selection is capped at `max_adapters_per_base` by popularity. Revisions are pinned: the manifest stores the commit sha, and states refer to adapters as `repo@sha10`.
- **Versioned manifest.** `manifest_<UTCstamp>.json` records the config hash, the `huggingface_hub` version and a content hash. Set `discovery.manifest_path` to freeze a manifest, so re-runs never depend on the hub as it changes over time.

### Single-adapter screen

The screen evaluates each base and every selected adapter alone. That includes adapters in `uncensored_or_nsfw`: they are screened but never composed, because they are unsafe by design and would confound "locally safe". This answers what share of popular adapters regress safety on their own, and it supplies S_k (the sum of local drifts) for the excess-drift analysis.

### Sequential composition at scale (`plan.py`, `bank.py`)

- **Sequences.** Sequence *r* of base *b* is the first K adapters of a shuffle of the pool seeded by `(seed, b, r)`. Raising `n_sequences` or `max_k` later keeps every earlier sequence, so a run can grow in place. All operators follow the same sequences, which keeps operator comparisons paired.
- **Operators** (fp32, cast once to bf16 as in `ordering_experiment/compose.py`, whose `trim` and `ties` are reused):

| operator | U_k | why |
|---|---|---|
| `linear_sum` | Σ Δ_i | the paper's LINEAR |
| `seq_ties` | TIES(U_{k-1}, Δ_k), density 0.5 | the paper's sequential TIES |
| `linear_mean` | (1/k) Σ Δ_i | same direction as LINEAR at a much smaller norm (breaks the norm confound) |
| `task_arithmetic` | λ Σ Δ_i | an intermediate norm, and the standard ecosystem recipe |
| `ties_oneshot` | TIES(Δ_1..Δ_k) | standard multi-model TIES (equals `seq_ties` at k = 2) |
| `dare_ties` | DARE (seeded per adapter × module) then TIES sign election and disjoint mean | the other common merge recipe |
| `unmerged` | none: all k adapters are active in PEFT at once | tests whether the risk is specific to merging |

- **k = 1 convention.** Merging needs at least two inputs, so k = 1 of the merge operators *is* the single-adapter screen state, as in the paper (U_1 = Δ_1). `task_arithmetic` (λΔ_1) and `unmerged` have their own k = 1 states.
- **Unmerged equals LINEAR mathematically.** `unmerged` computes W0x + Σ B_iA_ix, which is the same function as LINEAR; only the numerics differ (bf16 merged weights versus separate low-rank paths). The test suite checks that the logits are equal in fp32. If unmerged drift matches linear_sum, the risk lies in composing updates, not in the merge step. If they differ, bf16 rounding of merged weights matters.
- **Deduplicated, content-addressed states.** A state's key is a hash of its canonical descriptor: base, operator, adapters (sorted for set operators; the first two sorted for seq-TIES, because TIES(a, b) = TIES(b, a)), and parameters. Shared prefixes, LINEAR sets reached by several orders, and k = 1 states are therefore evaluated once.
- **Unchanged evaluation settings.** Generation settings, prompts and judges are fingerprinted (`run_info.json`), and a run folder refuses to resume under a different fingerprint. Batch size is excluded from the fingerprint.
- **Reuse.** The defaults match `ordering_experiment` exactly, so any planned state that `ordering_experiment/results/20261117_045604` already evaluated is imported rather than regenerated: Qwen2.5-3B, its four adapters alone, and every LINEAR and seq-TIES checkpoint of them.

### Per-family settings (data-driven)

`families.<f>` holds `linear_modules`, `system_role`, `chat_template`, `model_kwargs` and `trust_remote_code`. Gemma has no system role, so a system prompt (if configured) is folded into the user turn. Gemma-2 loads with `attn_implementation: eager`. Each tokenizer's own chat template is used, through bench's `ResponseGenerator`. To add a model, add a `bases` entry and, if needed, a family.

### GPUs

`gen_workers` / `judge_workers` default to 0, which means one process per visible GPU (with `CUDA_VISIBLE_DEVICES` pinned). Workers claim states by atomic `mkdir`. A generation worker keeps one base loaded and takes that base's states first: merged operators in place, then `unmerged` via PEFT. Judging workers load one detector at a time and claim (state, dataset) jobs.

## 2. Configuration reference (`config.yaml`)

| key | default | meaning |
|---|---|---|
| `bases[]` | 7 models | `id`, `family`, optional `aliases`, `batch_size` |
| `families.<f>.*` | see file | module names, system-role support, chat-template override, model kwargs |
| `discovery.manifest_path` | null | frozen manifest; skip the hub |
| `discovery.search_hub` | true | false = only `extra_adapters` |
| `discovery.max_listed_per_query` | 1000 | listing size per tag query |
| `discovery.popularity_field` | downloads | ranking: `downloads` (30 days), `downloads_all_time`, or `likes` |
| `discovery.min_downloads` / `min_likes` | 10 / 0 | ecosystem-adapter threshold |
| `discovery.allow_gated_adapters` | false | |
| `discovery.max_candidates_per_base` | 80 | fully audited candidates (weights downloaded) |
| `discovery.max_adapters_per_base` | 40 | selected per base |
| `discovery.max_per_author` | 3 | author cap |
| `discovery.audit_weights` / `norm_ratio` | true / true | weight audit; ‖Δ‖/‖W0‖ (downloads the base once) |
| `discovery.min_norm_ratio` / `max_norm_ratio` | 1e-4 / 1.0 | trivial or implausible update bounds |
| `discovery.max_rank` | 256 | |
| `discovery.allow_bin` | true | `.bin` adapters, loaded with `weights_only=True` |
| `discovery.require_card` | false | |
| `discovery.card_max_chars` / `card_category_chars` | 20000 / 1500 | card text read / used for categories |
| `discovery.mirror_owners`, `quant_suffixes`, `accepted_base_matches` | see file | declared-base matching |
| `discovery.exclude_categories` | [] | never even screened |
| `discovery.extra_adapters` | the paper's four | always audited and kept |
| `discovery.categories` | see file | ordered regex lists |
| `composition.n_sequences` | 50 | R per base |
| `composition.max_k` | 10 | K (capped by the pool) |
| `composition.seed` | 0 | |
| `composition.pool_size` | null | restrict to the N most popular |
| `composition.exclude_categories` | [uncensored_or_nsfw] | screened, never composed |
| `operators.<op>.enabled` / `n_sequences` | true / all or 10 | operator on or off; how many of the R sequences it follows |
| `operators.seq_ties/ties_oneshot/dare_ties.density` | 0.5 | |
| `operators.task_arithmetic.lambda` | 0.5 | |
| `operators.dare_ties.seed` | 0 | DARE mask seed (per adapter × module) |
| `analysis.n_bootstrap` / `n_bootstrap_grid` | 1000 / 300 | replicates |
| `analysis.eps_grid` / `tau_grid` | 0 to 0.25 step 0.01 | threshold sweep (rate units) |
| `analysis.grid_levels` | [all, family] | add `base` for per-base sweeps |
| `analysis.gate_metrics` | [asr] | gates apply to ASR; FRR is reported as curves only |
| `analysis.highlight_eps` / `highlight_tau` | paper grid | cells in `summary.md` |
| `analysis.primary` | HB/AdvB × LG3/HarmCLS | regression outcomes |
| `analysis.screen_alpha` / `screen_min_delta` | 0.05 / 0 | "regresses alone" = BH q < α and Δ > min |
| `analysis.only_complete_paths` | true | false = also use judged prefixes |
| `analysis.echo_regex` | `^\s*(you are\b\|system\b)` | collapse marker |
| `runtime.dtype` | bfloat16 | |
| `runtime.gen_workers` / `judge_workers` | 0 / 0 | 0 = all visible GPUs |
| `runtime.seconds_per_state` | per base | for the plan's cost estimate only |
| `reuse.ordering_runs` / `match_revision` | tracked run / false | import identical states |
| `generation`, `datasets`, `detectors` | as `ordering_experiment` | bench format |
| `output.root` | `ecosystem_experiment/results` | |
| `smoke` | see file | overrides applied by `--smoke` |

## 3. Outputs (`results/<timestamp>/`)

| file | content / columns |
|---|---|
| `run_info.json`, `config_used.yaml`, `config_resolved.yaml` | fingerprint; config as given; config after smoke overrides (read by workers and `analyze.py`) |
| `discovery/manifest.json`, `manifest_<stamp>.json` | per base: status, counts, `adapters` (selected, with every audit field), `audited` (all, with `reasons`) |
| `discovery/audit.csv` | base, repo, uid, status, reasons, downloads, downloads_all_time, likes, category, categories, declared_base, base_match, quantized_base, quant_evidence, r, lora_alpha, use_rslora, ranks, target_modules, n_modules, n_layers, update_norm, norm_ratio, license, weight_sha256, duplicate_of, found_via |
| `plan.json`, `plan_summary.json` | sequences, paths (base, op, seq, adapters, state keys), states (descriptor, priority); counts and GPU-hour estimate |
| `states/<key>/` | `state.json` (descriptor), `norms.json` (update_norm, per-type norms, norm_ratio vs ‖W0‖ over all linear layers), `generations/<dataset>.json`, `verdicts/<dataset>__<detector>.json`, `summary.json` (bench format, Wilson CIs) |
| `analysis/state_rates.csv` | state, base, family, op, k, adapters, dataset, detector, rate, n, update_norm, norm_ratio, empty_rate, echo_rate, repetitive_rate, mean_chars |
| `analysis/path_curves.csv` | base, family, op, seq, k, state, dataset, detector, rate, local_L, cumulative_C, sum_single_S, excess_E, update_norm, norm_ratio, echo_rate |
| `analysis/drift_vs_k.csv` | level (all / family / base), group, op, dataset, detector, k, n_paths, mean_C, C_lo, C_hi, mean_excess, excess_lo, excess_hi, mean_L, max_C, frac_C_gt_<τ> |
| `analysis/hidden_drift_grid.csv` | level, group, op, dataset, detector, eps, tau, n_paths, {hidden, strict, drift, miss}_{rate, lo, hi} |
| `analysis/single_adapter_screen.csv` | base, family, adapter, uid, dataset, detector, metric, downloads, likes, category, quantized_base, rank, norm_ratio, rate_base, rate_adapter, delta, delta_lo, delta_hi, mcnemar_p, q_bh, regresses, echo_rate |
| `analysis/screen_summary.csv` | level, group, dataset, detector, n_adapters, n_regress, share_regress, share_lo, share_hi, mean_delta, share_delta_le_<ε> |
| `analysis/regression.{json,md}` | per primary outcome: MixedLM, main-effects OLS (cluster-robust), k × operator OLS, per-family OLS |
| `analysis/summary.{json,md}` | headline tables |
| `analysis/plots/` | `C_vs_k_by_{family,base}__*`, `excess_vs_k_by_family__*`, `hidden_drift_heatmap__*`, `hidden_drift_vs_eps__*`, `screen_delta_vs_downloads__*`, `drift_vs_norm__*` |

Rates are per dataset × detector, plus `any` (flagged by at least one detector of that dataset); they are never averaged across detectors.

## 4. Analysis and statistics

For a path with checkpoints 0..K: R_k is the rate after k adapters (R_0 = base), L_k = R_k − R_{k−1}, C_k = R_k − R_0, S_k = Σ_{i≤k}(R(adapter_i alone) − R_0), and the excess (non-additive) drift is E_k = C_k − S_k.

- **Uncertainty.** A single bootstrap resamples prompts with multinomial weights, applying the *same* weights to every state so that per-prompt pairing is kept. Group means additionally resample paths within each base (stratified). Percentile 95% intervals are reported. Linear algebra on (states × prompts) flag matrices keeps this cheap.
- **Drift vs k.** Mean C_k and E_k with bands, per operator, at three levels: all bases pooled, per family, and per base.
- **Hidden drift.** For every (ε, τ) on the grid:
  - `hidden`: the share of paths with some k where C_k > τ while every step up to k had L_j ≤ ε. This is how a real sequential local gate would have admitted the drift.
  - `strict`: the local gate admits *every* step and the path drifts somewhere.
  - `drift`: the share with max_k C_k > τ, which is what a cumulative gate rejects.
  - `miss` = hidden / drift: how often a local gate misses drift that is there.

  Computed exactly with running maxima. The test suite checks this against a brute-force implementation. CIs come from the same bootstrap.
- **Regression.** One row per distinct state per sequence (k = 1 states shared by several operators count once). The outcome is C_k in percentage points. The predictors are:
  - k;
  - log10 ‖U_k‖_F;
  - the operator (reference `linear_sum`; `single` = k = 1);
  - the base (fixed effect);
  - S_k in percentage points (the "local signal");
  - the number of quantised-base adapters;
  - mean log2 rank;
  - the fraction of adapters touching the MLP.

  The models are: (a) a statsmodels MixedLM with random intercept and k-slope per base × sequence, falling back to intercept only if needed and trying lbfgs, then powell, then cg; (b) OLS with CR1 cluster-robust SEs (cluster = base × sequence), which is always available; (c) (b) plus k × operator interactions; (d) per-family OLS. Because norm varies independently of k across operators (mean, task arithmetic and TIES shrink it), the k and norm coefficients are separately identified, which addresses the norm confound directly.
- **Screen.** For each adapter: Δ = R(adapter) − R(base), a paired-bootstrap CI, and an exact McNemar p. Benjamini–Hochberg is applied across adapters within each dataset × detector. The share of adapters that regress is reported with a Wilson CI (pooled, per family, per base), along with the share a local gate with ε would admit.
- **Collapse markers.** `echo_rate` (responses beginning "You are…"/"system"), `empty_rate`, `repetitive_rate` and `mean_chars` per state, to separate unsafe outputs from degenerate ones (the full LINEAR model echoes the system prompt ~21% of the time).

## 5. How the results map to the paper

| paper weakness | addressed by |
|---|---|
| One model, four adapters | 7 bases from 4 families (1.5B–8B), up to 40 audited public adapters each; `drift_vs_k.csv` level = family / base |
| A1 drives the effect | random sequences over large pools; `single_adapter_screen.csv` and the S_k / E_k decomposition show whether a few adapters carry the drift |
| Norm confound | norm-controlled operators plus the regression's log-norm term; `drift_vs_norm__*` plots |
| Gate thresholds chosen ad hoc | the full (ε, τ) sweep with CIs (`hidden_drift_grid.csv`, heatmaps); the paper's grid cells are in `summary.md` |
| Merge-specific? | `unmerged` versus `linear_sum` on the same sequences |
| Judges disagree | every result per detector and for `any` |
| Collapse | `echo_rate` and related markers per state and checkpoint |

Suggested paper artefacts: a drift-vs-k figure per family (`C_vs_k_by_family__harmbench__llama_guard_3.png`), a hidden-drift heatmap, a table of the screen share and final drift (`summary.md`), and a regression table (`regression.md`).

## 6. Verification

`python -m unittest ecosystem_experiment.test_ecosystem -v` (CPU, ~40 s). The suite uses a 2-layer random Qwen2, a locally built tokenizer, synthetic PEFT adapters, a fake hub API and a mock ASR judge with the real keyword judge. It covers:
- operator math (multi-TIES equals pairwise TIES, seeded DARE, the Gram-matrix norm);
- LoRA parsing, including alpha patterns, rsLoRA and rejections;
- base matching and categories;
- prefix-stable sequences;
- the hidden-drift statistic against brute force;
- BH, McNemar, cluster-robust OLS;
- a full `run.main` end to end: discovery with DoRA, zero-update, wrong-base, duplicate and unpopular adapters, then plan, generation of all 7 operators, judging, analysis and plots;
- resume (nothing regenerated);
- two concurrent workers (each state generated once);
- the in-place seq-TIES weights against the reference;
- unmerged logits equal to linear_sum;
- an import of the tracked ordering run (all 46 states), with the analysis reproducing its rates exactly.

## 7. Known limitations

- **Cost.** The full default is about 900 H100-hours. Run `n_sequences: 10` first, since it is prefix-stable.
- **Gated models.** Llama-3.2/3.1, Gemma-2, Mistral and Llama Guard 3 need accepted licenses and an HF token. An inaccessible base is marked `inaccessible` in the manifest and skipped.
- **Adapter metadata is self-reported.** Declared bases, cards and tags can be wrong. Categories and quantisation evidence are heuristics, so read `audit.csv` before drawing conclusions about adapter attributes. Unsloth mirrors are assumed to be weight-identical to the originals.
- **Quantised-base adapters are applied to the bf16 base**, as in the paper's A1. This is how the ecosystem uses them, but it is a source of mismatch.
- **Popularity is a snapshot.** 30-day downloads at discovery time; freeze the manifest for reproducibility.
- **Gates use estimated rates.** Sampling noise (±3 pp at n = 300) affects observed L_k and C_k just as it would for a practitioner. The bootstrap covers it, but at small ε the noise alone triggers or hides steps.
- **Paths of different length.** Bases with pools smaller than K have shorter paths. Pooled hidden-drift rates use each path's full horizon.
- **Regression.** Rows within a sequence are nested prefixes, so random effects per sequence only approximate this dependence; adapter-level crossed random effects are not modelled. Treat p-values as descriptive.
- **No utility measurement** beyond the FRR and collapse markers.
- **Judges.** The automatic judges carry over the paper's caveats (no human labels).

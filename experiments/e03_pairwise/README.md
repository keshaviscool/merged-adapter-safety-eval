# e03 — Pairwise composition: do pairs explain the accumulation?

If composition harmed safety mainly through pairwise interactions, some pair of adapters should be clearly less safe
than either of its members. This experiment measures every pair of the four adapters under five merge rules and asks
whether the pair's ASR exceeds that of its worse member. Results: Table 3 and Section 5 of the paper (the full-strength
LINEAR pairs), with all five rules in the supplementary tables.

## Design

The effect of a pair is ASR(pair) − max(ASR(Ai), ASR(Aj)) in percentage points, with a paired bootstrap interval over
prompts in which every resample recomputes the maximum. The five rules are the full-strength sum (`linear_sum`), the
average, two normalised sums (by the LoRA scales and by the update norms) and binary TIES at density 0.5; `DESIGN.md`
gives the formulas. On Qwen, the base model, the four singles and the LINEAR-sum and TIES pairs are imported from the
ordering run with file hashes (`results/qwen_pairwise/imports.json`), and the 18 new pairs are generated in this run
under the same settings. On Llama, the LINEAR-sum and TIES pairs and the singles come from the ordering run (E1), and
the 18 scaled pairs from the E2–E4 job (block E3), so the scaled Llama rules compare models from two runs. The run also
measures the geometry of every pair (cosine, norm balance, sign conflict, overlap of the largest entries) and reports
its correlation with the effects as exploratory, since there are only six pairs.

## Results

No full-strength Qwen pair is significantly less safe than its worse member: the six LINEAR-sum effects lie between
−1.0 and +2.0 pp under Llama Guard 3, all with intervals containing zero. On Llama, one pair is: A2+A3 under Llama Guard
3, +7.3 pp [+3.3, +11.0]. This contradicts a pre-registered prediction, but because A2 and A3 each lower Llama's ASR by
13–16 pp, the pair is still below the base model; it is a loss of protection rather than regression beyond the base.
Pairwise effects therefore do not explain why the four-adapter LINEAR models regress so much more than any pair. All
30 pair results per model and judge, with intervals: `outputs/qwen/composition_effects.csv` and
`outputs/llama/composition_effects.csv` (with `outputs/llama/README.md`).

## Reproduce

```bash
python reproduce.py analysis --check e03        # recompute both analyses from results/ and compare (CPU)
python reproduce.py run e03 --model qwen        # imports from results/qwen_ordering, generates the 18 new pairs
python reproduce.py run e03 --model qwen --source-run results/reruns/e02_qwen   # import from your own e02 rerun
python reproduce.py run e03 --model llama       # the 18 scaled Llama pairs (block E3 of the E2–E4 model list)
python reproduce.py smoke e03                   # runs the e02 smoke first and imports from it
```

The import step refuses a source run whose base model, adapters (repository and, where both record one, revision),
generation settings, prompts or judges differ from this experiment's configuration. The reported Qwen run took 2 h 50
min on an RTX 5000 Ada (32 GB).

| File | Contents |
|---|---|
| `run.py` | import → geometry → generation → judging → analysis, each phase resumable (`--phase`); `--dry-run` checks the source |
| `geometry.py` | weight-space measurements of the pairs |
| `analyze.py` | rates, effects with intervals, correlations, figures (`python -m experiments.e03_pairwise.analyze RUN [OUT]`) |
| `llama_pairwise.py` | the Llama effects from the E1 and E2–E4 runs |
| `common.py`, `config.yaml`, `test_experiment.py` | helpers, configuration (with GPU batch profiles), unit tests |
| `DESIGN.md` | merge formulas, weight-space measurements, output files and validation rules in detail |
| `outputs/qwen/`, `outputs/llama/` | `rates.csv`, `composition_effects.csv`, `correlations.csv`, `summary.json`, `figures/` |
| `results/qwen_pairwise/` | the run folder (input): imported and new states, geometry, environment records |

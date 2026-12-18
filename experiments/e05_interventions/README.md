# e05 — Structural interventions and weight-space structure (Qwen)

At LINEAR's full norm, Qwen's LINEAR model degenerates into echoing the system prompt while joint TIES at the same norm
does not. This experiment asks which part of TIES prevents the degeneration, which adapters produce it, and what
carries the TIES order effect. It has two parts: controlled interventions that switch TIES components on one at a time
(GPU, safety and utility), and a weight-space analysis of the 14 norm-matched compositions (structure statistics on
GPU, analysis on CPU). Results: Section 7.2 and Table 5 of the paper. It was run on Qwen only.

## Design

All 14 intervention models are generated and judged in one run (`targets.json`, fixed before the run with
`PREREGISTRATION.md`). Block A puts four compositions at LINEAR's norm (23.47): trim-then-sum (TIES trimming only),
sign election with disjoint averaging and no trimming, joint TIES truncated to rank 64 (LINEAR's rank bound), and the
references LINEAR and joint TIES. Block C removes one adapter from LINEAR and rescales to the same norm. Block B
edits the highest- and lowest-ASR sequential-TIES endpoints at their own norms: swapping their share of update energy
in the layer-1 gate projection, or removing part of A1's update from the high-ASR endpoint. Contrasts are paired
bootstrap intervals, Holm-corrected within each block. The structure analysis (`structure/`) computes, for each of the
252 adapted matrices and each of the 14 norm-matched compositions of e04, the update's energy, cosines, overlap and sign
agreement of its largest entries, singular values and the retention of each adapter.

## Results

Sign election with disjoint averaging, without trimming, removes the degeneration: echo falls from 20.7% to 1.0% and
Llama Guard 3 ASR by 17.3 pp [−22.7, −12.0], and tool-calling accuracy returns from 68.7% to 90.0%. Trimming alone
barely changes LINEAR (echo 18.3%), and joint TIES truncated to rank 64 keeps echo low (2.3%), so low rank alone does
not explain the degeneration. Removing A1 or A3 before rescaling also removes most of the echo, so it needs both the
text-to-SQL and tool-calling updates at full strength. The experiment does not separate sign election from averaging.
In Block B, the layer-1 gate projection does not explain the TIES order effect, but removing a third of A1's update
from the high-ASR endpoint at fixed norm lowers its ASR by 5.0 pp [−7.7, −2.7] (Llama Guard 3) and 6.0 pp [−9.0, −3.3]
(classifier) while SQL accuracy drops from 76.3% to 57.4%: the order effect is carried by how much of A1 the endpoint
retains, which is also what gives it A1's skill. The structure analysis finds that LINEAR is the only composition whose
update is low-rank (rank at most 64, effective rank 14 against 51–71 for TIES) and retains every adapter fully, while
TIES retains 0.43–0.78 of each adapter depending on when it was merged. `RESULTS.md` and `structure/README.md` give
every number with its interval.

## Reproduce

```bash
python reproduce.py analysis --check e05            # intervention and structure analyses from results/ (CPU)
python reproduce.py run e05 --model qwen            # 14 models: safety, utility, then the structure statistics
python reproduce.py smoke e05                       # 2 models on 4 prompts, structure statistics on 3 modules
python experiments/e05_interventions/targets.py     # recompute the intervention targets (CPU)
```

The reported intervention run took 2 h 14 min on one H200, and the structure statistics 1 h 18 min on one A100.

| File | Contents |
|---|---|
| `targets.py`, `targets.json`, `PREREGISTRATION.md` | the 14 intervention models and the frozen design |
| `analyze.py`, `RESULTS.md` | per-model table and block contrasts; the results in full |
| `structure/compute.py`, `structure/analyze.py`, `structure/README.md` | weight-space statistics (GPU), their analysis (CPU) and its write-up |
| `outputs/qwen/` | `models.csv`, `comparisons.csv` |
| `structure/outputs/` | energy, cosine, overlap, spectrum, retention and module-scan tables and figures |
| `results/qwen_interventions/`, `results/qwen_structure_stats/` | generations, verdicts, utility outputs and weight statistics (input) |

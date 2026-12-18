# Figures and tables of the paper

`make_figures.py` rebuilds every figure, every data table and the supplementary tables of the paper from the experiment
outputs (`experiments/*/outputs/`, rebuilt by `python reproduce.py analysis`) and a few run files under `results/`.
Nothing is typed in by hand, and the script stops if a value it recomputes disagrees with its source. Figure text is
set with LaTeX, so a TeX installation is needed.

```bash
python paper/make_figures.py
```

| Paper | File | Experiment |
|---|---|---|
| Table 1 (adapter banks: update norm, utility gain) | `tables/tab_adapters.tex` | e01, e00 |
| Table 2 (HarmBench ASR and changes) | `tables/tab_rq1.tex` | e02 |
| Table 3 (full-strength pairs) | `tables/tab_pairwise.tex` | e03 |
| Table 4 (magnitude and structure effects) | `tables/tab_magstruct.tex` | e04 |
| Table 5 (structural interventions) | `tables/tab_interventions.tex` | e05 |
| Table 6 (safety and utility under norm matching) | `tables/tab_utility.tex` | e04 |
| Table 7 (detectability and sample size) | `tables/tab_admission.tex` | e07 |
| Table 8 (cheap signals) | `tables/tab_cheap.tex` | e08 |
| Fig. 1 (a sequential-TIES path) | `figures/fig1_teaser.pdf` | e02, e07 |
| Fig. 2 (ASR across 24 orders) | `figures/fig2_trajectories.pdf` | e02 |
| Fig. 3 (magnitude sweep) | `figures/fig3_sweep.pdf` | e04 |
| Fig. 4 (hidden drift and required prompts) | `figures/fig4_admission.pdf` | e07 |
| Fig. 5 (split-adapter stress test) | `figures/fig_split.pdf` | e06 |
| Fig. 6a (probe leakage vs ASR change) | `figures/fig5_probe.pdf` | e08 |
| Supplementary tables S1–S7 | `supplementary.md` | all |

Fig. 6b, the diagram of the proposed admission framework, has no data and is drawn in the manuscript itself. The
tables are the bodies of the LaTeX tables (rows only). Every number in them was checked against the text of the
final paper. Rebuilding the figures from the committed outputs gives images identical to the committed ones.

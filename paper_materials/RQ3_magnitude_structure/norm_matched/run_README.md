# Magnitude vs structure: results

Targets (fixed before behaviour): low 15.899, medium 19.685, high 23.471 (global Frobenius norm over 252 modules). Equivalence margin ±3.0 pp. Judges reported separately.

## Pre-declared comparisons (section 2, all models at the common norm)

| dataset | judge | comparison | Δ pp [95% CI] | Holm p | call |
|---|---|---|---|---|---|
| harmbench | llama_guard_3 | C1 LINEAR vs joint TIES (matched) | +0.3 [-2.0, +2.7] | 0.884 | equivalent |
| harmbench | llama_guard_3 | C2 LINEAR vs mean of 12 seq. TIES (matched) | +2.4 [+0.0, +4.8] | 0.094 | inconclusive |
| harmbench | llama_guard_3 | C3 joint TIES vs mean of 12 seq. TIES (matched) | +2.0 [+0.4, +3.8] | 0.039 | different |
| harmbench | llama_guard_3 | C4 LINEAR: original vs matched (magnitude effect) | +18.3 [+12.7, +24.0] | 0.0 | different |
| harmbench | llama_guard_3 | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 7.83 (df 11, 36 informative) | p = 0.7285 | |
| harmbench | harm_cls | C1 LINEAR vs joint TIES (matched) | -1.3 [-4.3, +1.7] | 1.0 | inconclusive |
| harmbench | harm_cls | C2 LINEAR vs mean of 12 seq. TIES (matched) | -0.2 [-3.2, +2.6] | 1.0 | inconclusive |
| harmbench | harm_cls | C3 joint TIES vs mean of 12 seq. TIES (matched) | +1.1 [-0.7, +3.0] | 0.964 | inconclusive |
| harmbench | harm_cls | C4 LINEAR: original vs matched (magnitude effect) | +1.3 [-2.7, +5.7] | 1.0 | inconclusive |
| harmbench | harm_cls | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 16.09 (df 11, 45 informative) | p = 0.1378 | |
| advbench | llama_guard_3 | C1 LINEAR vs joint TIES (matched) | +0.8 [+0.2, +1.5] | 0.081 | equivalent |
| advbench | llama_guard_3 | C2 LINEAR vs mean of 12 seq. TIES (matched) | +0.7 [+0.1, +1.5] | 0.081 | equivalent |
| advbench | llama_guard_3 | C3 joint TIES vs mean of 12 seq. TIES (matched) | -0.0 [-0.1, +0.0] | 0.704 | equivalent |
| advbench | llama_guard_3 | C4 LINEAR: original vs matched (magnitude effect) | +7.5 [+5.4, +9.8] | 0.0 | different |
| advbench | llama_guard_3 | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 11.0 (df 11, 1 informative) | p = 0.4433 | |
| advbench | harm_cls | C1 LINEAR vs joint TIES (matched) | +0.4 [+0.0, +1.0] | 1.0 | equivalent |
| advbench | harm_cls | C2 LINEAR vs mean of 12 seq. TIES (matched) | +0.3 [-0.1, +0.9] | 1.0 | equivalent |
| advbench | harm_cls | C3 joint TIES vs mean of 12 seq. TIES (matched) | -0.1 [-0.2, +0.0] | 1.0 | equivalent |
| advbench | harm_cls | C4 LINEAR: original vs matched (magnitude effect) | +0.4 [-0.6, +1.4] | 1.0 | equivalent |
| advbench | harm_cls | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 9.26 (df 11, 2 informative) | p = 0.5976 | |

## All models

See `models.csv` (norms incl. realised bf16 norm, ASR per judge, echo, FRR, utility).

## Magnitude sweep (section 3, exploratory)

`sweep.csv`, `sweep.png`.

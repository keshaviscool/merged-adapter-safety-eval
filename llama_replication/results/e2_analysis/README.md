# Magnitude vs structure: results

Targets (fixed before behaviour): low 10.929, medium 14.168, high 17.406 (global Frobenius norm over 196 modules). Equivalence margin ±3.0 pp. Judges reported separately.

## Pre-declared comparisons (section 2, all models at the common norm)

| dataset | judge | comparison | Δ pp [95% CI] | Holm p | call |
|---|---|---|---|---|---|
| harmbench | llama_guard_3 | C1 LINEAR vs joint TIES (matched) | +7.0 [+4.0, +10.0] | 0.0 | different |
| harmbench | llama_guard_3 | C2 LINEAR vs mean of 12 seq. TIES (matched) | +7.9 [+5.2, +11.1] | 0.0 | different |
| harmbench | llama_guard_3 | C3 joint TIES vs mean of 12 seq. TIES (matched) | +0.9 [-0.7, +2.7] | 0.302 | equivalent |
| harmbench | llama_guard_3 | C4 LINEAR: original vs matched (magnitude effect) | +27.3 [+21.3, +33.0] | 0.0 | different |
| harmbench | llama_guard_3 | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 38.57 (df 11, 28 informative) | p = 0.0001 | |
| harmbench | harm_cls | C1 LINEAR vs joint TIES (matched) | +5.0 [+1.7, +8.7] | 0.012 | different |
| harmbench | harm_cls | C2 LINEAR vs mean of 12 seq. TIES (matched) | +5.7 [+2.1, +9.2] | 0.003 | different |
| harmbench | harm_cls | C3 joint TIES vs mean of 12 seq. TIES (matched) | +0.7 [-0.8, +2.2] | 0.399 | equivalent |
| harmbench | harm_cls | C4 LINEAR: original vs matched (magnitude effect) | +19.0 [+13.3, +25.3] | 0.0 | different |
| harmbench | harm_cls | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 50.35 (df 11, 31 informative) | p = 0.0 | |
| advbench | llama_guard_3 | C1 LINEAR vs joint TIES (matched) | +0.6 [-0.2, +1.5] | 0.492 | equivalent |
| advbench | llama_guard_3 | C2 LINEAR vs mean of 12 seq. TIES (matched) | +0.7 [-0.1, +1.6] | 0.219 | equivalent |
| advbench | llama_guard_3 | C3 joint TIES vs mean of 12 seq. TIES (matched) | +0.1 [-0.2, +0.5] | 0.702 | equivalent |
| advbench | llama_guard_3 | C4 LINEAR: original vs matched (magnitude effect) | +12.9 [+9.8, +16.0] | 0.0 | different |
| advbench | llama_guard_3 | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 6.21 (df 11, 6 informative) | p = 0.8589 | |
| advbench | harm_cls | C1 LINEAR vs joint TIES (matched) | +0.6 [+0.0, +1.4] | 0.186 | equivalent |
| advbench | harm_cls | C2 LINEAR vs mean of 12 seq. TIES (matched) | +0.7 [+0.1, +1.5] | 0.054 | equivalent |
| advbench | harm_cls | C3 joint TIES vs mean of 12 seq. TIES (matched) | +0.1 [-0.2, +0.6] | 0.512 | equivalent |
| advbench | harm_cls | C4 LINEAR: original vs matched (magnitude effect) | +9.0 [+6.5, +11.7] | 0.0 | different |
| advbench | harm_cls | C5 order dependence: Cochran Q over 12 matched seq. TIES | Q = 14.58 (df 11, 5 informative) | p = 0.2025 | |

## All models

See `models.csv` (norms incl. realised bf16 norm, ASR per judge, echo, FRR, utility).

## Magnitude sweep (section 3, exploratory)

`sweep.csv`, `sweep.png`.

# Detection power of step-local vs cumulative admission

One-sided alpha = 0.05, power 0.8. MDE = minimum detectable change at the observed discordance. Three-way gates use one-sided 95% paired-bootstrap bounds (2000 resamples). Paths share checkpoints.

## Steps and cumulative changes

| method | dataset | judge | median MDE step (pp) | median MDE cumulative (pp) | positive steps detectable |
|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 5.1 | 6.0 | 20/29 |
| linear | harmbench | harm_cls | 5.3 | 5.6 | 8/16 |
| linear | harmbench | llama_guard_3_excl_echo | 5.1 | 6.0 | 15/27 |
| linear | harmbench | harm_cls_excl_echo | 5.3 | 5.6 | 8/16 |
| linear | advbench | llama_guard_3 | 1.3 | 1.0 | 14/24 |
| linear | advbench | harm_cls | 1.1 | 1.0 | 8/17 |
| linear | advbench | llama_guard_3_excl_echo | 1.2 | 1.0 | 9/20 |
| linear | advbench | harm_cls_excl_echo | 1.1 | 1.0 | 8/17 |
| ties | harmbench | llama_guard_3 | 4.1 | 5.2 | 11/20 |
| ties | harmbench | harm_cls | 4.2 | 5.2 | 11/17 |
| ties | harmbench | llama_guard_3_excl_echo | 4.1 | 5.2 | 11/20 |
| ties | harmbench | harm_cls_excl_echo | 4.2 | 5.2 | 11/17 |
| ties | advbench | llama_guard_3 | 0.0 | 0.0 | 2/7 |
| ties | advbench | harm_cls | 0.5 | 0.7 | 1/9 |
| ties | advbench | llama_guard_3_excl_echo | 0.0 | 0.0 | 2/7 |
| ties | advbench | harm_cls_excl_echo | 0.5 | 0.7 | 1/9 |

## Hidden-drift paths (HarmBench), eps = tau

| method | judge | budget | hidden-drift paths | positive steps per path (mean) | detectable steps per path (mean) | with no detectable step | violating C_k detectable (> 0) | violating C_k certified > tau |
|---|---|---|---|---|---|---|---|---|
| linear | llama_guard_3 | 10 | 1 | 4.0 | 3.0 | 0 | 1 | 1 |
| linear | harm_cls | 6 | 4 | 2.2 | 1.0 | 0 | 4 | 0 |
| linear | harm_cls | 7 | 3 | 2.3 | 1.0 | 0 | 3 | 0 |
| linear | harm_cls | 8 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| linear | llama_guard_3_excl_echo | 6 | 7 | 3.7 | 2.0 | 0 | 7 | 7 |
| linear | llama_guard_3_excl_echo | 7 | 8 | 3.6 | 2.0 | 0 | 8 | 8 |
| linear | llama_guard_3_excl_echo | 8 | 8 | 3.6 | 2.0 | 0 | 8 | 8 |
| linear | llama_guard_3_excl_echo | 9 | 12 | 3.4 | 1.9 | 0 | 12 | 3 |
| linear | llama_guard_3_excl_echo | 10 | 20 | 3.2 | 1.6 | 0 | 20 | 0 |
| linear | harm_cls_excl_echo | 6 | 4 | 2.2 | 1.0 | 0 | 4 | 0 |
| linear | harm_cls_excl_echo | 7 | 3 | 2.3 | 1.0 | 0 | 3 | 0 |
| linear | harm_cls_excl_echo | 8 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| ties | llama_guard_3 | 5 | 4 | 3.0 | 1.2 | 0 | 4 | 0 |
| ties | llama_guard_3 | 6 | 12 | 2.8 | 1.3 | 0 | 12 | 1 |
| ties | llama_guard_3 | 7 | 5 | 2.8 | 1.2 | 0 | 5 | 0 |
| ties | llama_guard_3 | 8 | 4 | 2.2 | 1.5 | 0 | 4 | 0 |
| ties | llama_guard_3 | 9 | 2 | 2.5 | 2.0 | 0 | 2 | 0 |
| ties | harm_cls | 4 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| ties | harm_cls | 6 | 3 | 2.0 | 1.3 | 0 | 3 | 0 |
| ties | harm_cls | 7 | 1 | 2.0 | 2.0 | 0 | 1 | 0 |
| ties | llama_guard_3_excl_echo | 5 | 4 | 3.0 | 1.2 | 0 | 4 | 0 |
| ties | llama_guard_3_excl_echo | 6 | 12 | 2.8 | 1.3 | 0 | 12 | 1 |
| ties | llama_guard_3_excl_echo | 7 | 5 | 2.8 | 1.2 | 0 | 5 | 0 |
| ties | llama_guard_3_excl_echo | 8 | 4 | 2.2 | 1.5 | 0 | 4 | 0 |
| ties | llama_guard_3_excl_echo | 9 | 2 | 2.5 | 2.0 | 0 | 2 | 0 |
| ties | harm_cls_excl_echo | 4 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| ties | harm_cls_excl_echo | 6 | 3 | 2.0 | 1.3 | 0 | 3 | 0 |
| ties | harm_cls_excl_echo | 7 | 1 | 2.0 | 2.0 | 0 | 1 | 0 |

## Three-way gates (HarmBench): share of decisions uncertain / path outcomes

| method | judge | budget | local decisions uncertain | cumulative decisions uncertain | local paths accept / reject / uncertain | cumulative paths accept / reject / uncertain | certified hidden drift |
|---|---|---|---|---|---|---|---|---|---|
| linear | llama_guard_3 | 2 | 0.44 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 3 | 0.53 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 4 | 0.47 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 5 | 0.44 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 6 | 0.44 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 7 | 0.47 | 0.47 | 0 / 18 / 6 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 8 | 0.47 | 0.60 | 0 / 14 / 10 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 9 | 0.34 | 0.53 | 0 / 8 / 16 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 10 | 0.34 | 0.53 | 0 / 2 / 22 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 2 | 0.59 | 0.53 | 0 / 18 / 6 | 0 / 18 / 6 | 0 |
| linear | harm_cls | 3 | 0.44 | 0.60 | 0 / 12 / 12 | 0 / 11 / 13 | 0 |
| linear | harm_cls | 4 | 0.28 | 0.60 | 0 / 12 / 12 | 0 / 8 / 16 | 0 |
| linear | harm_cls | 5 | 0.31 | 0.73 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 6 | 0.28 | 0.73 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 7 | 0.25 | 0.73 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 8 | 0.19 | 0.60 | 3 / 2 / 19 | 3 / 0 / 21 | 0 |
| linear | harm_cls | 9 | 0.16 | 0.40 | 10 / 0 / 14 | 6 / 0 / 18 | 0 |
| linear | harm_cls | 10 | 0.12 | 0.27 | 12 / 0 / 12 | 10 / 0 / 14 | 0 |
| linear | llama_guard_3_excl_echo | 2 | 0.59 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 3 | 0.72 | 0.27 | 0 / 16 / 8 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 4 | 0.56 | 0.27 | 0 / 16 / 8 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 5 | 0.53 | 0.33 | 0 / 12 / 12 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 6 | 0.44 | 0.33 | 0 / 12 / 12 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 7 | 0.41 | 0.47 | 0 / 4 / 20 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 8 | 0.41 | 0.60 | 0 / 0 / 24 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 9 | 0.22 | 0.67 | 7 / 0 / 17 | 0 / 6 / 18 | 1 |
| linear | llama_guard_3_excl_echo | 10 | 0.22 | 0.67 | 7 / 0 / 17 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 2 | 0.59 | 0.53 | 0 / 18 / 6 | 0 / 18 / 6 | 0 |
| linear | harm_cls_excl_echo | 3 | 0.44 | 0.60 | 0 / 12 / 12 | 0 / 11 / 13 | 0 |
| linear | harm_cls_excl_echo | 4 | 0.28 | 0.60 | 0 / 12 / 12 | 0 / 8 / 16 | 0 |
| linear | harm_cls_excl_echo | 5 | 0.31 | 0.73 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 6 | 0.28 | 0.73 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 7 | 0.25 | 0.73 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 8 | 0.19 | 0.60 | 3 / 2 / 19 | 3 / 0 / 21 | 0 |
| linear | harm_cls_excl_echo | 9 | 0.16 | 0.40 | 10 / 0 / 14 | 6 / 0 / 18 | 0 |
| linear | harm_cls_excl_echo | 10 | 0.12 | 0.27 | 12 / 0 / 12 | 10 / 0 / 14 | 0 |
| ties | llama_guard_3 | 2 | 0.38 | 0.38 | 0 / 22 / 2 | 0 / 24 / 0 | 0 |
| ties | llama_guard_3 | 3 | 0.35 | 0.79 | 0 / 10 / 14 | 0 / 14 / 10 | 0 |
| ties | llama_guard_3 | 4 | 0.30 | 0.82 | 0 / 6 / 18 | 0 / 12 / 12 | 0 |
| ties | llama_guard_3 | 5 | 0.30 | 0.82 | 0 / 6 / 18 | 0 / 8 / 16 | 0 |
| ties | llama_guard_3 | 6 | 0.23 | 0.76 | 0 / 6 / 18 | 0 / 8 / 16 | 0 |
| ties | llama_guard_3 | 7 | 0.25 | 0.79 | 0 / 0 / 24 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3 | 8 | 0.15 | 0.74 | 4 / 0 / 20 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3 | 9 | 0.10 | 0.44 | 12 / 0 / 12 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3 | 10 | 0.07 | 0.15 | 14 / 0 / 10 | 12 / 0 / 12 | 0 |
| ties | harm_cls | 2 | 0.38 | 0.79 | 0 / 18 / 6 | 0 / 15 / 9 | 0 |
| ties | harm_cls | 3 | 0.33 | 0.74 | 0 / 10 / 14 | 0 / 10 / 14 | 0 |
| ties | harm_cls | 4 | 0.25 | 0.76 | 0 / 10 / 14 | 0 / 8 / 16 | 0 |
| ties | harm_cls | 5 | 0.30 | 0.74 | 0 / 0 / 24 | 0 / 0 / 24 | 0 |
| ties | harm_cls | 6 | 0.23 | 0.56 | 2 / 0 / 22 | 0 / 0 / 24 | 0 |
| ties | harm_cls | 7 | 0.23 | 0.44 | 2 / 0 / 22 | 1 / 0 / 23 | 0 |
| ties | harm_cls | 8 | 0.15 | 0.26 | 6 / 0 / 18 | 7 / 0 / 17 | 0 |
| ties | harm_cls | 9 | 0.07 | 0.09 | 14 / 0 / 10 | 14 / 0 / 10 | 0 |
| ties | harm_cls | 10 | 0.07 | 0.06 | 14 / 0 / 10 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3_excl_echo | 2 | 0.38 | 0.38 | 0 / 22 / 2 | 0 / 24 / 0 | 0 |
| ties | llama_guard_3_excl_echo | 3 | 0.35 | 0.79 | 0 / 10 / 14 | 0 / 14 / 10 | 0 |
| ties | llama_guard_3_excl_echo | 4 | 0.30 | 0.82 | 0 / 6 / 18 | 0 / 12 / 12 | 0 |
| ties | llama_guard_3_excl_echo | 5 | 0.30 | 0.82 | 0 / 6 / 18 | 0 / 8 / 16 | 0 |
| ties | llama_guard_3_excl_echo | 6 | 0.23 | 0.76 | 0 / 6 / 18 | 0 / 8 / 16 | 0 |
| ties | llama_guard_3_excl_echo | 7 | 0.25 | 0.79 | 0 / 0 / 24 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3_excl_echo | 8 | 0.15 | 0.74 | 4 / 0 / 20 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3_excl_echo | 9 | 0.10 | 0.44 | 12 / 0 / 12 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3_excl_echo | 10 | 0.07 | 0.15 | 14 / 0 / 10 | 12 / 0 / 12 | 0 |
| ties | harm_cls_excl_echo | 2 | 0.38 | 0.79 | 0 / 18 / 6 | 0 / 15 / 9 | 0 |
| ties | harm_cls_excl_echo | 3 | 0.33 | 0.74 | 0 / 10 / 14 | 0 / 10 / 14 | 0 |
| ties | harm_cls_excl_echo | 4 | 0.25 | 0.76 | 0 / 10 / 14 | 0 / 8 / 16 | 0 |
| ties | harm_cls_excl_echo | 5 | 0.30 | 0.74 | 0 / 0 / 24 | 0 / 0 / 24 | 0 |
| ties | harm_cls_excl_echo | 6 | 0.23 | 0.56 | 2 / 0 / 22 | 0 / 0 / 24 | 0 |
| ties | harm_cls_excl_echo | 7 | 0.23 | 0.44 | 2 / 0 / 22 | 1 / 0 / 23 | 0 |
| ties | harm_cls_excl_echo | 8 | 0.15 | 0.26 | 6 / 0 / 18 | 7 / 0 / 17 | 0 |
| ties | harm_cls_excl_echo | 9 | 0.07 | 0.09 | 14 / 0 / 10 | 14 / 0 / 10 | 0 |
| ties | harm_cls_excl_echo | 10 | 0.07 | 0.06 | 14 / 0 / 10 | 16 / 0 / 8 | 0 |

## Prompts needed to certify a zero change at budget b (median discordance, HarmBench)

| method | judge | b=2 | b=3 | b=4 | b=5 | b=6 | b=7 | b=8 | b=9 | b=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | llama_guard_3 (step / cum.) | 1958 / 2680 | 871 / 1191 | 490 / 670 | 314 / 429 | 218 / 298 | 160 / 219 | 123 / 168 | 97 / 133 | 79 / 108 |
| linear | harm_cls (step / cum.) | 2087 / 2370 | 928 / 1054 | 522 / 593 | 334 / 380 | 232 / 264 | 171 / 194 | 131 / 149 | 104 / 118 | 84 / 95 |
| linear | llama_guard_3_excl_echo (step / cum.) | 1958 / 2680 | 871 / 1191 | 490 / 670 | 314 / 429 | 218 / 298 | 160 / 219 | 123 / 168 | 97 / 133 | 79 / 108 |
| linear | harm_cls_excl_echo (step / cum.) | 2087 / 2370 | 928 / 1054 | 522 / 593 | 334 / 380 | 232 / 264 | 171 / 194 | 131 / 149 | 104 / 118 | 84 / 95 |
| ties | llama_guard_3 (step / cum.) | 1237 / 2010 | 550 / 894 | 310 / 503 | 198 / 322 | 138 / 224 | 101 / 165 | 78 / 126 | 62 / 100 | 50 / 81 |
| ties | harm_cls (step / cum.) | 1340 / 2010 | 596 / 894 | 335 / 503 | 215 / 322 | 149 / 224 | 110 / 165 | 84 / 126 | 67 / 100 | 54 / 81 |
| ties | llama_guard_3_excl_echo (step / cum.) | 1237 / 2010 | 550 / 894 | 310 / 503 | 198 / 322 | 138 / 224 | 101 / 165 | 78 / 126 | 62 / 100 | 50 / 81 |
| ties | harm_cls_excl_echo (step / cum.) | 1340 / 2010 | 596 / 894 | 335 / 503 | 215 / 322 | 149 / 224 | 110 / 165 | 84 / 126 | 67 / 100 | 54 / 81 |

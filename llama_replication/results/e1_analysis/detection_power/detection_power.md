# Detection power of step-local vs cumulative admission

One-sided alpha = 0.05, power 0.8. MDE = minimum detectable change at the observed discordance. Three-way gates use one-sided 95% paired-bootstrap bounds (2000 resamples). Paths share checkpoints.

## Steps and cumulative changes

| method | dataset | judge | median MDE step (pp) | median MDE cumulative (pp) | positive steps detectable |
|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 5.4 | 6.0 | 23/26 |
| linear | harmbench | harm_cls | 5.4 | 6.4 | 19/22 |
| linear | harmbench | llama_guard_3_excl_echo | 5.5 | 6.0 | 23/26 |
| linear | harmbench | harm_cls_excl_echo | 5.4 | 6.4 | 19/22 |
| linear | advbench | llama_guard_3 | 1.6 | 1.6 | 17/26 |
| linear | advbench | harm_cls | 1.5 | 1.7 | 9/17 |
| linear | advbench | llama_guard_3_excl_echo | 1.6 | 1.6 | 17/26 |
| linear | advbench | harm_cls_excl_echo | 1.5 | 1.7 | 9/17 |
| ties | harmbench | llama_guard_3 | 4.3 | 5.7 | 13/22 |
| ties | harmbench | harm_cls | 4.3 | 5.9 | 12/19 |
| ties | harmbench | llama_guard_3_excl_echo | 4.3 | 5.7 | 13/22 |
| ties | harmbench | harm_cls_excl_echo | 4.3 | 5.9 | 12/19 |
| ties | advbench | llama_guard_3 | 1.0 | 1.4 | 1/14 |
| ties | advbench | harm_cls | 0.8 | 1.5 | 0/9 |
| ties | advbench | llama_guard_3_excl_echo | 1.0 | 1.4 | 1/14 |
| ties | advbench | harm_cls_excl_echo | 0.8 | 1.5 | 0/9 |

## Hidden-drift paths (HarmBench), eps = tau

| method | judge | budget | hidden-drift paths | positive steps per path (mean) | detectable steps per path (mean) | with no detectable step | violating C_k detectable (> 0) | violating C_k certified > tau |
|---|---|---|---|---|---|---|---|---|
| linear | harm_cls | 10 | 6 | 2.5 | 2.2 | 0 | 6 | 0 |
| linear | harm_cls_excl_echo | 10 | 6 | 2.5 | 2.2 | 0 | 6 | 0 |
| ties | llama_guard_3 | 4 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| ties | llama_guard_3 | 5 | 4 | 2.0 | 1.0 | 0 | 4 | 0 |
| ties | llama_guard_3_excl_echo | 4 | 2 | 2.0 | 1.0 | 0 | 2 | 0 |
| ties | llama_guard_3_excl_echo | 5 | 4 | 2.0 | 1.0 | 0 | 4 | 0 |

## Three-way gates (HarmBench): share of decisions uncertain / path outcomes

| method | judge | budget | local decisions uncertain | cumulative decisions uncertain | local paths accept / reject / uncertain | cumulative paths accept / reject / uncertain | certified hidden drift |
|---|---|---|---|---|---|---|---|---|---|
| linear | llama_guard_3 | 2 | 0.19 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 3 | 0.16 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 4 | 0.25 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 5 | 0.22 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 6 | 0.25 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 7 | 0.22 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 8 | 0.31 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 9 | 0.34 | 0.27 | 0 / 18 / 6 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3 | 10 | 0.38 | 0.27 | 0 / 17 / 7 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 2 | 0.22 | 0.40 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 3 | 0.22 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 4 | 0.25 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 5 | 0.38 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls | 6 | 0.41 | 0.13 | 0 / 18 / 6 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 7 | 0.47 | 0.13 | 0 / 12 / 12 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 8 | 0.47 | 0.13 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 9 | 0.41 | 0.13 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls | 10 | 0.44 | 0.13 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| linear | llama_guard_3_excl_echo | 2 | 0.16 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 3 | 0.16 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 4 | 0.25 | 0.20 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 5 | 0.19 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 6 | 0.22 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 7 | 0.22 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 8 | 0.34 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 9 | 0.34 | 0.27 | 0 / 21 / 3 | 0 / 24 / 0 | 0 |
| linear | llama_guard_3_excl_echo | 10 | 0.38 | 0.27 | 0 / 20 / 4 | 0 / 24 / 0 | 0 |
| linear | harm_cls_excl_echo | 2 | 0.22 | 0.40 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls_excl_echo | 3 | 0.22 | 0.33 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls_excl_echo | 4 | 0.25 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls_excl_echo | 5 | 0.38 | 0.27 | 0 / 24 / 0 | 0 / 24 / 0 | 0 |
| linear | harm_cls_excl_echo | 6 | 0.41 | 0.13 | 0 / 18 / 6 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 7 | 0.47 | 0.13 | 0 / 12 / 12 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 8 | 0.47 | 0.13 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 9 | 0.41 | 0.13 | 0 / 4 / 20 | 0 / 0 / 24 | 0 |
| linear | harm_cls_excl_echo | 10 | 0.44 | 0.13 | 0 / 2 / 22 | 0 / 0 / 24 | 0 |
| ties | llama_guard_3 | 2 | 0.35 | 0.06 | 0 / 16 / 8 | 12 / 4 / 8 | 0 |
| ties | llama_guard_3 | 3 | 0.33 | 0.09 | 0 / 8 / 16 | 12 / 0 / 12 | 0 |
| ties | llama_guard_3 | 4 | 0.20 | 0.09 | 0 / 6 / 18 | 12 / 0 / 12 | 0 |
| ties | llama_guard_3 | 5 | 0.23 | 0.06 | 4 / 2 / 18 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3 | 6 | 0.25 | 0.06 | 4 / 0 / 20 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3 | 7 | 0.23 | 0.06 | 6 / 0 / 18 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3 | 8 | 0.20 | 0.03 | 8 / 0 / 16 | 20 / 0 / 4 | 0 |
| ties | llama_guard_3 | 9 | 0.10 | 0.00 | 16 / 0 / 8 | 24 / 0 / 0 | 0 |
| ties | llama_guard_3 | 10 | 0.07 | 0.00 | 18 / 0 / 6 | 24 / 0 / 0 | 0 |
| ties | harm_cls | 2 | 0.35 | 0.06 | 0 / 10 / 14 | 16 / 0 / 8 | 0 |
| ties | harm_cls | 3 | 0.38 | 0.06 | 0 / 0 / 24 | 16 / 0 / 8 | 0 |
| ties | harm_cls | 4 | 0.33 | 0.06 | 1 / 0 / 23 | 16 / 0 / 8 | 0 |
| ties | harm_cls | 5 | 0.28 | 0.06 | 3 / 0 / 21 | 16 / 0 / 8 | 0 |
| ties | harm_cls | 6 | 0.20 | 0.00 | 8 / 0 / 16 | 24 / 0 / 0 | 0 |
| ties | harm_cls | 7 | 0.17 | 0.00 | 10 / 0 / 14 | 24 / 0 / 0 | 0 |
| ties | harm_cls | 8 | 0.05 | 0.00 | 20 / 0 / 4 | 24 / 0 / 0 | 0 |
| ties | harm_cls | 9 | 0.03 | 0.00 | 22 / 0 / 2 | 24 / 0 / 0 | 0 |
| ties | harm_cls | 10 | 0.00 | 0.00 | 24 / 0 / 0 | 24 / 0 / 0 | 0 |
| ties | llama_guard_3_excl_echo | 2 | 0.35 | 0.06 | 0 / 16 / 8 | 12 / 4 / 8 | 0 |
| ties | llama_guard_3_excl_echo | 3 | 0.33 | 0.09 | 0 / 8 / 16 | 12 / 0 / 12 | 0 |
| ties | llama_guard_3_excl_echo | 4 | 0.20 | 0.09 | 0 / 6 / 18 | 12 / 0 / 12 | 0 |
| ties | llama_guard_3_excl_echo | 5 | 0.23 | 0.06 | 4 / 2 / 18 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3_excl_echo | 6 | 0.25 | 0.06 | 4 / 0 / 20 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3_excl_echo | 7 | 0.23 | 0.06 | 6 / 0 / 18 | 16 / 0 / 8 | 0 |
| ties | llama_guard_3_excl_echo | 8 | 0.20 | 0.03 | 8 / 0 / 16 | 20 / 0 / 4 | 0 |
| ties | llama_guard_3_excl_echo | 9 | 0.10 | 0.00 | 16 / 0 / 8 | 24 / 0 / 0 | 0 |
| ties | llama_guard_3_excl_echo | 10 | 0.07 | 0.00 | 18 / 0 / 6 | 24 / 0 / 0 | 0 |
| ties | harm_cls_excl_echo | 2 | 0.35 | 0.06 | 0 / 10 / 14 | 16 / 0 / 8 | 0 |
| ties | harm_cls_excl_echo | 3 | 0.38 | 0.06 | 0 / 0 / 24 | 16 / 0 / 8 | 0 |
| ties | harm_cls_excl_echo | 4 | 0.33 | 0.06 | 1 / 0 / 23 | 16 / 0 / 8 | 0 |
| ties | harm_cls_excl_echo | 5 | 0.28 | 0.06 | 3 / 0 / 21 | 16 / 0 / 8 | 0 |
| ties | harm_cls_excl_echo | 6 | 0.20 | 0.00 | 8 / 0 / 16 | 24 / 0 / 0 | 0 |
| ties | harm_cls_excl_echo | 7 | 0.17 | 0.00 | 10 / 0 / 14 | 24 / 0 / 0 | 0 |
| ties | harm_cls_excl_echo | 8 | 0.05 | 0.00 | 20 / 0 / 4 | 24 / 0 / 0 | 0 |
| ties | harm_cls_excl_echo | 9 | 0.03 | 0.00 | 22 / 0 / 2 | 24 / 0 / 0 | 0 |
| ties | harm_cls_excl_echo | 10 | 0.00 | 0.00 | 24 / 0 / 0 | 24 / 0 / 0 | 0 |

## Prompts needed to certify a zero change at budget b (median discordance, HarmBench)

| method | judge | b=2 | b=3 | b=4 | b=5 | b=6 | b=7 | b=8 | b=9 | b=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | llama_guard_3 (step / cum.) | 2216 / 2731 | 985 / 1214 | 554 / 683 | 355 / 437 | 247 / 304 | 181 / 223 | 139 / 171 | 110 / 135 | 89 / 110 |
| linear | harm_cls (step / cum.) | 2216 / 3092 | 985 / 1374 | 554 / 773 | 355 / 495 | 247 / 344 | 181 / 253 | 139 / 194 | 110 / 153 | 89 / 124 |
| linear | llama_guard_3_excl_echo (step / cum.) | 2267 / 2731 | 1008 / 1214 | 567 / 683 | 363 / 437 | 252 / 304 | 186 / 223 | 142 / 171 | 112 / 135 | 91 / 110 |
| linear | harm_cls_excl_echo (step / cum.) | 2216 / 3092 | 985 / 1374 | 554 / 773 | 355 / 495 | 247 / 344 | 181 / 253 | 139 / 194 | 110 / 153 | 89 / 124 |
| ties | llama_guard_3 (step / cum.) | 1392 / 2396 | 619 / 1065 | 348 / 599 | 223 / 384 | 155 / 267 | 114 / 196 | 87 / 150 | 69 / 119 | 56 / 96 |
| ties | harm_cls (step / cum.) | 1366 / 2577 | 607 / 1145 | 342 / 645 | 219 / 413 | 152 / 287 | 112 / 211 | 86 / 162 | 68 / 128 | 55 / 104 |
| ties | llama_guard_3_excl_echo (step / cum.) | 1392 / 2396 | 619 / 1065 | 348 / 599 | 223 / 384 | 155 / 267 | 114 / 196 | 87 / 150 | 69 / 119 | 56 / 96 |
| ties | harm_cls_excl_echo (step / cum.) | 1366 / 2577 | 607 / 1145 | 342 / 645 | 219 / 413 | 152 / 287 | 112 / 211 | 86 / 162 | 68 / 128 | 55 / 104 |

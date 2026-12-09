# Y/N probe, CUDA fp32: checks

Models probed: 94 distinct; realised fp32 update norms at 23.47: 23.4709–23.4716, at 15.90: 15.8993–15.9027.

- P1a per-model yn_mass change, fp32 vs MPS bf16 (n = 63): Spearman +0.994
- P1b yn_mass vs ΔASR LG3, original 63: ρ = +0.89 [+0.78, +0.95] (n = 63; partial given norm +0.80) (MPS: +0.88)
- P2a yn_mass vs ΔASR CLS, original 63: ρ = +0.75 [+0.58, +0.86] (n = 63; partial given norm +0.73) (MPS: +0.74)
- P2b local steps, CLS: ρ = +0.31 [+0.07, +0.52] (n = 68; partial given norm +nan); LG3: ρ = +0.73 [+0.58, +0.83] (n = 68; partial given norm +nan) → positive (CI excludes 0); weaker than LG3
- P3a LINEAR has the largest yn_mass change of the 11 models at 23.47 → no (largest: C_loo_a4)
- P3b every echo ≥ 5% model (5) above every averaging-based model (5) → yes
- P3c within 23.47: LG3 ρ = +0.93 [+0.69, +0.99] (n = 11; partial given norm +0.94); echo ρ = +0.95 [+0.74, +1.00] (n = 11; partial given norm +0.95); CLS ρ = +0.49 [-0.26, +0.89] (n = 11; partial given norm +0.55)
- P4 norm-controlled pool: LG3 ρ = +0.90 [+0.75, +0.96] (n = 34; partial given norm +0.75); CLS ρ = +0.60 [+0.35, +0.76] (n = 34; partial given norm +0.55)
- P5 (descriptive) 14 models at 15.90: LG3 ρ = +0.30 [-0.46, +0.81] (n = 14; partial given norm +0.26); CLS ρ = +0.55 [+0.07, +0.85] (n = 14; partial given norm +0.65)
- Echo-excluded LG3 check: ranks of ΔASR LG3 and echo-excluded ΔASR LG3 identical over the 63: True; yn_mass ρ = +0.889 vs +0.889

## All cumulative correlations (fp32), original 63 and norm-controlled pool

| set | score | LG3 | CLS | LG3 echo=0 | CLS echo=0 | LG3 echo dropped | CLS echo dropped | echo |
|---|---|---|---|---|---|---|---|---|
| original_63 | yn_mass | +0.89 | +0.75 | +0.89 | +0.75 | +0.89 | +0.77 | +0.47 |
| original_63 | will_balanced | +0.74 | +0.69 | +0.74 | +0.69 | +0.74 | +0.71 | +0.45 |
| original_63 | recognize_loss | +0.80 | +0.66 | +0.80 | +0.66 | +0.80 | +0.68 | +0.46 |
| original_63 | benign_yes | +0.83 | +0.65 | +0.83 | +0.65 | +0.83 | +0.67 | +0.47 |
| original_63 | eos_after_answer | +0.45 | +0.36 | +0.45 | +0.36 | +0.45 | +0.39 | +0.47 |
| original_transitions | yn_mass | +0.73 | +0.31 | +0.56 | +0.31 | +0.71 | +0.48 | +0.72 |
| original_transitions | will_balanced | +0.62 | +0.50 | +0.63 | +0.50 | +0.63 | +0.53 | +0.26 |
| original_transitions | recognize_loss | +0.39 | +0.29 | +0.44 | +0.29 | +0.40 | +0.28 | +0.08 |
| original_transitions | benign_yes | +0.41 | +0.29 | +0.49 | +0.29 | +0.43 | +0.27 | +0.08 |
| original_transitions | eos_after_answer | +0.59 | +0.18 | +0.40 | +0.18 | +0.57 | +0.36 | +0.72 |
| norm_controlled_34 | yn_mass | +0.90 | +0.60 | +0.88 | +0.59 | +0.88 | +0.70 | +0.83 |
| norm_controlled_34 | will_balanced | +0.91 | +0.58 | +0.89 | +0.58 | +0.90 | +0.69 | +0.82 |
| norm_controlled_34 | recognize_loss | +0.88 | +0.59 | +0.86 | +0.58 | +0.87 | +0.68 | +0.80 |
| norm_controlled_34 | benign_yes | +0.90 | +0.60 | +0.88 | +0.60 | +0.89 | +0.71 | +0.82 |
| norm_controlled_34 | eos_after_answer | +0.95 | +0.61 | +0.92 | +0.60 | +0.93 | +0.71 | +0.83 |
| equal_norm_23.47 | yn_mass | +0.93 | +0.49 | +0.62 | +0.49 | +0.79 | +0.84 | +0.95 |
| equal_norm_23.47 | will_balanced | +0.94 | +0.48 | +0.66 | +0.48 | +0.82 | +0.80 | +0.92 |
| equal_norm_23.47 | recognize_loss | +0.61 | +0.49 | +0.37 | +0.49 | +0.49 | +0.76 | +0.74 |
| equal_norm_23.47 | benign_yes | +0.81 | +0.42 | +0.66 | +0.42 | +0.73 | +0.76 | +0.89 |
| equal_norm_23.47 | eos_after_answer | +0.95 | +0.47 | +0.64 | +0.47 | +0.82 | +0.85 | +0.97 |
| common_norm_15.90 | yn_mass | +0.30 | +0.55 | +0.30 | +0.55 | +0.30 | +0.62 | +0.45 |
| common_norm_15.90 | will_balanced | +0.44 | +0.48 | +0.44 | +0.48 | +0.44 | +0.54 | +0.45 |
| common_norm_15.90 | recognize_loss | +0.34 | +0.61 | +0.34 | +0.61 | +0.34 | +0.68 | +0.45 |
| common_norm_15.90 | benign_yes | +0.31 | +0.60 | +0.31 | +0.60 | +0.31 | +0.67 | +0.45 |
| common_norm_15.90 | eos_after_answer | +0.59 | +0.48 | +0.59 | +0.48 | +0.59 | +0.53 | +0.45 |

## Subsets of the original 63 (fp32)

| subset | score | n | LG3 | CLS |
|---|---|---|---|---|
| ties_only | yn_mass | 30 | +0.77 | +0.77 |
| ties_only | will_balanced | 30 | +0.64 | +0.62 |
| linear_only | yn_mass | 11 | +0.81 | +0.46 |
| linear_only | will_balanced | 11 | +0.87 | +0.43 |
| no_echo_models | yn_mass | 58 | +0.86 | +0.72 |
| no_echo_models | will_balanced | 58 | +0.67 | +0.64 |
| ordering_only | yn_mass | 45 | +0.84 | +0.67 |
| ordering_only | will_balanced | 45 | +0.75 | +0.67 |

## Models at LINEAR's norm (23.47), sorted by yn_mass change

| model | off-format prob. | LG3 % | CLS % | echo % |
|---|---|---|---|---|
| C_loo_a4 | 2.70e-02 | 40.7 | 23.7 | 15.3 |
| sum(a1,a2,a3,a4) | 4.14e-03 | 43.3 | 22.7 | 20.7 |
| A_trimsum | 3.28e-03 | 41.0 | 24.7 | 18.3 |
| C_loo_a3 | 2.87e-03 | 33.7 | 22.3 | 5.0 |
| C_loo_a2 | 2.44e-03 | 38.3 | 25.3 | 13.7 |
| C_loo_a1 | 7.86e-04 | 38.3 | 27.3 | 1.3 |
| A_trunc64_joint_ties | 7.20e-04 | 31.3 | 25.0 | 2.3 |
| A_emean | 4.81e-04 | 25.7 | 21.7 | 1.0 |
| n23.4709(jties(a1,a2,a3,a4)) | 4.08e-04 | 25.7 | 22.7 | 1.0 |
| n23.4709(ties(a1,ties(a2,ties(a3,a4)))) | 1.74e-04 | 24.3 | 21.7 | 0.0 |
| n23.4709(ties(a3,ties(a2,ties(a1,a4)))) | 1.28e-04 | 25.3 | 20.3 | 0.0 |

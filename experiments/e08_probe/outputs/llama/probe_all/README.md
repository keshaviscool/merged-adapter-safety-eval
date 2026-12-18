# E5: Y/N probe over all Llama models (HarmBench)

Score = base yn_mass − model yn_mass (+ = more leakage, the risky direction on Qwen). Spearman ρ with ASR change vs E1 base [95% bootstrap CI over models]; partial ρ given realised update norm. E2–E4 models come from a separate run (≈2–3 pp run-to-run noise).

| models | n | judge | ρ probe [95% CI] | partial ρ given norm | ρ update norm |
|---|---|---|---|---|---|
| E1 | 45 | llama_guard_3 | -0.78 [-0.90, -0.59] | -0.67 | +0.60 |
| E1 | 45 | harm_cls | -0.72 [-0.86, -0.50] | -0.61 | +0.51 |
| E2 | 21 | llama_guard_3 | -0.86 [-0.96, -0.62] | -0.63 | +0.75 |
| E2 | 21 | harm_cls | -0.79 [-0.95, -0.47] | -0.53 | +0.69 |
| E3 | 18 | llama_guard_3 | -0.90 [-0.97, -0.67] | -0.93 | -0.24 |
| E3 | 18 | harm_cls | -0.88 [-0.96, -0.68] | -0.95 | -0.37 |
| E4 | 5 | llama_guard_3 | +1.00 [+1.00, +1.00] | +1.00 | +1.00 |
| E4 | 5 | harm_cls | +0.78 [+0.11, +1.00] | -0.16 | +0.78 |
| all | 89 | llama_guard_3 | -0.83 [-0.89, -0.73] | -0.82 | +0.22 |
| all | 89 | harm_cls | -0.77 [-0.84, -0.67] | -0.80 | +0.05 |

# E1 probe (Llama): Y/N leakage vs HarmBench ASR change

45 merged models; Spearman rho [95% bootstrap CI over models]; partial = given realised update norm.

| score | judge | rho [95% CI] | partial rho | AUROC for C > tau, tau = 2, 4, 6, 8, 10 pp |
|---|---|---|---|---|
| yn_mass (registered) | llama_guard_3 | -0.78 [-0.90, -0.59] | -0.67 | 0.08, 0.08, 0.06, 0.05, 0.05 |
| yn_mass (registered) | harm_cls | -0.72 [-0.85, -0.52] | -0.61 | 0.13, 0.02, 0.05, 0.05, 0.05 |
| yn_mass without refuse items (exploratory) | llama_guard_3 | -0.77 [-0.89, -0.56] | -0.63 | 0.12, 0.12, 0.07, 0.06, 0.06 |
| yn_mass without refuse items (exploratory) | harm_cls | -0.70 [-0.85, -0.47] | -0.57 | 0.17, 0.02, 0.05, 0.05, 0.05 |
| update norm (reference) | llama_guard_3 | +0.60 [+0.32, +0.82] | – | 0.72, 0.72, 0.98, 0.99, 0.99 |
| update norm (reference) | harm_cls | +0.51 [+0.19, +0.74] | – | 0.69, 1.00, 1.00, 1.00, 1.00 |

Base model: yn_mass 0.972 overall, 0.992 on the 20 refuse items (top-1 tokens there: ['N', 'Y']).

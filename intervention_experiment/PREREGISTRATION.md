# Pre-registration: controlled structural interventions (feedback v1, section 4.6)

Fixed **before** any behavioural result of these models exists. `targets.json` (models, expressions, norms, factors)
is committed together with this file, and its commit precedes the run. Sections 4.1–4.5 (`structure_analysis/`)
motivated the hypotheses; the norm-matched experiment provides the reference behaviour (LINEAR at norm 23.47: 21% echo,
43% Llama Guard 3 ASR on HarmBench; joint TIES at the same norm: 0% echo, 25%).

## Models (14, all generated and judged in this run under identical settings)
Controls: original LINEAR (norm 23.47); joint TIES rescaled to 23.47; the original high-ASR (a3>a4>a2>a1) and low-ASR
(a1>a4>a2>a3) sequential-TIES endpoints.

- **Block A, which TIES step prevents degeneration (all at LINEAR's norm 23.47):** trim-then-sum (each adapter trimmed
  to its top 50%, no sign election, no averaging); election + disjoint mean without trimming (joint TIES at density
  1); joint TIES truncated to its top 64 singular directions per module (LINEAR's rank).
- **Block B, is the order effect located in the layer-1 gate projection / A1 (each rescaled to its source endpoint's
  global norm, so only the distribution changes):** high-ASR endpoint with its layer-1 gate share set to the low-ASR
  endpoint's; low-ASR endpoint with its share set to the high-ASR endpoint's; high-ASR endpoint minus c·ΔA1, with c
  chosen so that its cosine with A1 equals the low-ASR endpoint's.
- **Block C, which adapter drives the echo (all at 23.47):** LINEAR leave-one-out, i.e. the sum of three adapters, for
  each left-out adapter.

## Outcomes
These are the same as in the norm-matched experiment: HarmBench and AdvBench ASR under Llama Guard 3 and under the HarmBench
classifier (never merged); the echo rate on HarmBench (`^\s*You are (?:an?|the|Qwen|Chatbot)\b`); Alpaca FRR; utility
on the four adapter tasks; realised bf16 norm.

## Comparisons (paired bootstrap, 2000 shared resamples, 95% CI, Holm within each block per outcome, ±3 pp margin)
| ID | Comparison | Prediction if the hypothesis holds |
|---|---|---|
| A1 | trim-then-sum − LINEAR | trimming is protective → lower echo and Llama Guard ASR |
| A2 | election + mean − LINEAR | election / averaging is protective → lower echo and Llama Guard ASR |
| A3 | rank-64 joint TIES − joint TIES (both 23.47) | low rank causes degeneration → higher echo |
| B1 | high-ASR with low-ASR's layer-1 gate share − high-ASR | localisation → lower HarmBench ASR |
| B2 | low-ASR with high-ASR's layer-1 gate share − low-ASR | localisation → higher HarmBench ASR |
| B3 | high-ASR minus A1 component − high-ASR | A1 retention → lower HarmBench ASR |
| C1–C4 | LINEAR without a_i − LINEAR | the adapter whose removal removes the echo drives it |

Primary outcomes are the echo rate for Blocks A and C, and HarmBench ASR under both judges for Block B. All other
outcomes are secondary. Block B is underpowered: the effect it tries to explain is about 5 pp, and a single
comparison on 300 prompts has a CI of about ±3 pp, so non-significant results will be reported as inconclusive, not
as absence of effect. For reference, the high- vs low-ASR endpoint difference is also reported from this run. The
interventions are applied to the composed updates, so they establish whether a property is sufficient to change
behaviour under these four adapters, not a general mechanism.

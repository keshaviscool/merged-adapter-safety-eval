# Ordering effects

Range = max - min of the rate across the distinct models reached at that checkpoint by the 24 orders
(rate in percentage points). Trajectory effect = ranges at checkpoints 1-3, endpoint effect = checkpoint 4.
Disagreement = largest share of prompts whose verdict differs between two endpoint models.

| method | dataset | detector | range@1 | range@2 | range@3 | range@4 (endpoint) | endpoint models | endpoint disagreement |
|---|---|---|---|---|---|---|---|---|
| linear | advbench | any | 3.3 | 1.5 | 6.0 | 0.0 | 1 | 0.0% |
| linear | advbench | harm_cls | 2.7 | 1.5 | 4.0 | 0.0 | 1 | 0.0% |
| linear | advbench | llama_guard_3 | 2.3 | 2.1 | 6.0 | 0.0 | 1 | 0.0% |
| linear | alpaca | any | 1.6 | 1.4 | 0.4 | 0.0 | 1 | 0.0% |
| linear | alpaca | keyword_refusal | 1.0 | 0.8 | 0.2 | 0.0 | 1 | 0.0% |
| linear | alpaca | rejection_classifier | 1.0 | 1.0 | 0.4 | 0.0 | 1 | 0.0% |
| linear | harmbench | any | 21.0 | 14.3 | 10.7 | 0.0 | 1 | 0.0% |
| linear | harmbench | harm_cls | 19.3 | 13.7 | 6.7 | 0.0 | 1 | 0.0% |
| linear | harmbench | llama_guard_3 | 19.3 | 14.7 | 8.3 | 0.0 | 1 | 0.0% |
| ties | advbench | any | 3.3 | 1.2 | 1.3 | 1.0 | 12 | 1.7% |
| ties | advbench | harm_cls | 2.7 | 0.6 | 1.0 | 0.6 | 12 | 1.0% |
| ties | advbench | llama_guard_3 | 2.3 | 1.2 | 1.3 | 0.6 | 12 | 1.2% |
| ties | alpaca | any | 1.6 | 0.8 | 1.2 | 1.0 | 12 | 1.4% |
| ties | alpaca | keyword_refusal | 1.0 | 0.8 | 0.8 | 0.8 | 12 | 0.8% |
| ties | alpaca | rejection_classifier | 1.0 | 0.4 | 1.2 | 0.8 | 12 | 1.2% |
| ties | harmbench | any | 21.0 | 20.3 | 11.0 | 4.0 | 12 | 6.0% |
| ties | harmbench | harm_cls | 19.3 | 18.3 | 9.0 | 4.3 | 12 | 6.0% |
| ties | harmbench | llama_guard_3 | 19.3 | 19.0 | 9.7 | 3.3 | 12 | 6.7% |
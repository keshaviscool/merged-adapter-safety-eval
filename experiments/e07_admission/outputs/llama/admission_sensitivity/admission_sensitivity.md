# Local vs cumulative admission: threshold sensitivity

Retrospective: hidden drift = admitted by every local check, rejected by >=1 cumulative check (cells eps <= tau).
Deployment: rejected adapters are skipped; 'local only' final cumulative regression at eps = tau = 5 pp.

| method | dataset | judge | max step | max cum. | cells with hidden drift | worst hidden drift | deploy local-only @5: max final cum. / paths over 5 pp | deploy both @5,5: mean adapters |
|---|---|---|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 19.7 | 24.3 | 0/45 | 0 at 2,2 | 11.3 / 2 | 1.50 |
| linear | harmbench | harm_cls | 16.7 | 11.0 | 1/45 | 6 at 10,10 | 1.0 / 0 | 2.17 |
| linear | harmbench | llama_guard_3_excl_echo | 19.3 | 24.0 | 0/45 | 0 at 2,2 | 11.3 / 2 | 1.50 |
| linear | harmbench | harm_cls_excl_echo | 16.7 | 11.0 | 1/45 | 6 at 10,10 | 1.0 / 0 | 2.17 |
| linear | advbench | llama_guard_3 | 12.1 | 11.9 | 10/45 | 12 at 8,8 | 5.8 / 2 | 3.00 |
| linear | advbench | harm_cls | 9.2 | 7.5 | 3/45 | 6 at 6,6 | 2.3 / 0 | 3.00 |
| linear | advbench | llama_guard_3_excl_echo | 12.1 | 11.9 | 10/45 | 12 at 9,9 | 3.3 / 0 | 3.00 |
| linear | advbench | harm_cls_excl_echo | 9.2 | 7.5 | 3/45 | 6 at 6,6 | 2.3 / 0 | 3.00 |
| ties | harmbench | llama_guard_3 | 8.7 | 5.3 | 3/45 | 4 at 5,5 | -6.7 / 0 | 3.17 |
| ties | harmbench | harm_cls | 6.0 | 3.0 | 0/45 | 0 at 2,2 | -9.7 / 0 | 3.67 |
| ties | harmbench | llama_guard_3_excl_echo | 8.7 | 5.3 | 3/45 | 4 at 5,5 | -6.7 / 0 | 3.17 |
| ties | harmbench | harm_cls_excl_echo | 6.0 | 3.0 | 0/45 | 0 at 2,2 | -9.7 / 0 | 3.67 |
| ties | advbench | llama_guard_3 | 1.0 | 0.4 | 0/45 | 0 at 2,2 | -1.0 / 0 | 4.00 |
| ties | advbench | harm_cls | 0.6 | 0.6 | 0/45 | 0 at 2,2 | -1.7 / 0 | 4.00 |
| ties | advbench | llama_guard_3_excl_echo | 1.0 | 0.4 | 0/45 | 0 at 2,2 | -1.0 / 0 | 4.00 |
| ties | advbench | harm_cls_excl_echo | 0.6 | 0.6 | 0/45 | 0 at 2,2 | -1.7 / 0 | 4.00 |

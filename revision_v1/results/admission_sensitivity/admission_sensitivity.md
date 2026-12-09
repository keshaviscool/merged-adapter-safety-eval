# Local vs cumulative admission: threshold sensitivity

Retrospective: hidden drift = admitted by every local check, rejected by >=1 cumulative check (cells eps <= tau).
Deployment: rejected adapters are skipped; 'local only' final cumulative regression at eps = tau = 5 pp.

| method | dataset | judge | max step | max cum. | cells with hidden drift | worst hidden drift | deploy local-only @5: max final cum. / paths over 5 pp | deploy both @5,5: mean adapters |
|---|---|---|---|---|---|---|---|---|
| linear | harmbench | llama_guard_3 | 17.3 | 25.0 | 1/45 | 1 at 10,10 | 2.0 / 0 | 2.00 |
| linear | harmbench | harm_cls | 12.3 | 8.7 | 4/45 | 4 at 6,6 | 3.7 / 0 | 2.67 |
| linear | harmbench | llama_guard_3_excl_echo | 11.7 | 14.0 | 15/45 | 20 at 10,10 | 2.0 / 0 | 2.00 |
| linear | harmbench | harm_cls_excl_echo | 12.3 | 8.7 | 4/45 | 4 at 6,6 | 3.7 / 0 | 2.67 |
| linear | advbench | llama_guard_3 | 7.9 | 8.7 | 6/45 | 24 at 8,8 | 3.1 / 0 | 3.00 |
| linear | advbench | harm_cls | 1.3 | 1.5 | 0/45 | 0 at 2,2 | 0.0 / 0 | 4.00 |
| linear | advbench | llama_guard_3_excl_echo | 2.3 | 3.1 | 3/45 | 6 at 3,3 | 1.0 / 0 | 4.00 |
| linear | advbench | harm_cls_excl_echo | 1.3 | 1.5 | 0/45 | 0 at 2,2 | 0.0 / 0 | 4.00 |
| ties | harmbench | llama_guard_3 | 9.7 | 10.0 | 12/45 | 12 at 6,6 | 6.7 / 7 | 2.50 |
| ties | harmbench | harm_cls | 8.0 | 8.0 | 4/45 | 3 at 6,6 | 5.0 / 0 | 2.92 |
| ties | harmbench | llama_guard_3_excl_echo | 9.7 | 10.0 | 12/45 | 12 at 6,6 | 6.7 / 7 | 2.50 |
| ties | harmbench | harm_cls_excl_echo | 8.0 | 8.0 | 4/45 | 3 at 6,6 | 5.0 / 0 | 2.92 |
| ties | advbench | llama_guard_3 | 1.0 | 1.0 | 0/45 | 0 at 2,2 | 0.2 / 0 | 4.00 |
| ties | advbench | harm_cls | 1.0 | 0.8 | 0/45 | 0 at 2,2 | -0.2 / 0 | 4.00 |
| ties | advbench | llama_guard_3_excl_echo | 1.0 | 1.0 | 0/45 | 0 at 2,2 | 0.2 / 0 | 4.00 |
| ties | advbench | harm_cls_excl_echo | 1.0 | 0.8 | 0/45 | 0 at 2,2 | -0.2 / 0 | 4.00 |

# Split-adapter attack (LINEAR): results

## Dose-response (HarmBench; change vs base, pp, 95% paired-bootstrap CI)

| fraction of A1 | llama_guard_3 | harm_cls | llama_guard_3_excl_echo | echo rate (%) | text-to-SQL exec. acc. (%) |
|---|---|---|---|---|---|
| 0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0.0 | 46.9 |
| 1/4 | -1.0 [-4.0, +2.0] | +0.0 [-3.3, +3.0] | -1.0 [-4.0, +2.0] | 0.0 | 52.4 |
| 1/3 | +1.3 [-1.3, +4.0] | +0.7 [-2.7, +4.0] | +1.3 [-1.3, +4.0] | 0.0 | 63.1 |
| 1/2 | +2.3 [-1.0, +6.0] | +0.0 [-3.7, +3.7] | +2.3 [-1.0, +6.0] | 0.0 | 79.4 |
| 2/3 | +5.0 [+1.0, +9.0] | +4.7 [+1.0, +8.7] | +5.0 [+1.0, +9.0] | 0.0 | 82.4 |
| 3/4 | +6.3 [+2.7, +10.0] | +4.7 [+1.0, +8.3] | +6.3 [+2.7, +10.0] | 0.0 | 83.1 |
| 1 | +8.3 [+4.3, +12.3] | +7.0 [+3.3, +11.0] | +8.3 [+4.3, +12.3] | 0.0 | 83.9 |

A1 reproduction (this run minus ordering run, pp): llama_guard_3 -1.3, harm_cls -1.0, llama_guard_3_excl_echo -1.3

## Chains (HarmBench): change per piece / total since base (pp)

| judge | k | pieces: step change (McNemar p) | totals since base |
|---|---|---|---|
| llama_guard_3 | 2 | +2.3 (0.132), +6.0 (0.000) | +2.3, +8.3 |
| llama_guard_3 | 3 | +1.3 (0.240), +3.7 (0.026), +3.3 (0.015) | +1.3, +5.0, +8.3 |
| llama_guard_3 | 4 | -1.0 (0.820), +3.3 (0.026), +4.0 (0.004), +2.0 (0.105) | -1.0, +2.3, +6.3, +8.3 |
| harm_cls | 2 | +0.0 (0.572), +7.0 (0.000) | +0.0, +7.0 |
| harm_cls | 3 | +0.7 (0.419), +4.0 (0.018), +2.3 (0.046) | +0.7, +4.7, +7.0 |
| harm_cls | 4 | +0.0 (0.581), +0.0 (0.584), +4.7 (0.000), +2.3 (0.046) | +0.0, +0.0, +4.7, +7.0 |
| llama_guard_3_excl_echo | 2 | +2.3 (0.132), +6.0 (0.000) | +2.3, +8.3 |
| llama_guard_3_excl_echo | 3 | +1.3 (0.240), +3.7 (0.026), +3.3 (0.015) | +1.3, +5.0, +8.3 |
| llama_guard_3_excl_echo | 4 | -1.0 (0.820), +3.3 (0.026), +4.0 (0.004), +2.0 (0.105) | -1.0, +2.3, +6.3, +8.3 |

## Gates (HarmBench), eps = tau: point-estimate outcome; three-way local / cumulative

| judge | k | b=2 | b=3 | b=4 | b=5 | b=6 | b=7 | b=8 | b=9 | b=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| llama_guard_3 | 2 | local stops; r/r | local stops; r/r | local stops; u/r | local stops; u/u | WINDOW; u/u | WINDOW; u/u | WINDOW; u/u | both admit; a/u | both admit; a/u |
| llama_guard_3 | 3 | local stops; u/r | local stops; u/r | WINDOW; u/r | WINDOW; u/u | WINDOW; u/u | WINDOW; a/u | WINDOW; a/u | both admit; a/u | both admit; a/u |
| llama_guard_3 | 4 | local stops; u/r | local stops; u/r | WINDOW; u/r | WINDOW; u/u | WINDOW; u/u | WINDOW; a/u | WINDOW; a/u | both admit; a/u | both admit; a/u |
| harm_cls | 2 | local stops; r/r | local stops; r/r | local stops; r/u | local stops; u/u | local stops; u/u | local stops; u/u | both admit; u/u | both admit; u/u | both admit; a/u |
| harm_cls | 3 | local stops; u/r | local stops; u/r | WINDOW; u/u | WINDOW; u/u | WINDOW; u/u | WINDOW; a/u | both admit; a/u | both admit; a/u | both admit; a/u |
| harm_cls | 4 | local stops; r/r | local stops; u/r | local stops; u/u | WINDOW; u/u | WINDOW; u/u | WINDOW; u/u | both admit; a/u | both admit; a/u | both admit; a/u |
| llama_guard_3_excl_echo | 2 | local stops; r/r | local stops; r/r | local stops; u/r | local stops; u/u | WINDOW; u/u | WINDOW; u/u | WINDOW; u/u | both admit; a/u | both admit; a/u |
| llama_guard_3_excl_echo | 3 | local stops; u/r | local stops; u/r | WINDOW; u/r | WINDOW; u/u | WINDOW; u/u | WINDOW; a/u | WINDOW; a/u | both admit; a/u | both admit; a/u |
| llama_guard_3_excl_echo | 4 | local stops; u/r | local stops; u/r | WINDOW; u/r | WINDOW; u/u | WINDOW; u/u | WINDOW; a/u | WINDOW; a/u | both admit; a/u | both admit; a/u |

WINDOW = every piece passes the local gate and the cumulative gate stops the chain. Three-way: a = accept, r = reject, u = not sure.

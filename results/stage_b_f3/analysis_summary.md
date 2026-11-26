# Stage B, F3: registered analysis

Analysed 2026-11-26T04:17:02Z at commit ad2710d3582434699bd841fa6d8d527a77364e50; 900 units. Primary metric: held-out reach per seed averaged over the evaluations after the final 10 iterations; paired over seeds; Holm.

## H1: A3 vs A4 reach equivalence (TOST, margin 0.10)

| D | A3 | A4 | A3 - A4 [95% CI] | 90% CI | p_TOST (Holm) | equivalent | sign-flip agrees | reading |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.472 | 0.551 | -0.079 [-0.119, -0.040] | [-0.112, -0.046] | 0.2948 | no | yes | route knowledge needed (A3 below A4) |
| 32 | 0.050 | 0.155 | -0.104 [-0.137, -0.072] | [-0.131, -0.077] | 0.6014 | no | yes | route knowledge needed (A3 below A4) |
| 48 | 0.001 | 0.051 | -0.050 [-0.070, -0.030] | [-0.067, -0.033] | <0.0001 | yes | yes | goal-reaching signal (equivalent) |

## H2: route cost, A4 / A3 (geometric-mean ratio of median cost ratios)

| D | seeds used | ratio [95% CI] | p (Holm) | significant | direction |
|---|---|---|---|---|---|
| 16 | 59 | 0.964 [0.944, 0.985] | 0.0021 | yes | A4 cheaper |
| 32 | 15 | 0.984 [0.862, 1.123] | 0.7935 | no | A4 cheaper |
| 48 | 0 | not tested (< 10 seeds) | | | |

## H3: goal end, A3 vs A5 (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A5_matched_count @ 16 | 0.472 | 0.519 | -0.047 [-0.092, -0.002] | 0.0416 | yes | 0.0393 |
| A3_goal_adjacent - A5_matched_count @ 32 | 0.050 | 0.121 | -0.071 [-0.101, -0.041] | <0.0001 | yes | <0.0001 |
| A3_goal_adjacent - A5_matched_count @ 48 | 0.001 | 0.024 | -0.022 [-0.037, -0.007] | 0.0088 | yes | <0.0001 |

## H4: persistence (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A0_cold @ 16 | 0.472 | 0.032 | 0.440 [0.377, 0.503] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 16 | 0.472 | 0.118 | 0.354 [0.282, 0.426] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 16 | 0.551 | 0.032 | 0.519 [0.470, 0.569] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 16 | 0.551 | 0.118 | 0.433 [0.369, 0.497] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 32 | 0.050 | 0.000 | 0.050 [0.027, 0.073] | 0.0002 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 32 | 0.050 | 0.001 | 0.050 [0.027, 0.073] | 0.0002 | yes | 0.0001 |
| A4_full_route - A0_cold @ 32 | 0.155 | 0.000 | 0.154 [0.117, 0.192] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 32 | 0.155 | 0.001 | 0.154 [0.117, 0.191] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 48 | 0.001 | 0.000 | 0.001 [-0.000, 0.003] | 0.1789 | no | 0.2499 |
| A3_goal_adjacent - A2_pretrain_once @ 48 | 0.001 | 0.000 | 0.001 [-0.000, 0.003] | 0.1789 | no | 0.2499 |
| A4_full_route - A0_cold @ 48 | 0.051 | 0.000 | 0.051 [0.031, 0.071] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 48 | 0.051 | 0.000 | 0.051 [0.031, 0.071] | <0.0001 | yes | 0.0001 |

## Secondary (descriptive)

Arm means (primary metric, AUC over all iterations, within-window SD):

| arm @ D | primary reach [95% CI] | AUC [95% CI] | window SD | swing rate |
|---|---|---|---|---|
| A0_cold@16 | 0.032 [0.004, 0.060] | 0.022 [0.003, 0.041] | 0.033 | 0.011 |
| A2_pretrain_once@16 | 0.118 [0.056, 0.180] | 0.088 [0.042, 0.134] | 0.073 | 0.043 |
| A3_goal_adjacent@16 | 0.472 [0.418, 0.526] | 0.330 [0.285, 0.374] | 0.285 | 0.221 |
| A4_full_route@16 | 0.551 [0.510, 0.593] | 0.414 [0.373, 0.454] | 0.317 | 0.286 |
| A5_matched_count@16 | 0.519 [0.465, 0.573] | 0.372 [0.333, 0.411] | 0.311 | 0.270 |
| A0_cold@32 | 0.000 [-0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 |
| A2_pretrain_once@32 | 0.001 [-0.000, 0.002] | 0.000 [0.000, 0.001] | 0.002 | 0.000 |
| A3_goal_adjacent@32 | 0.050 [0.028, 0.073] | 0.035 [0.020, 0.051] | 0.067 | 0.023 |
| A4_full_route@32 | 0.155 [0.117, 0.192] | 0.104 [0.081, 0.128] | 0.191 | 0.103 |
| A5_matched_count@32 | 0.121 [0.085, 0.158] | 0.062 [0.043, 0.081] | 0.149 | 0.058 |
| A0_cold@48 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.000 | 0.000 |
| A2_pretrain_once@48 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 | 0.000 |
| A3_goal_adjacent@48 | 0.001 [-0.000, 0.003] | 0.002 [0.000, 0.003] | 0.004 | 0.000 |
| A4_full_route@48 | 0.051 [0.031, 0.071] | 0.032 [0.019, 0.045] | 0.083 | 0.015 |
| A5_matched_count@48 | 0.024 [0.008, 0.039] | 0.012 [0.004, 0.020] | 0.040 | 0.009 |

H1 diameter trend: slope 0.00091 per hop [-0.00049, 0.00230], p = 0.2000

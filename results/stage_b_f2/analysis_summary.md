# Stage B, F2: registered analysis

Analysed 2026-11-26T04:16:38Z at commit 7f135f3a48b82530654f63e602149435bb16e2cd; 900 units. Primary metric: held-out reach per seed averaged over the evaluations after the final 10 iterations; paired over seeds; Holm.

## H1: A3 vs A4 reach equivalence (TOST, margin 0.10)

| D | A3 | A4 | A3 - A4 [95% CI] | 90% CI | p_TOST (Holm) | equivalent | sign-flip agrees | reading |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.606 | 0.642 | -0.035 [-0.069, -0.002] | [-0.063, -0.008] | 0.0004 | yes | yes | goal-reaching signal (equivalent) |
| 32 | 0.181 | 0.309 | -0.128 [-0.168, -0.088] | [-0.161, -0.094] | 0.9145 | no | yes | route knowledge needed (A3 below A4) |
| 48 | 0.013 | 0.098 | -0.085 [-0.105, -0.066] | [-0.102, -0.069] | 0.1418 | no | yes | route knowledge needed (A3 below A4) |

## H2: route cost, A4 / A3 (geometric-mean ratio of median cost ratios)

| D | seeds used | ratio [95% CI] | p (Holm) | significant | direction |
|---|---|---|---|---|---|
| 16 | 60 | 0.945 [0.915, 0.976] | 0.0022 | yes | A4 cheaper |
| 32 | 49 | 0.892 [0.837, 0.951] | 0.0022 | yes | A4 cheaper |
| 48 | 11 | 0.854 [0.711, 1.025] | 0.0827 | no | A4 cheaper |

## H3: goal end, A3 vs A5 (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A5_matched_count @ 16 | 0.606 | 0.616 | -0.010 [-0.048, 0.028] | 1.0000 | no | 1.0000 |
| A3_goal_adjacent - A5_matched_count @ 32 | 0.181 | 0.186 | -0.005 [-0.049, 0.038] | 1.0000 | no | 1.0000 |
| A3_goal_adjacent - A5_matched_count @ 48 | 0.013 | 0.032 | -0.019 [-0.031, -0.006] | 0.0158 | yes | 0.0095 |

## H4: persistence (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A0_cold @ 16 | 0.606 | 0.263 | 0.343 [0.259, 0.428] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 16 | 0.606 | 0.275 | 0.331 [0.241, 0.421] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 16 | 0.642 | 0.263 | 0.379 [0.299, 0.459] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 16 | 0.642 | 0.275 | 0.367 [0.281, 0.453] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 32 | 0.181 | 0.001 | 0.180 [0.141, 0.218] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 32 | 0.181 | 0.001 | 0.180 [0.142, 0.219] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 32 | 0.309 | 0.001 | 0.307 [0.277, 0.338] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 32 | 0.309 | 0.001 | 0.308 [0.277, 0.339] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 48 | 0.013 | 0.000 | 0.013 [0.007, 0.019] | 0.0003 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 48 | 0.013 | 0.001 | 0.012 [0.006, 0.019] | 0.0003 | yes | 0.0001 |
| A4_full_route - A0_cold @ 48 | 0.098 | 0.000 | 0.098 [0.077, 0.120] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 48 | 0.098 | 0.001 | 0.098 [0.077, 0.119] | <0.0001 | yes | 0.0001 |

## Secondary (descriptive)

Arm means (primary metric, AUC over all iterations, within-window SD):

| arm @ D | primary reach [95% CI] | AUC [95% CI] | window SD | swing rate |
|---|---|---|---|---|
| A0_cold@16 | 0.263 [0.190, 0.335] | 0.170 [0.119, 0.220] | 0.178 | 0.088 |
| A2_pretrain_once@16 | 0.275 [0.202, 0.347] | 0.200 [0.145, 0.255] | 0.189 | 0.123 |
| A3_goal_adjacent@16 | 0.606 [0.563, 0.649] | 0.540 [0.511, 0.569] | 0.332 | 0.297 |
| A4_full_route@16 | 0.642 [0.604, 0.679] | 0.573 [0.545, 0.602] | 0.349 | 0.335 |
| A5_matched_count@16 | 0.616 [0.574, 0.658] | 0.486 [0.451, 0.522] | 0.330 | 0.311 |
| A0_cold@32 | 0.001 [0.000, 0.002] | 0.001 [0.001, 0.001] | 0.004 | 0.000 |
| A2_pretrain_once@32 | 0.001 [-0.000, 0.002] | 0.001 [0.001, 0.002] | 0.003 | 0.000 |
| A3_goal_adjacent@32 | 0.181 [0.143, 0.220] | 0.098 [0.077, 0.119] | 0.190 | 0.085 |
| A4_full_route@32 | 0.309 [0.278, 0.340] | 0.205 [0.185, 0.225] | 0.294 | 0.207 |
| A5_matched_count@32 | 0.186 [0.150, 0.223] | 0.091 [0.073, 0.109] | 0.228 | 0.099 |
| A0_cold@48 | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.000 | 0.000 |
| A2_pretrain_once@48 | 0.001 [-0.001, 0.002] | 0.000 [-0.000, 0.000] | 0.002 | 0.000 |
| A3_goal_adjacent@48 | 0.013 [0.007, 0.019] | 0.007 [0.004, 0.009] | 0.027 | 0.001 |
| A4_full_route@48 | 0.098 [0.077, 0.120] | 0.066 [0.056, 0.076] | 0.142 | 0.041 |
| A5_matched_count@48 | 0.032 [0.020, 0.043] | 0.017 [0.012, 0.022] | 0.063 | 0.007 |

H1 diameter trend: slope -0.00156 per hop [-0.00300, -0.00011], p = 0.0346

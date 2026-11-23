# Stage A: registered analysis

Analysed 2026-11-23T23:51:33Z at commit 633b5bf696c8096ca9611dac7e31a7040492c842; 1560 units. Primary metric: held-out reach per seed averaged over the evaluations after the final 10 iterations; paired over seeds; Holm.

## H1: A3 vs A4 reach equivalence (TOST, margin 0.10)

| D | A3 | A4 | A3 - A4 [95% CI] | 90% CI | p_TOST (Holm) | equivalent | sign-flip agrees | reading |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.693 | 0.646 | 0.048 [0.022, 0.073] | [0.027, 0.069] | <0.0001 | yes | yes | goal-reaching signal (equivalent) |
| 32 | 0.516 | 0.532 | -0.016 [-0.054, 0.022] | [-0.048, 0.015] | <0.0001 | yes | yes | goal-reaching signal (equivalent) |
| 48 | 0.466 | 0.474 | -0.008 [-0.035, 0.019] | [-0.031, 0.014] | <0.0001 | yes | yes | goal-reaching signal (equivalent) |

## H2: route cost, A4 / A3 (geometric-mean ratio of median cost ratios)

| D | seeds used | ratio [95% CI] | p (Holm) | significant | direction |
|---|---|---|---|---|---|
| 16 | 60 | 0.962 [0.932, 0.994] | 0.0351 | yes | A4 cheaper |
| 32 | 60 | 0.925 [0.899, 0.953] | <0.0001 | yes | A4 cheaper |
| 48 | 60 | 0.962 [0.933, 0.993] | 0.0351 | yes | A4 cheaper |

## H3: goal end, A3 vs A5 (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A5_matched_count @ 16 | 0.693 | 0.598 | 0.095 [0.068, 0.122] | <0.0001 | yes | <0.0001 |
| A3_goal_adjacent - A5_matched_count @ 32 | 0.516 | 0.452 | 0.064 [0.031, 0.098] | 0.0006 | yes | 0.0005 |
| A3_goal_adjacent - A5_matched_count @ 48 | 0.466 | 0.432 | 0.034 [-0.006, 0.074] | 0.0978 | no | 0.0976 |

## H4: persistence (paired t)

| contrast | mean a | mean b | a - b [95% CI] | p (Holm) | significant | sign-flip p (Holm) |
|---|---|---|---|---|---|---|
| A3_goal_adjacent - A0_cold @ 16 | 0.693 | 0.381 | 0.312 [0.228, 0.396] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 16 | 0.693 | 0.463 | 0.230 [0.148, 0.312] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 16 | 0.646 | 0.381 | 0.264 [0.176, 0.353] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 16 | 0.646 | 0.463 | 0.182 [0.098, 0.266] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 32 | 0.516 | 0.029 | 0.487 [0.447, 0.528] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 32 | 0.516 | 0.156 | 0.360 [0.295, 0.425] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 32 | 0.532 | 0.029 | 0.503 [0.465, 0.542] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 32 | 0.532 | 0.156 | 0.376 [0.311, 0.441] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A0_cold @ 48 | 0.466 | 0.000 | 0.465 [0.436, 0.495] | <0.0001 | yes | 0.0001 |
| A3_goal_adjacent - A2_pretrain_once @ 48 | 0.466 | 0.032 | 0.434 [0.393, 0.474] | <0.0001 | yes | 0.0001 |
| A4_full_route - A0_cold @ 48 | 0.474 | 0.000 | 0.474 [0.443, 0.504] | <0.0001 | yes | 0.0001 |
| A4_full_route - A2_pretrain_once @ 48 | 0.474 | 0.032 | 0.442 [0.398, 0.486] | <0.0001 | yes | 0.0001 |

## Secondary (descriptive)

H1 on the originally registered 60-iteration window (iterations 51-60):

| D | A3 - A4 [95% CI] | p_TOST (Holm) | equivalent |
|---|---|---|---|
| 16 | 0.038 [0.009, 0.067] | <0.0001 | yes |
| 32 | -0.015 [-0.050, 0.020] | <0.0001 | yes |
| 48 | -0.039 [-0.079, 0.001] | 0.0017 | yes |

Arm means (primary metric, AUC over all iterations, within-window SD):

| arm @ D | primary reach [95% CI] | AUC [95% CI] | window SD | swing rate |
|---|---|---|---|---|
| A0_cold@6 | 0.823 [0.773, 0.872] | 0.690 [0.639, 0.741] | 0.211 | 0.232 |
| A1_her@6 | 0.919 [0.900, 0.938] | 0.788 [0.762, 0.815] | 0.135 | 0.151 |
| A2_pretrain_once@6 | 0.797 [0.735, 0.859] | 0.679 [0.623, 0.734] | 0.202 | 0.233 |
| A3_goal_adjacent@6 | 0.897 [0.877, 0.918] | 0.816 [0.799, 0.833] | 0.175 | 0.207 |
| A4_full_route@6 | 0.818 [0.787, 0.849] | 0.723 [0.699, 0.746] | 0.266 | 0.303 |
| A5_matched_count@6 | 0.779 [0.743, 0.816] | 0.650 [0.624, 0.676] | 0.276 | 0.326 |
| A0_cold@16 | 0.381 [0.298, 0.464] | 0.266 [0.207, 0.325] | 0.184 | 0.140 |
| A1_her@16 | 0.687 [0.659, 0.714] | 0.588 [0.572, 0.604] | 0.241 | 0.200 |
| A2_pretrain_once@16 | 0.463 [0.392, 0.534] | 0.324 [0.267, 0.380] | 0.226 | 0.160 |
| A3_goal_adjacent@16 | 0.693 [0.663, 0.723] | 0.594 [0.578, 0.610] | 0.265 | 0.268 |
| A4_full_route@16 | 0.646 [0.618, 0.673] | 0.551 [0.529, 0.572] | 0.257 | 0.242 |
| A5_matched_count@16 | 0.598 [0.568, 0.628] | 0.476 [0.455, 0.497] | 0.263 | 0.248 |
| A0_cold@32 | 0.029 [0.003, 0.055] | 0.023 [0.004, 0.042] | 0.028 | 0.011 |
| A1_her@32 | 0.475 [0.445, 0.505] | 0.390 [0.375, 0.404] | 0.296 | 0.214 |
| A2_pretrain_once@32 | 0.156 [0.098, 0.215] | 0.120 [0.081, 0.160] | 0.119 | 0.074 |
| A3_goal_adjacent@32 | 0.516 [0.482, 0.550] | 0.456 [0.443, 0.470] | 0.351 | 0.327 |
| A3_native@32 | 0.537 [0.504, 0.570] | 0.459 [0.446, 0.472] | 0.347 | 0.336 |
| A4_full_route@32 | 0.532 [0.504, 0.561] | 0.489 [0.476, 0.503] | 0.315 | 0.286 |
| A5_matched_count@32 | 0.452 [0.419, 0.486] | 0.382 [0.365, 0.398] | 0.312 | 0.286 |
| A0_cold@48 | 0.000 [-0.000, 0.001] | 0.001 [0.001, 0.002] | 0.001 | 0.000 |
| A1_her@48 | 0.380 [0.352, 0.408] | 0.323 [0.312, 0.333] | 0.302 | 0.223 |
| A2_pretrain_once@48 | 0.032 [0.002, 0.062] | 0.033 [0.013, 0.052] | 0.029 | 0.018 |
| A3_goal_adjacent@48 | 0.466 [0.436, 0.496] | 0.397 [0.387, 0.407] | 0.400 | 0.366 |
| A3_native@48 | 0.447 [0.415, 0.479] | 0.392 [0.380, 0.403] | 0.388 | 0.361 |
| A4_full_route@48 | 0.474 [0.444, 0.505] | 0.453 [0.443, 0.463] | 0.346 | 0.332 |
| A5_matched_count@48 | 0.432 [0.401, 0.464] | 0.349 [0.329, 0.368] | 0.360 | 0.337 |

A3-native vs A4 at d = 32: 0.005 [-0.030, 0.039]; vs A3: 0.021 [-0.015, 0.056]

A3-native vs A4 at d = 48: -0.028 [-0.066, 0.011]; vs A3: -0.019 [-0.055, 0.016]

H1 diameter trend: slope -0.00175 per hop [-0.00309, -0.00041], p = 0.0108

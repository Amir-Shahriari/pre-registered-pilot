# Amendment 13: confirmatory tests (registered analysis, run once)

Commit bb23e7d5106ee60541e3ff1af9ce260366dd0c39; Delta = A4 - A3.

| Test | Label | Estimate | 95% CI | 90% CI | p diff (Holm) | p TOST (Holm) | Reading |
|---|---|---|---|---|---|---|---|
| T1 | pooled over F2, F3, margin 0.05 | -0.007 | [-0.021, +0.007] | [-0.019, +0.005] | 0.3164 | 0.0000 | equivalent (equivalent, not different): return labels do not carry the advantage |
| T2 | pooled over F2, F3, margin 0.05 | -0.016 | [-0.033, +0.001] | [-0.031, -0.001] | 0.1436 | 0.0002 | equivalent (equivalent, not different): the margin loss does not carry the advantage |
| T4 | cell D24 | +0.164 | [+0.115, +0.214] | [+0.123, +0.205] | 0.0000 | 1.0000 | difference (different, not shown equivalent): counts for the prediction (full routes help on roads at d = 24) |
| T5 | pooled over NY16, NY32, BAY16, BAY32, margin 0.075 | +0.117 | [+0.101, +0.133] | [+0.104, +0.130] | 0.0000 | 1.0000 | difference (different, not shown equivalent): counts for the prediction (full routes help on the DIMACS road graphs) |

## Cells

| Test | Cell | n | Mean | 95% CI | Floor | Margin |
|---|---|---|---|---|---|---|
| T1 | F2 | 120 | +0.000 | [-0.022, +0.023] | no | 0.05 |
| T1 | F3 | 60 | -0.014 | [-0.031, +0.002] | no | 0.05 |
| T2 | F2 | 120 | -0.017 | [-0.048, +0.013] | no | 0.05 |
| T2 | F3 | 60 | -0.015 | [-0.032, +0.002] | no | 0.05 |
| T4 | D24 | 60 | +0.164 | [+0.115, +0.214] | no | 0.07 |
| T5 | NY16 | 120 | +0.077 | [+0.040, +0.113] | no | 0.1 |
| T5 | NY32 | 120 | +0.160 | [+0.128, +0.191] | no | 0.05 |
| T5 | BAY16 | 120 | +0.083 | [+0.050, +0.116] | no | 0.1 |
| T5 | BAY32 | 120 | +0.149 | [+0.123, +0.175] | no | 0.05 |

## Reach per arm and cell (place means for road cells)

| Cell | Arm | n | Mean | 95% CI |
|---|---|---|---|---|
| F2 | A5_matched_count | 120 | 0.182 | [0.157, 0.207] |
| F2 | A4_full_route_1s | 120 | 0.300 | [0.274, 0.326] |
| F2 | A5_matched_count_1s | 120 | 0.017 | [0.010, 0.024] |
| F2 | A3_goal_adjacent_m0 | 120 | 0.169 | [0.143, 0.196] |
| F2 | A4_full_route_m0 | 120 | 0.268 | [0.244, 0.292] |
| F2 | A3_goal_adjacent | 120 | 0.183 | [0.157, 0.210] |
| F2 | A4_full_route | 120 | 0.299 | [0.275, 0.323] |
| F3 | A3_goal_adjacent | 60 | 0.049 | [0.029, 0.070] |
| F3 | A4_full_route | 60 | 0.168 | [0.131, 0.205] |
| F3 | A5_matched_count | 60 | 0.127 | [0.091, 0.162] |
| F3 | A4_full_route_1s | 60 | 0.153 | [0.118, 0.189] |
| F3 | A5_matched_count_1s | 60 | 0.009 | [0.005, 0.013] |
| F3 | A3_goal_adjacent_m0 | 60 | 0.050 | [0.030, 0.070] |
| F3 | A4_full_route_m0 | 60 | 0.154 | [0.119, 0.189] |
| D24 | A3_goal_adjacent | 60 | 0.266 | [0.212, 0.321] |
| D24 | A4_full_route | 60 | 0.431 | [0.389, 0.472] |
| D24 | A5_matched_count | 60 | 0.394 | [0.354, 0.433] |
| NY16 | A3_goal_adjacent | 120 | 0.630 | [0.589, 0.672] |
| NY16 | A4_full_route | 120 | 0.707 | [0.680, 0.734] |
| NY32 | A3_goal_adjacent | 120 | 0.196 | [0.157, 0.234] |
| NY32 | A4_full_route | 120 | 0.355 | [0.324, 0.386] |
| BAY16 | A3_goal_adjacent | 120 | 0.562 | [0.518, 0.606] |
| BAY16 | A4_full_route | 120 | 0.645 | [0.617, 0.674] |
| BAY32 | A3_goal_adjacent | 120 | 0.099 | [0.071, 0.128] |
| BAY32 | A4_full_route | 120 | 0.248 | [0.218, 0.278] |

## Secondary: A5-1s - A5

- F2: -0.165 [-0.190, -0.141], n = 120
- F3: -0.118 [-0.152, -0.084], n = 60

T4 coverage: 60 of 60 registered places have an accepted d = 24 ball.

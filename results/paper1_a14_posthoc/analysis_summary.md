Written after the registered analysis from its stored analysis.json, by scripts/a14_summary.py: the registered run crashed while formatting this text. No number was recomputed.

# Amendment 14: exploratory analyses (registered, run once; descriptive)

Commit 77d2ab9fa53c13a43328e99623719c0024e6ae72; Delta = A4 - A3. Readings are exploratory and uncorrected.

## E1 matched depth (narrow SAGE, F2 d32, 120 seeds)

- slope of Delta per doubling: 0.045 [0.029, 0.061]; amendment 8 full width: 0.027 [0.011, 0.044]
- L = 2: Delta 0.116 [0.089, 0.143]
- L = 4: Delta 0.153 [0.126, 0.180]
- L = 8: Delta 0.206 [0.180, 0.232]

## E2 GIN

- F1_d32: Delta -0.014 [-0.043, +0.016]; equivalent (equivalent, not different) (exploratory, uncorrected)
- F2_d32: Delta +0.208 [+0.163, +0.253]; difference (different, not shown equivalent) (exploratory, uncorrected)
- F3_d16: Delta +0.141 [+0.095, +0.188]; difference (different, not shown equivalent) (exploratory, uncorrected)
- F3_d32: Delta +0.201 [+0.158, +0.244]; difference (different, not shown equivalent) (exploratory, uncorrected)
- ordering: {'F1_near_zero': True, 'F2_positive': True, 'F3_positive': True}

## E3 baselines

- F2_d16: A1_her 0.669 [0.621, 0.717]; B1_rlpd_goal_entering 0.635 [0.582, 0.688]; B2_rlpd_full_route 0.703 [0.667, 0.739]; B3_jsrl 0.647 [0.601, 0.693]; RLPD Delta +0.068 [+0.020, +0.116]; JSRL h = 0 share 0.5166666666666667
- F2_d32: A1_her 0.073 [0.046, 0.101]; B1_rlpd_goal_entering 0.174 [0.135, 0.213]; B2_rlpd_full_route 0.328 [0.298, 0.358]; B3_jsrl 0.194 [0.158, 0.230]; RLPD Delta +0.153 [+0.116, +0.191]; JSRL h = 0 share 0.36666666666666664
- F3_d16: A1_her 0.419 [0.359, 0.480]; B1_rlpd_goal_entering 0.471 [0.408, 0.534]; B2_rlpd_full_route 0.547 [0.499, 0.594]; B3_jsrl 0.514 [0.473, 0.556]; RLPD Delta +0.075 [+0.027, +0.124]; JSRL h = 0 share 0.5
- F3_d32: A1_her 0.031 [0.005, 0.056]; B1_rlpd_goal_entering 0.043 [0.018, 0.068]; B2_rlpd_full_route 0.215 [0.173, 0.256]; B3_jsrl 0.108 [0.070, 0.146]; RLPD Delta +0.172 [+0.139, +0.205]; JSRL h = 0 share 0.21666666666666667

## E4 demonstration share

- F2_d32_share0.1: Delta +0.127 [+0.085, +0.168]
- F2_d32_share0.5: Delta +0.196 [+0.148, +0.244]
- F2_d32_share0.3_registered: Delta +0.128 [+0.088, +0.168]
- F3_d16_share0.1: Delta +0.076 [+0.031, +0.120]
- F3_d16_share0.5: Delta +0.060 [+0.023, +0.097]
- F3_d16_share0.3_registered: Delta +0.079 [+0.040, +0.119]

## E5 transfer

- F3: transfer A3_goal_adjacent 0.003 [0.002, 0.003]; A4_full_route 0.005 [0.004, 0.006]; Delta transfer +0.002 [+0.001, +0.003]; Delta in-instance +0.133 [+0.099, +0.167]
- F2: transfer A3_goal_adjacent 0.006 [0.005, 0.007]; A4_full_route 0.006 [0.005, 0.007]; Delta transfer +0.000 [-0.001, +0.001]; Delta in-instance +0.121 [+0.085, +0.157]

## E6 DIMACS structure (one seed per ball; planned 2026-12-09, before amendment 13 ran)

- NY16: Spearman(Delta, deg4) -0.27 [-0.43, -0.10]; (Delta, right angle) -0.26 [-0.42, -0.09]
- NY32: Spearman(Delta, deg4) -0.24 [-0.41, -0.06]; (Delta, right angle) -0.15 [-0.32, +0.04]
- BAY16: Spearman(Delta, deg4) -0.15 [-0.33, +0.03]; (Delta, right angle) -0.19 [-0.36, -0.01]
- BAY32: Spearman(Delta, deg4) -0.07 [-0.26, +0.11]; (Delta, right angle) -0.07 [-0.26, +0.13]

## E7 cost: see analysis.json (e7) and reports/figures/a14_e7_cost.png


# Amendment 5: structural features and the A4 - A3 gap (exploratory)

Analysed 2026-11-27T00:44:05Z at commit f5231f3fad6060c7bf03028b2d26fa85c842ecb5. 820 instances; floor cells excluded from the main analysis: F2@48, F3@48, F3T@48. Exploratory: no confirmatory claim, no multiplicity correction.

## (a) Spearman correlation with the gap (main analysis)

| feature | pooled [95% CI] | mean within cell [95% CI] | cells with variation |
|---|---|---|---|
| articulation_share | 0.318 [0.255, 0.380] | 0.048 [-0.088, 0.177] | 5 |
| dead_end_share | 0.310 [0.247, 0.372] | 0.010 [-0.124, 0.142] | 5 |
| betweenness_gini | 0.298 [0.232, 0.363] | -0.039 [-0.124, 0.048] | 11 |
| goal_reachability | -0.340 [-0.404, -0.276] | -0.076 [-0.155, 0.007] | 12 |
| goal_degree | -0.192 [-0.260, -0.125] | -0.020 [-0.103, 0.066] | 11 |
| route_cut_vertices | 0.311 [0.243, 0.376] | 0.144 [0.007, 0.279] | 5 |
| n_nodes | -0.168 [-0.236, -0.101] | -0.191 [-0.325, -0.046] | 5 |
| mean_degree | -0.181 [-0.243, -0.119] | 0.017 [-0.065, 0.100] | 11 |
| D | 0.187 [0.121, 0.252] | n/a n/a | 0 |

## (b) Regression with cell fixed effects (per SD; within-cell R^2 0.031)

| column | coefficient [95% CI] |
|---|---|
| articulation_share | 0.007 [-0.074, 0.086] |
| dead_end_share | -0.012 [-0.080, 0.062] |
| betweenness_gini | 0.002 [-0.050, 0.050] |
| goal_reachability | -0.012 [-0.049, 0.024] |
| goal_degree | -0.010 [-0.024, 0.004] |
| route_cut_vertices | 0.008 [-0.021, 0.038] |
| n_nodes | -0.095 [-0.180, -0.039] |
| mean_degree | 0.028 [-0.042, 0.101] |

## (c) Leave one family out

| held out | instances | Spearman, instances | Spearman, cell means | MAE, cell means |
|---|---|---|---|---|
| F1 | 420 | 0.219 | 0.679 | 0.095 |
| F2 | 120 | 0.190 | n/a | 0.073 |
| F3 | 140 | 0.017 | 0.500 | 0.210 |

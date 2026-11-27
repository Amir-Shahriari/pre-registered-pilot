# Amendment 6: route-level features and the A4 - A3 gap (exploratory)

Analysed 2026-11-27T01:13:13Z at commit 10bc3e9259eb0d4aee05880e8b569c740d410500. 820 instances; floor cells excluded from the main analysis: F2@48, F3@48, F3T@48. Exploratory: no confirmatory claim, no multiplicity correction.

**Registered reading: path multiplicity does not explain the gap.**

## (a) Spearman correlation with the gap (main analysis)

| feature | predicted sign | pooled [95% CI] | mean within cell [95% CI] | cells with variation |
|---|---|---|---|---|
| log10_shortest_paths | - | -0.058 [-0.125, 0.011] | -0.104 [-0.188, -0.011] | 11 |
| near_optimal_corridor | - | 0.063 [-0.007, 0.134] | -0.006 [-0.084, 0.073] | 12 |
| edge_disjoint_paths | - | -0.349 [-0.410, -0.286] | -0.041 [-0.125, 0.039] | 11 |
| heldout_route_sharing | + | 0.291 [0.225, 0.356] | 0.053 [-0.027, 0.130] | 12 |
| n_nodes |  | -0.168 [-0.236, -0.101] | -0.191 [-0.326, -0.046] | 5 |
| mean_degree |  | -0.181 [-0.244, -0.120] | 0.017 [-0.066, 0.102] | 11 |
| D |  | 0.187 [0.120, 0.253] | n/a n/a | 0 |

## (b) Regression with cell fixed effects (per SD; within-cell R^2 0.031)

| column | coefficient [95% CI] |
|---|---|
| log10_shortest_paths | -0.028 [-0.069, 0.014] |
| near_optimal_corridor | 0.010 [-0.005, 0.024] |
| edge_disjoint_paths | -0.008 [-0.025, 0.009] |
| heldout_route_sharing | 0.011 [-0.002, 0.024] |
| n_nodes | -0.104 [-0.183, -0.050] |
| mean_degree | 0.003 [-0.063, 0.073] |

## (c) Leave one family out

| held out | instances | Spearman, instances | Spearman, cell means | MAE, cell means | amendment 5 MAE |
|---|---|---|---|---|---|
| F1 | 420 | 0.215 | 0.536 | 0.090 | 0.095 |
| F2 | 120 | 0.274 | n/a | 0.047 | 0.073 |
| F3 | 140 | 0.102 | -0.500 | 0.075 | 0.210 |

## (d) Overlap with amendment 5's features (pooled Spearman, main rows)

| route feature | articulation_share | dead_end_share | betweenness_gini | goal_reachability | goal_degree | route_cut_vertices |
|---|---|---|---|---|---|---|
| log10_shortest_paths | -0.647 | -0.641 | -0.414 | 0.261 | 0.082 | -0.563 |
| near_optimal_corridor | -0.369 | -0.359 | -0.149 | 0.084 | 0.018 | -0.300 |
| edge_disjoint_paths | -0.756 | -0.739 | -0.680 | 0.844 | 0.507 | -0.812 |
| heldout_route_sharing | 0.557 | 0.538 | 0.569 | -0.638 | -0.352 | 0.536 |

## Reading (section 4 of the amendment)

Within-cell signal in the predicted direction: log10_shortest_paths no, near_optimal_corridor no, edge_disjoint_paths no, heldout_route_sharing no.
Transfer (LOFO cell-mean MAE below amendment 5's): F1 yes, F2 yes, F3 yes.
**Reading: path multiplicity does not explain the gap.**

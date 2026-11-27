# Amendment 6 report: route-level features (path multiplicity) and the A4 − A3 gap

**Pre-registration:** amendment 6 (`prereg/amendments/2026-11-27_route_features.md`).
- Design and code committed at `9109fc8`.
- Registered at `10bc3e9`, before any route feature was related to any outcome.

**No training runs.** Every outcome is a unit that was already analysed. All units were read
through their registered SHA-256 manifests, byte for byte, as clean experiment units.

**Features:** `results/route_features/features.json`, 820 instances, computed at `9109fc8` from a
clean tree in 7 s.

**Analysis:** `python -m dsp.route_analysis` ran once at `10bc3e9`. Its output was committed
unchanged at `6e81cde`:
- `results/route_features/analysis_summary.md`;
- `results/route_features/analysis.json`.

**Exploratory throughout:** no confirmatory claim and no multiplicity correction.

## Bottom line

**Registered reading: path multiplicity does not explain the gap.**

- **Within cells, no feature passes the registered rule.** The rule needs, in the predicted
  direction, both a fixed-effects coefficient and a within-cell mean correlation whose CIs exclude
  0.
- **The closest is the number of hop-shortest routes.**
  - Within cells, more shortest routes go with a smaller gap: mean ρ = −0.104 [−0.188, −0.011].
  - With cell fixed effects its coefficient is −0.028 [−0.069, 0.014] per SD, which does not
    exclude 0.
  - With the floor cells included, the within-cell correlation also loses significance:
    −0.043 [−0.124, 0.039].
- **Cell-level predictions improve across families.** Leave-one-family-out errors on cell means
  are below amendment 5's for every held-out family, most for road graphs: 0.075 against 0.210.
  But the ranking of road-graph cells is wrong (ρ = −0.5 over 3 cells).
- **Within-cell R² is unchanged** at 0.031 (amendment 5: 0.031). As in amendment 5, node count is
  the only term whose coefficient excludes 0.

So route multiplicity, as measured here, describes the families. It does not explain why one graph
in a cell benefits from full routes more than another.

## 1. The four features (base graph, training query s → t)

| Feature | Definition | Predicted sign |
|---|---|---|
| `log10_shortest_paths` | log10 of the exact number of hop-shortest s–t routes | − |
| `near_optimal_corridor` | nodes on some route within 10% of the optimal step cost, per node of one shortest route | − |
| `edge_disjoint_paths` | maximum number of edge-disjoint s–t routes | − |
| `heldout_route_sharing` | share of held-out start candidates whose cheapest route to t uses a non-final transition of the training route (a transition A4 replays and A3 does not) | + |

**The near-shortest feature is a corridor width, not a count.** Counting simple routes under a
cost bound is #P-hard, and on lattices at d = 48 there are 10^11.7 to 10^13.5 hop-shortest routes
alone.

**Medians by cell:**

| Cell | log10 shortest routes | Corridor | Edge-disjoint routes | Route sharing |
|---|---|---|---|---|
| F1 625 nodes, d = 16 / 32 / 48 | 2.7 / 6.6 / 13.5 | 3.2 / 5.6 / 6.9 | 2 / 2 / 2 | 0.55 / 0.83 / 1.00 |
| F1-S, d = 16 / 32 / 48 | 3.1 / 7.0 / 11.3 | 2.7 / 5.7 / 8.8 | 2 / 2 / 2 | 0.70 / 0.86 / 0.79 |
| F2, d = 16 / 32 / 48 | 2.1 / 4.2 / 6.3 | 3.2 / 5.2 / 7.8 | 2 / 1 / 2 | 1.00 / 1.00 / 1.00 |
| F3, d = 16 / 32 / 48 | 0.6 / 0.8 / 1.2 | 1.9 / 3.5 / 5.8 | 1 / 1 / 1 | 1.00 / 1.00 / 1.00 |

The supervisor's description holds at the family level:
- Lattices have many equally short routes. Roads have very few: about 4 at d = 16, against 470 to
  1,300 on lattices.
- Random geometric graphs sit between them.
- On random geometric and road graphs, almost every held-out start's cheapest route joins the
  training route before its last step.

The corridor of near-optimal routes differs much less between families.

## 2. Results (main analysis: 680 instances in 12 cells, floor cells excluded)

**(a) Spearman correlation with the gap:**

| Feature | Pooled [95% CI] | Mean within cell [95% CI] |
|---|---|---|
| log10 shortest routes | −0.058 [−0.125, 0.011] | **−0.104 [−0.188, −0.011]** |
| near-optimal corridor | 0.063 [−0.007, 0.134] | −0.006 [−0.084, 0.073] |
| edge-disjoint routes | −0.349 [−0.410, −0.286] | −0.041 [−0.125, 0.039] |
| held-out route sharing | 0.291 [0.225, 0.356] | 0.053 [−0.027, 0.130] |

- Edge-disjoint routes and route sharing correlate with the gap only between families, like
  amendment 5's features.
- The shortest-route count is the reverse. Pooled it is flat, because it rises steeply with
  diameter on lattices. Within cells it has a weak negative relation in the predicted direction:
  10 of 11 cells are negative.

**(b) Least squares with cell fixed effects** (per SD; within-cell R² = 0.031):

| Column | Coefficient [95% CI] |
|---|---|
| log10 shortest routes | −0.028 [−0.069, 0.014] |
| near-optimal corridor | 0.010 [−0.005, 0.024] |
| edge-disjoint routes | −0.008 [−0.025, 0.009] |
| held-out route sharing | 0.011 [−0.002, 0.024] |
| node count | −0.104 [−0.183, −0.050] |
| mean degree | 0.003 [−0.063, 0.073] |

**(c) Leave one family out:**

| Held out | Spearman, instances | Spearman, cell means | MAE, cell means | Amendment 5 MAE |
|---|---|---|---|---|
| F1 | 0.215 | 0.536 | 0.090 | 0.095 |
| F2 | 0.274 | n/a (2 cells) | 0.047 | 0.073 |
| F3 | 0.102 | −0.500 | 0.075 | 0.210 |

- **Held-out F3:** the predicted cell gaps are 0.021, 0.102 and 0.017; the observed are 0.079,
  0.104 and 0.181. The magnitudes are closer than amendment 5's, whose predictions were negative,
  but the order is wrong.

**(d) Overlap with amendment 5's features** (pooled Spearman):
- Edge-disjoint routes track goal reachability (0.84) and route cut vertices (−0.81).
- The shortest-route count tracks articulation share (−0.65) and dead-end share (−0.64).
- The route features largely re-measure what amendment 5 measured.

**With floor cells** (820 instances; in the JSON):
- No route feature's within-cell mean or fixed-effects CI excludes 0.
- Within-cell R² is 0.015.

## 3. What this means

1. **Path multiplicity, at the level of single graphs, does not explain the gap here.** The one
   hint, fewer shortest routes going with a larger gap within cells, is weak. It does not survive
   the fixed-effects model or the inclusion of floor cells.
2. **The between-family story stays plausible but untested by these data.** Families differ
   sharply in route multiplicity, and they differ in the gap. With only three families, that
   cannot separate route multiplicity from any other family-level difference.
3. **A sharper test needs variation within a family.**
   - **Shortcuts:** one option is lattices whose shortcut density is varied on purpose, so that
     the number of shortest routes changes at a fixed size and diameter.
   - **Depth:** another is the registered depth axis (priority 2), which tests a mechanism on the
     agent's side rather than the graph's.
   - Neither is proposed here. Both would need new training runs and a new amendment.
4. **Measurement limits:**
   - The features use the base graph, not the perturbed states the agent trained on.
   - The training route is the base-graph cheapest route, not the actual set of demonstrations.
   - Route sharing is at its ceiling on most F2 and F3 graphs.

## 4. Not done

- No new training.
- No analysis beyond the registered one, which ran once.
- Stage B priority 2 (depth) stays deferred.

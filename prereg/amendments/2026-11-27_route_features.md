# Amendment 6 (2026-11-27): route-level features and the A4 − A3 gap (exploratory, no training)

- **Status: registered.** The design and code were committed at `9109fc8`. `prereg/SHA256SUMS`
  covers this text, the code and the features file in the registration commit, before any route
  feature is related to any outcome.
- **No new training runs.** Every outcome comes from units already analysed, read through their
  registered SHA-256 manifests.
- **Exploratory throughout.** There is no confirmatory claim and no multiplicity correction. The
  reading in section 4 is fixed here so that it cannot move after the results are seen.
- **The depth axis (stage B priority 2) stays deferred.**

## Who decided, and on what information

The investigator asked for this amendment on 2026-11-27, relaying the supervisor:

> Propose amendment 6 (exploratory, no new training): compute route-level features on all
> existing instances before looking at their relation to the gap: number of shortest paths
> start->goal (log), number of near-shortest paths within 10% of optimal, edge-disjoint path
> count, and the share of held-out starts whose shortest path to the goal shares the training
> route. Register the same within-cell and leave-one-family-out analyses as amendment 5, run
> once, and report.

**Information available:** every outcome of stage A, stage B priority 1 and amendment 5.
- **The hypothesis came after those outcomes.** It was formed after amendment 5 showed that its
  six node-level and graph-level features do not explain the gap within cells.
- **The hypothesis (path multiplicity):** where many near-equal routes join start and goal (as on
  lattices), knowing where the goal is suffices, because any sensible route works. Where there are
  few, the agent must learn the specific route, so full routes matter more.
- **What has not been computed** before registration: any relation between these four features
  and any outcome.
- **What was looked at:** feature values, with no outcomes. They were computed on 37 instances (3
  per family and diameter) to check runtime and that the definitions are well defined.

## 1. Features

All four are computed on each instance's **base graph**:
- every node and edge active, base weights, no perturbation;
- `s` and `t` are the training query's start and goal, a diametral pair at hop distance D;
- step costs are the environment's (`dsp.reward.step_cost`), so they are directed.

| Feature | Definition | Predicted sign of the correlation with the gap |
|---|---|---|
| `log10_shortest_paths` | log10 of the exact number of hop-shortest s–t paths | negative (more routes, smaller gap) |
| `near_optimal_corridor` | number of nodes v with c(s, v) + c(v, t) ≤ 1.10 · c(s, t), divided by D + 1; c is the cheapest step cost | negative |
| `edge_disjoint_paths` | maximum number of edge-disjoint s–t paths (local edge connectivity) | negative |
| `heldout_route_sharing` | share of held-out start candidates whose cheapest route to t uses at least one non-final transition of the training route (the cheapest s–t route) | positive |

**Why the near-shortest feature is a corridor, not a count.**
- The instruction asks for "number of near-shortest paths within 10% of optimal". Counting simple
  paths under a cost bound is #P-hard.
- On lattices at d = 48 the count is far beyond any enumeration: in the instances checked, the
  hop-shortest paths alone number 10^11.7 to 10^13.5.
- **The registered operationalisation** is the width of the band of nodes that lie on some route
  within 10% of the optimal cost, per node of one shortest route. A wider corridor means more
  near-optimal alternatives. This is computed exactly with two Dijkstra runs.

**Why "non-final transition".**
- A3 replays only the goal-entering transition of each solver route. A4 also replays the non-final
  ones. So a held-out start can use A4's extra demonstrations directly only through a non-final
  transition.
- On road graphs the goal often has degree 1, so every route shares the final edge. Counting it
  would make the feature trivially 1.

**Held-out candidates** use the evaluation's band rule on the base graph: hop distance to t in
[ceil(0.5 · ecc(t)), ecc(t)], excluding s and t. The evaluated starts were drawn from these
candidates on a perturbed evaluation state. Using the candidate set keeps the features independent
of every unit file.

**Training route.**
- **The approximation:** the training route is approximated by the cheapest s–t route on the base
  graph.
- **The real demonstrations** are A* and Yen routes on perturbed states, plus one A* route per
  iteration. They concentrate around this route but are not identical to it.

**Known overlaps:**
- `edge_disjoint_paths` is bounded by min(deg s, deg t). On road graphs the goal's degree is
  usually 1, so this feature is mostly 1 there and largely duplicates amendment 5's `goal_degree`.
- `log10_shortest_paths` grows with D on lattices; D and the cell effects absorb that.

**Covariates** as in amendment 5: `n_nodes`, `mean_degree`, `D`.

**File:** `results/route_features/features.json`, all 820 instances (F1 stage A, F1-S, F2, F3,
F3 thesis-rate), written by `scripts/route_features.py` from a clean tree with the SHA-256 of every
instance file it read.

## 2. Outcomes

These are the same as amendment 5's feature analysis:
- **The outcome:** the per-seed gap A4 − A3 on the primary metric, in every cell of F1 (D = 6, 16,
  32 and 48), F1-S, F2, F3 and F3 thesis-rate. Each instance is one seed of one cell.
- **How units are read:** through their registered manifests. F1-S units are now read through
  `results/followup_f1_sized/units.sha256` (committed at `823ae19`), byte for byte, as clean
  experiment units, like every other reused unit.
- **Floor cells:** cells where both arms' mean reach is below 0.10 are excluded from the main
  analysis: F2@48, F3@48 and F3T@48. A sensitivity analysis includes them.

## 3. Analyses (the same three as amendment 5, on the four route features)

- **(a) Spearman correlation with the gap,** pooled and within each cell.
  - It reports the mean of the within-cell correlations.
  - CIs come from 10,000 bootstrap resamples of instances within cells, seed 20261128.
- **(b) Least squares with cell fixed effects.**
  - Inputs: the four standardised route features, plus `n_nodes` and `mean_degree`.
  - Bootstrap CIs, same resampling and seed; within-cell R².
  - Features constant within every cell are dropped.
- **(c) Leave one family out.**
  - The families are F1 (F1 + F1-S), F2 and F3 (F3 + F3T).
  - Fit the gap on the four route features plus the three covariates (intercept, no cell effects)
    on two families, then predict the third.
  - Reported: Spearman over instances, Spearman over cell means (where there are more than 2
    cells), and the MAE of cell means.
- **(d) Descriptive overlap** (no reading): pooled Spearman between each route feature and each of
  amendment 5's six features, on the main analysis rows.

All four are run on the main rows and again with the floor cells included.

## 4. Reading (fixed now)

**Within-cell signal.** A route feature carries within-cell signal if, in the main analysis, all
three hold:
- its fixed-effects coefficient's 95% CI excludes 0;
- its within-cell mean Spearman's 95% CI excludes 0;
- both have the predicted sign (section 1).

**Transfer across families.** The route features transfer if the leave-one-family-out MAE on cell
means is below amendment 5's for every held-out family. The baselines are read unrounded from
`results/followup_features/analysis.json` (main analysis):
- F1: 0.095;
- F2: 0.073;
- F3: 0.210.

| Result | Reading |
|---|---|
| at least one feature with within-cell signal, and transfer | **path multiplicity predicts the gap** |
| at least one feature with within-cell signal, no transfer | **within-family signal only** |
| no feature with within-cell signal | **path multiplicity does not explain the gap** |

The reading is computed by the code from the analysis output. The report states it unchanged.

## 5. Runtime

- Features: under a second per instance (largest graph 3,075 nodes); about a minute for all 820
  on one core.
- Analysis: a few minutes, dominated by the bootstrap.

## 6. Run order

1. Implement `dsp/routes.py` (features), `dsp/route_analysis.py` (analysis) and
   `scripts/route_features.py`, with tests. Commit.
2. Compute `results/route_features/features.json` from the clean tree. Commit.
3. Register: add this text, the code, the features file, the F1-S unit manifest and amendment 5's
   feature analysis output (`results/followup_features/analysis.json`, for the baselines) to
   `prereg/SHA256SUMS`. Extend `prereg/accepted_prior.yaml`'s c82d53b entry by exactly the files
   whose hash then differs. Commit and push.
4. Run `python -m dsp.route_analysis` once from the clean tree. Commit its output unchanged.
5. Report, then stop.

## 7. Implementation (before registration)

**Code at `9109fc8`:**
- `dsp/routes.py`: the four features;
- `dsp/route_analysis.py`: analyses (a)–(d) and the reading;
- `scripts/route_features.py`: writes the features file.

**Tests:**
- `tests/test_amendment6.py`: 13 tests, all passing. Among them:
  - known values on hand-built graphs;
  - the training route equals the environment's own solver route on a dev lattice;
  - the parametrised analyses reproduce amendment 5's functions exactly.
- **Full suite:** 330 passed. The GPU timing test that has failed since M1 was deselected.

**Features:** `results/route_features/features.json`, 820 instances.
- **Provenance:** written from the clean tree at `9109fc8` in 7 s. It records the stack and the
  hash of every instance file it read.
- **Values looked at:** only per-cell medians, with no outcomes.
- **A ceiling:** `heldout_route_sharing` is at its ceiling of 1 in the median F2 and F3 cell, so
  it can carry little within-cell signal there.

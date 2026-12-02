# Amendment 9 (2026-12-02): WL structural redundancy and curvature (descriptive, no training)

- **Status: registered.** The design and code were committed at `b0f0487`, and the features file
  at `b3b0f8b` (only the row count and the absence of NaN were checked). `prereg/SHA256SUMS`
  covers this text, the code and the features file in the registration commit, before any
  feature value is looked at or related to any outcome.
- **No new training runs.** Every outcome comes from units already analysed, read through their
  registered SHA-256 manifests.
- **One pre-registered prediction** (section 3), about feature values only. Everything relating
  features to outcomes is **exploratory** (section 4), with no multiplicity correction.
- Amendment 7 stays on hold. The goal-marker node-feature variant (a parked idea) is not part of
  this amendment.

## Who decided, and on what information

The investigator asked for this amendment on 2026-12-02 (pasted instruction):

> Amendment 9 (descriptive analysis, no training): pre-register, then for every graph instance
> already used (F1, F1-S, F2, F3 at each diameter) compute: WL structural redundancy
> rho_L = 1 - (#colour classes after L rounds)/|V| for L = 2, 4, 8, with the goal marked in the
> input features; Balanced Forman curvature summary statistics (mean, min, 10th percentile);
> |V|, diameter, degree statistics. Pre-registered prediction: rho_L ranks lattices > random
> geometric > roads. Exploratory: correlate rho_L and curvature with the per-graph full-route
> advantage already measured. Report effect sizes and confidence intervals. CPU only.

**Information available:** every outcome of stage A, stage B priority 1 and amendments 5, 6 and 8.
- The prediction comes from the proposal's Paper 2 hypothesis H1: where many nodes are
  structurally equivalent, a goal-only signal suffices. That hypothesis was formed **after** the
  outcomes showed that the gap is near zero on lattices and larger on random geometric and road
  graphs.
- **What has not been computed** before this text: any value of rho_L or of the curvature on any
  instance, and so any relation between them and any outcome.

## 1. Features (base graph only)

Each instance's **base graph**: every node and edge active, base weights, no perturbation, taken as
an undirected simple graph (`dsp.routes.undirected`, as in amendment 6). `t` is the training query's
goal.

| Feature | Definition |
|---|---|
| `wl_rho_L`, L = 2, 4, 8 | 1 − (number of colour classes after L rounds of 1-WL colour refinement) / \|V\|. The initial colour marks the goal only (1 at t, 0 elsewhere). Each round, a node's new colour is its old colour with the multiset of its neighbours' colours |
| `bfc_mean`, `bfc_min`, `bfc_p10` | mean, minimum and 10th percentile over edges of the Balanced Forman curvature (Topping et al., ICLR 2022, Definition 1) |
| `n_nodes`, `n_edges`, `diameter` (realised), `deg_mean`, `deg_std`, `deg_min`, `deg_max` | descriptive |

**What rho_L measures, and what it does not.**
- It measures redundancy **in the topology with the goal marked**: how many nodes an L-layer
  message-passing encoder could not tell apart if its only input were the goal marker.
- **The trained agent is not that encoder.** Its node inputs are normalised coordinates, the
  active flag and the node penalty (`src/qwarm/env/pyg_adapter.py`). Coordinates make every node
  distinguishable in principle, and the goal enters only the Q head, not the node features
  (amendment 8). So rho_L is a structural property of the graph family, not a measurement of what
  the trained encoder fails to distinguish.
- **"Goal marked in the input features"** is read as the initial WL colour. That is the
  instruction's own wording, and it differs from the agent's actual inputs (see above).

**Curvature implementation.**
- It follows the paper's Definition 1, with w ≠ i made explicit in the 4-cycle condition. It is
  not the SDRF reference code, whose square count differs.
- Edges with an endpoint of degree 1 get 0, as in the definition.
- **Tests** (known values): an interior grid edge 0; K_n n/(n−1); C4 1; C7 0; internal
  degree-3 tree edge −2/3.

**Sets.** As in amendment 6: F1 (stage A, D = 6, 16, 32, 48), F1-S, F2, F3, and the F3 thesis-rate
arm (F3T). F3T shares F3's places; its rows are needed only to join outcomes in section 4.

**File:** `results/wl_features/features.json`. It is written by `scripts/wl_features.py` from a
clean tree, with the SHA-256 of every instance file it read.

## 2. Outcomes (section 4 only)

These are the same as amendments 5 and 6:
- the per-seed gap A4 − A3 on the primary metric in every cell, each instance one seed of one cell,
  read through the registered unit manifests;
- floor cells (both arms below 0.10: F2@48, F3@48, F3T@48) excluded from the main rows, with a
  sensitivity run that includes them.

## 3. Pre-registered prediction (features only)

**Prediction:** family means of rho_L satisfy **F1 > F2 > F3** (lattices > random geometric graphs >
road networks), at every target diameter D ∈ {16, 32, 48} and every L ∈ {2, 4, 8}: 9 combinations.

**Statistics, for each combination and each pair (F1 − F2, F2 − F3):**
- the difference of family means;
- a bootstrap 95% CI, with 10,000 resamples of instances within family and D, seed 20261202;
- Cliff's delta.

**Holding rule:** the ranking **holds** in a combination when both CIs lie above 0.

| Result | Reading |
|---|---|
| holds in all 9 combinations | **ranking confirmed** |
| holds in 1–8 | **ranking partly confirmed** (the report names where it fails) |
| holds in none | **ranking not confirmed** |

- **Secondary** (reported, no reading): F1-S − F2, the size-matched lattices against random
  geometric graphs, with the same statistics.
- **No multiplicity correction.** The 9 combinations are not independent (the same instances
  serve every L), and the reading requires all of them.

## 4. Exploratory: features against the gap

These analyses are run on the main rows and again with the floor cells included. Features: the six
in section 1, `wl_rho_2/4/8` and `bfc_mean/min/p10`. Covariates: `n_nodes`, `deg_mean` and `D`.

- **(a) Spearman correlation with the gap,** pooled and within each cell, with the mean of the
  within-cell correlations. CIs come from 10,000 bootstrap resamples of instances within cells,
  seed 20261202. The code is amendment 6's (`dsp.route_analysis.correlations`).
- **(b) Least squares with cell fixed effects** on the six standardised features plus `n_nodes`
  and `deg_mean`. Bootstrap CIs; within-cell R². Features constant within every cell are dropped.
- **(c) Leave one family out** (F1 + F1-S, F2, F3 + F3T): fit on two families, predict the third.
  Reported: Spearman and MAE of cell means.
- **(e) Across cells:** the Spearman correlation between the cell means of each feature and the
  cell means of the gap. CIs come from resampling instances within cells. This is the comparison
  the proposal's theory speaks to: does a family's redundancy track its gap?
- **Expected direction, stated for the record only:** negative for rho_L (more redundancy, smaller
  gap) and negative for curvature (more negative curvature, i.e. bottlenecks, larger gap).
- **No reading label.** The report gives effect sizes and CIs only.

## 5. Runtime

- Features: under a second per instance (largest graph about 3,000 nodes), on CPU.
- Analysis: a few minutes, dominated by the bootstrap.

## 6. Run order

1. Implement `dsp/wl.py` (features), `dsp/wl_analysis.py` (analysis) and `scripts/wl_features.py`,
   with tests. Commit.
2. Compute `results/wl_features/features.json` from the clean tree, without looking at any value
   before registration other than a completeness check (row count, no NaN). Commit.
3. Register: add this text, the code and the features file to `prereg/SHA256SUMS`. Extend
   `prereg/accepted_prior.yaml`'s c82d53b entry by exactly the files whose hash then differs.
   Commit.
4. Run `python -m dsp.wl_analysis` once from the clean tree. Commit its output unchanged.
5. Report, then stop.

## 7. Implementation (before registration)

**Code:**
- `dsp/wl.py`: the features;
- `dsp/wl_analysis.py`: the prediction test and analyses (a), (b), (c) and (e); (a)–(c) reuse
  `dsp.route_analysis` unchanged;
- `scripts/wl_features.py`: writes the features file.

**Tests:**
- `tests/test_amendment9.py`: 12 tests, all passing. They cover the known curvature values, WL on
  paths and cycles, monotone refinement, Cliff's delta, the reading labels and one real stage A
  instance.
- **Full suite:** 361 passed. The known GPU timing test was deselected.

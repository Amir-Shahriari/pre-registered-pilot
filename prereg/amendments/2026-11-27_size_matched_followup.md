# Amendment 5 (2026-11-27): size-matched follow-up, a floor guard for every H1 reading, structural features

- **Status: registered.** The investigator approved on 2026-11-27, and the design was committed
  at `83b16c7` before any code for it was written. `prereg/SHA256SUMS` covers this text, the code,
  both configs, the F1-S instances and the features in the registration commit, before any F1-S
  or F3-L unit ran.
- **Implementation:** see section 8.
- **Replaces priority 2 as the next step.** The depth axis (amendment 2) is deferred, not
  withdrawn. It stays registered and runs only if the investigator approves it later. It makes no
  H1 equivalence reading, so the floor guard (section 2.3) does not change it.

## Who decided, and on what information

The investigator approved on 2026-11-27, relaying the supervisor. The draft of 2026-11-26 was
approved with one addition:

> Amendment 5 approved, with one addition: register the two primary readings explicitly:
> (a) structure: size-matched F1 vs F2 at the same node count and diameter (A4 - A3 gap);
> (b) size: F1 at 625 vs 1,225 nodes at d = 48 (with the floor guard).
> Comparisons with stage A's d = 16 lattice are descriptive only (shortcut counts differ).
> Keep the two extra features. Then register, write and test the code, smoke-run, and start;
> blind until done, analyses once, then stop.

**Information available:** every priority 1 outcome (F2, F3 and the thesis-rate arm). This design
was chosen after those outcomes were read, and it responds to them.
- The confirmatory tests and the two primary readings use new units: F1-S and F3-L.
- They compare those units with existing, already analysed units (F2 and stage A), whose files are
  fixed by registered SHA-256 manifests.
- The structural-feature analysis reuses existing outcomes and is exploratory throughout.

## 1. Why

**Where A3 fell behind A4 in priority 1.** The A3 − A4 95% CI excludes 0 in all six F2/F3
cells. Above the floor, A3 is behind on F2 at d = 32 and on F3 at d = 16 and 32. The d = 48 cells
of both families are at the floor:

| Cell | A3 | A4 |
|---|---|---|
| F2, d = 48 | 0.013 | 0.098 |
| F3, d = 48 | 0.001 | 0.051 |

**What the design cannot separate.** "Graph structure" is mixed up with three other things:
- **Node count:** F1 has 625 nodes at every D. F2 and F3 grow with D, from about 110 to 1,220.
- **Training budget:** F3 at d = 16 is still learning at iteration 100.
- **Goal reachability:** the share of states in which F3's training query can be solved has a
  median of 0.71 at d = 16 and 0.53 at d = 48, at half rates.

**Two comparisons separate them cleanly:**
- **Structure:** a lattice against F2 at the same node count and diameter.
- **Size:** near-pure lattices of 625 and 1,225 nodes at d = 48.

Stage A's lattices at d = 16 and 32 have more shortcuts (48 and about 8 chords) than the
follow-up's (3–9), so comparisons with them mix size with shortcut structure. They are
descriptive only.

## 2. Design

**The gap.** In this amendment the gap is A4 − A3 per seed: held-out reach on the primary metric,
where a positive gap means full routes reach more. H1 keeps the registered sign, A3 − A4.

### 2.1 F1-S: lattices at F2's node counts

**Graphs**
- Square lattices with sides 12, 23 and 35, giving 144, 529 and 1,225 nodes at D = 16, 32 and 48.
  - F2's median node counts are 147.5, 528 and 1,217.5.
  - F3's are 106.5, 465 and 1,086.
- Same mechanism as F1: the thesis DynamicGraph with nested shortcut chords, the chord count
  chosen by search on the exact hop diameter. Thesis perturbation rates (0.15 / 0.05). The same
  budget, reward, evaluation and agent as stage A.
- `configs/followup_f1_sized.yaml`. New master seed `20261126`, distinct from stage A's
  (`20261122`) and from the dev seeds. `max_attempts: 100` grid seeds per instance.
- **Recording:** each F1-S instance records its lattice side, so its file alone defines its graph.

**Feasibility probe** (topology only, dev grid seeds, not test conditions):

| Lattice | D | Exact hits | Chords in the hits |
|---|---|---|---|
| 12 × 12 | 16 | 10 of 24 | 3–7 |
| 23 × 23 | 32 | 3 of 3 | 3–5 |
| 35 × 35 | 48 | 4 of 24 | 3–9 |

At a 17% hit rate, 100 attempts all miss with probability about 10⁻⁸ per instance.

**Arms and seeds:** A0, A3, A4, A5; seeds 0–59; 100 iterations. A2 is dropped, so H4 is not tested
here; it replicated in 22 of 24 priority 1 contrasts.

**Confirmatory tests on F1-S**, as registered for stage A:
- H1: TOST within ±0.10, Holm over the three D, with the floor guard;
- H2: Holm over the testable D;
- H3: Holm over the three D.

**Primary reading (a), structure: F1-S against F2 at the same node count and diameter.**
- At each D, the Welch t test and 95% CI of mean gap(F2) − mean gap(F1-S). The comparison is
  unpaired, because it crosses different instances.
- **Floor guard:** a D where either cell has both arm means below 0.10 is **uninformative
  (floor)**. F2 at d = 48 is such a cell.
- Holm adjustment runs over the D that are not at the floor.

| Condition | Reading |
|---|---|
| Holm-adjusted p < 0.05 | **structure:** the gap differs between lattice and random geometric graph at matched size and diameter (direction reported) |
| otherwise | **no structure difference detected** (the CI is reported; this is not an equivalence claim) |

**Primary reading (b), size: lattices of 625 against 1,225 nodes at d = 48.**
- The Welch t test and 95% CI of mean gap(F1-S, d = 48) − mean gap(stage A F1, d = 48).
- Both are near-pure lattices: stage A's d = 48 lattice is the bare 25 × 25 lattice, with 0 chords.
- **Floor guard:** if either cell has both arm means below 0.10, the reading is **uninformative
  (floor)**.

| Condition | Reading |
|---|---|
| p < 0.05 | **size:** the gap differs between 625 and 1,225 nodes (direction reported) |
| otherwise | **no size difference detected** (the CI is reported) |

**Registered secondary:** reach levels.
- At d = 48: the mean reach of A3 and of A4, F1-S against stage A, by Welch 95% CI. Does lattice
  reach collapse with size?
- At each D: A4's mean reach, F1-S against F2.
- These carry the result where a reading is uninformative because of the floor.

**Descriptive only**, as 95% Welch CIs with no reading:
- gap(F1-S) − gap(stage A F1) at d = 16 and 32, where shortcut counts differ;
- gap(F3) − gap(F1-S) at each D, where node counts are less well matched;
- the arm means, learning curves, area under the learning curve and oscillation of stage A's
  secondary set, excluding A1 and A2.

### 2.2 F3-L: road graphs at d = 16 with 200 iterations

**Setup**
- `configs/followup_f3_long.yaml`: the 60 F3 d = 16 instances (`results/stage_b_f3/instances.json`,
  read in place), the same training seeds, arms A3 and A4, and `n_iterations: 200`. Everything
  else as F3.
- Epsilon decays over the first 10 iterations and is then held, so the extra 100 iterations
  only add training.

**Primary metric:** held-out reach averaged over iterations 191–200.

**Tests:** H1 at d = 16 (TOST within ±0.10, a single test at α = 0.05, with the floor guard), and
the A3 − A4 95% CI.

**Convergence:** per arm, the paired per-seed change in reach from the mean over iterations
141–150 to the mean over 191–200, with a 95% t CI. An arm is **still rising** if the CI's lower
bound is above 0.

**Gap change:** per seed and within the same runs, (A3 − A4 over 191–200) − (A3 − A4 over 91–100),
with a 95% t CI.

**Readings:**

| Condition | Reading |
|---|---|
| both arm means below 0.10 over 191–200 | **uninformative (floor)** |
| equivalent over 191–200, and the gap change's CI excludes 0, towards zero | **gap closes with training** |
| not equivalent, A3 − A4 CI below 0, neither arm still rising | **gap persists at convergence** |
| not equivalent, A3 − A4 CI below 0, an arm still rising | **gap persists, training not converged** |
| otherwise | **unresolved** |

**Reproducibility check** (reported, not required): the share of units whose held-out reach after
iterations 1–100 equals, at every iteration, that of the corresponding F3 d = 16 unit. Those units
have the same seed, instance and schedule.

### 2.3 Floor guard for every H1 reading from now on

- **The rule:** if both arms' mean reach is below 0.10 (the TOST margin; `dsp/sensitivity.FLOOR`)
  at a D, the H1 reading is **uninformative (both arms below 0.10)**, whatever TOST gives. The
  difference and its CI are still reported.
- **Where it applies:** F1-S, F3-L and any later H1 reading. The depth axis makes none.
- **Priority 1's recorded verdicts do not change.** The F1-S analysis adds a table, labelled post
  hoc, that applies the guard to priority 1.
  - It relabels **F3 d = 48** (A3 0.001, A4 0.051) and **F2 d = 48** (A3 0.013, A4 0.098) as
    uninformative.
  - Both difference CIs still exclude 0.

### 2.4 Structural features and an exploratory analysis

**Features per instance** (`dsp/features.py`; topology and perturbation only, no training):
1. **articulation-point share:** articulation points / nodes, on the instance graph with every
   edge active;
2. **dead-end share:** nodes of degree 1 / nodes;
3. **betweenness concentration:** the Gini coefficient of exact, unweighted node betweenness;
4. **goal reachability under perturbation:** the share of 200 perturbation states, drawn from the
   instance graph's own random stream (iterations 1–200, the stream training uses), in which the
   training query start → goal has a path over active nodes and edges. The rates are those of the
   instance's config (the method of amendment 4);
5. **goal degree:** the training goal's degree. A3's demonstrations are goal-entering steps, and a
   dead-end goal has only one;
6. **route cut vertices:** nodes other than start and goal that every start–goal path passes
   through, meaning bottlenecks any route must use.

Covariates: node count, mean degree, D.

**Instance sets** (`scripts/structural_features.py` writes `results/followup_features/features.json`
before registration; topology only):

| Set | Instances | Config |
|---|---|---|
| F1 | 240 (stage A, D = 6, 16, 32, 48) | `configs/stage_a.yaml` |
| F1-S | 180 | `configs/followup_f1_sized.yaml` |
| F2 | 180 | `configs/stage_b_f2.yaml` |
| F3 | 180 | `configs/stage_b_f3.yaml` |
| F3-thesis | 40 | `configs/stage_b_f3_thesis.yaml` (feature 4 at the thesis rates) |

Lattices have no articulation points or dead ends, so features 1, 2 and 6 vary only within F2 and
F3.

**Outcome:** the per-seed gap A4 − A3 on the primary metric, in every cell with both arms:
- F1: D = 6, 16, 32, 48. F1-S, F2 and F3: D = 16, 32, 48. F3-thesis: D = 16, 48.
- F3-L is excluded: it reuses F3's instances at a different budget.
- **Floor cells** (both arm means below 0.10) are excluded from the main analysis. Every analysis
  is repeated with them, as a sensitivity check.

**Analyses** (all exploratory: no confirmatory claim and no multiplicity correction; the results
are reported as hypotheses for Paper 2; bootstrap seed 20261127):
- a. **Correlations:** the Spearman correlation of each feature and covariate with the gap, both
  pooled over the cells and within each cell, plus the mean of the within-cell correlations.
  - Bootstrap 95% CIs from 10,000 resamples of instances within cells.
  - A feature that is constant within a cell has no correlation there.
- b. **Regression:** least squares of the gap on the standardised features and on node count and
  mean degree, with cell fixed effects. Features constant within every cell are dropped. Bootstrap
  95% CIs (10,000 resamples within cells).
- c. **Leave one family out:** the families are F1 (F1 + F1-S), F2, and F3 (F3 + F3-thesis).
  - Fit the gap on two families: standardised features and the three covariates, an intercept, no
    cell effects, and features constant in the training data dropped.
  - Predict the third family.
  - Report the Spearman correlation between predicted and observed gaps over its instances, and
    between predicted and observed cell means over its cells, plus the mean absolute error of the
    cell means.

## 3. Reused units

The analyses read F2, F3, F3-thesis and stage A units only through their registered SHA-256
manifests:
- `results/stage_a/units.sha256`;
- `results/stage_b_f2/units.sha256`;
- `results/stage_b_f3/units.sha256`;
- `results/stage_b_f3_thesis/units.sha256` (registered here).

Every file read must match its manifest byte for byte, and must be a clean experiment unit, as
the depth analysis does for stage A. F1-S and F3-L units must have run under this registration
(`dsp.report.check_units`).

`prereg/accepted_prior.yaml` keeps amendment 4's single entry (`c82d53b`). Its `changed` list
grows by this amendment's files, so it stays exact.

## 4. Runtime estimate

**Method**
- The basis is priority 1's measured unit wall times at 31 workers.
- F1-S cells use F2's mean unit time at the same D and arm, since node counts are within 3%. At 625
  nodes, F1's unit times and F2's interpolated ones agree within 4%.
- F3-L uses F3's d = 16 unit times doubled.
- Wall time = summed unit time / 31. This rule gave 7.28 h for F3, against 7.35 h measured.

| Part | Units | Summed unit time | Wall time, 31 workers |
|---|---|---|---|
| F1-S units: d = 16 / 32 / 48 | 240 / 240 / 240 | 63 / 85 / 118 h | 2.0 / 2.7 / 3.8 h |
| F3-L units | 120 | about 50 h | about 1.7 h |
| **Total** | **840** | **about 316 h** | **about 10.5 h** |

Building instances and features takes under 30 minutes.

## 5. Power

| Test | Basis | Power |
|---|---|---|
| H1 on F1-S | per-seed SDs of 0.10–0.155 | at a true difference of 0: at least 0.99 at Holm's strictest level. At 0.05: 0.62–0.96. |
| readings (a) and (b) | Welch, 60 + 60 seeds | 80% power for gap differences of 0.06–0.08. The F2-against-F1 gap difference observed at d = 32 is 0.11. |
| F3-L gap change | paired, SD about 0.15 | 80% power for 0.055 |

## 6. Risks

- **F1-S at d = 48 may fall to the floor,** as F2 did at the same node count. Then (b) is
  uninformative, and the reach levels carry the result.
- **(a) is uninformative at d = 48,** because F2's cell there is at the floor. Its informative
  diameters are 16 and 32.
- **F3-L may not converge by iteration 200.** The reading is then "gap persists, training not
  converged".
- **The features are confounded with family.** Only the within-cell analyses speak to
  prediction.

## 7. Run order

1. Commit this text.
2. Code and tests, a smoke run on dev instances, then a commit.
3. From that clean commit, build the F1-S instances and the structural features (topology only).
   Check that every F1-S instance can supply 40 held-out starts.
4. Register: `prereg/SHA256SUMS` covers this amendment, the code, both configs, the F1-S
   instances, the features and the F3-thesis unit manifest. Commit and push.
5. Run F1-S units, then F3-L units, under `scripts/keep_awake.py`, blind. Commit them with
   SHA-256 manifests.
6. Run each analysis once, from a clean tree: `python -m dsp.followup f1s`, then `f3l`, then
   `features`.
7. Stop and report. Then make the shareable page for the supervisor.

## 8. Implementation (before registration)

**Code at `3126264`**
- `dsp/instances.py`: `grid.side_by_diameter` gives the lattice per diameter. Configs without it
  build exactly as before, which a test checks on a stage A instance.
- `dsp/arms.py`: the required arms of the `F1_sized` and `F3_long` designs.
- `dsp/features.py` and `dsp/followup.py`.
- `scripts/structural_features.py` and `scripts/f1s_eval_check.py`.

**Tests**
- `tests/test_amendment5.py`: 29 tests, all passing.
- Full suite: 317 passed and 1 failed. The failure is the GPU timing test
  `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`, which has failed
  since M1.

**Smoke run** (dev instances only, master seed 99991126 and F3's backward-walk bench places):
- 24 F1-S units at 10 iterations and 4 F3-L units at 12 iterations (`results/followup_*_smoke`);
- the F1-S analysis run end to end on them, with the manifest-verified F1, F2 and F3 units.

**F1-S instances** (`results/followup_f1_sized/instances.json`, built from the clean tree at
`3126264`):
- all 180 hit their diameter exactly;
- 2–10 chords, median 4, at every D;
- at most 14 of the 100 grid-seed attempts were needed.

**Held-out feasibility** (`results/followup_f1_sized/eval_check.json`):
- every instance has at least 55 band candidates;
- at least 75% of perturbation states are usable, so all 21 draws of an evaluation fail with
  probability below 10⁻¹².

**Features:** `results/followup_features/features.json`, 820 instances, from the same clean tree.

## Machine-readable summary

```yaml
amendment: 5
date: "2026-11-27"
written_after_outcomes_read: [stage_b_f2, stage_b_f3, stage_b_f3_thesis]
priority_2_depth: deferred
gap: A4 - A3 (per seed, primary metric)
f1_sized:
  config: configs/followup_f1_sized.yaml
  lattice_side: {16: 12, 32: 23, 48: 35}      # 144 / 529 / 1,225 nodes (F2 medians 147.5 / 528 / 1,217.5)
  master_seed: 20261126
  max_attempts: 100
  perturbation: [0.15, 0.05]
  arms: [A0_cold, A3_goal_adjacent, A4_full_route, A5_matched_count]
  seeds: 60
  n_iterations: 100
  tests: [H1 (Holm over 3 D, floor guard), H2, H3]
primary_readings:
  a_structure: {contrast: gap(F2) - gap(F1-S), at: [16, 32, 48], test: welch, holm: over non-floor D,
                floor: either cell both arms < 0.10 -> uninformative}
  b_size: {contrast: gap(F1-S d48, 1225 nodes) - gap(stage A F1 d48, 625 nodes), test: welch,
           floor: either cell both arms < 0.10 -> uninformative}
secondary: [reach levels d48 F1-S vs stage A (A3, A4), A4 reach F1-S vs F2 per D]
descriptive: [gap(F1-S) - gap(stage A) at d16 and d32, gap(F3) - gap(F1-S) per D]
f3_long:
  config: configs/followup_f3_long.yaml
  instances: results/stage_b_f3/instances.json (d16, seeds 0-59)
  arms: [A3_goal_adjacent, A4_full_route]
  n_iterations: 200
  primary_window: [191, 200]
  convergence: paired change 141-150 -> 191-200 per arm; still rising if CI95 lower > 0
  gap_change: (191-200) - (91-100), paired
floor_guard: {floor: 0.10, applies_to: every H1 reading from amendment 5 on,
              priority_1_relabel: post hoc table only (F2 d48, F3 d48)}
features: [articulation_point_share, dead_end_share, betweenness_gini, goal_reachability_200_states,
           goal_degree, route_cut_vertices]
covariates: [n_nodes, mean_degree, D]
exploratory: {bootstrap: 10000, seed: 20261127,
              analyses: [spearman pooled and within cell, regression with cell fixed effects, leave-one-family-out]}
reused_units_by_manifest: [results/stage_a/units.sha256, results/stage_b_f2/units.sha256,
                           results/stage_b_f3/units.sha256, results/stage_b_f3_thesis/units.sha256]
runtime_estimate: {units: 840, summed_unit_hours: 316, wall_hours_31_workers: 10.5}
```

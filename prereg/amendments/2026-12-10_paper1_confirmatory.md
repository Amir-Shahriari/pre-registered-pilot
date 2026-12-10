# Amendment 13 (2026-12-10): Paper 1 confirmatory tests

- **Status:** approved in substance by the investigator on 2026-12-10 (`drafts/amendment13_draft.md`).
  It becomes registered when it is hashed into `prereg/SHA256SUMS` and committed (section 8). This
  file differs from the draft only by implementation facts fixed before registration: the training
  seed 2 index, the F3 seed 1 arm list, the floor definition for T1/T2, the recomputed cost, and the
  file and command names.
- **Purpose:** turn the stage A/B structure dependence into Paper 1's controlled finding (RQ1).
  - It tests whether the full-route advantage survives two obvious confounds: return labels and
    the DQfD margin loss.
  - It tests whether the advantage replicates on held-out road data: roads at d = 24 and the
    DIMACS road benchmark.
  - It makes no mechanism claim.
- **Confirmatory tests:** four (T1, T2, T4, T5), Holm over the four. The matched-depth test
  planned earlier is exploratory and moves to amendment 14.
- **Exploratory arms:** amendment 14, registered separately (decision D11).
- **Standing rules:**
  - every unit saves its final weights;
  - runs are blind;
  - each registered analysis runs once;
  - nothing is pushed by an agent;
  - amendment 7 stays on hold.

## Who decided, and on what information

**Decided by the investigator on 2026-12-10**, accepting the suggested defaults:

| Decision | Choice |
|---|---|
| Scope | Four confirmatory tests. Matched depth (narrow encoder only) is exploratory in amendment 14. Weight-shared depth and the multi-goal agent move to Paper 2. |
| D1 margins | T4: 0.07. T5: each DIMACS cell takes the OSM road margin at the same d (0.10 at d = 16, 0.05 at d = 32). The pooled margin is the mean over the cells that enter the test (0.075 if all four do). |
| D2 / place rule | Confirmatory road cells use only stage B's 60 registered places, with **two training seeds per place**, analysed by place (n = 60). The 60 new places (walk positions 283–838) are **not** used in any confirmatory test. They are a held-out set for zero-shot transfer in amendment 14. |
| D3 pooling | Equal-weight mean of per-cell estimates, stratified SE, Welch–Satterthwaite df |
| D5 reuse | T1/T2 pair with registered A3/A4 units wherever they exist (section 2) |
| D6 DIMACS inputs | Constant node penalty 0.0; coordinates min–max normalised per ball; distance and time scaled per region to F3's draw means; half perturbation rates as F3 |
| D7 DIMACS instances | 120 disjoint balls per region and d (16, 32), one seed each |
| D8 | Confirmed in code (code report §4): A3 is identical under both label conditions, so it is shared |
| D9 floor | If one cell of a pooled test has both arms below 0.10, the test runs on the remaining cell(s) with their own margin, labelled so |
| D10 | No new HER lattice runs |
| D11 | Two amendments: this one (confirmatory) first |
| Arms | A5 and A5-1s stay in T1 as the secondary count control |
| Sign convention | Every Δ here is **A4 − A3** (full route minus goal-only; positive = full routes help). Stage A/B and amendments 5–12 reported A3 − A4, so for those numbers the sign flips and the interval endpoints swap. |
| Bootstrap seed | 20261212 (new; IQM summaries only) |
| Novelty | Two independent checks (2026-12-09 and 2026-12-10) found no paper that does this work. Claims C2–C5 are narrowed in the paper. No test changes. |

**Information available when finalised:**
- every outcome of stages A/B and amendments 5, 6 and 8–12;
- the code sprint report (`reports/paper1_code_report.md`): a reproduction check of 4/4
  registered units identical, an analysis module that reproduces the registered numbers, and dev
  benchmark timings;
- dev-instance runs of every new arm, read for timing only. Their reach was not used for any
  choice in this document.
- No unit of any new arm has run on a confirmatory instance.

## 1. Question

Does the full-route advantage Δ = reach(A4) − reach(A3) on irregular graphs survive one-step labels
and the removal of the margin loss? Does it replicate on roads at an unseen diameter and on a public
road benchmark?

## 2. Design

**Fixed from stage B unless stated:**
- GraphSAGE `FastGNNDQN`, L = 2, 64 hidden; γ = 0.99, lr 1e-4, target update every 100 steps;
- one-step TD (MSE), no n-step term; DQfD margin 0.8, weight 1;
- `expert_ratio` 0.30; A* pre-seed library (3 routes) plus one route per iteration;
- visited-node masking;
- held-out reach over the last 10 iterations, 40 held-out starts per evaluation.

**New arms** (code report §1): A4-1s, A5-1s (one-step demonstration labels), A3-m0 and A4-m0
(`imitation_lambda` = 0).

**Confirmatory units:**

| Test | Cell | Instances and seeds | Units run (new) | Units reused |
|---|---|---|---|---|
| T1, T2 | F2 d = 32 | amendment 8's F2 d32 instances, seeds 0–119 | A4-1s, A5, A5-1s, A3-m0, A4-m0 on 120 seeds | A3, A4 from amendment 8 (L = 2) |
| T1, T2 | F3 d = 32 | stage B's 60 places (stage B's d32 instances, read in place); training seed 1 = stage B's seed index i; training seed 2 = i + 300 (unused for F3: earlier F3 seeds are 0-59 and 200-209) | seed 1: A4-1s, A5-1s, A3-m0, A4-m0 (240); seed 2: A3, A4, A5, A4-1s, A5-1s, A3-m0, A4-m0 (420) | stage B A3, A4, A5 for seed 1 (stage B ran A5 on all 60) |
| T4 | F3 d = 24, 200 iterations | stage B's 60 places, new d24 instances, training seeds i and i + 300 | A3, A4, A5 on up to 120 units per arm | none |
| T5 | DIMACS NY and BAY, d = 16 and 32 | 120 disjoint balls per region and d, experiment master seed 20261211, forward centre walk | A3, A4 on 480 balls | none |

- **Training seed 2:** a copy of the place's instance (same ball, query, edge weights, perturbation
  stream and calibration) whose `seed_index` is i + 300 (`train_seed_offsets` in the config,
  `dsp.instances.with_train_seeds`). `seed_index` seeds training and draws the 40 held-out starts;
  the graph does not depend on it (tested).

- **T4 coverage:** each registered place keeps its stage B seed index and is tried at d = 24 with
  stage B's acceptance rule (`places.from_instances`, `dsp.instances.make_f3_instances_at_places`).
  A place with no accepted d = 24 ball is dropped from T4, and the count is reported. The test uses the places that remain, still analysed by place.
- **T5 covariates:** every DIMACS ball records `deg4_share` and `right_angle_share`. These are
  descriptive covariates, analysed in amendment 14.

## 3. Implementation

From the code sprint report §10:
- **Files:**
  - `dsp/arms.py` (variant arms, label and margin switches, encoder wiring), `dsp/demos.py`,
    `dsp/fastdqn.py`, `dsp/encoders.py`, `dsp/dimacs.py`, `dsp/paper1_analysis.py`,
    `dsp/instances.py`, `dsp/run.py`, `dsp/families.py`;
  - scripts `dimacs_fetch.py`, `dimacs_instances.py`, `f3_extend_places.py`,
    `f3_d24_instances.py`;
  - configs `configs/paper1_*.yaml`.
- Every new behaviour is off by default.
- Four registered units were rerun and are identical apart from timing.
- The analysis module reproduces stage A/B H1–H4 and amendment 8 P1/P2 exactly.
- D8: the goal-only arm's transition is identical under both labellings.
- Tests: 92 new; full suite 512 passed. The one GPU latency test fails only under load.

**Changes made after the code report, before registration:**
- `dsp/instances.py`: `with_train_seeds` (one instance copy per training-seed offset) and
  `make_f3_instances_at_places` (registered places at a new diameter);
- `dsp/run.py`: `train_seed_offsets` and `places.from_instances`; without them every earlier config
  runs and builds as before;
- `dsp/arms.py`: a paper1 config names its arms in `required_arms`, which must equal `arms`;
- configs (six, confirmatory): `paper1_t12_f2`, `paper1_t12_f3_s1`, `paper1_t12_f3_s2`,
  `paper1_roads_d24` (200 iterations), `paper1_dimacs_ny`, `paper1_dimacs_bay`. The F3 configs use
  only the 60 registered places. The code report's `paper1_t12_f3` and `paper1_ref_f3_d32` were
  removed; `paper1_narrow_L4/L8` belong to amendment 14 and are not registered here;
- `dsp/paper1_a13.py`: the registered analysis (section 4), built on `dsp/paper1_analysis.py`. It
  reports every Δ as A4 − A3 and fixes the margins, the stratified pooling with Welch–Satterthwaite
  df, the floor rule and the bootstrap seed 20261212;
- tests: `tests/test_paper1_a13.py` (18). Full suite and reproduction check: section 3a.

## 3a. Checks on the final code (2026-12-10, before registration)

- **Reproduction:** six registered units rerun with this code at their own configs, rows identical
  apart from timing fields: stage B F2 d32 seed 0 A3 and A4; amendment 8 F2 L = 4 d32 seed 0 A3 and
  A4; stage B F3 d32 seed 0 A4 and A5.
- **Tests:** full suite 530 passed, 6 skipped, 1 xfailed, 1 failed. The failure is
  `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`, a GPU latency
  threshold that fails only under machine load (it passes on an idle machine; CPU-only design).
  The Paper 1 tests (87) all pass.
- **Runner smoke (dev instances, 2 iterations):** the seed-2 config writes units `s300_*` whose
  instance is the place's own with `instance_index` 0 and `seed_index` 300; the d = 24 config with
  offsets 0 and 300 writes `s0_*` and `s300_*` on the same ball, with the same evaluation graph state.

## 4. Pre-registered predictions and readings

**The decision rule for every test:**
- a two-sided 95% difference test and TOST at 90% against the stated margin;
- the readings: **difference**, **equivalent**, **small difference within the margin**,
  **inconclusive**;
- Holm adjusts the difference p-values over T1, T2, T4 and T5, and separately the TOST p-values;
- **floor guard:** a cell is on the floor when its reference arms A3 and A4 both average below
  0.10 (road cells: place means). This is the amendment 4/5 rule; for T1 and T2 it is applied to
  the reference pair, because a gap measured at the floor cannot shrink or grow informatively;
- **D9:** a pooled test drops its floor cells and runs on the rest: one remaining cell at its own
  margin, several pooled at the mean of their margins, labelled. A test with every cell on the
  floor (for T4, its only cell) is uninformative and leaves the Holm family.

| Test | Estimand (per seed or place) | Margin | Reading → interpretation |
|---|---|---|---|
| **T1 labelling** | A4-1s − A4. Equivalent to the change in Δ because A3 is shared (D8). F3: mean of the two training seeds per place. Pooled over F2 and F3 by D3. | ±0.05 | **Equivalent:** return labels do not carry the advantage. **Difference, negative:** return labels carry part of it. **Small difference:** a small label share within the margin. **Inconclusive:** neither. |
| **T2 margin-off** | (A4-m0 − A3-m0) − (A4 − A3); pooled as T1 | ±0.05 | **Equivalent:** the margin loss does not carry the advantage. **Difference, negative:** it carries part. Others as T1. |
| **T4 roads d = 24** | A4 − A3, mean of two training seeds per place; n = places with a d24 ball | 0.07 | **Difference, positive:** counts for the prediction (Δ > 0). **Equivalent:** counts against. Both arms are reported against the floor. |
| **T5 DIMACS** | A4 − A3 per ball; equal-weight mean over the cells above the floor | Mean of the included cells' margins | **Difference, positive:** counts for. **Equivalent:** counts against. Per-cell readings are reported too. |

**Secondary (descriptive, not tested):** A5-1s − A5 (the matched-count arm as a pure count
control); reach per arm and cell; IQM with stratified bootstrap (seed 20261212).

## 5. Power

- **T1, T2:** the paired SDs are 0.155 (F2 d32) and 0.126 (F3 d32). The F2 cell has n = 120. The
  F3 cell has n = 60 places, each the mean of two seeds, so its SD is lower than 0.126 when seed
  noise dominates. A change in Δ of about 0.05 is detectable at the strictest Holm level (0.05/4).
- **T4:** n = 60 places or fewer, with two seeds averaged within each place. The minimum
  detectable effect is about 0.05.
- **T5:** n = 120 per cell, pooled over up to four cells.

## 6. Seeds and data

- **F2:** amendment 8's d32 instances, seeds 0–119. The registered A3/A4 units are reused; new
  arms run on the same seeds.
- **F3:**
  - stage B's 60 registered places only, for T1, T2 and T4;
  - training seed 1 = stage B's index; training seed 2 = a new index per place, recorded in the
    config and checked against every registered range;
  - excluded: the 10 amendment 12 pilot places, and every new place (walk positions 283–838).
- **DIMACS:**
  - the NY and BAY Challenge 9 graphs, from Internet Archive copies of the official files
    (official site 404 on 2026-12-09);
  - MD5 and SHA-256 checksums in `data/dimacs/DATA_SOURCES.md`; node and arc counts match the
    published ones;
  - terms: public domain per the archived page.
- **Pilot data:** no pilot seed or place is reused.

## 7. CPU estimate

These numbers are from the dev benchmark (code report §8), adjusted to this design:

| Item | Units | Rate (dev benchmark, s/unit) | Unit-hours |
|---|---|---|---|
| F2 T1/T2 | 600 | 987 | 165 |
| F3 T1/T2 | 660 (240 seed 1, 420 seed 2) | 849 | 156 |
| T4, 200 iterations | up to 360 | about 1,706 (2 × 853) | up to 171 |
| T5 NY | 480 | 688 (d16), 776 (d32) | 98 |
| T5 BAY | 480 | 543 (d16), 784 (d32) | 88 |
| **Total** | **up to 2,580** | | **≈ 678, about 22–23 h on 31 workers** |

Recomputed from the final configs on 2026-12-10.

## 8. Run order

1. **Commit the code:** commit the `paper1-code` changes locally, after the full test suite and
   the reproduction check pass on the committed tree. Never push.
2. **Build the instances:** from a clean tree, `python -m dsp.run instances --config
   configs/paper1_roads_d24.yaml` (F3 d24 on the 60 registered places) and the same for
   `paper1_dimacs_ny.yaml` and `paper1_dimacs_bay.yaml` (d16/d32). Commit them.
3. **Register:**
   - add this document, the code, the configs and the instance files to `prereg/SHA256SUMS`;
   - extend `prereg/accepted_prior.yaml` by exactly the files whose hash differs;
   - commit with the message "Register amendment 13".
4. **Run blind:** `python -m dsp.run units --config <config> --workers 31` for each confirmatory
   config, longest first: T4, then T1/T2 (F2, F3 seed 2, F3 seed 1), then T5 (NY, BAY). Use
   `scripts/keep_awake.py`, and inspect no outcome until all have finished. Progress is read only
   from the runner's log lines (unit counts and training seconds).
5. **Commit the results:** commit the units, weights and `units.sha256` per folder.
6. **Analyse once:** run `python -m dsp.paper1_a13` once (it writes `results/paper1_a13/`), and
   commit its output unchanged.
7. **Report:** write `reports/amendment13_report.md`, then stop.

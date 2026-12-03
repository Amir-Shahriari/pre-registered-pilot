# Amendment 11 (2026-12-03): goal marker against a zero-marker control (F2, d = 32, L = 2, 4, 8)

- **Status: registered.** Design and code at `988b42c`. `prereg/SHA256SUMS` covers this text, the
  code, the six configs, the instance file and amendment 8's F2 unit manifests in the registration
  commit, before any amendment 11 unit has run.
- **New training runs: 1,440 units.** F2 at d = 32; L = 2, 4, 8; arms A3 and A4; seeds 0–119
  (amendment 8's instances and training seeds); two marker conditions.
- **Every unit saves its final weights** (standing rule, 2026-12-02).
- **One pre-registered primary prediction** (H3) and one secondary prediction. Runs are blind, and
  the registered analysis runs once.
- **Origin:** the draft `drafts/amendment11_goal_marker.md` (2026-12-02), written before amendment
  10 was analysed. This text supersedes it.

## Who decided, and on what information

The investigator approved it on 2026-12-03 (pasted instruction):

> Register amendment 11 with its own control arm: same extra input column, fixed at 0, same seeds,
> so marker vs control differ only in the column's value. Keep 120 seeds unless the time estimate
> exceeds ~45 h on 31 workers; if it does, tell me before registering. Save weights. Pre-registered
> prediction (H3): the depth slope of the A4 - A3 gap is smaller with the marker than without.
> Secondary: with the marker, kappa_L falls with L. Don't push; I'll push.

**Information available:**
- every outcome of stage A, stage B and amendments 5, 6, 8, 9 and 10;
- in particular, amendment 8 (on F2 the gap widens with depth: +0.027 per doubling) and
  amendment 10 (the widening replicates on new instances: +0.035 [0.015, 0.057]);
- amendment 10's κ, which is flat with depth on F2 without a marker;
- no outcome of any run with a goal marker, because none has run.

## 1. Question

Is the depth widening of the gap on random geometric graphs related to the goal not being
identifiable in the node features?
- The agent's node inputs are the normalised coordinates, the active flag and the node penalty
  (`src/qwarm/env/pyg_adapter.py`). The goal enters only the Q head.
- If marking the goal in the input lets message passing carry goal information, the gap's depth
  slope should be smaller with the marker.

## 2. Design

**The intervention:** one extra node feature, so the input has 5 columns instead of 4.
- **Marked ("on"):** 1 at the instance's goal, 0 elsewhere.
- **Zero-marker control ("zero"):** the same column, 0 at every node.

**The marker is constant within a unit.** Training uses one query per instance, (start, goal), and
every held-out query has the same goal (`dsp.arms.heldout_eval`: queries (s, goal) for the
held-out starts s). So the column never has to be rebuilt per query. Checked in the code before
registration.

**Why the control has its own runs.**
- Adding an input column changes the shape of the first layer, so one seed draws different initial
  weights (the random stream shifts). Against amendment 8's 4-column units, a marked unit would
  differ in two things: the marker's information and the initial weights.
- Marked and control units of a seed have the same shapes, so they start from identical weights.
  A test checks this for the encoder, Q head and both target networks at L = 2, 4 and 8.
- They therefore differ only in the value of the column at the goal node.

**The cells:** `configs/followup_marker_<cond>_L<L>.yaml`, for cond "on" and "zero".
- Each equals amendment 8's `configs/followup_depth_f2_L<L>.yaml` except `name`, `design`
  (`marker_followup`), `results_dir`, `model.goal_marker`, `save.final_weights`, and at L = 2
  `seeds`. Amendment 8 ran L = 2 only for seeds 60–119 and reused stage B's units for 0–59; here
  every L runs seeds 0–119. Tested in `tests/test_amendment11.py`.
- Instances: `results/followup_depth_f2/instances.json` (amendment 8's, registered).

## 3. Implementation

- **`dsp/fastdqn.py`:**
  - `FastGNNDQN` takes `goal_marker` (None, "on" or "zero") and `marker_goal`;
  - `node_features(data)` returns `data.x` itself when there is no marker, and otherwise `data.x`
    plus the marker column;
  - the encoder reads `node_features(data)` in `encode` and in the batched update. The thesis trace
    path refuses a marker.
- **`dsp/arms.py`:**
  - `run_arm` passes the marker and the instance's goal, with `node_in_dim` 5 when a marker is set;
  - `check_config` accepts a marker only in the `marker_followup` design, with arms A3 and A4;
  - `final_weights` saves the input the encoder actually read (5 columns), plus `goal_marker`.
- **Unchanged without a marker, verified before registration:**
  - tiny units were run with the code at `8c46f5e` (before this change) and with the new code;
  - configs: amendment 8's F2 L = 2 and L = 8, and amendment 10's F2 L = 4, which saves weights;
    arms A3 and A4;
  - every row (timing aside) and every saved weight tensor was identical.
- **`dsp/marker_analysis.py`:** the registered analysis (sections 4–5).
- **Tests:** `tests/test_amendment11.py`, 19 tests:
  - the config differences;
  - the marker column's values;
  - identical initial weights for marked and control units;
  - saved weights reproduce the live encoder's embeddings;
  - amendment 10's 4-column weights still load;
  - the readings, including the floor rule.
- **Full suite:** 398 passed (`tests/` 232, `tests_thesis/` 166; 6 skipped, 1 expected failure).

## 4. Pre-registered prediction (primary, H3)

**The outcome:** the per-seed gap A4 − A3 on the primary metric (held-out reach, mean over
iterations 91–100), as in amendment 8.

**The test:**
- For each seed and condition, the gap's slope per doubling of L (`dsp.depth.slope_per_doubling`
  over L = 2, 4, 8).
- d_s = slope(marked) − slope(control), paired by seed.
- **Prediction: mean d_s < 0.** One-sample t on d_s, two-sided, α = 0.05.
- Bootstrap 95% CIs of mean d_s and of the mean marked slope: 10,000 resamples, seed 20261204.

**Floor rule (amendment 8's):** applied per condition.
- If only L = 8 is a floor cell, the slope uses L = 2 and 4.
- If more cells are floor cells, or the two conditions would use different depths, the reading is
  "uninformative (floor)".

| Result | Reading |
|---|---|
| p < 0.05, mean d_s < 0, and the marked slope's CI includes 0 or lies below it | **goal marking removes the depth widening** |
| p < 0.05, mean d_s < 0, and the marked slope's CI lies above 0 | **goal marking reduces the depth widening** |
| p < 0.05, mean d_s > 0 | **goal marking widens the depth widening** (opposite direction) |
| otherwise | **no evidence that goal marking changes the depth widening** |

**"Removes" does not prove a zero slope.** It means the marked slope's CI includes 0 and the
difference from the control is significant. The report states the marked slope's CI next to it.

## 5. Secondary prediction and descriptive results

**S1 (registered):** with the marker, κ falls with L.
- κ is computed as in amendment 10 (`dsp.embed.kappa`, on the goal's component of the evaluation
  state), from the saved marked weights and inputs, averaged over the two arms.
- Test: per-seed slope per doubling, one-sample t, two-sided, α = 0.05.
- Readings: **falls** (p < 0.05, slope < 0), **rises** (p < 0.05, slope > 0), otherwise **no
  evidence**.
- No Holm correction: the primary and S1 answer different questions and are read separately.
- With the marker in the input, κ measures how distinct the goal is after message passing, which
  amendment 10's κ could not.

**Descriptive (no readings):**
- A3 and A4 reach and the gap per (condition, L), with bootstrap CIs;
- the gap slopes of the two conditions, and their correlation across seeds;
- κ per arm in both conditions, and the control's κ slope;
- the marked − control gap at each L;
- **the control against amendment 8's 4-feature units on the same seeds and instances:** the
  difference of gap slopes, which estimates what the initialisation change alone does. Amendment
  8's units are read through their committed manifests.

## 6. Power

**The spread of per-seed F2 gap slopes:** SD 0.09 per doubling in amendment 8, and 0.083 in
amendment 10.

**The SD of d_s depends on the correlation r between the marked and control slopes of a seed.**
- At r = 0: SD ≈ 0.12–0.13, and 120 pairs detect a mean difference of about 0.030–0.033 per
  doubling with 80% power at α = 0.05. That is about the size of the whole widening (0.027–0.035).
- A positive r, plausible with the same instance and the same initial weights, lowers that limit.
  The analysis reports r.

**What this means for the readings.**
- Full removal of the widening is detectable.
- A partial reduction, for example half the widening, is likely to read "no evidence" unless r is
  substantial.
- A "no evidence" reading cannot rule out reductions smaller than about 0.03 per doubling, and the
  report says so.

## 7. CPU estimate

**Measured on this machine:** amendment 10's F2 cells (60 seeds × 2 arms, 31 workers) took
5,365 s (L = 2), 7,410 s (L = 4) and 12,218 s (L = 8): 24,993 s for 360 units.
- Amendment 11 has 4 times as many F2 units: 2 conditions × 120 seeds.
- The fifth input column adds negligible cost.
- **Estimate: about 28 h** (range 27–31 h) on 31 workers, under the investigator's 45 h threshold.
- The draft's 38–42 h came from amendment 8's 16-worker timings scaled by the CPU benchmark. That
  method overestimated amendment 10 by about 1.5 times.
- **Disk:** about 0.9 GB of unit files and weights, by amendment 10's sizes.

## 8. Run order

1. Implement and test the code (section 3). Commit.
2. No new instances: amendment 8's file is reused, already registered.
3. **The investigator approved** the design and the 45 h threshold (2026-12-03); the estimate is
   below it.
4. Register: add this text, `dsp/fastdqn.py`, `dsp/arms.py`, `dsp/marker_analysis.py` and the six
   configs to `prereg/SHA256SUMS`. Extend `prereg/accepted_prior.yaml`'s c82d53b entry by exactly
   the files whose hash then differs: `dsp/fastdqn.py` changes, which leaves every earlier design
   unchanged (section 3); the new files are added. Commit.
5. Run the units blind:
   `python -m dsp.run units --config configs/followup_marker_<cond>_L<L>.yaml --workers 31`, all
   six cells, longest first (L = 8, then 4, then 2; marked before control within each L).
6. Commit the units, the weight files and `units.sha256` per folder, listing both.
7. Run `python -m dsp.marker_analysis` once. Commit its output unchanged.
8. Report, then stop.

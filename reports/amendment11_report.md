# Amendment 11 report: goal marker against a zero-marker control (F2, d = 32, L = 2, 4, 8)

**Commits:**
- design and code: `988b42c`;
- registration: `2f37eb3`;
- units: `11dfe86` (1,440 units and 1,440 weight files, with manifests);
- analysis, run once: `cb4eb13` (run at `11dfe86`).

All numbers come from `results/followup_marker/analysis.json` and `analysis_summary.md`.
Each condition has 120 seeds, paired by seed, on amendment 8's instances and training seeds.

## Bottom line

| Prediction | Reading |
|---|---|
| **H3 (primary):** the gap's depth slope is smaller with the marker than without | **goal marking removes the depth widening** (p 1.5 × 10⁻⁵) |
| **S1 (secondary):** with the marker, κ falls with L | **falls** (p 0.042) |

1. **With the goal marked, the A4 − A3 gap no longer widens with depth. It narrows.**
   - Marked slope per doubling: −0.036 [−0.053, −0.020].
   - Zero-marker control: +0.018 [0.001, 0.035].
   - Paired difference: −0.055 [−0.078, −0.031]; d_z −0.41.
   - The marked slope's CI lies below 0, which the registered table reads as "removes" (section 4
     of the amendment). Strictly, the slope reverses rather than goes to zero.
2. **The flip comes from shallow depth, not from deep depth.** This is the main qualification.
   - The marker widens the gap at L = 2: marked − control +0.093 [0.058, 0.129].
   - At L = 4 and L = 8 the marker makes no detectable difference: +0.009 [−0.023, 0.040] and
     −0.016 [−0.049, 0.017].
   - At L = 2 the marker lowers A3's reach (0.139 against 0.183) and raises A4's (0.372 against
     0.323).
   - So marking the goal does not close the gap at any depth. At L = 8, where amendment 8's
     widening is largest, marked and control gaps are about the same (0.161 against 0.176).
3. **What this means for the mechanism.** The amendment asked whether the widening is related to
   the goal not being identifiable in the node features (section 1).
   - The registered answer is yes in the narrow sense: with the goal in the input, the depth
     slope changes sign.
   - The fuller pattern does not fit the simple dilution account. That account predicts that a
     marker helps the goal-only arm (A3) most where the encoder is deep. Instead, the marker
     changes little at depth and hurts A3 at L = 2.
   - The wording "full routes compensate for structure a shallow encoder can't represent" is not
     contradicted. A claim that goal identifiability *explains* the widening is not supported.
4. **The control behaves like amendment 8.**
   - The control's gap still widens with depth (+0.018), in amendment 8's direction. Its CI only
     just excludes 0.
   - Control against amendment 8's 4-feature units on the same seeds: slope difference −0.009
     [−0.029, 0.011]. The extra column and the changed initialisation alone have no detectable
     effect.
5. **S1 is weak.**
   - κ with the marker: L2 1.435, L4 1.347, L8 1.378, so it is not monotone; L = 4 is lowest.
   - Slope −0.029 per doubling; t-test CI [−0.056, −0.001], p 0.042, d_z −0.19. The bootstrap CI
     [−0.054, +0.0003] just includes 0.
   - The registered rule reads "falls". The evidence is at the edge of the threshold.

## Cells (descriptive)

Held-out reach, mean over iterations 91–100. Gap CIs are bootstrap 95%.

| cell | A3 | A4 | gap [95% CI] | κ (A3 / A4) |
|---|---|---|---|---|
| marked, L = 2 | 0.139 | 0.372 | 0.233 [0.204, 0.263] | 1.575 / 1.295 |
| marked, L = 4 | 0.182 | 0.371 | 0.189 [0.159, 0.219] | 1.505 / 1.188 |
| marked, L = 8 | 0.183 | 0.344 | 0.161 [0.132, 0.189] | 1.528 / 1.228 |
| control, L = 2 | 0.183 | 0.323 | 0.140 [0.109, 0.170] | 1.284 / 1.241 |
| control, L = 4 | 0.172 | 0.352 | 0.180 [0.152, 0.209] | 1.342 / 1.207 |
| control, L = 8 | 0.150 | 0.327 | 0.176 [0.149, 0.204] | 1.408 / 1.208 |
| amendment 8, L = 2 | 0.183 | 0.299 | 0.116 [0.089, 0.143] | n/a |
| amendment 8, L = 4 | 0.179 | 0.346 | 0.167 [0.136, 0.199] | n/a |
| amendment 8, L = 8 | 0.148 | 0.319 | 0.171 [0.144, 0.197] | n/a |

- No cell is a floor cell, so every slope uses L = 2, 4 and 8.
- Gap slope per doubling: marked −0.036 [−0.053, −0.019]; control +0.018 [0.001, 0.036];
  amendment 8 +0.027 [0.012, 0.043].
- κ slope per doubling in the control: +0.023 [0.004, 0.041]. Without a marker, κ *rises* with
  depth, as amendment 10 found on F1-S.
- The marker raises κ mainly in A3 (L = 2: 1.575 against 1.284). A3's goal is more distinct in
  its embeddings at L = 2, yet A3 reaches fewer held-out goals there. This is descriptive only.

## Power

- The correlation of the marked and control slopes across seeds is 0.045, so the amendment's
  r = 0 case applies (about 0.030–0.033 per doubling detectable with 80% power).
- The observed difference, −0.055, is well above that limit.
- The per-L marked − control differences at L = 4 and L = 8 are not powered as tests and carry no
  reading. Their CIs rule out effects larger than about 0.04–0.05 in either direction.

## Run notes

- All 1,440 units ran at `2f37eb3`, in experiment mode, on a clean tree. All 1,440 weight hashes
  match their units.
- The driver was started three times:
  - 2026-12-03 14:18 local: it stopped when its session ended, before any unit finished.
  - 15:42: the investigator paused it with 2 units done.
  - 2026-12-04 17:03: the investigator paused it again with 31 of the control L = 2 units done.
- Each stop killed the units in flight, which were rerun from scratch; finished units were
  skipped. The tracebacks in `results/followup_marker_on_L8/run.log` come from those kills.

## Open points for the investigator

- **Wording for the pitch and Paper 1:**
  - "Marking the goal in the input removes the depth widening" is the registered reading and can
    be stated.
  - It should not be extended to "the widening is caused by the goal not being identifiable",
    because the marker does not narrow the gap at depth.
- **Amendment 7 is still on hold.** Nothing here changes that.
- **Push pending:** 26 local commits ahead of `origin/main` (gh not logged in; the investigator
  pushes).

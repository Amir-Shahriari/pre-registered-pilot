# M2 budget rule (fixed before any learning curve is run)

Date: 2026-11-22. Committed before the dev learning-curve run, so the rule cannot be fitted to the curves.

## Data

- **Instances:** dev instances only. Master seed 99991122, seed indices 0–7, all four
  diameters (6, 16, 32, 48), exact diameters as in stage A.
  - The experiment's instances (master seed 20261122) are not used, so the test conditions stay
    unseen until the pre-registration is committed.
- **Arms:** all seven, with A3_native at d = 32 and 48 only. That makes 8 x 26 = 208 units, on
  CPU.
- **Training length:** 60 iterations of 200 episodes, i.e. 12,000 episodes, 6x the thesis
  budget. Every other setting is the stage A config.
- **Epsilon schedule:** the thesis schedule (0.40 to 0.05) over the first 10 iterations, then
  held at 0.05.
- **Checkpoints:** after every iteration, the agent gets the same held-out evaluation the final
  evaluation of a run of that length would give it.
  - `tests/test_checkpoints.py` checks that the checkpoint after k iterations of the 60-iteration
    run equals the result of a k-iteration run.
  - So the curve is the result at every shorter budget, not an approximation of it.

## Rule

1. For arm a and diameter D, let m(a, D, k) be the held-out reach rate at step budget 300 after
   k iterations, averaged over the 8 dev seeds.
2. Smooth over 5 checkpoints: s(a, D, k) = mean of m(a, D, j) for j = k−4..k.
3. Take the end level e(a, D) = s(a, D, 60).
4. **The budget B\*** is the smallest k in {10, 15, 20, ..., 60} such that

   s(a, D, k) ≥ e(a, D) − 0.03

   for every persistent primary arm a ∈ {A3_goal_adjacent, A4_full_route, A5_matched_count} and
   every primary diameter D ∈ {16, 32, 48}.
5. If only k = 60 satisfies it, B\* = 60. The report then names the arms and diameters that were
   still rising at 12,000 episodes.
6. **Compute cap:** if the stage A runtime estimate at B\* on the chosen device exceeds 48 hours
   of wall-clock time, B\* is cut to the largest multiple of 5 that fits. The report says so.
7. B\* is one budget for every arm and every diameter. It is written into `configs/stage_a.yaml`
   and the pre-registration.

## Why these choices

- **Only the persistent arms in the rule.** H1–H3 compare persistent arms. A0, A1 and A2 may
  never learn at d = 48, and waiting for them to plateau would leave the budget unbounded.
  - H4 compares the persistent arms with A0 and A2 at B\*. The report shows the A0, A1 and A2
    curves so a reader can see whether those arms were still rising at B\*.
- **The 0.03 tolerance** is under a third of the ±10-point equivalence margin of H1.
- **A falling curve:** if a curve peaks and then falls, the rule takes the earliest budget that
  reaches the end level. The report flags any curve whose peak is more than 0.05 above its end
  level.

## Other uses of the dev runs

- **Per-iteration training times**, for the runtime estimate.
- **The SD across seeds of paired per-seed differences**, for the power table.
- **Evaluation-state redraw counts.**

No dev result enters a hypothesis test.

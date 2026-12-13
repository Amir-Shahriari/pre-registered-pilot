# Amendment 13 report: Paper 1 confirmatory tests (T1 labelling, T2 margin-off, T4 roads d = 24, T5 DIMACS)

**Commits:**
- design and code: `5e91a7b`;
- instances: `5566ab6`;
- registration: `af0f49f`;
- units: `bb23e7d` (2,580 units and 2,580 weight files, with manifests and run logs);
- registered analysis, run once: `fe80da2` (run at `bb23e7d`, exit 0 in 49 s);
- T5 per-cell readings, computed afterwards (deviation 1): this report's commit,
  `scripts/a13_t5_cells.py` → `results/paper1_a13_posthoc/t5_cells.json`.

All confirmatory numbers come from `results/paper1_a13/analysis.json` and `analysis_summary.md`.
Δ = A4 − A3 everywhere (full route minus goal-entering). Every unit ran at `af0f49f` in experiment
mode with a clean tree, and every weight file matches the hash in its unit record.

## Bottom line

Holm over the four tests, separately for the difference and the TOST p-values.

| Test | Estimate | 95% CI | 90% CI | Margin | p diff (Holm) | p TOST (Holm) | Reading | Interpretation (registered) |
|---|---|---|---|---|---|---|---|---|
| **T1 labelling** (A4-1s − A4; F2 + F3, d = 32) | −0.007 | [−0.021, +0.007] | [−0.019, +0.005] | ±0.05 | 0.316 | < 0.0001 | **equivalent** | Return labels do not carry the full-route advantage. |
| **T2 margin-off** ((A4-m0 − A3-m0) − (A4 − A3); F2 + F3, d = 32) | −0.016 | [−0.033, +0.001] | [−0.031, −0.001] | ±0.05 | 0.144 | 0.0002 | **equivalent** | The DQfD margin loss does not carry the advantage. |
| **T4 roads, d = 24** (A4 − A3, 60 places × 2 seeds) | +0.164 | [+0.115, +0.214] | [+0.123, +0.205] | 0.07 | < 0.0001 | 1.000 | **difference, positive** | Counts for the prediction: full routes help on roads at d = 24. |
| **T5 DIMACS** (A4 − A3; NY and BAY, d = 16 and 32, pooled) | +0.117 | [+0.101, +0.133] | [+0.104, +0.130] | 0.075 | < 0.0001 | 1.000 | **difference, positive** | Counts for the prediction: full routes help on the DIMACS road graphs. |

1. **The full-route advantage is real on road graphs at intermediate and long diameter, and it
   replicates on a second, independent road source.**
   - T4: on the 60 registered OSM places at d = 24, with 200 iterations, A4 reaches 0.431 and A3
     0.266. Neither arm is on the floor, which was the point of moving from d = 32 to d = 24.
   - T5: on 480 DIMACS hop balls (New York and Bay Area), Δ is positive in every cell (table
     below), larger at d = 32 than at d = 16.
2. **The advantage is not an artefact of how demonstrations are labelled or of the margin loss.**
   - T1: full routes with one-step TD labels reach the same as with return labels (equivalent
     within ±0.05).
   - T2: switching the DQfD margin loss off leaves Δ unchanged (equivalent within ±0.05).
   - So the advantage comes from the content of the stored transitions (the hops along the route),
     the reading Paper 1 needs.
3. **No cell was on the floor.** Every test ran on all its registered cells (D9 not triggered), and
   the Holm family is all four tests.

## Cells

| Test | Cell | n | Mean | 95% CI | Margin |
|---|---|---|---|---|---|
| T1 | F2 d = 32 | 120 | +0.000 | [−0.022, +0.023] | 0.05 |
| T1 | F3 d = 32 | 60 places | −0.014 | [−0.031, +0.002] | 0.05 |
| T2 | F2 d = 32 | 120 | −0.017 | [−0.048, +0.013] | 0.05 |
| T2 | F3 d = 32 | 60 places | −0.015 | [−0.032, +0.002] | 0.05 |
| T4 | F3 d = 24 | 60 places | +0.164 | [+0.115, +0.214] | 0.07 |
| T5 | NY d = 16 | 120 balls | +0.077 | [+0.040, +0.113] | 0.10 |
| T5 | NY d = 32 | 120 balls | +0.160 | [+0.128, +0.191] | 0.05 |
| T5 | BAY d = 16 | 120 balls | +0.083 | [+0.050, +0.116] | 0.10 |
| T5 | BAY d = 32 | 120 balls | +0.149 | [+0.123, +0.175] | 0.05 |

### T5 per-cell readings (computed after the registered analysis from its stored statistics)

Section 4 promises per-cell T5 readings, but `dsp/paper1_a13.py` stores only each cell's paired
difference (n, mean, sd, se, df, t, p, 95% CI). The readings below apply the registered four-way rule
(`dsp.paper1_analysis.reading`) and TOST (`tost_from_estimate`) to those stored values with each
cell's registered margin. The p-values are **unadjusted and descriptive**; they are outside the Holm
family and decide nothing. See deviation 1.

| Cell | Mean | 90% CI | Margin | p diff | p TOST | Reading |
|---|---|---|---|---|---|---|
| NY d = 16 | +0.077 | [+0.046, +0.107] | 0.10 | < 0.0001 | 0.106 | difference |
| NY d = 32 | +0.160 | [+0.133, +0.186] | 0.05 | < 0.0001 | 1.000 | difference |
| BAY d = 16 | +0.083 | [+0.055, +0.111] | 0.10 | < 0.0001 | 0.160 | difference |
| BAY d = 32 | +0.149 | [+0.127, +0.171] | 0.05 | < 0.0001 | 1.000 | difference |

At d = 16 the 90% CIs reach above zero but not past the 0.10 margin, so each cell reads as a
difference that is not shown to be equivalent. At d = 32 the whole CI lies above the margin.

## Reach per arm (descriptive)

Place means for road cells. A5 is the matched-count control (one random non-goal transition per
route, the same count as A3); "-1s" is one-step TD labels; "-m0" is margin weight 0.

| Cell | A3 | A4 | A5 | A4-1s | A5-1s | A3-m0 | A4-m0 |
|---|---|---|---|---|---|---|---|
| F2 d = 32 | 0.183 | 0.299 | 0.182 | 0.300 | 0.017 | 0.169 | 0.268 |
| F3 d = 32 | 0.049 | 0.168 | 0.127 | 0.153 | 0.009 | 0.050 | 0.154 |
| F3 d = 24 | 0.266 | 0.431 | 0.394 | – | – | – | – |
| NY d = 16 | 0.630 | 0.707 | – | – | – | – | – |
| NY d = 32 | 0.196 | 0.355 | – | – | – | – | – |
| BAY d = 16 | 0.562 | 0.645 | – | – | – | – | – |
| BAY d = 32 | 0.099 | 0.248 | – | – | – | – | – |

**Secondary (registered, descriptive): A5-1s − A5** = −0.165 [−0.190, −0.141] on F2 (n = 120) and
−0.118 [−0.152, −0.084] on F3 (n = 60).

T4 coverage: all 60 registered places have an accepted d = 24 ball.

## Surprises

1. **On roads, one random return-labelled transition per route recovers most of the full-route
   advantage.**
   - F3 d = 24: A5 0.394 against A3 0.266 and A4 0.431, about 78% of the gap.
   - F3 d = 32: A5 0.127 against A3 0.049 and A4 0.168, about 66% of the gap.
   - On F2 (random geometric) it recovers none: A5 0.182 against A3 0.183.
   - This is descriptive. It matters for Paper 3, where the question is how few transitions match
     full routes: on roads a small, non-goal sample already carries much of the effect.
2. **That recovery depends on return labels; full routes do not.**
   - With one-step labels the matched-count arm collapses (A5-1s 0.017 on F2, 0.009 on F3), while
     full routes are unaffected (T1 equivalent).
   - A consistent reading: an isolated non-goal transition is useful only if its label already
     carries the return, whereas a full route lets one-step TD chain values back from the goal.
     This is an interpretation, not a tested claim.
3. **F3 d = 32 sits just above the floor.** A3 averages 0.049 and A4 0.168, so the pair is above
   the 0.10 rule only through A4. T1 and T2 still read equivalent on F3 alone (cell CIs within
   ±0.05), but its goal-entering arms have little room to move.

## Deviations and run notes

1. **T5 per-cell readings were computed after the registered analysis.** Section 4 promises them;
   the registered code does not produce them. They come from the analysis's stored per-cell
   statistics, change no registered number and enter no decision (table above).
2. **Interruptions.** The machine was shut down twice during the runs. The runner was resumed with
   unchanged settings each time; finished units were skipped and an interrupted unit was rerun from
   scratch with the same seed and code, so no result depends on the interruptions.
   - 2026-12-11: last unit 03:38; restart 03:45 and a manual Start-menu power-off 03:47 (not a
     Windows Update restart); next unit 07:41.
   - 2026-12-11: last unit 16:31; manual Start-menu restart 17:14 and power-off 18:40; resumed
     2026-12-13 05:37; next unit 05:43.
3. **Resumed from a detached HEAD.** By the second resume `paper1-code` had moved to `3ada346`, which
   adds only `drafts/` and `proposal/`. The runner was resumed from a detached checkout of
   `af0f49f` so every unit records the registered commit; the branch was restored before the units
   commit.
4. Runs: first unit 2026-12-10 19:33, last unit 2026-12-13 16:04. Order as registered: T4, T1/T2
   (F2, F3 seed 2, F3 seed 1), T5 (NY, BAY). No outcome was inspected before the analysis ran.

## What this decides, and what it does not

- **Decides:** Paper 1's four confirmatory results. Full routes beat goal-entering transitions on
  roads at d = 24 (T4) and on DIMACS road graphs (T5), and the advantage is not carried by return
  labels (T1) or by the margin loss (T2).
- **Does not decide:** anything about depth, other encoders, baselines, shares, transfer or cost.
  Those are amendment 14's exploratory analyses (E1–E7), still to be registered and run. Surprises 1
  and 2 are descriptive and need their own test before any claim.

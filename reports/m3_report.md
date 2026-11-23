# M3 report: stage A results

2026-11-24.

- **Analysis:** the registered analysis, `python -m dsp.report`, ran once at `633b5bf`.
- **Outputs:** written by that run and committed unchanged in `2668272`.
  - `results/stage_a/analysis.json`, holding every number below;
  - `results/stage_a/analysis_summary.md`;
  - `reports/figures/m3_curves.png` and `m3_contrasts.png`.
- **This report:** it reads those outputs and runs no new tests. Two post hoc remarks are marked
  as such, and both use numbers already in `analysis.json`:
  - the window-to-window comparison of means in section 3;
  - the ±0.05 reading in section 5.

## Bottom line

**Goal-adjacent transitions alone were equivalent to full routes on held-out reach at every tested
diameter, d = 16, 32 and 48.**
- By the registered reading this is a **goal-reaching signal**, not route knowledge, at every D.
- The gap moved with diameter. A3 was slightly ahead at d = 16 (+0.048). By d = 32 and 48 the
  difference was close to zero, still well within the ±0.10 margin.

**What full routes did add:**
- **Cheaper routes:** routes were 4–7% cheaper at every diameter (H2).
- **Faster learning:** reach rose faster at d = 32 and 48, as the area under the curve shows.
- **Not a higher final level:** A3 caught up by iterations 91–100.

**The goal-entering transition mattered.**
- A3 beat an equal number of non-final route transitions (A5) at d = 16 and 32.
- At d = 48 the difference was smaller and not significant.

**Persistent demonstrations rescued long-horizon learning, replicating the rerun (H4):**
- At d = 48, cold start and pretrain-once reached from almost no held-out start (0.000 and 0.032).
- Both persistent arms reached from about 0.47 of them.

**Robustness:** the sign-flip test gave the same verdict as the paired t on every primary test.

## 1. What ran

- **Units:** 1,560 of 1,560 (60 seeds × 26 arm and diameter cells).
  - Every unit ran at `163eae0`, in experiment mode, from a clean tree, on CPU.
  - Every unit carries the registered SHA256SUMS record (`1cec1ffc…f20505`) and config hash.
  - The runner checked all of this before reading any outcome.
- **Commits:** the units and their SHA-256 manifest (`results/stage_a/units.sha256`) are in
  `633b5bf`.
- **Execution:** 31 workers, one thread each, held awake by the process-level request.
  - **Running time:** about 19.6 h in three segments, against an estimate of 19.0 h.
  - **Pauses:** the run was paused twice at the investigator's request, and resumed with the
    same command each time:
    - 2026-11-23 01:54, at 155 of 1,560 units;
    - 2026-11-23 20:53, at 1,264 of 1,560.
  - **Units in progress at a pause** were discarded and rerun from scratch, as section 7 of the
    registration provides. They are not treated as failures.
  - **Record:** both pauses are noted in `results/stage_a/run.log`.
- **Failures:** none. No unit crashed, so no unit was rerun for a failure and no seed was
  dropped. Every contrast is paired over 60 seeds.
- **Blinding:** no unit outcome was read before the units were committed and the runner ran.
- **Deviations from the registration and amendment 1:** none beyond the two pauses.

## 2. Primary results

**Primary metric:** held-out reach per seed, averaged over the evaluations after iterations
91–100, giving 400 rollouts per seed. All tests are paired over 60 seeds.

### H1: A3 (goal-adjacent) vs A4 (full-route), equivalence within ±0.10

| D | A3 | A4 | A3 − A4 [95% CI] | 90% CI (TOST) | p_TOST (Holm) | equivalent | registered reading |
|---|---|---|---|---|---|---|---|
| 16 | 0.693 | 0.646 | +0.048 [+0.022, +0.073] | [+0.027, +0.069] | < 0.0001 | yes | goal-reaching signal |
| 32 | 0.516 | 0.532 | −0.016 [−0.054, +0.022] | [−0.048, +0.015] | < 0.0001 | yes | goal-reaching signal |
| 48 | 0.466 | 0.474 | −0.008 [−0.035, +0.019] | [−0.031, +0.014] | < 0.0001 | yes | goal-reaching signal |

- At d = 16, A3 is also significantly *above* A4: the 95% CI excludes 0. That difference is
  within the margin, so the registered reading is still equivalence.
- **The diameter question** (secondary, registered):
  - The A3 − A4 difference falls with diameter: slope −0.00175 per hop [−0.00309, −0.00041],
    p = 0.011.
  - Over 16 to 48 hops that is about −0.056, so A3's advantage at d = 16 is gone by d = 32.
  - Nothing in the tested range points to A4 pulling ahead on reach. The trend has not been
    tested beyond d = 48.

### H2: route cost, A4 / A3

**What the ratio is:** the geometric mean over seeds of the per-seed ratio of median cost ratios.
It is computed on the (evaluation, start) pairs that both arms reached in iterations 91–100.

| D | seeds | ratio [95% CI] | p (Holm) | direction |
|---|---|---|---|---|
| 16 | 60 | 0.962 [0.932, 0.994] | 0.035 | A4 cheaper |
| 32 | 60 | 0.925 [0.899, 0.953] | < 0.0001 | A4 cheaper |
| 48 | 60 | 0.962 [0.933, 0.993] | 0.035 | A4 cheaper |

- Where both arms reach the goal, full-route agents take routes 4–7% cheaper. This holds at every
  diameter and fits route knowledge improving route quality, though not reach.
- The effect is small and not monotone in D: it is largest at d = 32.

### H3: goal end, A3 vs A5 (matched-count, one non-final transition per route)

| D | A3 | A5 | A3 − A5 [95% CI] | p (Holm) | significant |
|---|---|---|---|---|---|
| 16 | 0.693 | 0.598 | +0.095 [+0.068, +0.122] | < 0.0001 | yes |
| 32 | 0.516 | 0.452 | +0.064 [+0.031, +0.098] | 0.0006 | yes |
| 48 | 0.466 | 0.432 | +0.034 [−0.006, +0.074] | 0.098 | no |

- **What H3 controls for:** A5's transitions keep their Monte Carlo labels, which include the
  discounted goal bonus. So H3 asks whether the goal-entering transition matters beyond an equal
  number of labelled route transitions.
- **d = 16 and 32:** it matters.
- **d = 48:** the observed difference, 0.034, is below the 0.051 that amendment 1 gave 80% power
  to detect. So this is a failure to detect, not evidence of no difference.
- **Secondary windows:** the d = 48 contrast is significant on the 51–60 window (+0.067) and on
  the AUC (+0.048).
- **Trend:** the H3 difference shrinks with diameter (0.095, 0.064, 0.034). This is descriptive;
  no trend test was registered for H3.

### H4: persistence

All 12 contrasts are significant (Holm p < 0.0001), with sign-flip agreement.

| D | A0 cold | A2 pretrain-once | A3 − A0 | A3 − A2 | A4 − A0 | A4 − A2 |
|---|---|---|---|---|---|---|
| 16 | 0.381 | 0.463 | +0.312 | +0.230 | +0.264 | +0.182 |
| 32 | 0.029 | 0.156 | +0.487 | +0.360 | +0.503 | +0.376 |
| 48 | 0.000 | 0.032 | +0.465 | +0.434 | +0.474 | +0.442 |

95% CIs are in `analysis_summary.md`. The narrowest lower bound is +0.098 (A4 − A2 at d = 16).

**The rerun's rescue replicates with held-out starts and 60 seeds.** Without persistent
demonstrations, agents at d = 32 and 48 reach from almost no held-out start within this budget.
With them, they reach from about half.

### Robustness

- Every primary p-value was recomputed with the registered Monte Carlo sign-flip test (100,000
  flips) and Holm-adjusted the same way.
- No verdict differs from the paired t, in H1, H2, H3 or H4.

## 3. Learning speed, final level and oscillation (amendment 1 secondary measures)

![learning curves](figures/m3_curves.png)

**Speed against final level (AUC = mean reach over iterations 1–100):**

| D | A3 AUC | A4 AUC | A3 − A4 [95% CI] |
|---|---|---|---|
| 16 | 0.594 | 0.551 | +0.043 [+0.028, +0.058] |
| 32 | 0.456 | 0.489 | −0.033 [−0.047, −0.019] |
| 48 | 0.397 | 0.453 | −0.056 [−0.066, −0.045] |

- **AUC result:** the AUC TOST also shows equivalence at all three D.
- **Who learns faster:** A4 is significantly faster at d = 32 and 48, and A3 at d = 16.
  - At d = 48 the curves show A4 rising within the first 10 iterations, while A3 needs about
    40.
- **The budget extension mattered for this reading.**
  - On the originally registered 51–60 window, A3 − A4 at d = 48 was −0.039 [−0.079, +0.001].
  - On 91–100 it is −0.008 [−0.035, +0.019].
- **Where learning stands at 100 iterations** (post hoc, comparing the 51–60 and 91–100
  window means):
  - d = 32 and 48: the persistent arms are roughly flat between those two windows. For example,
    A3 at d = 48 goes from 0.453 to 0.466, and A4 from 0.492 to 0.474.
  - d = 16: they are still rising (A3 0.613 to 0.693, A4 0.575 to 0.646).
  - So stage A still describes a fixed budget, not converged agents. That matters most at
    d = 16.

**Oscillation:** this is per seed, averaged per arm.

| arm | d = 16 window SD / swing rate | d = 32 | d = 48 |
|---|---|---|---|
| A3 goal-adjacent | 0.265 / 0.27 | 0.351 / 0.33 | 0.400 / 0.37 |
| A4 full-route | 0.257 / 0.24 | 0.315 / 0.29 | 0.346 / 0.33 |
| A5 matched-count | 0.263 / 0.25 | 0.312 / 0.29 | 0.360 / 0.34 |
| A1 HER | 0.241 / 0.20 | 0.296 / 0.21 | 0.302 / 0.22 |

- **The columns:** window SD is the SD of reach over iterations 91–100. Swing rate is the share
  of consecutive changes, over iterations 1–100, of at least 0.5.
- **The pattern:**
  - The greedy policies still flip between reaching from most starts and from few. At d = 48,
    about a third of consecutive evaluations of the persistent arms swing by at least 0.5.
  - Oscillation grows with diameter.
  - A3 oscillates slightly more than A4 at d = 32 and 48.
- **Consequence:** A3 and A4 reach similar average levels by different paths. A4 is steadier;
  A3 swings more.
- **Single final evaluation:** this is why it is not informative (next section).

## 4. Other secondary results

These are descriptive, with no multiplicity correction.

**Single final evaluation (after iteration 100):**
- **H1:** not equivalent at any D. The differences are +0.023, −0.023 and −0.027, with 95% CIs
  of ±0.08 to ±0.10 that include 0, so the registered reading on this metric is inconclusive. That is as planned:
  `pilot.md` section 6 put its power near zero.
- **H3:** significant only at d = 16 (+0.141).
- **H4:** all 12 contrasts significant.

**The originally registered 60-iteration window (iterations 51–60):**
- **H1:** equivalent at all three D (+0.038, −0.015, −0.039).
- **H2:** A4 cheaper at d = 32 (0.951) and 48 (0.970), not at 16 (1.011).
- **H3:** significant at all three D (+0.102, +0.071, +0.067).
- **H4:** all 12 contrasts significant.
- So the registered 60-iteration experiment would have given the same H1 and H4 verdicts.

**A3-native** (the thesis sampler, no fill):
- vs A4: +0.005 [−0.030, +0.039] at d = 32 and −0.028 [−0.066, +0.011] at d = 48. TOST
  unadjusted p < 0.001 at both, so it is equivalent within ±0.10.
- vs A3: +0.021 and −0.019, both CIs including 0.
- So the expert-share choice does not change the A3 vs A4 result.

**d = 6** (descriptive only: about 6–7.5 mean degree, so a denser graph):
- A3 0.898, A4 0.818, A3 − A4 +0.080 [+0.050, +0.110]. That is not equivalent: the 90% CI
  reaches 0.105.
- Full routes do not beat cold start here (−0.005), and goal-adjacent transitions do (+0.075).

**HER (A1) against the demonstration arms** (paired t, unadjusted):
- **d = 16:** HER matches A3 (−0.007) and is above A4 (+0.041).
- **d = 32 and 48:** it falls below A3 and A4, by −0.041 and −0.057 at d = 32, and by −0.086
  and −0.094 at d = 48.
- **Against the rerun:** HER reached the goal in 15/30 runs at d = 48 there, the most of any arm.
  On held-out reach with 60 seeds it sits below every persistent arm at d = 48.

**Reach within 1,000 steps:** identical to reach within 300 steps, to three decimals, in every
cell. Reached routes finish well within 300 steps; the step limit does not bind.

**Trained-query reach on the final training state** (Wilson 95% CI, n = 60):
- At d = 48: A3 0.35, A4 0.38, A5 0.40, A1 0.40, A0 0.00, A2 0.00.
- With these CI widths (about ±0.12) this single-state metric does not separate the
  demonstration arms.

## 5. What this does and does not show

**Supported, within this design:**
- On F1 lattices up to diameter 48, a fixed 20,000-episode budget, and this agent, persistent
  goal-entering transitions alone give held-out reach equivalent to full solver routes within
  ±0.10.
- The goal-entering transition carries more than an equal number of other labelled route
  transitions, at d = 16 and 32.
- Full routes add modest route-cost savings and faster early learning at larger diameters.

**Limits:**
- **The margin:** ±0.10 is about 20% of the reach levels at d = 32 and 48 (about 0.47–0.53).
  Smaller differences, such as A4's early speed advantage, are within it.
  - The point estimates at d = 32 and 48 are close to zero (−0.016 and −0.008). Their 90% CIs
    lie within ±0.05, so the equivalence would also hold at that tighter margin.
  - That is a post hoc observation, not a registered test.
- **The budget:** a fixed budget. Learning at d = 16 was still rising.
- **d = 48:** every instance is the bare lattice, so d = 48 is close to repeated runs on one
  topology.
- **d = 6:** confounded by degree.
- **A5** still carries goal information through its labels, so H3 is not goal signal against no
  goal signal.
- **Policies oscillate strongly.** The windowed primary metric handles this. But any single
  snapshot of these agents, as in the thesis metric and the final evaluation, is unreliable.
- **Scope:** one graph family (F1), one agent and one reward. Nothing here is tested beyond
  d = 48 or on other families.

## 6. Questions stage B could address

Stage B is not covered by this registration. It needs approval and a dated amendment.
- **Larger diameters or a longer budget:** to test whether the falling A3 − A4 trend continues
  past d = 48. The trend slope here is the only evidence on that.
- **Other graph families:** to separate diameter from lattice structure, given that d = 48 is
  only the bare lattice.
- **Why A3 catches up:** A4's early speed advantage and A3's catch-up could be checked with value
  diagnostics on the existing units (descriptive).

## Files

| File | Content |
|---|---|
| `results/stage_a/analysis.json` | every number, including per-seed values and curves |
| `results/stage_a/analysis_summary.md` | tables written by the runner |
| `results/stage_a/analysis_run.log` | the runner's output |
| `results/stage_a/units/`, `units.sha256` | 1,560 unit files and their manifest |
| `results/stage_a/run.log` | driver log, including the two pause notes |
| `reports/figures/m3_curves.png` | learning curves per arm and diameter |
| `reports/figures/m3_contrasts.png` | H1, H3 and H4 contrasts with CIs |

![contrasts](figures/m3_contrasts.png)

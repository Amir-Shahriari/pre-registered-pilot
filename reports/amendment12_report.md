# Amendment 12 report: implementation pilot of two external baselines (RLPD-style, JSRL-style)

**Commits:**
- design and code: `f0d6338`;
- instances: `e2d20c0`;
- registration: `19a3833`;
- units: `d8507d3` (100 units and 100 weight files, with manifests);
- summary, run once: `018ab84` (run at `d8507d3`).

All numbers come from `results/baselines_pilot/analysis.json` and `analysis_summary.md`, except
the pause-corrected costs. Those follow the rule fixed in the units commit message before the
summary was run.

This is an implementation pilot. Every number is descriptive: there are no hypothesis tests, and
none of this is a confirmatory claim. Each cell has 10 seeds. They are new seeds that no
registered test uses: F2 seeds 180–189, and F3 seed indices 200–209, which are new road places.

## Bottom line

| Baseline | (a) completes | (b) mean reach > 0.10 in a cell | (c) cost × A4, pooled (registered / pause-corrected) | (d) not degenerate | Decision |
|---|---|---|---|---|---|
| RLPD-GE (B1) | yes, 20/20 | yes (F3 0.521; F2 0.109) | 1.22 / 1.59 | yes | **enters Paper 1** |
| RLPD-FR (B2) | yes, 20/20 | yes (F3 0.628; F2 0.331) | 1.31 / 1.85 | yes | **enters Paper 1** |
| JSRL (B3) | yes, 20/20 | yes (F3 0.552; F2 0.165) | 0.97 / 0.93 | yes | **enters Paper 1** |

1. **All three baselines can be adapted, learn and are affordable.**
   - Every unit finished without errors.
   - Every arm has learned something by the end in both cells: no unit's held-out reach stayed at
     0 throughout.
   - RLPD costs about 1.6–1.9× an A4 unit and JSRL about 0.9×, well inside the 3× limit.
   - Settings for Paper 1 are the registered ones:
     - RLPD: 50/50 symmetric sampling, LayerNorm Q head, 10 heads with target subset 1,
       gradient steps × 1.5, one-step demonstrations, no margin loss.
     - JSRL: A* guide; H1 = the guide's mean solve length; 10 stages; moving average over 5
       evaluations; 5% tolerance; guided steps stored as online data, with no demonstration pool.
2. **RLPD with full routes matches or slightly exceeds A4. RLPD with goal-entering content does
   not.**
   - RLPD-FR against A4: +0.053 in F2 (0.331 against 0.278) and +0.002 in F3.
   - RLPD-GE against A4: −0.169 in F2 and −0.105 in F3. RLPD-GE is close to A3 in both cells
     (−0.037 and +0.030).
   - So the full-route against goal-entering ordering from the main study holds under a second,
     independently published replay recipe. With 10 seeds this is a description, not a test.
3. **JSRL sits between A3 and A4.**
   - F2: 0.165 (A3 0.146, A4 0.278).
   - F3: 0.552 (A3 0.491, A4 0.626).
4. **RLPD-GE passes (b) through F3 alone.** Its F2 mean of 0.109 is just above the floor, and its
   F2 bootstrap CI [0.054, 0.164] includes values below it. The decision does not depend on F2.

## Pilot table (descriptive)

Held-out reach, mean over iterations 91–100. CIs are bootstrap 95% (10,000 resamples). "Train s"
is the registered train_s per unit. Cost is train_s relative to A4 over the same seeds, and the
corrected column removes the pause (section "Surprises").

| Cell | Arm | Units | Mean reach [95% CI] | − A4 | − A3 | Train s/unit | Cost × A4 (registered) | Cost × A4 (pause-corrected) |
|---|---|---|---|---|---|---|---|---|
| F2, d = 32 | A3 (reference) | 10 | 0.146 [0.055, 0.258] | −0.132 | — | 1365 | 0.93 | 0.93 |
| F2, d = 32 | A4 (reference) | 10 | 0.278 [0.206, 0.367] | — | +0.132 | 1468 | 1.00 | 1.00 |
| F2, d = 32 | RLPD-GE | 10 | 0.109 [0.054, 0.164] | −0.169 | −0.037 | 2350 | 1.60 | 1.60 |
| F2, d = 32 | RLPD-FR | 10 | 0.331 [0.250, 0.422] | +0.053 | +0.185 | 2707 | 1.84 | 1.84 |
| F2, d = 32 | JSRL | 10 | 0.165 [0.090, 0.252] | −0.113 | +0.019 | 1369 | 0.93 | 0.93 |
| F3, d = 16 | A3 (reference) | 10 | 0.491 [0.362, 0.603] | −0.135 | — | 5353 | 0.98 | 0.90 |
| F3, d = 16 | A4 (reference) | 10 | 0.626 [0.520, 0.733] | — | +0.135 | 5456 | 1.00 | 1.00 |
| F3, d = 16 | RLPD-GE | 10 | 0.521 [0.362, 0.664] | −0.105 | +0.030 | 6083 | 1.11 | 1.58 |
| F3, d = 16 | RLPD-FR | 10 | 0.628 [0.516, 0.725] | +0.002 | +0.137 | 6381 | 1.17 | 1.86 |
| F3, d = 16 | JSRL | 10 | 0.552 [0.459, 0.641] | −0.075 | +0.060 | 5366 | 0.98 | 0.92 |

F2 had finished before the pause, so its registered and corrected costs are the same. F3's
registered train_s per unit includes the pause for 30 of 50 units.

## Learning curves and arm details (descriptive)

Cell-mean held-out reach at iterations 10, 50 and 100, with the maximum over the run:

| Cell | A3 | A4 | RLPD-GE | RLPD-FR | JSRL |
|---|---|---|---|---|---|
| F2 | 0.01 / 0.10 / 0.17 (max 0.27) | 0.03 / 0.19 / 0.28 (0.41) | 0.00 / 0.05 / 0.14 (0.22) | 0.03 / 0.22 / 0.27 (0.48) | 0.00 / 0.12 / 0.12 (0.29) |
| F3 | 0.05 / 0.43 / 0.38 (0.68) | 0.08 / 0.35 / 0.52 (0.76) | 0.09 / 0.30 / 0.46 (0.67) | 0.30 / 0.41 / 0.56 (0.86) | 0.08 / 0.15 / 0.55 (0.70) |

- **RLPD:**
  - Demonstrations fill 50% of every batch, against 30% for A3/A4.
  - The final demonstration pools match the references' pools (F2: 61 for GE, 2,548 for FR; F3:
    74 and 1,370). So the two RLPD arms differ from A3/A4 only in the RLPD recipe.
  - RLPD-FR rises fastest early in F3 (0.30 at iteration 10, against 0.08 for A4).
- **JSRL curriculum:**
  - F2: H1 = 35–43 steps. Only 2 of 10 units reached h = 0, both at iteration 45. The others
    ended at h = 4–26.
  - F3: H1 = 16–20. 4 of 10 units reached h = 0, at iterations 69–98. The others ended at
    h = 2–11.
  - The guide's share of training steps fell from 0.56 to 0.21 in F2 and from 0.68 to 0.13 in F3
    over the run.
  - Held-out evaluation always uses the learner alone, without the guide. JSRL's reach is
    therefore the learner's, even where training still had a guided prefix.

## Surprises

1. **The investigator's pause is inside the registered cost measure for F3.**
   - The driver was suspended 2026-12-06 from 20:55:22 to 22:56:59 local (7,297 s), after F2 had
     finished.
   - The 30 F3 units in flight each carry the pause in train_s, as one iteration that is
     7,282–7,296 s too long.
   - Every arm's first-wave units were paused alike, so the same constant was added to numerator
     and denominator. That pulls every ratio towards 1: registered RLPD-GE 1.22 against 1.59
     corrected, and JSRL 0.97 against 0.93.
   - The correction rule was fixed in the units commit before the summary was run, and was
     computed from timings only. Every ratio is under 3× either way, so no decision depends on
     the pause.
   - For the cost of a Paper 1 design, use the corrected ratios. They agree with the dev timings
     (RLPD 1.6–2.0×, JSRL 0.8–0.9×).
2. **The registered summary crashed after writing its outputs.**
   - The Windows console's cp1252 encoding cannot print "−" (U+2212).
   - `analysis.json` and `analysis_summary.md` were complete. They were committed unchanged, and
     the summary was not rerun.
   - A later fix should print with UTF-8 output. It changes no number.
3. **JSRL rarely finished its curriculum in 100 iterations, especially in F2** (2 of 10 units).
   - The paper's rule advances only when the moving average of evaluation scores holds within 5%
     of the best so far.
   - One greedy evaluation episode per iteration (deviation D-J5) makes that score noisy, so
     stages are held for longer.
   - If JSRL is in Paper 1, its row should report the final h. A sensitivity variant with more
     evaluation episodes would also help, if budget allows.
4. **RLPD-GE's F2 reach sits at the floor.** Goal-entering content gives a 61-transition pool on
   F2. At 50% of each batch, RLPD replays that pool very often, and it does not help: RLPD-GE is
   at or below A3 in F2.
5. **The F3 pilot places are easier than stage B's.** A4 reaches 0.626 here. These are smaller
   towns that could not host a d = 48 ball. Comparisons are within the cell, but the F3 levels
   should not be read against stage B's.
6. **No implementation surprises during the runs.** A3 and A4 behaved as references should: the
   same row layout, and amendment 8's seed-60 units reproduced exactly before registration.

## What this decides, and what it does not

- RLPD-GE, RLPD-FR and JSRL all qualify for the Paper 1 plan with the settings above. Including
  them still needs Paper 1's own registration: fresh seeds, and its own tests and power.
- Paper 1 must not reuse F2 seeds 180–189 or the 10 pilot places (F3 seed indices 200–209), or
  must say that it does.
- Nothing here bears on any confirmatory claim of the earlier amendments.

# Stage B priority 1 report: F2 (random geometric) and F3 (OSM roads)

**Pre-registration:** amendments 2–4.

**Units:**
- F2 and F3: 900 each, run at `c82d53b`.
- F3 at the thesis perturbation rates: 80, run at `bd63025`.

**Analyses:** each ran once, from a clean tree:
- F2: `7f135f3` → `ad2710d`;
- F3: `ad2710d` → `ea33787`;
- sensitivity: `ea33787` → `7edf69a`.

**Outputs:**
- `results/stage_b_f2/analysis_summary.md`;
- `results/stage_b_f3/analysis_summary.md`;
- `results/stage_b_f3_thesis/analysis_summary.md`;
- figures in `reports/figures/stage_b_f{2,3}_*.png`.

**Comparison:** F1 numbers are from stage A (`reports/m3_report.md`).

## Bottom line

**The stage A result does not replicate on random geometric or road graphs beyond the shortest
diameter.** On F1, goal-adjacent transitions (A3) matched full routes (A4) at every diameter. On
F2 and F3, A3 is below A4 in all six cells, with every 95% CI excluding 0:

| d | F1 (stage A) | F2 | F3 |
|---|---|---|---|
| 16 | +0.048, equivalent | −0.035, **equivalent** | −0.079, not equivalent |
| 32 | −0.016, equivalent | −0.128, not equivalent | −0.104, not equivalent |
| 48 | −0.008, equivalent | −0.085, not equivalent | −0.050, "equivalent" at the floor (see below) |

Table entries are A3 − A4 held-out reach. The equivalence test is TOST at ±0.10 with Holm.

**F3 at d = 48: the registered reading is "equivalent", but it is a floor artefact.**
- **Reach:** A3 reaches 0.001 and A4 0.051. Both are below the 0.10 margin, so the test passes
  almost by construction.
- **A3 adds nothing:** A3 is no better than learning from scratch (A3 − A0 = 0.001, p = 0.18).
- **The difference is real:** A4 − A3 is reliably positive (95% CI 0.030 to 0.070).
- **The record:** the main analysis was registered without a floor guard, so "equivalent" stands
  in the record. It is not evidence for the goal-reaching-signal account. Amendment 4 added
  that guard for the sensitivity arm only.

**The goal-entering transition does not beat other transitions on these graphs (H3 does not
replicate).**
- **F1:** A3 beat A5 (one non-final transition per route) at d = 16 and 32.
- **F2:** no difference at d = 16 and 32, and A3 below A5 at d = 48.
- **F3:** A3 is below A5 at every diameter (−0.047, −0.071, −0.022; all p < 0.05 after Holm).

**Persistence replicates (H4).**
- **The contrasts:** A3 and A4 beat both learning from scratch (A0) and pretrain-once (A2) in 22
  of 24 contrasts.
- **The exceptions:** A3 at F3 d = 48, which is at zero.
- **Without persistent demonstrations:** both families reach essentially nothing at d = 32 and 48
  (A0 and A2 at 0.001 or less).

**Full routes give cheaper routes where it can be tested (H2).**
- **d = 16:** A4 / A3 = 0.945 on F2 and 0.964 on F3.
- **F2 d = 32:** 0.892.
- **d = 48:** too few seeds reach the goal: F2 has 11 seeds and the result is not significant;
  F3 has none, so it was not tested.

**The F3 sensitivity arm says the halving did not create F3's A3 < A4 result.**
- **d = 16:** at the thesis rates the gap widens, from −0.057 to −0.181. The change is −0.124,
  95% CI [−0.215, −0.033]. The reading is "dependent on the perturbation rate", and the
  dependence runs against A3.
- **d = 48:** uninformative (A3 0.000, A4 0.011).

**Robustness:** the sign-flip test agreed with the paired t on every H1 test in both families.

## 1. What ran

- **Priority 1:** amendment 2 (F2, F3) and amendment 3 (the F3 thesis-rate arm).
- **Units:**
  - F2 and F3 each ran 5 arms (A0, A2, A3, A4, A5) × 3 diameters × 60 seeds, for 900 units
    each.
  - The thesis-rate arm ran A3 and A4 × d = 16, 48 × 20 seeds, for 80 units.
- **Hardware:** CPU, 31 workers. Summed unit time was 325 h (F2), 226 h (F3) and 20 h
  (thesis-rate arm).
- **Interruptions:**
  - F2 was paused once at the investigator's request (796 of 900 units) and resumed with the same
    command. Units in progress at the pause were rerun from scratch.
  - No unit failed in F2 or F3.
- **The thesis-rate arm crashed at its first unit under `c82d53b`:**
  - The cause: the pre-seed fallback was capped at 20 perturbation states. At the thesis rates,
    seeds 16 and 24 at d = 48 first have a solver route in states 29 and 41.
  - Amendment 4 raised the cap to 200 for this arm and added a floor guard. It was committed and
    pushed before any stage B outcome was read, and the 80 units then ran without failure.
- **Accepting the F2 and F3 units:** amendment 4 changed registered files. So the F2 and F3 units
  were accepted through `prereg/accepted_prior.yaml`, which requires:
  - an exact match to the `c82d53b` registration;
  - every change since to be declared.
  Each analysis records this: 900 of 900 units ran under the earlier registration.

**The graphs grow with diameter** (amendment 3, section 3). F1 holds 625 nodes at every d. F2
grows from about 150 to 530 to 1,200 nodes, and F3 from about 110 to 480 to 1,180. So in F2 and F3,
diameter and size change together.

## 2. Primary results

**Primary metric:** held-out reach per seed, averaged over the evaluations after iterations 91–100.
Analyses are paired over 60 seeds, with Holm correction within each family.

### H1: A3 vs A4, equivalence within ±0.10

| family | d | A3 | A4 | A3 − A4 [95% CI] | 90% CI | p_TOST (Holm) | registered reading |
|---|---|---|---|---|---|---|---|
| F2 | 16 | 0.606 | 0.642 | −0.035 [−0.069, −0.002] | [−0.063, −0.008] | 0.0004 | goal-reaching signal (equivalent) |
| F2 | 32 | 0.181 | 0.309 | −0.128 [−0.168, −0.088] | [−0.161, −0.094] | 0.91 | route knowledge needed |
| F2 | 48 | 0.013 | 0.098 | −0.085 [−0.105, −0.066] | [−0.102, −0.069] | 0.14 | route knowledge needed |
| F3 | 16 | 0.472 | 0.551 | −0.079 [−0.119, −0.040] | [−0.112, −0.046] | 0.29 | route knowledge needed |
| F3 | 32 | 0.050 | 0.155 | −0.104 [−0.137, −0.072] | [−0.131, −0.077] | 0.60 | route knowledge needed |
| F3 | 48 | 0.001 | 0.051 | −0.050 [−0.070, −0.030] | [−0.067, −0.033] | <0.0001 | goal-reaching signal (equivalent) |

**Diameter trend in A3 − A4:**

| family | slope per hop [95% CI] | p |
|---|---|---|
| F2 | −0.0016 [−0.0030, −0.0001] | 0.035 |
| F3 | +0.0009 [−0.0005, +0.0023] | 0.20 |

F3's slope is pulled toward 0 by the floor at d = 48. Size grows with D, so neither trend is an
effect of diameter alone.

**Near the floor at d = 48:**
- **F2:** A4 reaches 0.098 and A3 0.013, so both are below the margin. TOST fails narrowly: the
  90% CI's lower end is −0.102.
- **F3:** both arms are lower still, and TOST passes.

The TOST verdicts at d = 48 therefore say little about the mechanism in either family. What they
do show is that A4 > A3 with CIs that exclude 0.

### H2: route cost, A4 / A3

| family | d | seeds used | ratio [95% CI] | p (Holm) |
|---|---|---|---|---|
| F2 | 16 | 60 | 0.945 [0.915, 0.976] | 0.002 |
| F2 | 32 | 49 | 0.892 [0.837, 0.951] | 0.002 |
| F2 | 48 | 11 | 0.854 [0.711, 1.025] | 0.08 |
| F3 | 16 | 59 | 0.964 [0.944, 0.985] | 0.002 |
| F3 | 32 | 15 | 0.984 [0.862, 1.123] | 0.79 |
| F3 | 48 | 0 | not tested (< 10 seeds) | |

### H3: goal end, A3 vs A5

| family | d | A3 | A5 | A3 − A5 [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| F2 | 16 | 0.606 | 0.616 | −0.010 [−0.048, 0.028] | 1.00 |
| F2 | 32 | 0.181 | 0.186 | −0.005 [−0.049, 0.038] | 1.00 |
| F2 | 48 | 0.013 | 0.032 | −0.019 [−0.031, −0.006] | 0.016 |
| F3 | 16 | 0.472 | 0.519 | −0.047 [−0.092, −0.002] | 0.042 |
| F3 | 32 | 0.050 | 0.121 | −0.071 [−0.101, −0.041] | <0.0001 |
| F3 | 48 | 0.001 | 0.024 | −0.022 [−0.037, −0.007] | 0.009 |

On F1, A3 − A5 was +0.095, +0.064 and +0.034. On F2 and F3 the sign is reversed or the difference
is null.

### H4: persistence

| family | d | A0 | A2 | A3 | A4 | significant contrasts (of 4) |
|---|---|---|---|---|---|---|
| F2 | 16 | 0.263 | 0.275 | 0.606 | 0.642 | 4 |
| F2 | 32 | 0.001 | 0.001 | 0.181 | 0.309 | 4 |
| F2 | 48 | 0.000 | 0.001 | 0.013 | 0.098 | 4 |
| F3 | 16 | 0.032 | 0.118 | 0.472 | 0.551 | 4 |
| F3 | 32 | 0.000 | 0.001 | 0.050 | 0.155 | 4 |
| F3 | 48 | 0.000 | 0.000 | 0.001 | 0.051 | 2 (A4 only) |

## 3. F3 at the thesis perturbation rates (secondary, descriptive)

The arm uses 20 seeds, with the same instances and training seeds as the main F3 units. Tests are
unadjusted. The reading follows amendment 3, with amendment 4's floor guard.

| d | A3 / A4 at thesis rates | A3 − A4 [95% CI] | A3 − A4 at half rates | change [95% CI] | reading |
|---|---|---|---|---|---|
| 16 | 0.178 / 0.359 | −0.181 [−0.270, −0.092] | −0.057 [−0.113, −0.000] | −0.124 [−0.215, −0.033] | dependent on the perturbation rate |
| 48 | 0.000 / 0.011 | −0.011 [−0.021, −0.001] | −0.072 [−0.126, −0.017] | +0.060 [0.014, 0.107] | uninformative (both arms below 0.10) |

**How often the training query is solvable** (topology only, 200 states;
`results/stage_b_f3_thesis/query_solvability.json`):

| d | thesis rates, median [min–max] | half rates, median [min–max] |
|---|---|---|
| 16 | 0.34 [0.12–0.64] | 0.71 [0.34–0.95] |
| 48 | 0.10 [0.01–0.64] | 0.53 [0.20–0.92] |

At d = 48 and the thesis rates, the training goal cannot be reached in most iterations, which is
why both arms are at the floor.

**What this means for the halving:**
- Halving made F3 easier.
- It did not make A3 look worse than A4; at d = 16, the full rates make A3's deficit larger.
- So F3's "A3 below A4" result is conservative with respect to the rate choice.

## 4. Learning curves

See `reports/figures/stage_b_f2_curves.png` and `stage_b_f3_curves.png`.

- **F2 at d = 16:** the demonstration arms level off near 0.6 in the second half of training. A3
  and A4 get there by about iteration 50; A5 gets there later.
- **F3 at d = 16:** the A3, A4 and A5 curves are still rising at iteration 100. F3's d = 16 result
  is therefore read at a budget where training has not converged.
- **At d = 32 and 48 in both families:** A4 separates from A3 early and stays above it.

## 5. What this does and does not show

**Supported, within this design:**
- **Persistence (H4)** generalises to random geometric and real road graphs. Demonstrations kept in
  replay are what make any learning possible at d ≥ 32 at this budget; one-off pretraining does
  not.
- **Full routes give cheaper routes (H2)** wherever enough seeds reach the goal to test it.
- **On F2 at d = 16** (about 150 nodes), goal-adjacent transitions match full routes, as on F1.

**Not supported:**
- **The goal-reaching-signal account (H1)** does not hold on F2 at d ≥ 32 or on F3 at any tested
  d. There, full routes carry information that goal-adjacent transitions alone do not supply at
  this budget.
- **"The goal end is what matters" (H3)** does not hold on F2 or F3. An equal number of other
  transitions from the same routes does as well (F2) or better (F3).

**Why F1 and F2/F3 differ is not established by this design.** Candidates:

| Candidate | What differs |
|---|---|
| Graph size | F2 and F3 reach about 1,200 nodes at d = 48, against 625 on F1. |
| Fixed training budget | F3 is still learning at d = 16. |
| Local structure | Degree-2 road chains; random geometric clustering. |
| Lower goal reachability under perturbation | Training query solvable in a median of 0.53 of states at F3 d = 48 (half rates), against about 0.85–0.97 goal reachability on F1. |

The depth axis (priority 2) runs on F1 only. It will not separate these candidates.

**For the Paper 1 claim and the proposal pitch (section 3a):**
- **Claims that no longer hold as stated:** 2 ("goal-reaching signal is enough for reach") and 3
  ("the goal end is what matters"). Both hold on F1 only.
- **Claims that generalise:** claim 1 (rescue by persistence) and claim 4 (full routes buy cheaper
  routes).
- **Scope:** the pitch says "Scope until then: one synthetic graph family". That scope note is
  now the operative limit on claims 2 and 3. The pitch has not been changed.

## 6. Not done

- **Priority 2 (depth, F1):** queued until the investigator approves.
- **No analysis beyond the registered ones was run.**

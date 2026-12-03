# Amendment 10 report: embedding measures with saved weights (F2 and F1-S, d = 32, L = 2, 4, 8)

**Commits:**
- design and code: `936faf4`, `4c17fce` (60 seeds);
- instances: `f8785a0` (F2), `c31dbc8` (F1-S);
- registration: `4ab665c` (SHA256SUMS: 143 files);
- units: `9cbd377` (720 units and 720 weight files, with manifests);
- analysis, run once: `7946dc9`.

All numbers come from `results/followup_embed/analysis.json` and `analysis_summary.md`.

## Bottom line

| Prediction | Reading |
|---|---|
| **P1:** σ higher on F1-S than on F2, at each L | **mixed** (supported at L = 8 only) |
| **P2:** κ decreases with L, in each family | **not confirmed** (flat on F2; on F1-S it *increases*, significantly) |
| **P3:** A3-vs-A4 CKA higher on F1-S than on F2, at each L | **confirmed** (all three L) |

1. **The two arms' representations differ more on random geometric graphs than on lattices,** at
   every depth (P3). On both families they also grow apart as depth increases (descriptive).
2. **Within-shell similarity (σ) separates the families only at L = 8** (g 1.35). At L = 2 the
   difference has the predicted sign but misses the Holm threshold (adjusted p 0.052). At L = 4
   there is no difference.
3. **The goal does not become less distinctive in the embeddings as depth increases** (P2). On
   F2, where the gap widens with depth, κ is flat. On F1-S it rises.
4. **The sanity check holds:**
   - all six new gaps have amendment 8's direction;
   - F2's gap again widens with depth: +0.035 [0.015, 0.057] per doubling, against amendment 8's
     +0.027.
5. **The power limits apply.** At 60 seeds per family, "not confirmed" and "mixed" cannot rule out
   effects smaller than g ≈ 0.52 (P1, P3) or d_z ≈ 0.37 (P2) at α = 0.05. Against the strictest
   Holm level, the limits are 0.66 and 0.48. Each reading below states the limit that applies.

## Caveats that apply to every measure

- **The node features include the coordinates.** The agent's node inputs are the normalised
  coordinates, the active flag and the node penalty (`src/qwarm/env/pyg_adapter.py`). So every
  embedding carries position information from the input itself, not only what message passing
  computes from topology.
  - σ and CKA partly reflect how the encoder maps coordinates.
  - κ measures how atypical the goal node's embedding is, given its coordinates and local
    structure.
- **The embeddings do not depend on the query.** The goal is not a node feature; it enters only
  the Q head. So:
  - "on held-out queries" means "on the evaluation state on which the held-out queries were
    evaluated";
  - κ cannot measure how much goal information survives message passing, because no goal
    information is in the input. A flat or rising κ says nothing for or against the dilution
    account. That account needs the goal in the input, which is the subject of the amendment 11
    draft.
- **Both arms of each seed were measured on the same evaluation state** in all 360 seed-cells
  (`same_eval_state` = 1.0). CKA used the nodes common to both: about 517 per seed on F2, about
  502 on F1-S.
- **The investigator paused the run for about 3 hours during the F1-S L = 8 cell** (2026-12-02
  23:14 to 2026-12-03 02:19 local).
  - The processes were suspended and then resumed, not restarted, so no unit was discarded or
    rerun.
  - Only the recorded wall times include the pause, and no analysis uses them.

## 1. P1: σ (mean within-shell cosine similarity), F1-S − F2

Welch, two-sided. CI: bootstrap 95% of the mean difference (10,000 resamples, seed 20261203).
Holm over all 8 tests.

| L | F1-S | F2 | difference [95% CI] | Hedges' g | p | Holm p | supports |
|---|---|---|---|---|---|---|---|
| 2 | 0.697 | 0.672 | +0.025 [0.005, 0.044] | 0.44 | 0.017 | 0.052 | no |
| 4 | 0.614 | 0.612 | +0.002 [−0.022, 0.027] | 0.03 | 0.86 | 1 | no |
| 8 | 0.710 | 0.616 | +0.094 [0.070, 0.119] | 1.35 | 1.5 × 10⁻¹¹ | 1.2 × 10⁻¹⁰ | **yes** |

**Reading: mixed.**
- **L = 8:** a large, clear difference in the predicted direction.
- **L = 2:** the predicted sign, and the unadjusted CI excludes 0. But g 0.44 is below the
  smallest effect this design detects reliably (0.52 at α = 0.05), and the test misses after
  Holm.
- **L = 4:** no difference (g 0.03). The CI rules out differences larger than about 0.027.
  Effects below g ≈ 0.52 cannot be ruled out in general, but this estimate sits near 0.
- **Not monotone in L.** σ falls from L = 2 to L = 4 in both families. It then rises again on
  F1-S only (0.614 → 0.710), while F2 stays flat (0.612 → 0.616).

## 2. P2: κ (goal distinctiveness), slope per doubling of L

Per-seed slope of κ on log₂ L, then a one-sample t-test, two-sided. CI: bootstrap of the mean
slope.

| family | κ at L = 2 / 4 / 8 | mean slope [95% CI] | d_z | p | Holm p | supports |
|---|---|---|---|---|---|---|
| F2 | 1.354 / 1.357 / 1.360 | +0.003 [−0.019, 0.024] | 0.03 | 0.81 | 1 | no |
| F1-S | 1.496 / 1.416 / 1.597 | +0.051 [0.022, 0.078] | 0.46 | 0.0008 | 0.004 | no: **significant, opposite sign** |

**Reading: not confirmed.**
- **F2:** κ is flat. The CI rules out a decrease larger than about 0.02 per doubling, about 1.4%
  of κ. So the limit d_z ≈ 0.37 is not the binding one here: the estimate is precise and near 0.
- **F1-S:** κ *rises* with depth, and significantly after Holm, so this counts against the
  prediction rather than as support. The rise is not monotone: κ dips at L = 4 and rises at
  L = 8.
- **Descriptive, per arm:** κ is higher under A3 than under A4 in all six cells (A3 − A4 between
  +0.08 and +0.25). The goal is more atypical in the embeddings of goal-adjacent-trained
  networks.
- **The caveat above applies with full force.** κ here reflects coordinates and local structure,
  not goal information that message passing has diluted.

## 3. P3: linear CKA between the A3 and A4 embeddings, F1-S − F2

| L | F1-S | F2 | difference [95% CI] | Hedges' g | p | Holm p | supports |
|---|---|---|---|---|---|---|---|
| 2 | 0.918 | 0.880 | +0.038 [0.011, 0.066] | 0.49 | 0.008 | 0.032 | **yes** |
| 4 | 0.861 | 0.780 | +0.081 [0.049, 0.113] | 0.88 | 4.7 × 10⁻⁶ | 3.3 × 10⁻⁵ | **yes** |
| 8 | 0.690 | 0.601 | +0.089 [0.051, 0.127] | 0.83 | 1.1 × 10⁻⁵ | 6.7 × 10⁻⁵ | **yes** |

**Reading: confirmed.** All three tests support it.
- On lattices, the two demonstration arms produce more similar representations than on random
  geometric graphs. The difference grows from L = 2 (g 0.49) to L = 4 and 8 (g 0.83–0.88).
- **Descriptive:** CKA falls with depth in both families: F2 0.88 → 0.78 → 0.60; F1-S 0.92 →
  0.86 → 0.69. Deeper networks trained on the two arms diverge more.

## 4. Sanity: the gaps replicate amendment 8's direction (report only, no test)

Gap = A4 − A3 on held-out reach, mean over iterations 91–100.

| cell | A3 | A4 | gap [95% CI] | amendment 8 gap | same direction |
|---|---|---|---|---|---|
| F2, L = 2 | 0.168 | 0.290 | 0.121 [0.087, 0.156] | 0.116 | yes |
| F2, L = 4 | 0.158 | 0.334 | 0.176 [0.138, 0.212] | 0.167 | yes |
| F2, L = 8 | 0.146 | 0.338 | 0.192 [0.150, 0.234] | 0.171 | yes |
| F1-S, L = 2 | 0.562 | 0.571 | 0.010 [−0.022, 0.042] | 0.012 | yes |
| F1-S, L = 4 | 0.519 | 0.519 | 0.001 [−0.034, 0.037] | 0.046 | yes (nominally) |
| F1-S, L = 8 | 0.404 | 0.463 | 0.059 [0.025, 0.093] | 0.049 | yes |

- **Gap slope per doubling:** F2 +0.035 [0.015, 0.057], against amendment 8's +0.027. F1-S
  +0.025 [0.001, 0.048].
- **F2 replicates closely on new instances** (seeds 120–179), with gaps within about 0.02 of amendment
  8's at every L.
- **F1-S at L = 4:** the gap is essentially 0 (0.001), against amendment 8's 0.046. It counts as
  "same direction" only because 0.0005 > 0. Both CIs are wide, and the sanity check is not a
  test.

## 5. Exploratory: the measures against the gap (no readings)

**Within cells** (Spearman over 60 seeds; no correction across the 18 correlations; for
orientation, |ρ| ≥ 0.25 is roughly p < 0.05 uncorrected):

| cell | ρ(σ, gap) | ρ(κ, gap) | ρ(CKA, gap) |
|---|---|---|---|
| F2, L = 2 | +0.24 | +0.07 | −0.30 |
| F2, L = 4 | +0.17 | +0.18 | −0.15 |
| F2, L = 8 | +0.34 | +0.27 | −0.26 |
| F1-S, L = 2 | +0.21 | +0.39 | +0.08 |
| F1-S, L = 4 | −0.03 | +0.01 | −0.02 |
| F1-S, L = 8 | +0.07 | +0.06 | +0.07 |

- **On F2, the patterns hold at every L:**
  - seeds whose two arms' representations diverge more (lower CKA) have larger gaps;
  - seeds with higher σ also have larger gaps. Across families the relation runs the other way:
    F1-S has the higher σ and the smaller gap.
- **On F1-S, the correlations are near 0,** except κ at L = 2.

**Across the 6 cell means:** ρ(σ, gap) −0.26, ρ(κ, gap) −0.54, ρ(CKA, gap) −0.60.
- With 6 points, none can be distinguished from 0.
- The family difference drives them: F1-S has the higher κ and CKA and the smaller gap at every L.

## 6. What this does and does not establish

**Established:**
- **The arms' representations diverge more on F2 than on F1-S** at every depth tested. Where the
  gap is large (F2), the representations differ more. Within F2, seeds with more divergence tend
  to have larger gaps (exploratory).
- **F2's depth widening of the gap replicates** on new instances.

**Not established:**
- **That reduced within-shell similarity drives the gap.** σ separates the families only at
  L = 8, and within F2 it correlates with the gap in the opposite direction.
- **Anything about goal-information dilution.** κ cannot test it here, because the goal is not
  in the input. The F2 κ is flat while the F2 gap widens with depth, so goal distinctiveness in
  the unmarked embeddings does not track the widening.
  - The amendment 11 draft (goal marker plus a zero-marker control) would test dilution directly.
  - Whether to register it is the investigator's decision. This report makes no change to it.

**Power:** every "not confirmed" or "mixed" component above leaves effects below g ≈ 0.52
(Welch) or d_z ≈ 0.37 (slope) open at α = 0.05. The exceptions are where the CI itself is
narrower (P1 at L = 4, P2 on F2).

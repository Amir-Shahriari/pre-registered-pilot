# Amendment 5 report: size-matched follow-up

**Pre-registration:** amendment 5 (`prereg/amendments/2026-11-27_size_matched_followup.md`), design
committed at `83b16c7`, registered at `64b9545` before any follow-up unit.

**Units** (run at `64b9545`, experiment mode, clean tree; committed with hash manifests at `823ae19`):
- F1-S, lattices at F2's node counts: 720 units in 31,023 s (8.6 h; 264 unit-hours).
- F3-L, road graphs at d = 16 with 200 iterations: 120 units in 7,503 s (2.1 h; 61 unit-hours).

**Analyses:** each ran once, from a clean tree:
- F1-S, readings (a) and (b): `823ae19` → `448b6e8`;
- F3-L: `448b6e8` → `f5231f3`;
- structural features (exploratory): `f5231f3` → `98fc53c`.

**Outputs:**
- `results/followup_f1_sized/analysis_summary.md`, `results/followup_f3_long/analysis_summary.md`,
  `results/followup_features/analysis_summary.md` (and the `analysis.json` beside each);
- figures `reports/figures/followup_f1s_gaps.png`, `followup_f1s_curves.png`,
  `followup_f3l_curves.png`.

**Reused units** (stage A F1, F2, F3, F3 thesis-rate) were read through their registered unit
manifests, byte for byte, and all are clean experiment units.

The gap is A4 − A3 in held-out reach (full routes minus goal-adjacent transitions), averaged per
seed over the last 10 evaluations. A positive gap means full routes reached more held-out starts.

## Bottom line

**Both structure and size widen the gap, and neither closes it on road graphs.**

1. **Structure (reading a): at d = 32, random geometric graphs open a larger gap than lattices
   of the same size.** The F2 gap is 0.128 and the size-matched lattice gap is 0.018: difference
   0.109 [0.056, 0.162], Holm p = 0.0002. At d = 16 no difference is detected (0.031 [−0.011,
   0.073]). At d = 48 the reading is uninformative: F2 is at the floor.
2. **Size (reading b): on lattices at d = 48, the gap grows from 625 to 1,225 nodes.** It is 0.008
   at 625 nodes (stage A) and 0.057 at 1,225 nodes: difference 0.049 [0.006, 0.092], p = 0.025. The
   change comes from A3 (−0.069 [−0.113, −0.026]); A4 holds (−0.020 [−0.061, 0.021]).
3. **On size-matched lattices, A3 stays equivalent to A4 within ±0.10 at every diameter.** At
   d = 48, though, A3 is significantly below A4 (−0.057 [−0.091, −0.024]): equivalent within the
   margin, not equal.
4. **Road graphs with a doubled budget: unresolved.** After 200 iterations A3 still trails A4 by
   0.061 [0.020, 0.102] and neither arm is still rising. The gap has shrunk by 0.019 since
   iteration 100, which is not significant ([−0.017, 0.055]). The remaining gap lies inside the
   ±0.10 margin (TOST p = 0.029). Under the registered rule this is neither "closes" nor "persists".
5. **Structural features do not explain the gap within a cell (exploratory).** Pooled
   correlations reach |ρ| ≈ 0.2–0.34, but almost all of that is between families. Within cells,
   with cell fixed effects, no structural feature has a CI excluding 0 (within-cell R² = 0.031).
   Prediction does not carry across families either.

| d | F1, 625 nodes (stage A) | F1-S, size-matched | F2 | F3 |
|---|---|---|---|---|
| 16 | −0.048 | 0.004 | 0.035 | 0.079 |
| 32 | 0.016 | 0.018 | **0.128** | 0.104 |
| 48 | 0.008 | **0.057** | 0.085 (floor) | 0.050 (floor) |

*Mean gap A4 − A3. F1-S has 144 / 529 / 1,225 nodes, matching F2. Only F2 against F1-S at the same
d (reading a) and F1 against F1-S at d = 48 (reading b) are registered comparisons; the other
contrasts are descriptive, because stage A's lattice used a different number of shortcuts.*

![Gap A4 − A3 by family and diameter](figures/followup_f1s_gaps.png)

## 1. What ran

- **F1-S:** square lattices of side 12, 23 and 35 (144, 529 and 1,225 nodes, F2's node counts at
  d = 16, 32 and 48), with chords added until the hop diameter is exactly D. All 180 instances hit
  their diameter exactly with 2–10 chords. Arms A0 (cold), A3 (goal-adjacent), A4 (full routes)
  and A5 (matched count), 60 seeds, 100 iterations, at the thesis perturbation rates (0.15 / 0.05).
  Everything else is as in stage A.
- **F3-L:** F3's d = 16 road instances read in place, arms A3 and A4, 60 seeds, 200 iterations
  instead of 100. Everything else is as in F3. The first 100 iterations of all 120 units reproduce
  the F3 units of the same seed and arm exactly, at every iteration (120 of 120).
- **Structural features:** six per instance, computed on all 820 instances (F1, F1-S, F2, F3, F3
  thesis-rate) before any follow-up outcome existed. They are articulation-point share, dead-end
  share, betweenness Gini, goal reachability under perturbation, goal degree and route cut
  vertices.

## 2. Primary readings

### (a) Structure: F1-S against F2 at the same node count and diameter

| d | F1-S A3 / A4 | F2 A3 / A4 | gap F1-S | gap F2 | gap F2 − gap F1-S [95% CI] | p (Holm) | reading |
|---|---|---|---|---|---|---|---|
| 16 | 0.728 / 0.732 | 0.606 / 0.642 | 0.004 | 0.035 | 0.031 [−0.011, 0.073] | 0.142 | no structure difference detected |
| 32 | 0.566 / 0.584 | 0.181 / 0.309 | 0.018 | 0.128 | 0.109 [0.056, 0.162] | 0.0002 | **structure: larger gap on F2** |
| 48 | 0.397 / 0.454 | 0.013 / 0.098 | 0.057 | 0.085 | 0.028 [−0.011, 0.067] | n/a | uninformative (floor) |

The registered secondary comparison of reach levels shows the same thing more starkly. At the same
node count and diameter, A4 reaches more held-out starts on lattices than on F2: +0.090 at d = 16,
+0.275 at d = 32 and +0.356 at d = 48 (all CIs exclude 0). Random geometric graphs are much harder
than lattices of the same size, for both arms, and hardest for A3.

### (b) Size: lattices of 625 against 1,225 nodes at d = 48

| cell | A3 / A4 | gap [95% CI] |
|---|---|---|
| F1, 625 nodes (stage A) | 0.466 / 0.474 | 0.008 [−0.019, 0.035] |
| F1-S, 1,225 nodes | 0.397 / 0.454 | 0.057 [0.024, 0.091] |

Gap difference (1,225 − 625): 0.049 [0.006, 0.092], p = 0.025. **Reading: size, larger gap at
1,225 nodes.** A3 loses 0.069 [0.026, 0.113] of reach with the larger lattice; A4 loses 0.020
[−0.021, 0.061], which is not significant.

## 3. Confirmatory tests on F1-S

| d | A0 cold | A3 | A4 | A5 | A3 − A4 [95% CI] | TOST p (Holm) | reading |
|---|---|---|---|---|---|---|---|
| 16 | 0.724 | 0.727 | 0.732 | 0.714 | −0.004 [−0.030, 0.021] | <0.0001 | equivalent |
| 32 | 0.037 | 0.566 | 0.584 | 0.528 | −0.018 [−0.054, 0.017] | <0.0001 | equivalent |
| 48 | 0.003 | 0.397 | 0.454 | 0.352 | −0.057 [−0.091, −0.024] | 0.0069 | equivalent |

- **H1 (A3 ≈ A4 within ±0.10):** equivalent at all three diameters, as on stage A's lattice. At
  d = 48 the difference itself excludes 0.
- **H2 (route cost, A4 / A3):** full routes give 6–8% cheaper routes: 0.936 [0.910, 0.963],
  0.917 [0.896, 0.938] and 0.943 [0.915, 0.972]; all Holm p ≤ 0.0003. This replicates.
- **H3 (goal end, A3 against A5):** A3 − A5 = 0.013 [−0.018, 0.044], 0.037 [0.000, 0.074] and
  0.044 [0.005, 0.083]; Holm p = 0.39, 0.097 and 0.080. **No diameter reaches significance**, so
  stage A's H3 result (A3 beats A5 at d = 16 and 32) does not replicate on size-matched lattices.
  The point estimates still favour A3.
- **Cold start (A0):** on the 144-node lattice at d = 16, training from scratch reaches 0.724,
  the same as every demonstration arm. At d = 32 and 48 it stays near 0, as before.

![F1-S learning curves](figures/followup_f1s_curves.png)

## 4. F3-L: road graphs at d = 16 with 200 iterations

**Reading: unresolved.**

| quantity | value [95% CI] |
|---|---|
| A3 / A4, iterations 91–100 (identical to F3) | 0.472 / 0.551 |
| A3 / A4, iterations 191–200 | 0.547 / 0.608 |
| A3 − A4, 91–100 | −0.079 [−0.119, −0.040] (not equivalent) |
| A3 − A4, 191–200 | −0.061 [−0.102, −0.020] (equivalent, TOST p = 0.029) |
| gap change, 191–200 minus 91–100 | 0.019 [−0.017, 0.055] |
| A3 change, 141–150 to 191–200 | 0.024 [−0.025, 0.072] (not still rising) |
| A4 change, 141–150 to 191–200 | 0.020 [−0.027, 0.066] (not still rising) |

Both arms gain about 0.06–0.08 in reach from iteration 100 to 200 and then level off. A3 is still
behind A4 by 0.061, a difference that excludes 0. With more training the gap moved inside the
±0.10 equivalence margin, but its shrinkage is not significant. The registered rule gives "gap
closes" only if the gap change excludes 0, and "gap persists" only if the arms are not
equivalent. Neither holds, so the reading is "unresolved".

In plain terms: a doubled budget does not make goal-adjacent transitions catch up with full routes
on road graphs, but the remaining gap is small enough to fall inside the margin we pre-registered
as "practically equal".

![F3-L learning curves](figures/followup_f3l_curves.png)

*The dashed F3 curves (iterations 1–100) are hidden under the F3-L curves, because they are
identical.*

## 5. Structural features and the gap (exploratory)

Floor cells (F2 at d = 48, F3 at d = 48, F3 thesis-rate at d = 48) are excluded from the main
analysis, leaving 680 instances in 12 cells. Nothing here is confirmatory, and there is no
multiplicity correction.

| feature | Spearman, pooled [95% CI] | mean within cell [95% CI] |
|---|---|---|
| articulation-point share | 0.318 [0.255, 0.380] | 0.048 [−0.088, 0.177] |
| dead-end share | 0.310 [0.247, 0.372] | 0.010 [−0.124, 0.142] |
| betweenness Gini | 0.298 [0.232, 0.363] | −0.039 [−0.124, 0.048] |
| goal reachability under perturbation | −0.340 [−0.404, −0.276] | −0.076 [−0.155, 0.007] |
| goal degree | −0.192 [−0.260, −0.125] | −0.020 [−0.103, 0.066] |
| route cut vertices | 0.311 [0.243, 0.376] | 0.144 [0.007, 0.279] |

- **Pooled, every feature points the expected way.** Bottlenecks, dead ends, concentrated
  betweenness and poor goal reachability go with a larger gap. But these features mostly sort
  instances by family, and the families differ in gap.
- **Within a cell, the relations vanish.** Only route cut vertices has a within-cell mean whose CI
  excludes 0 (0.144), and only barely. With cell fixed effects, no structural feature's
  coefficient excludes 0 (within-cell R² = 0.031). The one covariate that does is node count:
  −0.095 [−0.180, −0.039] per SD. It varies only within random geometric and road-graph cells,
  where larger graphs went with a smaller gap (lattice cells have a fixed size).
- **Leave one family out:** a model fitted on two families ranks the held-out family's cells
  partly right, but its predicted gap sizes are off. Held-out F3 has a mean absolute error of
  0.21 on cell means, with the predicted gap negative where the observed gap is +0.08 to +0.18.
- **Including floor cells** (sensitivity, in `results/followup_features/analysis.json`) gives
  the same picture. No structural feature's fixed-effects coefficient excludes 0. The only
  within-cell mean that does is betweenness Gini, at −0.094 [−0.172, −0.015], which has the
  opposite sign to its pooled correlation.

So these instance-level features do not yet give a predictive account of when full routes are
needed. Whatever separates the families, these six measures do not capture it at the instance
level.

## 6. Post hoc: priority 1 H1 cells under the floor guard

The registered priority 1 verdicts are unchanged. Applying amendment 5's floor guard
retrospectively relabels two cells as uninformative:

| cell | A3 / A4 | registered reading | with floor guard |
|---|---|---|---|
| F2 at d = 48 | 0.013 / 0.098 | route knowledge needed | uninformative |
| F3 at d = 48 | 0.001 / 0.051 | equivalent | uninformative |

F2 at d = 16 and 32 and F3 at d = 16 and 32 keep their readings. Above the floor, the evidence that
A3 falls behind A4 comes from F2 at d = 32 and F3 at d = 16 and 32, as stated after priority 1.

## 7. What this does and does not show

- **Shows:** at d = 32, random geometric structure widens the gap beyond what a lattice of the
  same size and diameter produces. That gap is not a size artefact.
- **Shows:** size alone also widens the gap on lattices at d = 48. Both factors act, and the
  stage A lattice at 625 nodes understated the gap for larger graphs.
- **Shows:** on road graphs at d = 16, doubling the budget leaves A3 behind A4, by an amount now
  within the ±0.10 margin.
- **Does not show:** which property of random geometric or road graphs matters. The six registered
  features do not explain the gap within cells.
- **Does not show:** anything about d = 48 on F2 or F3, where both arms are at the floor.
- **Limits:** one model (GraphSAGE GNN-DQN with DQfD), one reward, one perturbation process;
  60 seeds per cell; the F3-L budget was extended only at d = 16.

## 8. Proposal pitch: claims these results bear on

The pitch (`proposal_pitch.md`, not under git) was not edited. Flagged for your decision:

1. **Claim 2, lattices** ("keeping only the goal-entering step matches full routes at every
   diameter tested").
   - This still holds under the registered ±0.10 margin.
   - But on the 1,225-node lattice at d = 48, full routes are significantly ahead (0.057), and
     size widened the gap (reading b).
   - "Matches" overstates this at that size; "within ±0.10 on lattices up to 1,225 nodes, with
     full routes ahead on the largest" would be accurate.
2. **Claim 3, lattices** ("the goal-entering step beats an equal number of other steps, at
   diameters 16 and 32"). **Contradicted on size-matched lattices.** A3 − A5 is not significant at
   any diameter (Holm p ≥ 0.08), although the point estimates favour A3. The claim now rests on
   stage A's 625-node lattice alone.
3. **"A goal signal alone was enough only on regular grids"** and the road-network sentence.
   - With twice the training, the road-graph gap at d = 16 falls within ±0.10 (0.061), though it
     stays significantly above 0.
   - "Full routes reached more held-out starts" remains true.
   - "A goal signal alone was not enough on roads" now depends on the budget, at least at d = 16.
4. **Claim 4** ("4–7% cheaper routes") is about stage A's lattice. On size-matched lattices it is
   6–8%. Across all families, full routes were cheaper in 9 of 11 testable cells (4–11%).
5. **"Next: a size-matched follow-up (under way)"** is now done and needs updating.
6. **Supported:** "What they need to contain depends on the graph." Reading (a) shows a
   structure effect at d = 32 that size does not explain.

## 9. Not done

- Stage B priority 2 (the depth axis) stays deferred and needs your approval.
- No analysis beyond the registered three was run. Each ran once.

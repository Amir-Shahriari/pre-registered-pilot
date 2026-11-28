# Amendment 8 (2026-11-29): the depth axis, retargeted to where the gap exists

- **Status:** written before any amendment 8 unit ran. `prereg/SHA256SUMS` is updated in the
  registration commit, which lists this file, the six configs, the two instance files, the
  analysis and every changed code file.
- **What came before:** amendments 5 and 6 were run and analysed once
  (`reports/followup_a5_report.md`, `reports/amendment6_report.md`). Their outcomes were read
  before this design. Nothing in them is re-analysed.
- **Amendment 7** (a path-multiplicity intervention) was proposed on 2026-11-27 and is on hold.
  It is not registered and not part of this amendment.

## Who decided, and on what information

On 2026-11-27 the investigator put amendment 7 on hold and asked for a design that retargets the
deferred depth axis. They approved this design on 2026-11-29:

> Amendment 8 approved: 120 seeds, both cells (F2 and F1-S at d = 32), L in {2, 4, 8}, arms A3
> and A4, no cold arm (~24 h). Use your mechanism wording ("structure a shallow encoder can't
> represent") and your substitution rule (the gap shrinking counts only if A3 reach rises with
> depth). Depth novelty: see the novelty run at
> C:\Users\amirh\Desktop\research_notes\demo-goal-signal-vs-route-knowledge (Part 2: QD1 query,
> Tolstaya 2020, Weil 2024; verdict open). Cite that; a refresh happens before submission.
> Register, test, smoke-run, then run blind and analyse once. Amendment 7 (d = 48, no A0) stays
> on hold until I decide after this.

## What it replaces

Priority 2 of amendment 2 (`2026-11-25_stage_b.md` §3) is **withdrawn, never run**. That design
put L in {2, 4, 8} on stage A's 625-node lattice at d = 16 and 48, with arms A0, A3 and A4
(720 units). It was deferred on 2026-11-26.
- At those cells the A4 − A3 gap is close to 0: at 625 nodes and d = 48 it is 0.008 (amendment 5),
  so there is little for depth to change.
- Its configs (`configs/stage_b_depth_L4.yaml`, `_L8.yaml`), `dsp/depth.py` and
  `dsp/depth_report.py` stay in the registered record. `dsp/depth_report.py` is never run.

## Question

Where the gap between full routes (A4) and goal-entering steps (A3) exists, on random geometric
graphs at d = 32, does more message-passing depth shrink it? And does depth shrink the difference
between random geometric graphs and size-matched lattices?

**Novelty.** No paper tests how message-passing depth changes the benefit of demonstrations
replayed in RL. This is Part 2 of the novelty run `demo-goal-signal-vs-route-knowledge`
(report `C:\Users\amirh\Desktop\reports\demo-goal-signal-vs-route-knowledge.md`, 2026-11-19,
grade low because known-item recall was 7/12). Its depth query QD1 and threat screen found no such
paper. The closest work:
- Tolstaya et al. 2020 (https://arxiv.org/abs/2011.01119, [full text]): receptive field relative to
  diameter matters for GNNs trained by behaviour cloning on solver demonstrations. Not RL with
  replayed demonstrations.
- Weil et al. 2024 (https://arxiv.org/abs/2402.05027, [full text]): message-passing reach against
  path length in GNN DQN routing agents, with no demonstrations.

The run's verdict is "open". A refresh is planned before submission.

## Cells

Both cells are at d = 32, with seeds 0–119 and master seed 20261126:

| Cell | Generator | Nodes | Instances |
|---|---|---|---|
| **F2@32** (primary) | stage B's F2 (`configs/stage_b_f2.yaml`) | 283–681 for seeds 0–59 | `results/followup_depth_f2/instances.json` |
| **F1S@32** (comparison) | amendment 5's F1-S (`configs/followup_f1_sized.yaml`), 23 × 23 lattice | 529 | `results/followup_depth_f1s/instances.json` |

- `scripts/depth_instances.py` builds seeds 0–119 with the registered generators. It writes nothing
  unless seeds 0–59 equal, field for field, the instances of the reused L = 2 units
  (`results/stage_b_f2/instances.json` and `results/followup_f1_sized/instances.json`, d = 32).
- Seeds 60–119 are new instances from the same generators. This is how amendment 1 went from 30 to
  60 seeds.
- F1-S also gets amendment 5's held-out feasibility check, in
  `results/followup_depth_f1s/eval_check.json`. F2's registered acceptance rule is applied while
  building.

## The depth manipulation

- **L in {2, 4, 8}.** At L ≠ 2 the encoder is the registered `dsp/fastdqn.DeepSAGEEncoder`: L
  SAGEConv layers with sum aggregation, ReLU and LayerNorm per layer, the thesis dropout between
  layers, and no residual connections. Nothing else in the model, training, reward or evaluation
  changes.
- **At L = 2** the agent keeps the thesis encoder, which `tests/test_depth.py` shows equals
  `DeepSAGEEncoder` at L = 2.
- **The reused L = 2 units are not rerun.** For seeds 0–59 they are stage B's F2 units and
  amendment 5's F1-S units at d = 32, A3 and A4 only. They are read only through their manifests
  (`results/stage_b_f2/units.sha256`, `results/followup_f1_sized/units.sha256`), byte for byte, as
  clean experiment units.
- **New L = 2 units for seeds 60–119** run through `configs/followup_depth_*_L2.yaml`.
  `tests/test_amendment8.py` trains a dev unit through each of these configs and through the
  original config and requires identical rows, timing aside.
- **Pairing:** a seed index keeps its instance and training seed at every L. The analysis refuses
  any unit whose instance differs from the instance file's.

## Arms

A3 (goal-entering transition only) and A4 (full routes). There is no cold arm (A0): at L = 2 it is
at the floor on F2@32 (0.002).

## Primary tests

The per-seed gap is g(L) = A4 − A3, in held-out reach averaged over iterations 91–100. Its slope
per doubling of L is the least-squares slope on log2 L, (g(8) − g(2)) / 2. This is the registered
H5 statistic (`dsp/depth.slope_per_doubling`). The L = 4 point enters only through the secondary
curvature check and the floor fallback.

- **P1, depth on random geometric graphs:** the mean F2@32 slope, one-sample t against 0,
  two-sided. Predicted sign: negative.
- **P2, depth and structure:** the F2@32 mean slope minus the F1S@32 mean slope, by Welch t (the
  cells have different instances), two-sided. Predicted sign: negative, meaning the structure
  difference shrinks with depth. At L = 2 that difference is 0.128 − 0.018 = 0.110.
- **Multiplicity:** Holm over P1 and P2, at α = 0.05.
- **Floor guard (per family and L):** a (family, L) cell is a floor cell if A3 and A4 both
  average below 0.10.
  - If only L = 8 is a floor cell, that family's slope is g(4) − g(2), labelled so.
  - If L = 4 or L = 2 is a floor cell, the family is uninformative, and so is every test that uses
    it.

### Readings

Deeper GNNs are a different model, so a shrinking gap alone is not evidence of substitution: the
gap can shrink because full routes stop working. The P1 reading therefore also uses A3's own slope
(per seed, over the same depths, one-sample t).

| P1 result (Holm) | A3 slope | Reading |
|---|---|---|
| CI below 0 | p < 0.05 and mean > 0 | **depth substitutes for route knowledge on random geometric graphs** |
| CI below 0 | otherwise | the gap shrinks with depth, but not because goal-entering steps improve |
| CI above 0 | any | depth widens the gap |
| not significant, and TOST at ±0.03 per doubling passes (α = 0.05) | any | depth closes less than half the gap by L = 8 (at most a partial effect) |
| otherwise | any | inconclusive |

- The A4 slope is reported with every P1 reading.
- **Why ±0.03 per doubling:** over L = 2 → 8 that is a change of 0.06, about half the L = 2 gap
  (0.128) and half the structure difference (0.110).

| P2 result (Holm) | Reading |
|---|---|
| CI below 0 | the structure difference shrinks with depth |
| CI above 0 | the structure difference grows with depth |
| otherwise | no evidence that depth changes the structure difference |

### Interpretation limit (part of the registered reading)

- The node features are coordinates, activity and penalty (`src/qwarm/env/pyg_adapter.py`).
  Nothing marks the goal.
- The goal enters only through its own embedding in the Q head (`[h_cur ‖ h_action ‖ h_goal]`).
- So message passing never carries goal information across the graph, at any depth. A deeper
  encoder gives each node more surrounding structure: up to 8 hops at L = 8, a quarter of the
  diameter.
- If depth closes the gap, the reading is that **full routes compensate for structure a shallow
  encoder can't represent**. It is not that the network "sees the goal".
- A variant that marks the goal in the node features is a different model. It is noted as future
  work and not part of this amendment.

## Secondary (reported, no reading)

- **Reach per (family, L):** A3 and A4 with 95% CIs. These are the model-level changes.
- **The gap per (family, L):** with CIs, and the H1 TOST at ±0.10 (unadjusted) with the floor flag.
- **Slopes:** A3 and A4 separately per family.
- **Curvature:** g(2) − 2g(4) + g(8) per family.
- **Cost:** the H2 cost ratio (A4 / A3) per (family, L).
- **Learning curves:** per (family, L) and arm.
- **Figure:** `reports/figures/followup_depth_gaps.png`.

## What the existing data say (L = 2, seeds 0–59, already analysed; design inputs only)

| Cell | A3 | A4 | Gap A4 − A3 | Per-seed gap SD |
|---|---|---|---|---|
| F2@32 | 0.181 | 0.309 | 0.128 | 0.155 |
| F1S@32 | 0.566 | 0.584 | 0.018 | 0.138 |

## Power (planning)

The basis is the per-seed gap SD at L = 2, assumed unchanged at L = 4 and 8. ρ, the correlation of
a seed's gap across depths, is not measured by any data. At L ≠ 2 the networks are rebuilt, so
training trajectories diverge, and amendment 5's features explained 3% of the gap. **The planning
value is ρ = 0.** Holm α = 0.025, 80% power, 120 seeds per family:

| ρ | P1: smallest detectable gap change, L = 2 → 8 | P2: power if the structure difference vanishes by L = 8 / halves | P(partial reading) if the true slope is 0 |
|---|---|---|---|
| 0 | 0.062 (half the gap) | 0.97 / 0.42 | 0.82 |
| 0.3 | 0.052 | 1.00 / 0.58 | 0.95 |

With 60 seeds (ρ = 0) these would be 0.089, 0.73 / 0.21 and 0.35. A null would then usually read
"inconclusive", which is why the investigator chose 120.

## Runtime (planning)

**How it was estimated:**
- Short dev units (12 iterations, master seed 99991126, d = 32, 2 seeds) at L = 2, 4 and 8, all 30
  run at once on 2026-11-27. Wall time only; no outcomes were kept.
- Each cell's time is its measured L = 2 full-unit time multiplied by its L / L = 2 short-unit
  ratio.
- The ratios: L = 4 is 1.47–1.63× and L = 8 is 2.18–2.72× the L = 2 time. These agree with
  amendment 2's ratios on the 625-node lattice (`results/runtime_estimate_b.json`).

| Units | Count | Unit-hours |
|---|---|---|
| L = 4 and 8, seeds 0–119, A3/A4, both families | 960 | about 660 |
| L = 2, seeds 60–119, A3/A4, both families | 240 | about 87 |
| **Total** | **1,200** | **about 747, so about 24 h at 31 workers** |

## Implementation

- **Configs** (`configs/followup_depth_{f2,f1s}_L{2,4,8}.yaml`): each copies the config of the
  design it extends. They differ only in name, design, results folder, instance file, diameter,
  seeds, arms, depth and the smoke profile (`tests/test_amendment8.py` checks this).
  - Smoke profiles use the existing dev instances (master seed 99991126):
    `results/stage_b_f2_bench/instances.json` and `results/followup_f1_sized_smoke/instances.json`.
- **`dsp/arms.py`:** the `depth_followup` design requires arms A3 and A4. Nothing else changes.
- **`scripts/depth_instances.py` (new):** the instances and the F1-S feasibility check.
- **`dsp/depth_followup.py` (new):** loading (manifests, unit checks, instance identity), the
  primary tests, readings, secondary outputs, figure and summary. It runs once:
  `python -m dsp.depth_followup`.
  - It refuses a dirty tree, any registration mismatch, a missing unit or an existing
    `results/followup_depth/analysis.json`.
- **`tests/test_amendment8.py` (new):**
  - configs against their sources;
  - L = 2 equivalence on dev units;
  - every reading on synthetic data;
  - the floor fallback and Holm;
  - the reused units' manifests;
  - instances against the registered ones.

## Execution, once registered

1. **Units, blind:** run under `scripts/keep_awake.py` from a clean tree, with no outcome read
   during the run:
   `python -m dsp.run units --config configs/followup_depth_<family>_L<L>.yaml --workers <n>`.
   The two families at the same L run side by side, with 16 + 15 workers. Order: L = 8, then 4,
   then 2.
2. Commit the units and their SHA-256 manifests (`results/followup_depth_*_L*/units.sha256`).
3. Run the analysis once (`python -m dsp.depth_followup`), report, and stop.
4. **Failures:** as stage A. A crashed unit is rerun from scratch. A unit that fails twice is
   reported and handled under `pilot.md` section 7.

## Registration facts (topology and dev only, before any amendment 8 unit)

- **Instances** were built at `bb21d27` from a clean tree (`scripts/depth_instances.py`).
  - **F2:** 120 instances with 283–730 nodes (seeds 60–119: 362–730). Seeds 0–59 equal stage B's
    d = 32 instances.
  - **F1-S:** 120 instances, all with 529 nodes and 2–9 chords. Seeds 0–59 equal amendment 5's
    d = 32 instances.
  - **F1-S held-out feasibility** (`results/followup_depth_f1s/eval_check.json`): every instance
    is usable, with at least 195 band candidates and at least 75% of perturbation states usable.
- **Smoke:** all six configs' smoke profiles ran at `bb21d27` on dev instances (master seed
  99991126; 2 seeds × 2 arms each, 10 iterations of 20 episodes). Every unit completed and
  recorded its depth and family (`results/followup_depth_*_smoke/`).
  - The analysis code path (secondary outputs, summary, figure) was exercised on those dev units,
    padded to 120 seeds. They are never analysed.
- **Tests:** `tests/test_amendment8.py` passes. This includes the L = 2 equivalence of the new and
  original configs on dev units, for both families.

## Machine-readable summary

```yaml
amendment: 8
date: "2026-11-29"
before_any_amendment_8_unit: true
written_after_outcomes_read: [stage_b_f2, stage_b_f3, followup_f1_sized, followup_f3_long, followup_features, route_features]
withdraws: amendment 2 priority 2 (depth on F1 625 nodes, d = 16 and 48; never run)
amendment_7: on hold, not registered
cells:
  F2@32: {configs: [configs/followup_depth_f2_L2.yaml, configs/followup_depth_f2_L4.yaml, configs/followup_depth_f2_L8.yaml],
          instances: results/followup_depth_f2/instances.json, reused_L2: "results/stage_b_f2/units.sha256 (d32, A3/A4, seeds 0-59)"}
  F1S@32: {configs: [configs/followup_depth_f1s_L2.yaml, configs/followup_depth_f1s_L4.yaml, configs/followup_depth_f1s_L8.yaml],
           instances: results/followup_depth_f1s/instances.json, reused_L2: "results/followup_f1_sized/units.sha256 (d32, A3/A4, seeds 0-59)"}
layers: [2, 4, 8]
seeds: "0-119 (L = 2: 0-59 reused, 60-119 new)"
arms: [A3_goal_adjacent, A4_full_route]
new_units: 1200
primary:
  gap: A4 - A3 per seed, held-out reach, iterations 91-100
  statistic: slope per doubling of L, (g(8) - g(2)) / 2
  P1: F2 mean slope, one-sample t, two-sided
  P2: F2 minus F1-S mean slope, Welch t, two-sided
  multiplicity: Holm over P1, P2, alpha 0.05
  floor: both arms < 0.10 in a (family, L) cell; L = 8 floor -> slope g(4) - g(2); L = 4 or 2 floor -> uninformative
  substitution_rule: P1 below 0 counts as substitution only if the A3 slope has p < 0.05 and mean > 0
  partial_margin_per_doubling: 0.03
analysis: python -m dsp.depth_followup, once
runtime_hours_31_workers: 24
novelty: research_notes/demo-goal-signal-vs-route-knowledge, Part 2, verdict open (grade low); refresh before submission
unchanged: [train, reward, eval, primary metric, margin 0.10, alpha 0.05, device cpu, workers 31]
```

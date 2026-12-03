# DRAFT (superseded 2026-12-03 by prereg/amendments/2026-12-03_goal_marker.md): Amendment 11, goal-marking intervention

- **Status: draft for the investigator.** No code, config or instance exists for it. It will be
  registered only after amendment 10 is analysed and the investigator approves.
- **Question (Paper 2, H3).** Is the depth-widening of the gap on random geometric graphs
  (amendment 8: +0.027 per doubling, Holm p 0.002) caused by the goal not being identifiable in
  the node features? If so, marking the goal in the input should shrink the depth slope of the gap.

## Design (proposed)

- **Intervention:** one extra node feature, a binary goal indicator (1 at the query's goal, 0
  elsewhere), so `node_in_dim` goes from 4 to 5.
  - It is set from the query goal of each Q evaluation (training and evaluation).
  - **Open implementation point:** every training batch has one goal per instance (the training
    query), but held-out queries share that goal. So the indicator is constant per instance, and
    no per-query re-encoding is needed. To confirm in the code before registering.
- **Cells:** F2 at d = 32; L = 2, 4, 8; arms A3 and A4. Everything else is amendment 8's F2 configs,
  plus `save.final_weights`.
- **Seeds:** 0–119, the same instances and training seeds as amendment 8.

### Design note: the first-layer initialisation caveat, and its control (investigator, 2026-12-02)

- **The problem:** adding an input column changes the shape of the first SAGE layer's weights. So
  the same seed draws different initial weights for the whole network (the random stream shifts).
  Against amendment 8's 4-column units, a marked unit would therefore differ in two things: the
  marker's information and the initial weights.
- **The control:** a **zero-marker control arm**. It gets the same 5-column input, with the marker
  column fixed at 0 for every node.
  - Marked and control units of a seed then have identical shapes, so with the same seed they draw
    identical initial weights. (The draft code must confirm this with a test: weights equal at
    step 0.)
  - Their only difference is the marker column's value at the goal node.
- **Consequence:** amendment 8's units can no longer serve as the paired control. Amendment 11
  needs its own control runs: two marker conditions (marked, zero) × A3/A4 × L = 2, 4, 8 per seed.
- **Secondary, descriptive:** the zero-marker control against amendment 8's 4-column units. This
  estimates how much the initialisation change alone moves the gap slope.

## Prediction (proposed)

- **P (H3):** the per-seed gap slope per doubling (A4 − A3 on log2 L) is smaller with the marker
  than in the zero-marker control.
- **Test:** the paired mean difference (marked − zero-marker control) over the seeds, one-sided in
  direction but reported two-sided.
- **Readings (proposed):**
  - **"goal marking removes the depth widening":** the difference's CI is below 0, and the marked
    slope's CI includes 0 or lies below it;
  - **"reduces it":** the CI is below 0, and the marked slope's CI is still above 0;
  - **"no evidence":** otherwise.
- **Secondary:** A3 and A4 reach per L with and without the marker. **κ_L** with the marker, which
  becomes directly interpretable because the goal is in the input.

## Power

- **Amendment 8's per-seed F2 gap slopes:** SD ≈ 0.09 per doubling, mean 0.027.
- **The paired difference's SD** is unknown. It depends on how correlated marked and unmarked
  slopes are within a seed.
  - **At correlation 0** (SD ≈ 0.13), 120 pairs detect a difference of about 0.033 per doubling
    with 80% power at α = 0.05. That is about the size of the whole effect, so 120 seeds are
    needed to detect full removal.
  - **At 30 seeds,** only a difference of about 0.07 is detectable: more than twice the effect.
  - **Recommendation:** 120 seeds.

## CPU estimate (with the zero-marker control)

- **Per seed:** 2 marker conditions × 2 arms × 3 depths = 12 units. That is 2 × 11,760 = 23,520
  core-seconds at 16-worker speed (amendment 8's F2 timings; the fifth input column adds
  negligible cost).
- **At 120 seeds:** 1,440 units, 2.82 M core-seconds. On 31 workers, 2.82 M / 16 / 1.29 ≈ 37 h,
  plus the tail: **≈ 38–42 h**.
- **At 60 seeds:** 720 units, **≈ 19–21 h**. The minimum detectable slope difference is then about
  0.046 per doubling at a within-seed correlation of 0, which is larger than the whole effect
  (0.027). A positive correlation between marked and control slopes of the same seed (the same
  instance and the same initial weights) would lower it; amendment 10 cannot estimate that.
- **Recommendation:** 120 seeds if the answer must distinguish "removes" from "reduces". The cost
  is about two days of CPU.

## Code it would need (not written)

- an input-feature switch (`model.goal_marker: true`) in the encoder input construction;
- tests showing that with the switch off, every unit is unchanged;
- the zero-marker control (`model.goal_marker: zero`), with a test that marked and control units of a seed start from identical weights;
- a paired analysis of marked against zero-marker units, plus the descriptive comparison with amendment 8's units.

# DRAFT: Amendment 11, goal-marking intervention (NOT registered, NOT to be run without approval)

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
  - **Paired control:** amendment 8's F2 units (no marker) are the paired control, read through
    their manifests. No control units are rerun.
  - **Caveat:** the extra input column changes the first layer's shape and hence its random
    initialisation. The marker is therefore not the only difference between paired units, even
    with the same seed.

## Prediction (proposed)

- **P (H3):** the per-seed gap slope per doubling (A4 − A3 on log2 L) is smaller with the marker
  than without.
- **Test:** the paired mean difference (marker − no marker) over the 120 seeds, one-sided in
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

## CPU estimate

- **Units:** 120 seeds × 3 depths × 2 arms = 720 units, F2 only.
- **Per seed:** amendment 8's F2 timings give 11,760 core-seconds (A3 + A4, L = 2, 4, 8, at
  16-worker speed). The fifth input column adds negligible cost.
- **Total:** 120 × 11,760 = 1.41 M core-seconds.
  - **At 31 workers:** 1.41 M / 16 / 1.29 ≈ 19 h, plus the tail: **≈ 20–22 h**.
  - **At 60 seeds:** ≈ 10–11 h, but then only a difference of about 0.047 per doubling is
    detectable, which is larger than the effect.

## Code it would need (not written)

- an input-feature switch (`model.goal_marker: true`) in the encoder input construction;
- tests showing that with the switch off, every unit is unchanged;
- a paired analysis reading amendment 8's F2 units through their manifests.

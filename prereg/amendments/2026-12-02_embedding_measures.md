# Amendment 10 (2026-12-02): embedding measures with saved weights (a subset retrain of amendment 8)

- **Status: registered.** Design and code at `936faf4` and `4c17fce` (60 seeds); instances at
  `f8785a0` (F2) and `c31dbc8` (F1-S). `prereg/SHA256SUMS` covers this text, the code, the six
  configs and the instance files in the registration commit, before any amendment 10 unit has run.
- **New training runs: 720 units.** F2 and F1-S at d = 32; L = 2, 4, 8; A3 and A4; seeds 120–179
  (new instances). The investigator chose 60 seeds on 2026-12-02 (section 6).
- **Every unit saves its final weights.** This is the standing rule from 2026-12-02 (README).
- **Three pre-registered predictions** (section 4), Holm-corrected together. The relation to the
  gap is exploratory. Runs are blind, and the registered analysis runs once.
- **Amendment 11** (a goal-marker intervention) is drafted separately
  (`drafts/amendment11_goal_marker.md`). It is not part of this registration and will not be
  registered or run without the investigator's approval.

## Who decided, and on what information

The investigator asked for this amendment on 2026-12-02 (pasted instruction):

> Amendment 10: embedding measures with saved weights (subset retrain of amendment 8). Design: F2
> and F1-S at d = 32; L = 2, 4, 8; arms A3 (goal-adjacent) and A4 (full route); a pre-registered
> number of new seeds (suggest 30, with power justified from amendment 8's effect sizes). Same
> configs as amendment 8 except saving weights. […] Measures, from final-layer embeddings on
> held-out queries: (a) sigma_L […] (b) kappa_L […] (c) linear CKA between A3 and A4 embeddings of
> the same seed and instance. Pre-registered predictions: P1 (H1) sigma_L higher on F1-S than F2
> at each L; P2 (H3) kappa_L decreases with L in both families; P3 (H1) A3-vs-A4 CKA higher on
> F1-S than F2. Exploratory: the per-cell gap against sigma_L and kappa_L. Holm across P1–P3;
> bootstrap CIs; effect sizes. Sanity check: the new gaps replicate amendment 8's direction
> (report only, no test).

**Information available:**
- every outcome of stage A, stage B, and amendments 5, 6, 8 and 9;
- in particular, amendment 8 (the gap widens with depth on F2) and amendment 9 (WL redundancy of
  the topology does not order the families by gap);
- no embedding of any trained network, because none was saved before this amendment.

## 1. Design

**The cells:** the cells of amendment 8. Each cell's config, `configs/followup_embed_<f>_L<L>.yaml`,
equals amendment 8's `configs/followup_depth_<f>_L<L>.yaml` in every key except `name`, `design`,
`results_dir`, `instances_file`, `seeds` and `save` (tested in `tests/test_amendment10.py`). Every
key that builds, trains or evaluates a unit is therefore amendment 8's.

**Seeds 120–179: new instances.**
- They come from the same registered generators and master seed (20261126), built by
  `scripts/embed_instances.py`.
- Before writing anything, the script rebuilds seeds 0–2 and requires them to equal amendment 8's
  instances field for field. This proves the generator is amendment 8's.
- F1-S also gets amendment 5's held-out feasibility check.
- **Widened from 30 to 60 seeds** before registration. The rebuilt file must reproduce the
  committed 30-seed build (`f4fd712`) for seeds 120–149, field for field, and the seed 0–2 check
  is repeated.

**Saving weights** (`save.final_weights: true`).
- **When:** after the final evaluation, the unit saves:
  - the encoder and Q-head `state_dict`s;
  - the evaluation state (node ids, node features, edge index);
  - the evaluation-state digest (checked against the row's);
  - the start, the goal and the held-out starts.
- **Where:** `units/d32/s<seed>_<arm>.pt`, next to the unit file. The unit records the file's
  SHA-256, and the folder's manifest lists both files.
- **Proof that it changes nothing else:** building the PyG view draws no random numbers. A test
  shows that the unit's row is identical, timing aside, with saving on or off.
- **Proof that the saved weights are right:** a second test shows that embeddings recomputed from
  the saved weights equal the live trained encoder's.

## 2. Measures (`dsp/embed.py`)

**Embeddings.**
- **What they are:** the final-layer node embeddings h_v of the trained online encoder on the
  unit's evaluation state, in eval mode (dropout off).
- **Why they don't depend on the query:** the goal is not a node feature (amendments 8 and 9), so
  h does not depend on which query is asked. "On held-out queries" therefore means: on the
  evaluation state on which the held-out queries were evaluated.
- **Node set V:** the active nodes of the goal's connected component in that state (edges as in
  the PyG edge index, undirected). Hop distances to the goal are taken within V.

**The three measures:**
- **σ (sigma):** for each distance-to-goal shell k ≥ 1 with at least 2 nodes, the mean pairwise
  cosine similarity of the shell's embeddings, excluding self-pairs. σ is the unweighted mean over
  those shells.
- **κ (kappa):** ‖h_g − mean_V h‖ / mean_{v∈V} ‖h_v − mean_V h‖.
- **CKA:** linear CKA between the A3 and A4 embeddings of the same seed and instance, on the
  nodes common to both units' V, aligned by node id. Columns are centred;
  CKA = ‖Yᵀ X‖²_F / (‖Xᵀ X‖_F ‖Yᵀ Y‖_F).
  - Both arms reach the same evaluation state: it is drawn from the graph's own stream (`dsp.arms`).
    Whether the digests match is recorded per seed.

**Unit of analysis.** One value per (family, L, seed): σ and κ averaged over the two arms, and the
seed's CKA. Per-arm σ and κ are reported descriptively.

## 3. Outcome used in the exploratory analysis and the sanity check

- **The outcome:** the per-seed gap A4 − A3 on the primary metric (held-out reach averaged over
  iterations 91–100), as in amendment 8.
- **How units are checked:** with `dsp.report.check_units` against this registration (no earlier
  registration accepted). Every unit and weight file is also checked against its manifest.

## 4. Pre-registered predictions

| ID | Prediction | Test | Tests |
|---|---|---|---|
| **P1** (H1) | σ is higher on F1-S than on F2, at each L | Welch, two-sided, per L | 3 |
| **P2** (H3) | κ decreases with L, in each family | per-seed slope of κ on log2 L (`dsp.depth.slope_per_doubling`), one-sample t, two-sided, per family | 2 |
| **P3** (H1) | A3-vs-A4 CKA is higher on F1-S than on F2 | Welch, two-sided, per L | 3 |

**Holm** over all 8 tests. A test **supports** its prediction when its Holm-adjusted p < 0.05 and
its estimate has the predicted sign.

| Result for a prediction | Reading |
|---|---|
| every one of its tests supports it | **confirmed** |
| none does | **not confirmed** |
| otherwise | **mixed** |

- A significant result with the opposite sign is reported as such. It never counts as support.
- **Effect sizes:** Hedges' g (P1, P3) and d_z (P2), with bootstrap 95% CIs of the mean
  difference or mean slope. The bootstrap uses 10,000 resamples, seed 20261203.

## 5. Exploratory and sanity (no readings)

- **Exploratory:**
  - the Spearman correlation of the per-seed gap with σ, κ and CKA within each of the 6 cells;
  - the Spearman correlation across the 6 cell means.
- **Sanity (report only, no test):** the mean gap per (family, L) with a bootstrap CI, its
  direction against amendment 8's gap means (`results/followup_depth/analysis.json`), and the
  per-family gap slope per doubling.

## 6. Power (from amendment 8's per-seed spread), and the seed count

**Seed count: 60 per family.** The investigator chose it on 2026-12-02 over the 30 first proposed.
No earlier embedding data exists to size the effects, and at 30 seeds a moderate effect would
likely read "not confirmed".

**Smallest effects detectable with 80% power at n = 60 per family:**
- **Welch (P1, P3):** Hedges' g ≈ 0.66 at the strictest Holm level (0.05/8), 0.52 at 0.05.
- **One-sample slope (P2):** d_z ≈ 0.48 at the strictest level, 0.37 at 0.05.
- **For comparison, at n = 30:** g ≈ 0.95 / 0.74 and d_z ≈ 0.70 / 0.53.
- **Power limits stated in advance:** a "not confirmed" or "mixed" reading cannot rule out effects
  below these sizes. The report states this next to every reading.

**Sanity check, from amendment 8's per-seed gap SDs (0.12–0.18):**
- With 60 seeds, the F2 gaps' CIs exclude 0 with probability ≈ 1 at every L.
- The F1-S gaps are small: amendment 8 found 0.012 at L = 2. Their sign at L = 2 stays uncertain,
  which is why the sanity check is report-only.

## 7. CPU estimate

**From amendment 8's units:** mean wall time per unit at 15–16 concurrent workers.

| Cell | A3 | A4 |
|---|---|---|
| F2, L = 2 | 1,221 s | 1,319 s |
| F2, L = 4 | 1,731 s | 1,837 s |
| F2, L = 8 | 2,777 s | 2,875 s |
| F1-S, L = 2 | 1,226 s | 1,246 s |
| F1-S, L = 4 | 1,683 s | 1,712 s |
| F1-S, L = 8 | 2,576 s | 2,608 s |

**At 60 seeds:**
- **Total:** 720 units, 22,811 core-seconds per seed (both families, all L, both arms), so
  1.37 M core-seconds at 16-worker speed.
- **At 31 workers:** the CPU benchmark (`results/benchmark.json`) gives 1.29× the throughput of 16
  workers, so **≈ 19–21 h**. At 30 seeds it would have been ≈ 10 h.
- **Saving weights:** negligible time; disk about 180 MB (150–355 KB per unit).
- **Analysis:** minutes, CPU only.

## 8. Run order

1. Implement and test the code (sections 1–2, `dsp/embed_analysis.py`). Commit.
2. Build the instances from the clean tree (`scripts/embed_instances.py f2`, then `f1s`).
   Topology only. Commit.
3. Run a smoke check on dev instances (the `smoke` profile; never analysed): pipeline and weight
   files. Not committed as data.
4. **The investigator approved 60 seeds and the estimate (2026-12-02).**
5. Register: add this text, the code, the six configs, the two instance files (and the F1-S
   eval check) and amendment 8's analysis output (the sanity reference) to
   `prereg/SHA256SUMS`. Extend `prereg/accepted_prior.yaml`'s c82d53b entry by exactly the files
   whose hash then differs (`dsp/run.py` and `dsp/arms.py` change; both leave earlier units'
   behaviour unchanged when `save.final_weights` is absent). Commit.
6. Run the units blind:
   `python -m dsp.run units --config configs/followup_embed_<f>_L<L>.yaml --workers 31`, all six
   cells, longest first.
7. Commit the units, the weight files and `units.sha256` per folder (listing both). The
   manifests are written after the runs, so they are not in `prereg/SHA256SUMS`. The analysis
   checks every unit and weight file against them and against each unit's recorded weight hash.
8. Run `python -m dsp.embed_analysis` once. Commit its output unchanged.
9. Report, then stop.

## 9. Implementation (before registration)

**Code:**
- `dsp/arms.py`: `final_weights`, called only when `save.final_weights` is set; the
  `embed_followup` design's required arms;
- `dsp/run.py`: writes the weights file atomically next to the unit, and records its name and hash
  in the unit;
- `dsp/embed.py`: the measures;
- `dsp/embed_analysis.py`: the predictions, readings, exploratory analysis and sanity check;
- `scripts/embed_instances.py`.

**Tests:** `tests/test_amendment10.py`, 17 passed; full suite 378 passed (known GPU timing test deselected). Among them:
- the config differences;
- the row is unchanged with saving on or off;
- rebuilt embeddings equal the live encoder's;
- the driver writes weights next to the unit, and a wrong hash is refused;
- CKA invariances, κ and σ on hand-built embeddings;
- the readings, and Holm over the 8 tests.

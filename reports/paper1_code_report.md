# Paper 1 code sprint report (branch `paper1-code`, 2026-12-10)

**Status:** uncommitted, unregistered, development work only.
- Branch `paper1-code`, from `87a4539`.
- Nothing was committed, pushed, hashed or registered.
- No unit ran on a confirmatory seed range of a new design. The only reruns were four registered
  default-setting units, for the reproduction check.
- Smoke and benchmark runs used dev instances only, written to `results/dev_paper1/`.

**Work split:**
- Five parallel workstreams (W1–W5), each owning its own files, then coordinator integration and
  W6.
- W7 (solver timing, transfer evaluation) was skipped. All five workstreams hit the 5-hour usage
  limit once and were resumed.

## 1. Files changed or added, by workstream

| WS | File | Change |
|---|---|---|
| W1 | `dsp/arms.py` | Four variant arms appended to `ARMS`, so indices 0–9 are unchanged: `A4_full_route_1s`, `A5_matched_count_1s`, `A3_goal_adjacent_m0`, `A4_full_route_m0`. `VARIANTS`, `parent_arm`, `arm_settings`, `PAPER1_ARMS`; `REQUIRED_ARMS["paper1"] = ()` (open: amendment 13 sets it). `check_config` gates the variants to `design: paper1`. Config keys `train.imitation_lambda`, `train.imitation_margin`, `train.demo_labels` (return / onestep); absent = old behaviour. A `variant` row field appears only when a setting is present. |
| W1 | `dsp/demos.py` | `DemoBuffer(labels=…)` and `preseed_library(labels=…)`. One-step labels reuse `dsp/baselines.onestep_transitions` / `onestep_preseed` (amendment 12 code, unchanged). |
| W2 | `dsp/fastdqn.py` | `encoder="sage"` kwarg (default path unchanged); `_build_alt_encoder`; `_rebuild_networks(make_encoder=None)`. |
| W2 | `dsp/encoders.py` (new) | `sage_narrow` (width chosen to match the L = 2 parameter count), `sage_shared` (input projection + one SAGE layer applied L times), `gin`; closed-form parameter counts; `param_counts(agent)`. |
| W3 | `dsp/dimacs.py`, `scripts/dimacs_fetch.py`, `scripts/dimacs_instances.py` (new) | DIMACS Challenge 9 loader, exact-diameter disjoint hop balls, `DimacsDynamicGraph` (constant penalty), grid-likeness covariates, F3 acceptance and calibration. |
| W3 | `data/dimacs/` (new) | `DATA_SOURCES.md`, `manifest.json`. `raw/` (20 MB) and `work/` (15 MB) are now in `.gitignore`. |
| W4 | `scripts/f3_extend_places.py`, `scripts/f3_d24_instances.py` (new) | Continued forward walk, new networks, acceptance; D = 24 builder (dev only) with separate `instance_index` / `train_seed_index`. |
| W4 | `data/f3/places_paper1/` (new, 4.7 MB) | 80 place files, `manifest_paper1.json`, `acceptance_d24_32.json`, `DATA_SOURCES.md` (ODbL and GeoNames attribution). Registered place files untouched. |
| W5 | `dsp/paper1_analysis.py` (new) | Paired t + sign-flip, TOST with per-test margins, four-way reading, Holm separately for difference and TOST p, stratified pooling (D3), floor rule (D9), change-in-Δ, slope per doubling, IQM + stratified bootstrap, Welch, loaders. |
| Coord. | `dsp/arms.py` | W2 wiring: `model.encoder` passed only when set. `encoder`, `width`, `param_counts` written to the row, and `encoder_kind` to the weights, only for a non-default encoder. `check_config` refuses an unknown encoder, or a non-sage encoder outside paper1. |
| Coord. | `dsp/instances.py` | `build_instance_graph`: a DIMACS branch before every earlier family. |
| Coord. | `dsp/run.py` | `build_instances`: a DIMACS branch (one region per config; `make_cell` calibrates). `_describe`: a DIMACS case. |
| Coord. | `dsp/families.py` | `load_place` falls back to `data/f3/places_paper1/` only when a file is not in `data/f3/places/`. Every registered place reads as before. |
| Coord. | `.gitignore` | `data/dimacs/raw/`, `data/dimacs/work/`. |
| W6 | `configs/paper1_*.yaml` (8 new) | `t12_f2`, `t12_f3`, `ref_f3_d32`, `roads_d24`, `dimacs_ny`, `dimacs_bay`, `narrow_L4`, `narrow_L8`; `design: paper1`, `save.final_weights: true`, a `dev` profile each. Headers state exactly which registered instances and seeds each one reuses. |
| Tests | `tests/test_paper1_w1.py` (15), `test_paper1_w2.py` (37), `test_paper1_w3.py` (8), `test_paper1_w4.py` (8), `test_paper1_analysis.py` (24) | All pass. |

## 2. Tests

- **Full suite** (`tests` + `tests_thesis`), after integration: **512 passed, 1 failed, 6 skipped,
  1 xfailed** (441 s).
- **The one failure:** `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`,
  a wall-clock latency bound on the GPU. It ran while the four reproduction units were loading the
  CPU, and it failed the same way under load during amendment 12.
- **Rerun idle:** `tests_thesis/test_batch_infer.py` gave **9 passed**. It does not touch any
  sprint code.

## 3. Reproduction check (defaults unchanged)

Four registered units were rerun in full with the branch's code at default settings (100
iterations, 1 thread, as the driver runs them). Each row was compared with the committed unit's
row, ignoring `train_s`, `checkpoint_eval_s` and `iter_train_s`.

| Registered unit | Result |
|---|---|
| stage B F2 d32 seed 0 A3 (`results/stage_b_f2/units/d32/s0_A3_goal_adjacent.json`) | **identical** (25 keys) |
| stage B F2 d32 seed 0 A4 | **identical** |
| amendment 8 F2 L = 4 d32 seed 0 A3 (`results/followup_depth_f2_L4/…`) | **identical** |
| amendment 8 F2 L = 4 d32 seed 0 A4 | **identical** |

**Other default checks:**
- W1: A0, A2, A3, A4 and A5 dev rows are identical with and without the new code.
- W2: state_dicts and the post-construction RNG state are identical at L = 1, 2, 4 and 8, with
  and without the goal marker.

Reusing the registered baseline units for pairing is therefore valid at default settings.

## 4. D8 evidence: the goal-only arm is unaffected by one-step labels

For every solver route on a dev instance (F2 d16, seed 0; 9 pre-seed and 4 refresh routes), A3's
stored goal-entering transition is the same `Transition`, field for field, under return and
one-step labels:
- state, action and label;
- `done` = True under both;
- next state = goal; valid next actions empty; goal.

The Monte Carlo return of the goal-entering step equals its one-step reward (for example 55.940649
under both).

A whole A3 unit with `train.demo_labels: onestep` gives a row identical to plain A3, apart from
timing and the `variant` field.

**One theoretical edge case:** the thesis pre-seed conversion stops a route at a hop whose reward
is exactly −5.0, while the one-step conversion stops when the step does not move. These never
differed on any route seen.

## 5. The analysis module reproduces registered numbers

`dsp/paper1_analysis.py` was recomputed from the committed unit files and compared with the
registered `analysis.json` values. Every number checked matches, to 12 decimals where stored.

| Quantity | Registered | Recomputed |
|---|---|---|
| Stage A D = 32, A3 − A4 mean, 90% CI | −0.016 [−0.048, 0.015] | −0.016083 [−0.047559, 0.015392] |
| Stage A D = 32, p_TOST / Holm | 1.899e-5 / 3.798e-5 | identical |
| All 9 stage A/B H1 cells: mean, CIs, p diff, p_TOST, Holm, verdict | — | identical |
| F2 Holm p_TOST at D16 / 32 / 48 | 4.025e-4 / 0.91455 / 0.14179 | identical |
| F3 Holm p_TOST at D16 / 32 / 48 | 0.29485 / 0.60141 / 7.778e-6 | identical |
| H3 (3) and H4 (12) Holm sets, sign-flip p (Monte Carlo) | — | bit-identical |
| Amendment 8 P1 slope per doubling | 0.027 [0.011, 0.044], p 0.001114 | 0.027385 [0.011157, 0.043614], p 0.001114 |
| Amendment 8 P2 Welch | 0.009052 [−0.013626, 0.031730], df 237.955, p 0.43245 | identical |
| Amendment 8 Holm P1 / P2 | 0.0022285 / 0.43245 | identical |

**Sign convention:** the brief's lattice figure, 0.016 [−0.015, 0.048], is A4 − A3. The registered
direction is A3 − A4. Amendment 13 should state which it uses.

## 6. DIMACS and roads at D = 24: dev ball sizes and supply

**DIMACS sources:**
- On 2026-12-09 the official Challenge 9 site (`diag.uniroma1.it/challenge9`) returned 404 for
  every URL.
- All six files (NY, BAY; distance `.gr`, time `.gr`, `.co`) are byte-for-byte Internet Archive
  copies of the official URLs.
- Checks: each decompresses completely, and its problem line matches the published counts (NY
  264,346 / 733,846; BAY 321,270 / 800,172).
- MD5s, SHA-256s and capture dates are in `data/dimacs/DATA_SOURCES.md`.
- Terms, quoted from the archived page: "Unless otherwise stated, the files … contain data/software
  in the public domain and can be freely downloaded."

**DIMACS dev cells** (4 balls each, backward walk, dev master seed 20261210):

| Cell | Nodes min / median / max | Passed F3 acceptance | Disjoint exact balls available (cap 300) |
|---|---|---|---|
| NY D16 | 76 / 106 / 171 | 4 of 7 | ≥ 300 (478 centres walked) |
| NY D32 | 389 / 408.5 / 711 | 4 of 5 | ≥ 300 (13,323 walked; the tightest) |
| BAY D16 | 106 / 119 / 181 | 4 of 6 | ≥ 300 |
| BAY D32 | 453 / 512.5 / 727 | 4 of 5 | ≥ 300 |

- **Supply:** F3 acceptance passes 57–80% of exact balls, so each cell can supply about 170–240
  accepted balls against the 120 needed.
- **Grid-likeness covariates:** `deg4_share` (requirement a) and `right_angle_share`. The second is
  the share of incident-edge pairs at intersections within ±10° of 90° or 180°. It is chosen
  because it does not change when DIMACS splits a road with degree-2 shape points.
- **Dev medians:** NY is more grid-like than BAY (right_angle_share 0.63–0.70 against 0.59–0.66;
  deg4_share 0.25–0.27 against 0.10–0.11).
- **Node penalty (D6):** constant 0.0, which is F3's initial and calibration-time penalty.
  Coordinates are min–max normalised per ball.
- **Weights:** DIMACS distance and time are scaled per region to F3's draw means (15.5 and 8.0).

**Roads at D = 24 (dev, 12 backward-walk places):**

| Acceptance criterion | Accepted |
|---|---|
| d24 only | 12 of 12 |
| d24 and d32 | 11 of 12 |
| d16, 24, 32 and 48 | 10 of 12 |

D = 24 balls have 154 / 258 / 377 nodes (min / median / max). Build time is 1–4 s per place.

### Place acceptance: the open decision (item 2; I have not chosen)

The 60 new places (walk positions 283–838) were accepted if they host an accepted ball at **d24 and
d32**. Stage B's 60 places had to host one at **d16, d32 and d48**. Under stage B's rule plus d24:

| | Count |
|---|---|
| New places that also pass d16 | 57 of 60 |
| New places that also pass d48 | **28 of 60** (the binding constraint) |
| New places that pass the stage B rule + d24 | **27 of 60** |
| All 86 walk candidates with a network, passing the stage B rule + d24 | 40 |
| All candidates the frame has under the default rules | 113 |

The new set is therefore weighted towards smaller places that cannot host a d48 ball, which is the
point raised in the brief.

**(a) Stage B's rule plus d24 for the new places.**
- At the observed 40 of 86, the 113 candidates give an estimated **~52 places**, short of 60. The
  27 candidates without networks would need building to confirm the figure.
- 120 places at d32 would not be reachable. The design would shrink to about 112 places, or would
  need the two-seeds-per-place fallback (D2, analysed by place).
- Old and new places then share one selection rule.

**(b) Register old (0–59) and new (60–119) places as two strata.**
- Keeps 120 places and the current extraction.
- The analysis treats place group as a stratum: stratified estimate, as in D3, with a
  group × arm description.
- The selection difference (the new group includes towns that cannot host d48) is stated in the
  registration.

Either option needs one line in `scripts/f3_extend_places.py` (`--require`), and the instance
files are built after the code is committed.

## 7. Matched depth: the narrow encoder overrides hidden_dim (item 3)

`train.hidden_dim: 64` in `paper1_narrow_L4/L8.yaml` is the L = 2 reference width. With
`model.encoder: sage_narrow`, the agent narrows both encoder and Q head. The configs now say so
inline. Parameter counts as logged in the dev benchmark units' rows (`width`, `param_counts`):

| | L = 2 default (reference) | narrow L = 4 | narrow L = 8 |
|---|---|---|---|
| width | 64 | **48** | **35** |
| encoder / head / total | 9,088 / 12,417 / **21,505** | 14,784 / 7,009 / **21,793** (+1.3%) | 18,270 / 3,746 / **22,016** (+2.4%) |

- **L = 2:** `sage_narrow` is the default model (width 64, test-checked). Amendment 8's L = 2
  units therefore serve as the narrow L = 2 cell, which is D5.
- **For comparison:** amendment 8's full-width L = 4 and L = 8 agents have 38,273 and 71,809
  parameters.
- **Item 4:** the header comments are corrected in all 8 configs, not only the narrow ones. The
  narrow, t12_f2 and t12_f3 configs now say they deliberately reuse amendment 8's (or stage B's)
  registered instances and training seeds for pairing.

## 8. Dev benchmark and CPU estimate

**How it was run:**
- Full-length units (100 iterations × 200 episodes) on dev instances, two dev seeds per arm and
  cell, in two batches of 28 and 26 concurrent units. That is close to the 31-worker load.
- **Sleep incident:** batch 2's first attempt ran through a system sleep (units showed about
  37,700 s). It was stopped. The six contaminated DIMACS units were deleted, and batch 2 was rerun
  under `scripts/keep_awake.py`, with `paper1_t12_f2` repeated as an in-batch reference.
- **Batch agreement:** the in-batch reference agrees with batch 1 to within ±4% per arm.

Mean wall time per unit, on dev instances:

| Config | D | Units needed | s / unit | Unit-hours | Wall h on 31 workers |
|---|---|---|---|---|---|
| paper1_t12_f2 (4 variants + A5, seeds 0–119) | 32 | 600 | 987 | 165 | 5.3 |
| paper1_t12_f3 (4 variants + A5, 120 places) | 32 | 600 | 849 | 141 | 4.6 |
| paper1_ref_f3_d32 (A3, A4, new places 60–119) | 32 | 120 | 849 | 28 | 0.9 |
| paper1_roads_d24 (A3, A4, 120 places) | 24 | 240 | 853 | 57 | 1.8 |
| paper1_dimacs_ny (A3, A4, 120 balls) | 16 | 240 | 688 | 46 | 1.5 |
| paper1_dimacs_ny | 32 | 240 | 776 | 52 | 1.7 |
| paper1_dimacs_bay | 16 | 240 | 543 | 36 | 1.2 |
| paper1_dimacs_bay | 32 | 240 | 784 | 52 | 1.7 |
| **Confirmatory total** | | **2,520** | | **577** | **≈ 19 h** |
| paper1_narrow_L4 (exploratory) | 32 | 240 | 1,266 | 84 | 2.7 |
| paper1_narrow_L8 (exploratory) | 32 | 240 | 1,732 | 115 | 3.7 |
| **With exploratory** | | **3,000** | | **777** | **≈ 25 h** |

- **Variant cost:** on the F2 dev instances, the variants cost 900–1,025 s per unit against 971–987
  s for A5. A5-1s is 0.99× A5 in both batches. Plain A3/A4 were not run on F2 dev; on F3 dev, A4
  takes 919 s and A4-1s 928 s.
- **Narrow encoder cost:**
  - Narrow L8 is **1.8×** an L = 2 unit (1,732 s against about 950 s, the mean of the L = 2
    variant arms on the same dev instances), and narrow L4 is 1.3×.
  - The brief's 2.3× is amendment 8's full-width L8. The parameter-matched encoder is cheaper.
- **What the totals assume:**
  - **Excluded:** units that are reused (stage B and amendment 8 A3/A4; seed indices 0–59 of the
    F3 references).
  - **Included:** A5 on F2 seeds 0–119 and on all 120 F3 places, because A5-1s needs an A5 partner
    and A5 has no units on F2 60–119 or on the new places. If A5-1s is dropped, subtract 240 units
    (about 37 unit-hours).
  - **Not included:** the matched-depth reference at L = 2 (reused) and any GIN arm.

## 9. Failed, skipped or not done

- **W7 (solver timing for Dijkstra / A* / D* Lite, zero-shot transfer evaluation):** skipped,
  because usage limits were hit once. `src/qwarm/oracles/` has Dijkstra and A* (classical and
  quantum-inspired variants) but no D* Lite.
- **`drafts/amendment13_draft.md` is not on disk:** it is not in `drafts/`, `research_notes/` or
  the Overleaf zip, so it could not be updated. Section 10 below is written to paste into its
  sections 3, 6 and 7.
- **The official DIMACS site is down** (archive copies used; section 6).
- **Experiment instance files are not built,** for `paper1_f3_d32` (registered 0–59 + new 60–119),
  `paper1_f3_d24` and the two DIMACS regions. They must be built from a clean tree after the code
  is committed, as in every earlier amendment, and after the place-acceptance decision.
- **No GIN config:** the encoder exists and is tested, but no exploratory GIN cell was specified.
- **Dev results not committed:** `results/dev_paper1/` (1.8 MB plus benchmark units and `.pt`
  files) is untracked. Commit it or delete it as you prefer.

## 10. Text for amendment 13 sections 3, 6 and 7 (paste into the draft)

**§3 Implementation.**
- Files: `dsp/arms.py` (variant arms, label and margin switches, encoder wiring), `dsp/demos.py`,
  `dsp/fastdqn.py`, `dsp/encoders.py`, `dsp/dimacs.py`, `dsp/paper1_analysis.py`,
  `dsp/instances.py`, `dsp/run.py`, `dsp/families.py`; scripts `dimacs_fetch.py`,
  `dimacs_instances.py`, `f3_extend_places.py`, `f3_d24_instances.py`; configs
  `configs/paper1_*.yaml`.
- Every new behaviour is off by default.
- Four registered units (stage B F2 d32 s0 A3/A4; amendment 8 F2 L4 d32 s0 A3/A4) were rerun and
  are identical apart from timing.
- The analysis module reproduces stage A/B H1–H4 and amendment 8 P1/P2 exactly.
- D8: the goal-only arm's transition is identical under both labellings.
- Tests: 92 new; full suite 512 passed. The one GPU latency test fails only under load.

**§6 Seeds and data.**
- F2 T1/T2: amendment 8's instances, seeds 0–119 (paired with registered A3/A4).
- F3 T1/T2 at d32: stage B's places 0–59 plus 60 new places (seed indices 60–119, walk positions
  283–838, acceptance rule per decision), excluding the 10 amendment 12 pilot places and every place
  stage B tried.
- Roads d24: the same 120 places, new d24 instances.
- DIMACS: NY and BAY Challenge 9 graphs (archive copies, checksums recorded), 120 disjoint balls per
  D (16, 32), experiment master seed 20261211, forward centre walk.
- Matched depth (exploratory): amendment 8's instances and seeds 0–119, narrow width 48 / 35.

**§7 CPU estimate.**
- 2,520 confirmatory units ≈ 577 unit-hours ≈ **19 h on 31 workers**.
- 3,000 units with the matched-depth exploratory cells ≈ 777 unit-hours ≈ **25 h**.
- Measured on dev instances at a 26–28-unit load.

## 11. Open decisions for the investigator

1. **F3 place acceptance** (section 6): (a) stage B's rule plus d24, about 52 places, so the
   design shrinks or uses two seeds per place; or (b) two strata of 60 + 60.
2. **Admit places stage B rejected?** W4 recommends no (the current default).
3. **`REQUIRED_ARMS["paper1"]`:** the arm list per config, and whether A5 / A5-1s stay in T1 (240
   units).
4. **Stratified pooled test df:** Welch–Satterthwaite was W5's choice. **Pooled margin:** for
   DIMACS, the mean of the cell margins (0.075) is to be set in the analysis config.
5. **Paper 1 bootstrap seed:** it currently defaults to amendment 5's seed.
6. **Sign convention** for reported Δ: A3 − A4 (registered) or A4 − A3 (the brief).
7. **D2 fallback** (two seeds per place): needs the analysis to group by `instance_index`.
8. **Whether to add a GIN exploratory cell,** and whether to run W7.
9. **Committing `results/dev_paper1/`.**

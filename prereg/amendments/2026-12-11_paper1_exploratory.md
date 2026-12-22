# Amendment 14 (2026-12-11): Paper 1 exploratory analyses

- **Status:** the design was approved by the investigator in chat on 2026-12-10
  (`drafts/amendment14_spec.md`). It becomes registered when it is hashed into `prereg/SHA256SUMS`
  and committed (section 8). That happens only after amendment 13's units and analysis are committed.
- **Exploratory and descriptive throughout.** This amendment has no confirmatory test, no Holm
  family and makes no claim beyond description. It reports means with 95% CIs, and IQMs where
  stated.
  - Readings under the four-way rule may be given for orientation only, labelled "exploratory,
    uncorrected".
  - Margin for those readings: 0.2 × the earlier full-route (A4) reach of the same cell, clamped to
    [0.05, 0.10].
- **Δ = A4 − A3 everywhere** (full route minus goal-only), as in amendment 13.
- **Standing rules:** every unit saves its final weights; runs are blind; the analysis runs once;
  nothing is pushed by an agent; amendment 7 stays on hold.
- **Held-out set:** the 60 new F3 places (walk positions 283–838, `data/f3/places_paper1/`) are
  reserved for zero-shot transfer (E5). No unit trains on them.

## Who decided, and on what information

- **Decided by:** the investigator, on 2026-12-10, in the spec this file implements.
- **Information available when the design was approved:**
  - every outcome of stages A/B and amendments 5, 6 and 8–12;
  - amendment 13's design, but none of its outcomes. Its units were running, and nothing of them
    had been read.
- **Information available when this file was registered:** amendment 13's outcomes were known and
  committed. The design was not changed after they were seen. The only differences from the spec
  are the implementation facts in "Departures from the spec", all fixed before any amendment 13
  outcome was read.

## Departures from the spec (implementation facts)

The investigator approved departures 1 and 2 on 2026-12-10, before any amendment 13 outcome was read.

1. **E5 F3 sources, training seed 2 only.** The spec named every amendment 13 F3 d = 32 A3/A4 unit,
   both training seeds. Training seed 1's A3 and A4 are stage B units, which predate
   `save.final_weights` (amendment 10) and have no weights. The sources are therefore the 60 A3 and
   60 A4 units of training seed 2 (`s300`–`s359`, `configs/paper1_t12_f3_s2.yaml`).
2. **E5 F2 sources: amendment 10's units.** Amendment 13 runs no default A3/A4 on F2: its F2 A3/A4
   are stage B and amendment 8 units, which saved no weights. The F2 sources are amendment 10's
   default-setting F2 d = 32 L = 2 A3 and A4 units (seeds 120–179,
   `configs/followup_embed_f2_L2.yaml`), the registered default units that saved weights.
3. **E2 width.** GIN at the parameter-matched width: 59, giving 21,713 trainable parameters against
   21,505 for the default GraphSAGE agent. The encoder kind is `gin_matched` (`dsp/encoders.py`),
   with the same width rule as the narrow encoder.
4. **E3 HER** is the registered arm `A1_her` (A0 plus hindsight relabelling, k = 4), unchanged.
5. **E7 inference timing** covers the cells that have a saved default-setting A4 agent: F2 d32,
   F3 d24, F3 d32, and the four DIMACS cells. F1 d32, F2 d16 and F3 d16 get solver timing only.

## 1. Questions (descriptive)

- **E1:** with depth separated from parameter count, how does Δ change with depth?
- **E2:** does the family ordering seen with GraphSAGE (F1 ≈ 0; F2 and F3 > 0) hold with a second
  encoder?
- **E3:** how do external baselines (HER, JSRL, RLPD-style replay) compare? Does Δ appear under
  RLPD-style replay?
- **E4:** does Δ keep its sign at demonstration shares of 0.1 and 0.5?
- **E5:** do agents trained on one instance reach goals on unseen instances, and is there a Δ under
  transfer?
- **E6:** does Δ on DIMACS road balls vary with grid-likeness?
- **E7:** what do the arms cost in time, memory and route quality, next to Dijkstra and A*?

## 2. Design

**Fixed from stage B unless stated:**
- GraphSAGE `FastGNNDQN`, L = 2, 64 hidden; γ = 0.99, lr 1e-4, target update every 100 steps;
- one-step TD, DQfD margin 0.8, weight 1; `expert_ratio` 0.30;
- A* pre-seed library plus one route per iteration; visited-node masking;
- 100 iterations; held-out reach over the last 10 iterations, 40 held-out starts.

**Training units:**

| Item | Config(s) | Arms | Cells | Seeds | Units |
|---|---|---|---|---|---|
| E1 | `paper1_narrow_L4`, `paper1_narrow_L8` | A3, A4 (narrow SAGE, widths 48 and 35) | F2 d32 | amendment 8's instances and seeds 0–119 (deliberate reuse, pairing with its L = 2 units) | 480 |
| E2 | `paper1_e2_gin_f1`, `_f2`, `_f3` | A3, A4 (GIN, width 59) | F1 d32; F2 d32; F3 d16 and d32 | F1 new 60–119; F2 new 190–249; F3 stage B places, training seed place + 600 | 480 |
| E3 | `paper1_e3_base_f2`, `_f3` | HER, B1 (RLPD-style A3), B2 (RLPD-style A4), B3 (JSRL) | F2 d16 and d32; F3 d16 and d32 | F2 new 250–309; F3 stage B places, place + 900 | 960 |
| E4 | `paper1_e4_r010_f2/f3`, `paper1_e4_r050_f2/f3` | A3, A4 at `expert_ratio` 0.1 and 0.5 | F2 d32; F3 d16 | F2 new 310–369 (shared by both shares); F3 place + 1200 (shared) | 480 |
| **Total** | | | | | **2,400** |

- **E3 settings:** the RLPD-style and JSRL settings are amendment 12's registered `baselines:` block,
  unchanged (tested). RLPD-style uses 1.5× gradient steps.
- **E5 (inference only, `configs/paper1_e5_transfer.yaml`, `dsp/transfer_eval.py`):**
  - Each saved agent is rebuilt as `FastGNNDQN` built it, its encoder and Q head are loaded, and
    nothing is trained.
  - **Targets:**
    - **F3:** the 60 held-out places at d = 32 under stage B's acceptance rule, target j at
      `seed_index` 1000 + j.
    - **F2:** new F2 d = 32 instances at seeds 370–429.
    - **No target is an instance any unit trained on, in any registration.** `dsp.transfer_eval
      targets` fingerprints each target's base graph (node coordinates and edges, SHA-256). It
      compares the fingerprints with every instance in every F2 or F3 instance file a registration
      trains on, comparing geonameids too for F3. The F2 files are stage B, amendments 8, 10 and 12,
      and amendment 14's E2–E4. The F3 files are stage B, the thesis-rate arm, amendment 12 and
      amendment 13's d24. Any overlap stops the build. The comparison is recorded in the targets file
      (`overlap_check`) and reported.
  - **Queries per (agent, target):** 10 perturbation states of the target's own stream × 40
    held-out starts, using the target's goal. Budget 300 is primary and 1000 secondary.
  - States and starts depend only on the target, so every agent sees the same queries.
- **E6 (analysis only):** amendment 13's T5 units, with per-ball covariates `deg4_share` and
  `right_angle_share`.
- **E7 (`configs/paper1_e7_cost.yaml`, `dsp/cost_bench.py`):**
  - **Workload:** the first 20 registered instances per cell, 40 held-out starts each.
  - **Solvers:** `ClassicalDijkstra` and `ClassicalAStar` (the demonstration oracle) are timed per
    query, then re-solved after one perturbation.
  - **Agents:** where a saved default-setting A4 agent exists, its inference time per query is
    timed.
  - **Conditions:** single thread, idle machine, after every training unit. D* Lite is not run,
    because there is none in the repository.

## 3. Implementation

**Code:**
- `dsp/encoders.py`, `dsp/fastdqn.py`: `gin_matched` (`matched_width`);
- `dsp/arms.py`: arms B1–B3 are allowed in the paper1 design;
- `dsp/transfer_eval.py` (E5); `dsp/cost_bench.py` (E7);
- `dsp/paper1_a14.py`: the analysis.

Every earlier config and unit is unchanged: `gin_matched` is a new encoder kind, and the B-arm gate
widens only for paper1 configs.

**Configs:** the eleven training configs above, `paper1_e5_transfer.yaml` and
`paper1_e7_cost.yaml`.

**Tests:** `tests/test_paper1_a14.py`. It covers:
- configs and the 2,400 unit total;
- seed ranges disjoint from every registered range and from each other (except where shared by
  design);
- amendment 12's baseline settings unchanged;
- the GIN width and parameter count;
- saved-agent loading, by round trip for SAGE and GIN;
- deterministic, shared transfer targets;
- the analysis helpers.

`tests/test_paper1_w1.py` and `tests/test_paper1_w2.py` are updated for the two code changes.

**Smoke runs (dev instances, 2 iterations; pipeline only, no outcome read):**
- every training config through `dsp.run`;
- the transfer pipeline (8 agents, 3 targets each, 400 queries per target);
- the cost benchmark on every cell.

## 3a. Checks after the merge (filled in before registration)

- Full test suite (2026-12-22, merged tree `64f1052`): 561 passed, 6 skipped, 1 xfailed, 1 failed. The
  failure is `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`, the GPU latency
  threshold that fails only under machine load (as in amendment 13 §3a; six reproduction runs were using
  the CPU at the time).
- Reproduction check, six registered units (2026-12-22, `64f1052`): stage B F2 d32 seed 0 A3 and A4,
  amendment 8 F2 L = 4 d32 seed 0 A3 and A4, stage B F3 d32 seed 0 A4 and A5, each rerun at its own
  stored config and instance with one thread: rows identical apart from timing fields, all six.
- Amendment 13's units accepted under this registration: all 2,580 (`dsp.report.check_units` with the
  new `accepted_prior.yaml` entry for `af0f49f`; F2 600, F3 seed 1 240, F3 seed 2 420, d24 360, NY 480,
  BAY 480). Both accepted-prior entries satisfy diff == changed (c82d53b: 123 files; af0f49f: 34).
- E5 target overlap check (`python -m dsp.transfer_eval targets`, 2026-12-22): F3, no overlap with 290
  trained instances in 4 files; F2, no overlap with 610 instances in 7 files. 60 targets per family.

## 4. Analyses (descriptive; `dsp/paper1_a14.py`)

**Common rules:**
- **Floor guard:** a contrast whose two arms both average below 0.10 is "uninformative (floor)".
- **Units of analysis:** on F3 cells the place is the unit (one training seed per place in E2–E4);
  elsewhere the seed or ball.

**E1:**
- per-seed slope of Δ per doubling of L over L = 2, 4, 8 (`dsp.depth.slope_per_doubling`), with
  its 95% CI;
- L = 2 uses amendment 8's units (stage B 0–59, amendment 8 60–119), read through their manifests;
- shown beside amendment 8's full-width slope, 0.027 [0.011, 0.044];
- per-L reach for each arm, and Δ per L.

**E2:**
- Δ per cell, with reach per arm;
- beside the registered GraphSAGE Δ of the same cell (stage A F1 d32, stage B F2 d32, F3 d16/d32);
- descriptive ordering flags: F1 |Δ| < 0.05; F2 and F3 CIs above 0.

**E3, per cell:**
- reach per arm;
- Δ under RLPD-style replay (B2 − B1);
- each baseline against stage B's registered A3 and A4 reach of the same cell (Welch), stated as a
  comparison across registrations;
- JSRL's final hand-over step `final_h`, and the share of units reaching h = 0.

**E4:**
- Δ at each share and cell, beside the registered Δ at 0.30 for the same cell (stage B; different
  seeds).

**E5, per family:**
- transfer reach per agent, the mean over targets;
- per arm, with a 95% CI;
- Δ under transfer, paired by source seed;
- Δ in-instance, from the sources' own registered primary reach;
- the per-agent ratio of transfer to in-instance reach (agents with in-instance reach > 0), and the
  ratio of means.

**E6, per region and d:**
- Spearman correlation of per-ball Δ with each covariate, with a bootstrap 95% CI (resampling balls,
  10,000 replicates, seed 20261213);
- mean Δ by covariate quartile, with 95% CIs;
- pooled across regions per d, with region as a stratum: ranks are taken within region and the
  bootstrap resamples within region;
- one figure (`reports/figures/a14_e6_dimacs_structure.png`): binned Δ against right-angle share, by
  region;
- one row per ball saved in `analysis.json` under `e6.balls`: region, d, ball, A3 and A4 reach (primary
  metric), Δ, `deg4_share` and `right_angle_share` (480 rows), so that the paper's structure figure can
  plot balls and covariate values rather than only quartiles (investigator decision, 2026-12-11).

The report states that Δ per ball comes from one seed, and that this analysis was planned on
2026-12-09, before amendment 13 ran.

**E7, per arm and cell (amendment 14's units, and the default-setting A3/A4 units of every registered
cell this amendment reads: stage A F1 d32; stage B F2 d16 and d32, F3 d16 and d32; amendment 8 F2 L = 2;
amendment 10 F2 L = 2; amendment 13 F3 d32 training seed 2; each labelled "registered default"):**
- reach is the **primary metric**, mean held-out reach over the last 10 iterations, as in every other
  analysis (not the final evaluation's `heldout_reach_rate`);
- a field that an older registered row does not record (no `demo` block) is left out, and reported as
  missing rather than zero. Training wall times of different registrations were measured under different
  machine loads (amendment 12's pause; amendment 13's interruptions on 2026-12-11), so the median is
  reported beside the mean and cross-registration timing is descriptive only;
- (investigator decision, 2026-12-11: E7 uses the primary metric and includes the default runs wherever
  saved records exist);
- training wall time;
- A* calls (demonstration routes; generation time = calls × the cell's A* time per query);
- stored demonstration transitions;
- median route cost ratio of successful held-out routes;
- the solver and inference timings;
- one figure (`reports/figures/a14_e7_cost.png`): stored transitions and wall time against reach.

## 5. Seeds and data

| Family | Already used (registered) | Amendment 14 |
|---|---|---|
| F1 (master 20261122) | 0–59 | 60–119 (E2) |
| F2 (master 20261126) | d32: 0–189; d16: 0–59 | 190–249 (E2), 250–309 at d16 and d32 (E3), 310–369 (E4), 370–429 (E5 targets, never trained) |
| F3 training seeds on stage B's places | 0–59, 200–209 (pilot places), 300–359 (amendment 13) | place + 600 (E2), + 900 (E3), + 1200 (E4) |
| F3 places | stage B's 60; the amendment 12 pilot's 10 | the 60 new places, as E5 targets only (`seed_index` 1000–1059) |
| E1 | — | amendment 8's F2 d32 seeds 0–119, reused deliberately for pairing |

## 6. Power

None claimed (descriptive). Cells have 60 seeds or places (E1: 120 seeds). E5 has 60 agents per arm
and family, each averaged over 60 targets × 400 queries.

## 7. CPU estimate

These figures use the dev benchmark (code report §8) and amendment 12's pilot cost ratios.

| Item | Units | Rate (s/unit) | Unit-hours |
|---|---|---|---|
| E1 | 480 | L4 1,266, L8 1,732 | 200 |
| E2 | 480 | about 950 (assumed, GIN close to SAGE) | 127 |
| E3 | 960 | HER about 900; RLPD-style 1.6–2.0× A4; JSRL 0.8–0.9× A4 | about 310 |
| E4 | 480 | about 900 | 120 |
| **Training total** | **2,400** | | **about 760, about 25 h on 31 workers** |
| E5 | 240 agents | under 10 min each | about 35 |
| E7 | one process | | under 1 h |

## 8. Run order

1. **Merge and check:** after amendment 13's units and analysis are committed on `paper1-code`,
   merge this work (branch `paper1-a14-wip`) and commit. Never push. Then, before registering, check
   and record in section 3a:
   - **the full test suite;**
   - **the reproduction check:** the six registered units of amendment 13 §3a (stage B F2 d32 seed 0
     A3/A4, amendment 8 F2 L = 4 d32 seed 0 A3/A4, stage B F3 d32 seed 0 A4/A5) rerun with the merged
     code, identical apart from timing. The merge changes `dsp/encoders.py`, `dsp/fastdqn.py` and
     `dsp/arms.py`, which amendment 13 registered;
   - **acceptance:** amendment 13's units are still accepted by `dsp.report.check_units` under the
     extended registration, through a new `accepted_prior.yaml` entry for amendment 13's
     registration commit.
2. **Build the instances from a clean tree:**
   - `python -m dsp.run instances --config <config>` for `paper1_e2_gin_f1`, `paper1_e2_gin_f2`,
     `paper1_e3_base_f2` and `paper1_e4_r010_f2`;
   - `python -m dsp.transfer_eval targets`.
   - Commit them.
3. **Register:**
   - add this document, the code, the configs, the instance and target files, and amendment 13's
     unit manifests (`units.sha256`) read here to `prereg/SHA256SUMS`;
   - extend `prereg/accepted_prior.yaml` by exactly the files whose hash differs: the existing
     c82d53b entry, plus a new entry for amendment 13's registration commit covering its six
     configs;
   - commit "Register amendment 14".
4. **Run blind**, under `scripts/keep_awake.py`, inspecting no outcome until every step has
   finished:
   - training in this order: E1 (L8, L4), E3 (F3, F2), E2 (F3, F2, F1), E4 (F2 r010, F2 r050,
     F3 r010, F3 r050), each with `python -m dsp.run units --config <config> --workers 31`;
   - then `python -m dsp.transfer_eval run --workers 31`;
   - then `python -m dsp.cost_bench` on the idle machine.
5. **Commit the results:** units, weights, transfer records, the benchmark, and `units.sha256` per
   folder.
6. **Analyse once:** run `python -m dsp.paper1_a14` once and commit its output unchanged.
7. **Report:** write `reports/amendment14_report.md` (descriptive, in the style of
   `reports/amendment12_report.md`), then stop.

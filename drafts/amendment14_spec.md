# Amendment 14 spec (exploratory, Paper 1): investigator-approved design to draft from

**Status:**
- Written 2026-12-10 for the Claude Code session in `demo-signal-pilot`. This file is the design
  approved in chat; it is not itself the amendment.
- Draft `prereg/amendments/2026-12-1x_paper1_exploratory.md` from it in the repo's amendment format.
- Register it after amendment 13's confirmatory runs and analysis are committed. Then run it blind
  and analyse once.
- Everything here is **exploratory and descriptive**. There are no confirmatory tests, no Holm
  family and no claims beyond description. Report 95% CIs and IQMs. Readings under the four-way
  rule may be given for orientation, labelled "exploratory, uncorrected", using the margin rule of
  §7.3 (0.2 × earlier full-route reach, clamped to 0.05–0.10).

**General rules:**
- Δ = A4 − A3 everywhere.
- 60 training seeds or places per cell unless stated.
- New seed indices: choose ranges that avoid every registered range (stage A/B; amendments 5,
  8–13, including the F3 seed-2 index place + 300 and all pilot seeds and places). Record the
  ranges in each config header. On the registered F3 places, a new training seed uses place
  index + 600, + 900 and so on.
- **The 60 new F3 places (walk positions 283–838) are reserved as the held-out transfer set
  (E5).** No training runs on them.
- Every unit saves its final weights. Use keep-awake for every run.

## E1. Matched depth (narrow encoder)

- **Configs:** `paper1_narrow_L4` and `paper1_narrow_L8`, as built in the sprint.
- **Arms and cells:** A3 and A4; F2 at d = 32 on amendment 8's instances, seeds 0–119; widths 48
  and 35. They pair by seed with amendment 8's L = 2 units, which are the narrow L = 2 cell.
- **Analysis:** per-seed slope of Δ per doubling (`dsp.depth.slope_per_doubling`) over L = 2, 4
  and 8, with a 95% CI. Show it beside amendment 8's full-width slope (0.027 [0.011, 0.044]). Also
  give per-L reach for each arm.
- **Units:** 480.

## E2. Second encoder (GIN)

- **Arms:** A3 and A4 with `model.encoder: gin`, L = 2, width set so the parameter count matches
  the GraphSAGE default (report it).
- **Cells:**
  - F1 (625-node lattice) at d = 32;
  - F2 at d = 32 (stage B instance family, new seeds);
  - F3 at d = 16 and d = 32 on the 60 registered places, new training seed index (place + 600).
- **Analysis:** Δ per cell with 95% CI. Report whether the family ordering seen with GraphSAGE
  holds (F1 ≈ 0; F2 and F3 > 0), descriptively.
- **Units:** 480.

## E3. External baselines (60 seeds; amendment 12's registered settings, unchanged)

- **Arms:** HER, JSRL (report the final hand-over step), RLPD-style A3 and RLPD-style A4 (1.5×
  gradient steps; call it "RLPD-style").
- **Cells:** F2 d = 16 and 32 (new seeds); F3 d = 16 and 32 on the registered places (training
  seed place + 900).
- **Analysis:**
  - reach per arm and cell, with 95% CIs;
  - Δ under RLPD-style replay (RLPD-A4 − RLPD-A3);
  - each baseline set against the registered A3 and A4 reach of the same cell (stage B), stated as
    a comparison across registrations.
- **Floor guard** as usual.
- **Units:** 960.

## E4. Demonstration share

- **Arms:** A3 and A4 at `expert_ratio` 0.1 and 0.5 (default 0.3).
- **Cells:** F2 d = 32 (new seeds) and F3 d = 16 (registered places, new training seed index).
- **Analysis:** Δ per share with 95% CI. Does Δ keep its sign at 0.1 and 0.5?
- **Units:** 480.

## E5. Zero-shot transfer (inference only)

Load saved weights. Do no training.

- **F3:**
  - Take every amendment 13 F3 d = 32 unit (A3, A4; both training seeds).
  - Evaluate each one on the 60 held-out new places at d = 32: 40 held-out starts × 10 fresh
    perturbations, using the place's own goal.
  - Report the reach of A3- and A4-trained agents on unseen places, and Δ under transfer.
- **F2:** evaluate amendment 13's F2 A3 and A4 units on 60 other F2 d = 32 instances that no unit
  trained on.
- **Analysis:**
  - transfer reach per arm with 95% CIs (unit = trained agent, averaged over target instances);
  - Δ under transfer;
  - the ratio of transfer reach to in-instance reach.

## E6. DIMACS structure

Uses amendment 13's T5 units only; nothing is run.

- **Per ball:**
  - Δ (one seed per ball, so noisy);
  - `deg4_share` and `right_angle_share`.
- **By region and d:**
  - Spearman correlation of Δ with each covariate, with a bootstrap 95% CI (resampling balls;
    seed recorded);
  - mean Δ by covariate quartile, with 95% CIs;
  - one figure: Δ against grid-likeness, binned, by region.
- **Pooled across regions:** the same, with region as a stratum.
- State in the report that Δ per ball comes from one seed, and that this analysis was planned
  before the outcomes were seen. It was planned on 2026-12-09, before amendment 13 ran.

## E7. Cost and memory

- **Per arm and cell (from amendment 13 and E1–E4 unit records):**
  - training wall time;
  - demonstration-generation time (A* calls × time per call);
  - stored demonstration transitions;
  - inference time per query.
- **Solvers, on the same workloads:** Dijkstra and A* solve time per query and re-solve time
  after a perturbation, measured on the same machine. No D* Lite (not in the repo).
- **Route cost** of successful agent routes relative to the solver's optimum, per arm.
- **One figure:** stored transitions and wall time against reach, per arm and family.

## Totals and order

- **About 2,400 training units** (E1 480, E2 480, E3 960, E4 480), plus inference (E5) and
  analysis only (E6, E7). That is roughly 25–30 h on 31 workers; recompute from the configs
  before registering.
- **Run order:** E1, E3 (longest), E2, E4, then the E5 inference, then E6 and E7.
- **Afterwards:**
  - one analysis script, `dsp/paper1_a14.py`, run once, with its output committed unchanged;
  - `reports/amendment14_report.md`, in the style of `reports/amendment12_report.md` (descriptive
    throughout).

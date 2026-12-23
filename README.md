# demo-signal-pilot

Pre-registered pilot. Do solver demonstrations replayed into a GraphSAGE-DQN router supply a
goal-reaching signal, which goal-adjacent transitions alone can provide, or route knowledge,
which needs full routes? And does the answer change as graph diameter grows at fixed node count?

Private, local-only until a private GitHub remote is supplied. Synthetic graphs and public data
only.

## Status

| Milestone | Status |
|---|---|
| M0 audit, repo set-up, GPU verification | done (`reports/m0_audit.md`) |
| M1 F1 generator, six arms, tests, smoke runs | done (`reports/m1_report.md`) |
| M2 pre-registration (hash recorded), runtime benchmark | done (`reports/m2_report.md`); registered at `a3e7c50` |
| Amendment 1: 60 seeds, 100 iterations, AUC and oscillation | committed before any stage A unit (`prereg/amendments/2026-11-22_seeds60_budget100.md`) |
| M3 stage A run and pre-registered analysis | done: 1,560 units (`633b5bf`), analysis run once (`2668272`); report `reports/m3_report.md` |
| Amendment 2: stage B (F2 random geometric and F3 OSM roads; depth axis L = 4, 8) | registered before any stage B unit (`prereg/amendments/2026-11-25_stage_b.md`); code at `578453d`; estimated 19 h (priority 1) and 18 h (priority 2) on CPU |
| Amendment 3: F3 at the thesis perturbation rates (secondary, 80 units); OSM extract provenance; run order | registered before any stage B unit (`prereg/amendments/2026-11-26_f3_thesis_rates.md`) |
| Amendment 4: F3 thesis-rate arm crash (pre-seed cap 20), cap 200 and floor guard; units under an earlier registration | registered before any stage B outcome was read (`prereg/amendments/2026-11-26_preseed_cap_floor.md`, `bd63025`) |
| Stage B priority 1 | done: F2 and F3 900 + 900 units (`68f991c`), F3 thesis-rate 80 units (`7f135f3`); registered analyses run once (`ad2710d`, `ea33787`, `7edf69a`); report `reports/stage_b_p1_report.md` |
| Amendment 5: size-matched follow-up (F1 lattices at F2's node counts, 144 / 529 / 1,225; F3 at d = 16 with 200 iterations; primary readings (a) structure and (b) size; floor guard on every H1 reading; structural features) | done: registered before any follow-up unit (`prereg/amendments/2026-11-27_size_matched_followup.md`, `64b9545`); F1-S 720 + F3-L 120 units (`823ae19`); analyses run once (`448b6e8`, `f5231f3`, `98fc53c`); report `reports/followup_a5_report.md` |
| Amendment 6: route-level features (path multiplicity) against the gap; exploratory, no training | done: registered before any route feature was related to an outcome (`prereg/amendments/2026-11-27_route_features.md`, `10bc3e9`); analysis run once (`6e81cde`); reading "path multiplicity does not explain the gap"; report `reports/amendment6_report.md` |
| Stage B priority 2 (depth on the 625-node lattice) | withdrawn by amendment 8, never run |
| Amendment 8: depth axis retargeted to F2 and F1-S at d = 32 (L = 2, 4, 8; A3, A4; 120 seeds; P1 F2 slope per doubling, P2 F2 minus F1-S, Holm; substitution only if A3 rises) | registered before any amendment 8 unit (`prereg/amendments/2026-11-29_depth_retargeted.md`); 1,200 units (`08789bc`); analysis run once (results/followup_depth/); reading P1 "depth widens the gap", P2 "no evidence that depth changes the structure difference" |
| Amendment 9: WL structural redundancy (goal-marker initial colour, L = 2, 4, 8) and Balanced Forman curvature; one pre-registered prediction (F1 > F2 > F3); exploratory relation to the gap; no training | registered before any feature value was looked at (`prereg/amendments/2026-12-02_wl_curvature.md`, `39ee012`); analysis run once (`8badaef`); reading "ranking partly confirmed" (2 of 9); report `reports/amendment9_report.md` |
| Amendment 10: embedding measures with saved weights (F2 and F1-S, d = 32, L = 2, 4, 8; A3, A4; seeds 120-179; P1 sigma, P2 kappa slope, P3 A3-A4 CKA, Holm over 8) | registered before any amendment 10 unit (`prereg/amendments/2026-12-02_embedding_measures.md`, `4ab665c`); 720 units with weights (`9cbd377`); analysis run once (`7946dc9`); readings P1 "mixed", P2 "not confirmed" (F1-S opposite sign), P3 "confirmed"; report `reports/amendment10_report.md` |
| Amendment 11: goal marker against a zero-marker control (F2, d = 32, L = 2, 4, 8; A3, A4; seeds 0-119; H3 paired gap-slope difference, S1 kappa slope with the marker) | registered before any amendment 11 unit (`prereg/amendments/2026-12-03_goal_marker.md`, `2f37eb3`); 1,440 units with weights (`11dfe86`); analysis run once (`cb4eb13`); readings H3 "goal marking removes the depth widening" (the flip comes from L = 2; no marker effect at L = 4, 8), S1 "falls" (p 0.042, borderline); report `reports/amendment11_report.md` |
| Amendment 12: implementation pilot of two external baselines (F2 d = 32 seeds 180-189, F3 d = 16 new places 200-209; L = 2; RLPD-GE, RLPD-FR, JSRL, A3, A4; descriptive checks (a)-(d) and a 3x-cost inclusion rule) | registered before any amendment 12 unit (`prereg/amendments/2026-12-06_baselines_pilot.md`, `19a3833`); 100 units with weights (`d8507d3`); summary run once (`018ab84`); all three baselines enter the Paper 1 plan (RLPD-FR about A4, RLPD-GE about A3, JSRL between; cost about 1.6-1.9x A4 for RLPD and 0.9x for JSRL, pause-corrected); report `reports/amendment12_report.md` |
| Amendment 13: Paper 1 confirmatory tests (T1 labelling and T2 margin-off on F2/F3 d = 32, T4 F3 roads d = 24, T5 DIMACS NY/BAY d = 16/32; Holm over four) | registered before any amendment 13 unit (`prereg/amendments/2026-12-10_paper1_confirmatory.md`, `af0f49f`); 2,580 units with weights (`bb23e7d`); analysis run once (`fe80da2`); T1 equivalent, T2 equivalent, T4 difference (+0.164), T5 difference (+0.117); T5 per-cell readings computed afterwards (a reported deviation); report `reports/amendment13_report.md` |
| Amendment 14: Paper 1 exploratory analyses (E1 matched depth, E2 GIN, E3 baselines, E4 demonstration share, E5 zero-shot transfer, E6 DIMACS structure, E7 cost; uncorrected) | registered before any amendment 14 unit (`prereg/amendments/2026-12-11_paper1_exploratory.md`, `6ca6bc4`); 2,400 units with weights, 240 transfer records and the cost benchmark (`77d2ab9`); analysis run once (`5f170d5`; the text summary crashed after the results were saved and was written afterwards, a reported deviation); E1 slope +0.045 per doubling, E2 to E4 keep the sign of the gap, E5 no transfer to unseen graphs, E6 weak, E7 no speed advantage over Dijkstra; report `reports/amendment14_report.md` |

## Standing rules for future amendments

- **Save final model checkpoints (investigator, 2026-12-02).** Every amendment that trains units must
  save each unit's final model `state_dict`, next to the unit file, and list it in the unit
  manifest. Embedding-level measures (goal contrast kappa_L, CKA) can then be computed later
  without retraining. Amendments 1–8 saved no weights: their "checkpoints" are evaluation
  records only.
- **Read node features for what they are.** The agent's node inputs are normalised coordinates,
  the active flag and the node penalty (`src/qwarm/env/pyg_adapter.py`); the goal enters only the
  Q head. Structural measures such as WL redundancy (amendment 9) therefore describe topology,
  not what the trained network fails to distinguish.

## Layout

- `src/qwarm/`, `vendor/thesis_scripts/`, `tests_thesis/`: vendored thesis code and tests
  (`VENDORED.md`).
- `dsp/`: this pilot's code. `dsp/device.py` refuses `"auto"` and refuses CUDA that is not
  really there. `dsp/stack.py` writes the stack record into every result file.
  - `graphs.py`, `instances.py`: F1 graphs and exact-diameter instances.
  - `demos.py`, `arms.py`: the arms (six primary + A3-native), evaluation after every iteration.
  - `analysis.py`: the pre-registered analysis (H1-H4, power functions).
  - `fastdqn.py`: the batched update, tested equal to the thesis agent.
  - `evaluate.py`, `reward.py`: thesis evaluation and reward calibration.
  - `run.py`: the resumable driver.
  - `families.py`, `sensitivity.py`, `depth.py`, `depth_report.py`: stage B families, the F3
    thesis-rate reading, the depth axis.
  - `features.py`, `followup.py`: amendment 5's structural features and analyses
    (`python -m dsp.followup f1s | f3l | features`).
  - `routes.py`, `route_analysis.py`: amendment 6's route-level features and analysis
    (`python -m dsp.route_analysis`).
  - `depth_followup.py`: amendment 8's depth analysis (`python -m dsp.depth_followup`); instances
    from `scripts/depth_instances.py`.
- `configs/stage_a.yaml`: the stage A design (60 iterations, CPU, 31 workers), plus the dev,
  smoke and bench profiles (dev instances only).
- `prereg/`: the pre-registration (`pilot.md`, `pilot.yaml`, `amendments/`, `SHA256SUMS`).
- `scripts/dev_curves.py`, `scripts/power_table.py`, `scripts/benchmark_summary.py`,
  `scripts/runtime_estimate.py`: M2 budget rule, power, device benchmark, runtime estimate.
- `scripts/verify_gpu.py`: writes `results/m0/gpu_check.json`.
- `scripts/check_smoke.py`: checks smoke unit files against the pipeline invariants.

## Environment

```
uv venv --python 3.11.15 .venv
uv pip install --python .venv/Scripts/python.exe --index-strategy unsafe-best-match -r requirements-lock.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/verify_gpu.py
.venv/Scripts/python.exe -m dsp.run instances --smoke           # topology only
.venv/Scripts/python.exe -m dsp.run units --smoke --workers 8 --device cpu
```

Experiment units (`python -m dsp.run units --workers 31`, no profile) refuse a dirty tree, any
command-line override, and any file whose hash differs from `prereg/SHA256SUMS`.

## Data and attribution

- **F1 and F2:** synthetic graphs, generated by this code.
- **F3 road networks** (stage B): derived from OpenStreetMap.
  - **Credit:** map data © OpenStreetMap contributors, available under the Open Database
    License (ODbL) 1.0, https://www.openstreetmap.org/copyright.
  - **Source:** Geofabrik's Australia extract, `australia-latest.osm.pbf`, from
    https://download.geofabrik.de/australia-oceania/.
    - Last-Modified 2026-11-23 23:40:06 GMT; replication timestamp 2026-11-23T21:21:17Z.
    - SHA-256 `356efea9b44783d96561865a7a3056db79fb4316564324e4a9d90e0e75633a53`.
  - **Derived databases:** the files in `data/f3/places/` and the F3 instance files in
    `results/stage_b_f3*/`. If they are ever released publicly, they must be offered under the
    ODbL.
- **Place frame:** GeoNames `cities5000` (CC BY 4.0, https://www.geonames.org).
- **Scope:** all 60 F3 places, and all F3 results, are Australian (`data/f3/DATA_SOURCES.md`).

# Amendment 3 (2026-11-26): F3 sensitivity arm at the thesis perturbation rates; data provenance; run order

- **Status:** committed before any stage B unit ran.
- **Scope:** it adds to amendment 2 (`2026-11-25_stage_b.md`) and changes nothing registered
  there.
- **Hashes:** `prereg/SHA256SUMS` is updated in the same commit.

## Who decided, and on what information

After reading amendment 2 and its runtime estimates, the investigator asked for the following
(2026-11-26):

> 1. Confirm the F3 sensitivity arm (thesis perturbation rates, up to 20 accepted places, A3 and
>    A4, d = 16 and 48) is in the stage B registration. If not, add it as an amendment now
>    (secondary).
> 2. Record the Geofabrik extract filename, date and SHA-256 in the registration, and add an
>    OpenStreetMap (ODbL) attribution note to the README.
> 3. [push to the private repository] before starting.
> Then run priority 1 (F2, then F3), blind, then the registered analysis once, then stop.
> Queue priority 2 only after I approve.

The arm was not in amendment 2. It had not been proposed earlier, and the investigator's choice
then was "halve for F3 only". It is added here.

**Information available:** stage A's results; topology-only diagnostics. No stage B unit had run.

## 1. The F3 sensitivity arm (secondary)

**Purpose:** to show whether F3's A3 vs A4 reading depends on the decision to halve the
perturbation rates (amendment 2, section 2.4).

**Design** (`configs/stage_b_f3_thesis.yaml`):
- the main F3 instances, unchanged: same place, centre, hop ball, query, weight seed and
  calibration. The calibration uses only the unperturbed graph, so it does not depend on the
  rates.
- the thesis perturbation rates: each directed edge off with probability 0.15, each node 0.05;
- arms A3 and A4;
- d = 16 and 48;
- the same training seeds.

So each sensitivity unit is paired with the main F3 unit of the same seed and arm. Only the
perturbation rates differ.

**Selection** (`scripts/build_f3_thesis_rates.py`, topology only, from a clean tree): walking the
seed indices in order, take the first 20 whose d = 16 and d = 48 instances both pass the
feasibility check at the thesis rates.

- **First pass, under amendment 2's rule:**
  - The rule: at least 40 band candidates, and at least 60% of 20 perturbation states with 40
    usable starts.
  - Only 4 of the 60 seeds qualified (3, 4, 18, 40), which is too few for any reading. The
    record is `results/stage_b_f3_thesis/instances_rule060.json`, built at `f5b6ad0`.
  - At the thesis rates, the median over seeds of the lower of a seed's two usable shares
    (d = 16, d = 48) is 0.30. At half the rates every F3 instance has at least 0.60 (medians
    0.75–0.80). That is the fragmentation found in amendment 2.
- **Rule for this arm only (`b7d377f`):**
  - At least 25% usable states, with the evaluation redraw cap raised from 20 to 200.
  - An evaluation can then fail only if all 201 draws are unusable: probability 0.75^201 ≈
    8 × 10⁻²⁶.
  - The evaluation state is still the first post-training perturbation that qualifies. Only the
    cap changes, and it binds only on failure.
- **Result** (`results/stage_b_f3_thesis/instances.json`, at `b7d377f`):
  - 20 seeds: 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 15, 16, 18, 19, 20, 23, 24, 25. That is 20
    of the first 26 F3 seeds, so the sample is barely filtered.
  - Thesis-rate usable share: median 0.48 at d = 16 and 0.53 at d = 48, minimum 0.25.
- **Units:** 20 seeds × 2 arms × 2 diameters = **80 units**, in `results/stage_b_f3_thesis/`.

**Analysis** (`dsp/sensitivity.py`; `python -m dsp.sensitivity`, once, after the main F3 units
and these). On the 20 seeds, at each of d = 16 and 48:
- at the thesis rates: A3 and A4 means; A3 − A4 with its 95% paired-t CI; its TOST at margin
  0.10, unadjusted;
- at half the rates: A3 − A4 on the same seeds, from the main F3 units;
- the change in A3 − A4 (thesis minus half), paired by seed;
- each arm's change in reach.

**Reading:** descriptive. The halving is supported if A3 − A4 at the thesis rates is also within
±0.10 (unadjusted TOST) and its change from half rates has a 95% CI that includes 0. Otherwise
the F3 reading is reported as dependent on the perturbation rate.

**Before reading any outcome, the runner checks:**
- every sensitivity unit and every main F3 unit (experiment mode, the registration in force, a
  clean tree, the registered device);
- that each pair used the same instance.

**Runtime:** about 24 h of summed unit time, about 1–1.5 h on 31 workers. It is computed from the
F3 cell estimates of amendment 2, plus redraw overhead at the thesis rates.

## 2. Data provenance (recorded here as part of the registration)

- **OpenStreetMap extract:**
  - file `australia-latest.osm.pbf`, from https://download.geofabrik.de/australia-oceania/;
  - Last-Modified: Mon, 23 Nov 2026 23:40:06 GMT; replication timestamp 2026-11-23T21:21:17Z;
  - 977,558,492 bytes;
  - SHA-256 `356efea9b44783d96561865a7a3056db79fb4316564324e4a9d90e0e75633a53`;
  - MD5 `ee8be23488f18c167738216a8f4317d2`, matching Geofabrik's published `.md5`.
- **Licence:** © OpenStreetMap contributors, ODbL 1.0. Attribution is in `README.md` and
  `data/f3/DATA_SOURCES.md`.
- **GeoNames:** `cities5000.zip`, downloaded 2026-11-24T13:16:47Z, SHA-256
  `a032af7a47d61eceb537916272cd1b573db40b59557a270f5fb8f2c9c798e22d`, CC BY 4.0.
- **Scope:** all 60 F3 places are Australian. F3 results describe Australian road networks only.

## 3. How F2 and F3 relate to F1 (interpretation note, no change to any test)

- **F1** varies the diameter at a fixed size: 625 nodes, mean degree 3.8–4.1.
- **F2 and F3** keep the local structure fixed and grow the graph. The node count rises with D:
  about 150 → 530 → 1,200 (F2) and 110 → 480 → 1,180 (F3) at d = 16 → 32 → 48. So in F2 and F3,
  diameter and size change together.
- **What each claim can rest on:** results are reported with F1 as the test that isolates
  diameter at a fixed size, and F2 and F3 as tests of whether the result holds on random
  geometric and real road graphs. A diameter trend within F2 or F3 is not read as an effect of
  diameter alone.

## 4. Run order

1. **Priority 1** (after the push to the private repository):
   1. F2 (`configs/stage_b_f2.yaml`), then F3 (`configs/stage_b_f3.yaml`), then the F3
      sensitivity arm (`configs/stage_b_f3_thesis.yaml`).
   2. Each is run by `python -m dsp.run units --config <config> --workers 31`, under
      `scripts/keep_awake.py`, blind.
   3. Then the units and a SHA-256 manifest are committed.
   4. Then each registered analysis runs once:
      - `python -m dsp.report --config configs/stage_b_f2.yaml`;
      - the same for F3;
      - `python -m dsp.sensitivity`.
   5. Then stop.
   - About 20–21 h in all: F2 10.7 h, F3 8.4 h, sensitivity about 1–1.5 h.
2. **Priority 2** (depth; amendment 2, section 3) is queued only after the investigator approves
   it, following the priority 1 report.

## Machine-readable summary

```yaml
amendment: 3
date: "2026-11-26"
before_any_stage_b_unit: true
adds_to: prereg/amendments/2026-11-25_stage_b.md
f3_thesis_rates_arm:
  config: configs/stage_b_f3_thesis.yaml
  instances: results/stage_b_f3_thesis/instances.json      # = main F3 instances of the selected seeds
  perturbation: {edge: 0.15, node: 0.05}                     # thesis rates (main F3: 0.075 / 0.025)
  seeds: [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 15, 16, 18, 19, 20, 23, 24, 25]
  selection: first 20 seeds whose d16 and d48 instances have >= 25% usable states at the thesis rates
  first_selection_rule_060: {seeds: [3, 4, 18, 40], file: results/stage_b_f3_thesis/instances_rule060.json}
  max_eval_redraws: 200                                      # this arm only; main designs 20
  arms: [A3_goal_adjacent, A4_full_route]
  diameters: [16, 48]
  units: 80
  status: secondary, descriptive
  analysis: python -m dsp.sensitivity (once)
osm_extract: {file: australia-latest.osm.pbf, source: Geofabrik, last_modified: "2026-11-23T23:40:06Z",
              replication_timestamp: "2026-11-23T21:21:17Z",
              sha256: 356efea9b44783d96561865a7a3056db79fb4316564324e4a9d90e0e75633a53, licence: ODbL 1.0}
scope_f3: Australia only
interpretation: F1 isolates diameter at fixed size; F2/F3 test realistic graphs, where size grows with diameter
run_order: [F2, F3, F3_thesis_rates, analyses once each, stop; priority 2 only after approval]
```

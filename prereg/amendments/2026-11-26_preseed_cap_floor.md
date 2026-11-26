# Amendment 4 (2026-11-26): F3 thesis-rate arm, pre-seed fallback cap and floor guard; units under an earlier registration

- **Status:** committed before any F3 thesis-rate unit completed, and before any stage B outcome was
  read. The 1,800 F2 and F3 units exist (committed at `68f991c`); none has been analysed.
- **Scope:** the F3 thesis-rate sensitivity arm (amendment 3), plus one rule that lets the
  registered analyses use units run under the registration at `c82d53b`. Nothing else in
  amendments 2 and 3 changes.
- **Hashes:** `prereg/SHA256SUMS` is updated in the same commit.

## Who decided, and on what information

The sensitivity arm stopped at its first unit (below). The investigator was shown the cause and
the topology-only solvability figures in section 2, and chose (2026-11-26):

> Raise cap + floor guard: for this arm only, raise the solver-route limit from 20 to 200 states,
> the same as evaluation; all 40 instances then pass. Report how often the training query can be
> solved. Count equivalence at the thesis rates as support for halving only where at least one
> arm's mean reach is 0.10 or more. Commit before any outcome is read, rerun the 80 units, then run
> the three analyses once each.

**Information available:** stage A's results; topology and solver diagnostics. No stage B
outcome had been read: the F2 and F3 units were complete but had not been analysed, and no
sensitivity unit had finished.

## 1. What happened

- **The run:** priority 1 ran F2 (900 units), then F3 (900 units), with no failure. F2 was paused
  once at the investigator's request, at 796 of 900, and resumed with the same command. The
  units are committed with SHA-256 manifests at `68f991c`.
- **The crash:** the sensitivity arm (`configs/stage_b_f3_thesis.yaml`, under `c82d53b`) stopped
  at its first unit with `RuntimeError: no solver route in 20 perturbation states`. The log is
  `results/stage_b_f3_thesis/run_crash_c82d53b.log`. No sensitivity unit file was written.
- **Root cause:** before training, A3 and A4 build the thesis pre-seed library over the first 3
  perturbation states of the instance's own stream. If that library is empty, `preseed_routes`
  tries 4, 5, ... states, up to a cap of 20 that was set for stage A, where the fallback was never
  needed. Amendment 3 raised the evaluation redraw cap to 200 but did not touch this cap.
  - At the thesis rates, the training query of seed 16 at d = 48 has its first solver route in
    state 29, and that of seed 24 at d = 48 in state 41.
  - A rerun would fail the same way, because the stream is seeded. So amendment 2's rule
    (rerun a crashed unit once) cannot apply.

## 2. Training-query solvability (topology only)

`scripts/f3_query_solvability.py`, run from a clean tree at `2543780`, writes
`results/stage_b_f3_thesis/query_solvability.json`.

- **What it measures:** for each of the 40 instances, at each rate, 200 perturbation states drawn
  from the instance graph's own stream (the stream the pre-seed library and training use), and
  whether the training query start → goal has a path in each.
- **Check:** the first state with a path matches, for every instance, the state where the
  pre-seed fallback stops (an independent diagnostic run through `preseed_library`).

Share of states in which the training query is solvable (median [min–max] over the 20 seeds):

| d | thesis rates (0.15 / 0.05) | half rates (0.075 / 0.025) |
|---|---|---|
| 16 | 0.34 [0.13–0.64]; none below 0.10 | 0.71 [0.34–0.95] |
| 48 | 0.10 [0.01–0.64]; 10 of 20 below 0.10 | 0.53 [0.20–0.92]; none below 0.10 |

- **The first solver route** comes later than state 3 for 7 of 20 instances at d = 16 and 12 of 20
  at d = 48 at the thesis rates. At half the rates that happens only for seed 5 at d = 16 (state 4).
- **Why this matters for the reading:** at d = 48 and the thesis rates, the training goal cannot
  be reached in about 90% of training iterations on half the instances. Both arms may then end
  near zero reach.
  - If both arms' mean reach is below 0.10, their paired difference lies inside the ±0.10 TOST
    margin almost by construction, so the test passes.
  - Amendment 3's reading rule would then count that as support for halving, though it says
    nothing about A3 against A4.
- **Not a filter:** amendment 3's selection checked only the evaluation states (at least 40 usable
  held-out starts), not the training query. This amendment does not re-select. The 20 seeds and
  40 instances are unchanged.

## 3. Changes

**3.1 Pre-seed fallback cap (sensitivity arm only)**
- `train.max_preseed_states: 200` in `configs/stage_b_f3_thesis.yaml`, the same as the arm's
  evaluation redraw cap.
- `dsp/arms.py`: `preseed_cap(T)` reads it, defaulting to 20 (the value every earlier unit ran
  with). `run_arm` passes it to `preseed_routes`. No other config sets the key, so F1, F2, F3 and
  the depth axis behave exactly as registered.
- With the cap at 200, all 40 instances have a pre-seed route (latest: state 41).
- The fallback stays a no-op whenever the first 3 states give a route.

**3.2 Reading of the sensitivity arm, with a floor guard**

At each of d = 16 and 48, from the thesis-rate means of A3 and A4:

| Condition | Reading |
|---|---|
| both means below 0.10 (`FLOOR` = the TOST margin) | **uninformative (both arms below 0.10)** |
| otherwise: A3 − A4 equivalent within ±0.10 (unadjusted TOST) and the 95% CI of its change from half rates includes 0 | **halving supported** |
| otherwise | **dependent on the perturbation rate** |

- `dsp/sensitivity.py` records the reading, its parts and the solvability summary in
  `analysis.json` and `analysis_summary.md`.
- Everything else in amendment 3's analysis is unchanged.

**3.3 Units run under an earlier registration**
- **The problem:** `dsp/report.py`'s `check_units` accepted a unit only if it ran under exactly the
  registration in force. This amendment changes registered files, so after it the F2 and F3
  units (run at `c82d53b`) would be refused by `python -m dsp.report` and by `dsp.sensitivity`.
- **The new rule:** `check_units` also accepts a unit declared in `prereg/accepted_prior.yaml`
  (registered here), under four conditions:
  1. the unit's recorded registration equals `prereg/SHA256SUMS` at the declared commit exactly.
     This is read from git and checked against the declared hash
     (`280a250a…a689` at `c82d53b`).
  2. its config is listed (`configs/stage_b_f2.yaml`, `configs/stage_b_f3.yaml`).
  3. every file whose hash differs from the registration in force is declared, with a reason.
  4. the unit's config is not among them.
- **The declared files:**
  - `dsp/arms.py`;
  - `dsp/report.py`;
  - `dsp/sensitivity.py`;
  - `configs/stage_b_f3_thesis.yaml`;
  - this amendment;
  - `prereg/accepted_prior.yaml`;
  - `results/stage_b_f3_thesis/query_solvability.json`;
  - the two unit manifests.
  None changes what the F2 and F3 units ran or the analysis applied to them.
- **Recording:** each analysis records how many units ran under each registration
  (`registrations` in its units summary).

**3.4 Registered here:** the F2 and F3 unit manifests (`results/stage_b_f2/units.sha256`,
`results/stage_b_f3/units.sha256`, 900 units each), so those units are fixed before the
sensitivity arm runs.

**Tests:** `tests/test_amendment4.py` (18 tests) covers:
- the cap's default and its override;
- the config scope;
- each acceptance condition, including refusals for an undeclared change, an uncovered config,
  an inexact record and a changed config;
- the registered list against git history;
- the three readings and the summary.

The pilot tests pass. The full suite has one failure, the GPU timing test
`tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`, which has failed since
M1.

## 4. Run order (replaces amendment 3, section 4, from this point)

1. Rerun the 80 sensitivity units from scratch under this registration:
   `python -m dsp.run units --config configs/stage_b_f3_thesis.yaml --workers 31`, under
   `scripts/keep_awake.py`, blind. Estimated 1–2 h: 24 h summed unit time from amendment 3, plus
   longer episodes where the goal cannot be reached.
2. Commit those units with a SHA-256 manifest.
3. Run each registered analysis once, from a clean tree:
   - `python -m dsp.report --config configs/stage_b_f2.yaml`;
   - the same for F3;
   - `python -m dsp.sensitivity`.
4. Stop. Priority 2 is queued only after the investigator approves it.

## Machine-readable summary

```yaml
amendment: 4
date: "2026-11-26"
before_any_stage_b_outcome_read: true
units_existing: {F2: 900, F3: 900, commit: 68f991c, analysed: false}
crash: {config: configs/stage_b_f3_thesis.yaml, commit: c82d53b, units_written: 0,
        error: "no solver route in 20 perturbation states",
        cause: "pre-seed fallback cap 20; seeds 16 and 24 at d48 need states 29 and 41",
        log: results/stage_b_f3_thesis/run_crash_c82d53b.log}
preseed_cap: {key: train.max_preseed_states, default: 20, f3_thesis_rates: 200}
query_solvability:
  file: results/stage_b_f3_thesis/query_solvability.json
  n_states: 200
  d16: {thesis_median: 0.34, half_median: 0.71}
  d48: {thesis_median: 0.10, half_median: 0.53, thesis_below_0.10: 10}
reading:
  floor: 0.10            # = TOST margin; both arm means below it -> uninformative
  halving_supported: equivalent (unadjusted TOST, +-0.10) and change CI95 includes 0 and not floor
  otherwise: dependent on the perturbation rate
accepted_prior: {file: prereg/accepted_prior.yaml, commit: c82d53b,
                 configs: [configs/stage_b_f2.yaml, configs/stage_b_f3.yaml]}
registered_manifests: [results/stage_b_f2/units.sha256, results/stage_b_f3/units.sha256]
run_order: [F3 thesis-rate units (80, from scratch), commit units, F2 analysis, F3 analysis,
            sensitivity analysis, stop; priority 2 only after approval]
```

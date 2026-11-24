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
| Stage B runs | not started: waiting for the investigator's go |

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
- `configs/stage_a.yaml`: the stage A design (60 iterations, CPU, 31 workers), plus the dev,
  smoke and bench profiles (dev instances only).
- `prereg/`: the pre-registration (`pilot.md`, `pilot.yaml`, `SHA256SUMS` over 68 files).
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

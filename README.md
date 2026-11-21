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
| M2 pre-registration (hash recorded), runtime benchmark | not started |
| M3 stage A run and pre-registered analysis | not started |

## Layout

- `src/qwarm/`, `vendor/thesis_scripts/`, `tests_thesis/`: vendored thesis code and tests
  (`VENDORED.md`).
- `dsp/`: this pilot's code. `dsp/device.py` refuses `"auto"` and refuses CUDA that is not
  really there. `dsp/stack.py` writes the stack record into every result file.
  - `graphs.py`, `instances.py`: F1 graphs and exact-diameter instances.
  - `demos.py`, `arms.py`: the six arms.
  - `fastdqn.py`: the batched update, tested equal to the thesis agent.
  - `evaluate.py`, `reward.py`: thesis evaluation and reward calibration.
  - `run.py`: the resumable driver.
- `configs/stage_a.yaml`: the stage A design (budget and device fixed at M2).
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

Experiment units (`python -m dsp.run units` without `--smoke`) refuse a dirty tree, and they
refuse to run until the pre-registration is committed (`prereg/SHA256SUMS`, M2).

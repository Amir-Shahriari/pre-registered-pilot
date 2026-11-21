# Vendored code

Nothing was committed or pushed to any source repository. Everything below was read with
`git archive` / `git show`, which do not modify the source repo.

## Thesis core

Source: local clone of `Thesis_Project` (C:\Users\amirh\Desktop\Thesis_Project), commit
`0fb9bb3c476fec064b555587690dbbd742a65f1a`, the commit the thesis results and the matched diameter
rerun used. That clone's `src/` is clean at this commit (only untracked run logs differ).

Copied verbatim:
- `src/qwarm/**` and `LICENSE` (MIT);
- `tests/` as `tests_thesis/`, minus three files that test the demo web app (`demo_app/` and
  fastapi are not part of this repo): `test_demo_app_server.py`, `test_demo_smoke.py`,
  `test_offline.py`;
- `scripts/{run_sweep_50x50,run_persistence_ablation,run_goaladj_ablation}.py` as
  `vendor/thesis_scripts/` (Dijkstra, the dual-budget evaluation and DQfD pretraining helpers).

## Reward-plumbing patches

Four files are taken instead from the private pilot repo `pdr-diameter`
(C:\Users\amirh\projects\pdr-diameter), commit `3efddc29ec4436fa09ac54bab9bf60474330dc75`:

- `src/qwarm/training/expert_seeding.py`
- `src/qwarm/replay/expert_replay_buffer.py`
- `src/qwarm/training/train_gnn_dqn.py`
- `src/qwarm/training/her.py`

They pass the calibrated `goal_bonus` / `cost_scale` through to the expert transitions,
goal-adjacent seeding and HER, which hard-coded +100 at the thesis commit, and add an optional
per-episode goal log. All of them are no-ops at the thesis defaults (`goal_bonus=100`,
`cost_scale=1`); see `pdr-diameter/VENDORED.md`. `diff -r --strip-trailing-cr` confirms that
`src/qwarm` here is identical to the vendored copy in `pdr-diameter`.

## Environment

`requirements-lock.txt` is the exact freeze of the environment that ran the matched rerun
(Python 3.11.15, torch 2.11.0+cu128, torch-geometric 2.8.0.post1). The thesis `uv.lock` pins a
CPU-only torch wheel on Windows and cannot give a GPU environment.

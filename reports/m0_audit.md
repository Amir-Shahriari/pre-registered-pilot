# M0 audit: reusable code, gaps, environment

Date: 2026-11-22. No existing repository was committed to or pushed.

## 1. Where the code is

| Brief name | Found at | State |
|---|---|---|
| qwarm-gnn-rl | Desktop/qwarm-gnn-rl | PUBLIC remote; branch `demo-ui-telemetry-redesign` with uncommitted edits to `gnn_dqn.py`, `dynamic_graph.py` and two run scripts. Not used. |
| qwarm-gnn-rl-staging | Desktop/qwarm-gnn-rl-staging | Same remote (public), older; no HER, no goal-adjacent ablation. Not used. |
| Thesis-Project | Desktop/**Thesis_Project** (underscore) | Remote `Amir-Shahriari/Thesis_Project`; HEAD `0fb9bb3`, `src/` clean. The most complete copy of the thesis code. **Source of the vendored core.** |
| thesis | Desktop/thesis | LaTeX, audits and ledgers only; no experiment code. |
| Hybrid-Path-Finding-Framework | **not on disk** | Only old Claude session folders (Jul 2026) remain under `~/.claude/projects`. Nothing to reuse. |
| old diameter pilot | **C:\Users\amirh\projects\pdr-diameter** (outside the Desktop) | Remote `Amir-Shahriari/pdr-diameter`; HEAD `3efddc2`, clean. Contains the cloud pilot branches and the later matched rerun. **Source of the reward-plumbing patches and the design/stack/driver patterns.** |

## 2. The prior evidence is not what the brief's CONTEXT says

The brief cites "only PDR reached goals at diameter 48; goal-adjacent seeding solved 4/30". That
is the **cloud pilot** (branches `diameter-pilot-0/60/1250`, 2026-11-04). Each of its three
sessions wrote its own driver with different budgets (50/120/70 episodes per iteration) and
expert pools, so its levels are not comparable with each other.

The same day a **matched rerun** (one driver, one config, pre-registered, 10 cells x 3 seeds x
5 arms x 4 levels, 600 runs, CPU) was done to check it. `pdr-diameter/reports/matched_rerun.md`:

| Diameter (median) | Cold | PDR | Goal-adjacent only | HER | Pretrain only |
|---|---|---|---|---|---|
| 6 | 24 | 30 | 30 | 19 | 24 |
| 15.5 | 3 | 25 | 22 | 13 | 8 |
| 30.5 | 0 | 16 | 18 | 9 | 0 |
| 48 | 0 | 12 | 8 | 15 | 0 |

(runs reaching the goal, of 30)

- Pre-registered trend tests: PDR - cold slope p(Holm) = 1.00; PDR - goal-adjacent p(Holm) = 1.00.
  "Pre-registered trend not confirmed." The 5 x 25 scale-up was put on hold pending your and
  your supervisor's decision.
- At diameter 48 the cloud-pilot pattern **did not replicate**: PDR 12/30, goal-adjacent 8/30,
  HER 15/30. Goal-adjacent matched PDR on reach at every diameter.
- Descriptive only: where both reached, PDR's routes were much closer to Dijkstra at short
  diameters (median cost ratio 1.63 vs 3.89 at d=6; 1.24 vs 2.90 at d=15.5), equal at 30.5.
- At diameters 30.5 and 48 training reach was still rising at the end of the thesis budget
  (2,000 episodes): long-horizon numbers are budget-limited, not converged.

The 2026-11-19 novelty report (`Desktop/reports/demo-goal-signal-vs-route-knowledge.md`, line 80
and finding 8) still quotes the cloud-pilot numbers.

## 3. Reusable

| Component | Where (vendored here) | Notes |
|---|---|---|
| GraphSAGE GNN-DQN | `src/qwarm/agents/gnn_dqn.py` | Goal-conditioned Q(s,a,g). **L = 2 SAGEConv layers, hard-coded**; hidden 64 at 25x25. DQfD margin loss on expert transitions (lambda 1.0, margin 0.8). |
| Training loop | `src/qwarm/training/train_gnn_dqn.py` | Mixed batches at expert_ratio rho (0.30); per-iteration perturbation; per-iteration expert refresh for PDR; HER hook (`her_k`); per-episode goal log. |
| Two-pool buffer (PDR) | `src/qwarm/replay/expert_replay_buffer.py` | Expert pool never evicted; expert steps stored with **full discounted MC return, done=True**. |
| Solver demonstrations | `src/qwarm/training/expert_seeding.py`, `oracles/pool.py` | `classical_only` pool: A* + Yen k-shortest (k=3) over 3 perturbation states at pre-seed. |
| HER | `src/qwarm/training/her.py` | "future" strategy, k=4; exact relabelling with calibrated goal bonus. |
| Pretrain-once (DQfD) | `vendor/thesis_scripts/run_persistence_ablation.py::pretrain_dqfd` | 1,000 steps, pool then removed. |
| Goal-adjacent block | `train_gnn_dqn.py`, `run_goaladj_ablation.py` | **All active in-edges of the goal** (read off adjacency, no solver). |
| Visited-node masking | `PathfindingEnv(mask_visited=True)` | Visited neighbours removed from the action set; no revisit penalty; boxed-in episodes end with no penalty. Same rule in the greedy evaluator. |
| Graph with diameter knob | `src/qwarm/env/dynamic_graph.py` (`n_chords`) | 25x25 grid + n random chords; nested chord sets per grid seed. Matched-rerun scan: 0 chords -> 48, 7 -> 30.5, 60 -> 15.5, 1250 -> 6 (medians). |
| Reward calibration | `pdr-diameter/pilot/design.py::calibrate` | cost_scale = mean step cost on 25 Dijkstra paths; goal_bonus = 5 x E[C*]. To be copied in M1. |
| Stack record, pooling guard, resumable parallel driver | `pdr-diameter/pilot/{stack,run}.py` | Atomic one-file-per-unit results, skip-if-exists resume, dirty-tree refusal. Patterns copied in M1. |
| Exact paired stats | `pdr-diameter/pilot/stats.py`, `qwarm/eval/statistics.py` | Sign-flip and McNemar helpers exist; to be checked in M1/M2. |

## 4. Missing (to build in M1-M2)

1. **A3 and A5 as specified.** No arm yet takes "goal-entering transitions from solver routes"
   or "random route segments matched in count to A3".
2. **Configurable depth L** (stage B).
3. **Per-instance diameter targeting** at 6/16/32/48 with achieved diameter and query hop
   distance logged per instance (old pilot used fixed chord counts; 7 chords gave 27-35).
4. **Held-out query evaluation.** The thesis and both pilots train and evaluate on the *same*
   single (start, goal) query; "reach" there is a greedy rollout of the trained query on the
   re-perturbed graph.
5. **Pure sparse reward** (S1 as worded). The thesis reward is per-step cost + goal bonus.
6. Potential-based shaping (S2) exists as `lambda_shape` but uses a static distance map (stage B).
7. F2 (random geometric) and F3 (OSMnx) generators (stage B).
8. Steps-to-first-success and demonstration-count fields in result rows.

## 5. Environment and GPU

- `.venv`: Python 3.11.15, torch **2.11.0+cu128** (CUDA build 12.8; arch list includes
  **sm_120**), torch-geometric 2.8.0.post1. RTX 5080, compute capability 12.0, driver 621.24.
- `results/m0/gpu_check.json` (commit `10a5a7a`, clean tree). It runs the thesis training loop
  with persistent expert replay on a 25x25 grid on `cuda`:
  - parameters of the online and target encoder and Q-head are all on cuda;
  - 6,535 forward-pass inputs were recorded through hooks, all on cuda, none on CPU;
  - 48 of 48 gradient batches were computed on cuda graph data;
  - 1,056 of 3,072 sampled transitions were expert transitions (34%; target ratio 0.30);
  - peak GPU memory was 67.5 MB.
- **Throughput:** the same check took 36.6 s on cuda and 1.19 s on one CPU thread, about 32x,
  with identical replay counts (`results/m0/cpu_comparison.json`). The GPU was shared with a
  game at 90-96% utilisation, so the ratio is only indicative. The matched rerun measured 4-7x
  on this machine. The cause is in the code: every action selection syncs with the GPU
  (`.item()`), and `learn_from_batch` loops over the 64 transitions in Python. Resolve at M2.

## 6. Tests

`pytest` (tests + tests_thesis): **167 passed, 2 failed, 6 skipped, 1 xfailed** (24 min).
- Skipped: qiskit and qiskit_aer are not installed (quantum oracles, unused here).
- Failed: `test_batch_infer_gpu2_1000q_under_100ms` (655 ms against a 110 ms gate, "85 ms on
  unloaded machine") and `test_batch_infer_gpu3_speedup_vs_sequential` (40.5x against 50x).
  Both are wall-clock gates on the demo's batched inference, which the pilot does not use. They
  failed while the game held the GPU at 96%. They are left unmodified and will be rerun with
  the GPU idle before any long run.
- New tests (`tests/test_gpu.py`): all 3 pass: "auto" is refused, the build has the sm_120
  kernel, and training plus replay batches run on cuda.

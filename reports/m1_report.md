# M1 report: F1 generator, six arms, tests, smoke runs

Date: 2026-11-22. Local repo only; nothing pushed; no existing repository touched.

## 1. What was built

| File | What it does |
|---|---|
| `dsp/graphs.py`, `dsp/instances.py` | F1 graphs: a 25x25 lattice (625 nodes) plus random shortcut edges (the thesis `DynamicGraph` with `n_chords`). Each (seed index, diameter) instance hits its target hop diameter **exactly**, and its training query is a pair of nodes exactly one diameter apart. |
| `dsp/demos.py` | One stream of solver routes for A3/A4/A5 (the thesis pre-seed library plus one A* route per iteration), with one selection rule per route. |
| `dsp/arms.py` | The six arms on one instance and seed, then evaluation. |
| `dsp/fastdqn.py` | Batched update and action selection, numerically equal to the thesis GNN-DQN. |
| `dsp/evaluate.py`, `dsp/reward.py` | Thesis greedy evaluation (visited mask, budgets 300/1000) and the thesis reward calibration. |
| `dsp/run.py` | Driver. Instances are built first (topology only). Units run in parallel and each writes one JSON file atomically, so a killed run resumes. Experiment units refuse a dirty tree and refuse to run without the committed pre-registration. |
| `scripts/check_smoke.py` | Checks smoke unit files against the pipeline invariants. |
| `configs/stage_a.yaml` | The stage A design. The budget and the device are marked to be fixed at M2. |

## 2. The arms as implemented

Shared by every arm:
- the instance graph and its per-iteration perturbations, drawn from the graph's own random stream, which no arm touches;
- the training query, the seed and the thesis trainer and budget;
- the thesis reward (step cost plus goal bonus, calibrated per instance);
- the visited-node mask in training and evaluation (no revisit penalty; a boxed-in episode just ends);
- the agent: FastGNNDQN, L = 2, hidden 64.

No arm gets the thesis's adjacency-read goal-adjacent block.

| Arm | Demonstrations |
|---|---|
| A0 cold | none, expert ratio 0 |
| A1 HER | none; hindsight relabelling, "future", k = 4 |
| A2 pretrain-once | 1,000 DQfD steps on the full-route pre-seed pool, then the pool is removed |
| A3 goal-adjacent | the goal-entering (final) transition of every solver route, persistent, ratio 0.30 |
| A4 full-route | every transition of every solver route, persistent, ratio 0.30 (thesis PDR without the adjacency block) |
| A5 matched-count | one random non-final transition per solver route, label kept, persistent, ratio 0.30 |

A3, A4 and A5 select from the same routes. A3 and A5 are subsets of A4 and keep exactly one
transition per route.

## 3. Instances (stage A, topology only, no training)

`results/stage_a/instances.json`: 120 instances (4 diameters x 30 seed indices), built from a
clean tree at `264e8e9` before any training of this design. The log is `results/stage_a/instances.log`.

| Target diameter | Instances | Achieved diameter | Query hops | Nodes | Edges | Shortcuts, median [range] | Mean degree | Exact on first grid seed |
|---|---|---|---|---|---|---|---|---|
| 6 | 30 | 6 (all) | 6 (all) | 625 | 1,905–2,174 | 806 [712–987] | 6.10–6.96 | 30/30 |
| 16 | 30 | 16 (all) | 16 (all) | 625 | 1,238–1,270 | 47.5 [38–70] | 3.96–4.06 | 26/30 |
| 32 | 30 | 32 (all) | 32 (all) | 625 | 1,202–1,211 | 5 [2–11] | 3.85–3.88 | 14/30 (worst: 12th seed) |
| 48 | 30 | 48 (all) | 48 (all) | 625 | 1,200 | 0 | 3.84 | 30/30 |

- At d = 48 every instance is the bare lattice. The instances differ in edge weights, in their
  perturbations and in which pair of opposite corners is the query.
- The goal bonus (5 x E[C*] in cost units) grows with diameter: 23–30 at d = 6, 40–59 at d = 16,
  65–86 at d = 32 and 98–104 at d = 48.

## 4. Tests

Full suite (`tests/` + `tests_thesis/`, log `results/m1_pytest.log`): **194 passed, 2 failed,
6 skipped, 1 xfailed** (24 min).

- **All 30 pilot tests pass.** The 27 new in M1:
  - `test_fastdqn.py` (5): the batched update matches the thesis `learn_from_batch` in loss and
    in every online and target parameter, over 25 consecutive steps.
    - The batches mix online, terminal, HER-style and expert (margin-loss) transitions, and the
      run crosses target-network updates. It is tested on CPU and on CUDA, and with the
      fixed-goal call the DQfD pretraining uses.
    - Greedy actions and Q-values are identical.
    - A mutation check confirmed the test fails if gamma, the margin or lambda is changed.
    - The batched update is 3.6x faster per step on one CPU thread (5.2 against 18.5 ms).
  - `test_graphs.py` (8): fixed node count; lattice and weights kept; nested shortcuts;
    monotone diameter; the diameter search is correct; exact diameters and diametral queries
    at 6/16/32/48; held-out starts are in the band, reachable, unique and reproducible.
  - `test_arms.py` (6): the selection rules; A3 and A5 nested in A4 and count-matched on a
    real solver library; every arm gets the same mask, seed, query and budget, with no
    adjacency block, and HER, ratio and fill only where intended.
    - **A4 reproduces the thesis trainer's own PDR path (without the adjacency block) bit for
      bit:** the same expert pool, episode outcomes and parameters.
    - End to end on all six arms: identical graph states and held-out starts across arms.
  - `test_eval_driver.py` (3): the evaluator equals the thesis `_eval_dual_budget` and Dijkstra
    on 40 queries; experiment runs are refused without a matching pre-registration; a unit
    file carries the git commit, dirty flag, packages, device, CUDA build, seeds and threads.
  - `test_sampler.py` (5): the default is exactly the thesis sampler; `expert_fill` gives
    19/64 expert transitions with a small pool and leaves large pools to the thesis sampler.
- **Failed: the same two thesis wall-clock gates as at M0.** They time the demo's batched GPU
  inference, which the pilot does not use:
  - `test_batch_infer_gpu2`: 369 ms against a 110 ms threshold;
  - `test_batch_infer_gpu3`: a 30.5x speed-up against 50x.

  At the start of the run another process held the GPU at 94% with 7 GB in use. Both are
  left unmodified, to rerun on an idle GPU before M3.
- Skipped: qiskit is not installed (quantum oracles, unused).

## 5. Smoke runs

Dev instances come from a different master seed, so they never overlap the experiment. Each
run used 2 iterations x 20 episodes: 24 units on CPU (6 arms x 4 diameters) and 6 on CUDA (d = 16).
These are pipeline checks only; no outcome is analysed or reported.

`scripts/check_smoke.py` passes on all 30 unit files. It checks that:
- the device in the stack equals the device the model actually ran on (`cuda:0` for the CUDA
  runs);
- each file records a clean tree and its commit;
- the achieved diameter, query hops, 625 nodes and 40 solvable held-out starts are present;
- every arm at a diameter trained and was evaluated on identical graph states (hash) with
  identical held-out starts;
- A3 = A5 = one transition per goal-reaching route, A4 = every route transition, and the A2
  pretraining pool equals A4's pre-seed;
- A0, A1 and A2 sampled no expert transitions during RL.

| d | Solver routes | A3 / A5 pool | A4 pool | A2 pretrain pool | Expert share per batch, A3 / A5 | A4 |
|---|---|---|---|---|---|---|
| 6 | 11 | 11 | 77 | 64 | 0.16 | 0.30 |
| 16 | 4 | 4 | 68 | 52 | 0.06 | 0.31 |
| 32 | 8 | 8 | 291 | 256 | 0.12 | 0.39 |
| 48 | 7 | 7 | 352 | 304 | 0.11 | 0.36 |

(Thesis sampler, `expert_fill: false`. A4 is above 0.30 early because the thesis sampler tops up a
short online pool from the expert pool.)

Time per unit at this budget, CPU: 0.6–1.6 s, and 7–9 s for A2 (its 1,000 pretraining steps).
CUDA: 2–30 s, and 120 s for A2. During the CUDA runs another process held the GPU at 93% with
10 GB in use, so these times are not a benchmark (M2).

## 6. Decisions and corrections before M2

1. **Correction to the M0 report: the expert share of a batch is not equal across arms.**
   - The thesis sampler draws expert transitions without replacement. A pool smaller than the
     target of 19 per batch (0.30 x 64) therefore caps the share at the pool size.
   - A3 and A5 keep one transition per route, so they have about 3–12 routes at the start and
     add at most one per iteration. In the smoke runs their expert share was 6–16% per batch,
     against 30–39% for A4. The matched rerun's goal-adjacent arm had the same cap.
   - A3 vs A5 is unaffected: both have the same pool size, so the same share. A3 vs A4
     differs in content *and* in volume.
   - The M0 statement that "all demo arms spend the same 30% of each batch on demonstrations"
     was wrong.
   - `train.expert_fill` is now implemented and tested.
     - `false`: the thesis sampler.
     - `true`: a pool smaller than 19 is drawn with replacement, so every persistent arm
       spends 19 of 64 slots on demonstrations.
   - Pools of 19 or more are sampled by the thesis sampler either way, so A4 is unchanged.
   - **Recommendation: `true`.** Then A3 vs A4 differs only in what is replayed, not in how
     much. The cost is a further step away from the rerun's goal-adjacent condition.
2. **F1 adds shortcuts; it does not rewire.**
   - Rewiring at a constant 1,200 edges was checked here: 10 graphs each at p = 0.05, 0.2,
     0.5 and 1.0 bottomed out at diameter 9–10, so d = 6 cannot be reached at 625 nodes.
   - F1 therefore keeps the lattice and adds shortcuts, as the thesis and the rerun did.
   - Mean degree is 3.84–4.09 at d = 16, 32 and 48, but 6.0–7.5 at d = 6. Results at d = 6
     carry that difference in degree.
3. **Exact diameters.**
   - With the first grid seed, a target was hit exactly in 30/30 graphs at d = 6, 25/30 at
     d = 16 and 13/30 at d = 32. At low chord counts one shortcut can cut the diameter by
     several hops.
   - Each instance therefore takes the first grid seed in its seed's sequence that hits the
     target exactly; the attempt number is recorded.
   - Every instance's achieved diameter equals its target, and the training query is one
     diameter long.
4. **Evaluation state.**
   - Held-out starts are evaluated on a fresh perturbation after training. With 5% node
     deactivation, the goal itself can be switched off in it, which happened at d = 48 in
     the first smoke run.
   - The evaluation state is therefore the first post-training perturbation in which the goal
     is active and at least 40 band nodes can reach it. It is the same state for every arm,
     and the number of redraws is recorded.
   - The trained query is also scored on the final training state, as in the thesis.
5. **Held-out starts.** 40 per seed, with the same goal as training. Starts are drawn from
   nodes whose base-graph hop distance to the goal lies between 0.5 and 1.0 of the goal's
   eccentricity, and which can reach the goal on the evaluation state.
6. **Still open for M2:** the training budget (from learning curves), the device (benchmark),
   and the analysis details of the reframed H1–H4.
   - For H1: TOST on the per-seed held-out reach rate, A3 − A4, paired over 30 seeds, margin
     ±10 points, Holm across diameters. The paired test still needs choosing (t or exact
     sign-flip).
   - For H2: cost ratio on held-out queries reached by both arms.

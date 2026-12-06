# Amendment 12 (2026-12-06): implementation pilot of two external baselines (RLPD-style, JSRL-style)

- **Status: registered.** Design and code at `f0d6338`; instances at `e2d20c0`.
  `prereg/SHA256SUMS` covers this text, the method notes, the code, the two configs and the two
  instance files in the registration commit, before any amendment 12 unit has run.
- **Purpose:** an implementation and sanity pilot only. It checks three things:
  - that two published demonstration-augmented methods can be adapted faithfully to our GNN-DQN
    and graphs;
  - that they learn (reach above the 0.10 floor);
  - what they cost.
- **Reach numbers are descriptive.** They will not be used for any confirmatory claim. They will
  not change the Paper 1 design, except to decide whether each baseline is included and with
  which settings.
- **New training runs:** 100 units (2 cells × 5 arms × 10 seeds). Every unit saves its final
  weights (standing rule, 2026-12-02).
- **Registered checks:** four descriptive checks and one decision rule, fixed below before any
  run. There are no hypothesis tests. Runs are blind, and the registered summary runs once.
- **Amendment 7 stays on hold.**

## Who decided, and on what information

The investigator instructed it on 2026-12-06 (pasted brief):

> Plan, register and run a small implementation pilot of two external baselines (amendment 12).
> Follow the repo's pre-registration protocol exactly, as for amendments 8–11. Do not push; I push
> myself. Amendment 7 stays on hold.

**The design choices the brief fixed:**
- the cells, the arms and 10 seeds per cell;
- checks (a)–(d) and the decision rule;
- RLPD with goal-entering and full-route content;
- JSRL with the solver as guide.

**The choices left to the method notes:** the RLPD ensemble and update-to-data setting, and the
JSRL curriculum details. They are fixed in `prereg/amendments/2026-12-06_baselines_pilot_notes.md`,
written from the papers and the RLPD code before any test-instance run.

**Information available:**
- every outcome of stage A, stage B and amendments 5, 6, 8, 9, 10 and 11;
- development runs of the new arms on dev instances only (stage B's dev instances: F2 master
  seed 99991126, F3 dev places walked backward). Their reach was seen while checking that the
  code runs and while timing it. Dev instances are never test conditions.

## 1. Question

Can two published methods that use demonstrations or a prior policy be adapted to this agent and
these graphs, do they learn, and what do they cost?
- **RLPD** (Ball et al., ICML 2023): off-policy RL that samples prior data symmetrically with
  online data, with LayerNorm and an ensemble in the critic.
- **JSRL** (Uchendu et al., ICML 2023): a guide policy rolls in for the first h steps of each
  episode, and h shrinks over a curriculum.

A Paper 1 that compares goal-entering and full-route replay should say how established
demonstration methods fare in the same setting. This pilot decides only whether each can be
included, and with which settings.

## 2. Design

**Cells:**
- **F2** (random geometric graphs) at d = 32: `configs/baselines_pilot_f2.yaml`, which is
  amendment 8's F2 L = 2 design.
- **F3** (roads) at d = 16: `configs/baselines_pilot_f3.yaml`, which is stage B's F3 design
  (half perturbation rates).
- Both cells: L = 2, the default 100 iterations × 200 episodes and the default perturbation
  rates.
- Each config differs from its base only in name, design, results_dir, instances_file, seeds,
  arms, the `baselines` block (read only by B1–B3) and save. F3 also changes diameters ([16])
  and the dev profile. This is tested in `tests/test_amendment12.py`.

**Arms:**

| Arm | What it is |
|---|---|
| B1_rlpd_goal_entering (RLPD-GE) | The RLPD recipe with the goal-entering transition of every solver route |
| B2_rlpd_full_route (RLPD-FR) | The RLPD recipe with every transition of every solver route |
| B3_jsrl (JSRL) | The solver as guide policy for the first h steps of each training episode, h on the paper's curriculum |
| A3_goal_adjacent | The reference arm, rerun on the same seeds |
| A4_full_route | The reference arm, rerun on the same seeds |

**The RLPD recipe** (notes, section 1):
- symmetric 50/50 sampling;
- LayerNorm in the Q head;
- 10 Q heads on the shared encoder, with a random target subset of 1;
- gradient steps × 1.5;
- no margin loss;
- one-step demonstration transitions.

The demonstrations are the same routes as A3/A4: the pre-seed library and one A* route per
iteration.

**JSRL** (notes, section 2):
- H1 = the guide's mean solve length;
- 10 stages; moving average over 5 evaluations; tolerance 5%;
- guided online data only.

**Seeds** (10 per cell, never used by any registered unit):
- **F2:** no F2 d = 32 seed is free of a registered confirmatory test. Seeds 0–59 are stage B's
  and amendment 8's L = 2, seeds 60–119 are amendment 8's (also amendment 11's), and seeds
  120–179 are amendment 10's. So new seeds **180–189** are used.
  - Built with amendment 8's generator and master seed (`scripts/baselines_instances.py f2`).
  - Rebuilding seeds 0–2 reproduces amendment 8's instances field for field.
- **F3:** every accepted F3 place (seed indices 0–59) is used by stage B's registered tests at
  d = 16, and by amendment 5's F3-L. New places from the registered forward walk are used:
  - the first 10 places, in walk order, that stage B tried but never accepted as a seed (they
    failed at d = 32 or 48) and that have an accepted instance at d = 16;
  - each is rebuilt at d = 16 with stage B's code and master seed, and the accepted centre
    attempt and feasibility share equal stage B's walk log (`scripts/baselines_instances.py f3`);
  - seed indices **200–209** are their training seeds;
  - **caveat:** these places are smaller towns on average (they could not host a d = 48 ball).
    The references run on the same places, so every comparison is within the cell.
- **Effect on later work:** a later Paper 1 registration excludes F2 seeds 180–189 and these 10
  places, or states that it reuses them.

## 3. Implementation

- **`dsp/baselines.py`** (new). Every adaptation is documented in the notes.
  - RLPD: `onestep_transitions`, `onestep_preseed`, `RLPDBuffer`, `LNHead`, `EnsembleHead` (the
    members batched as stacked weights) and `RLPDGNNDQN`.
  - JSRL: `jsrl_stages`, `JSRLCurriculum`, `guide_route`, `guide_solve_length` and `train_jsrl`
    (the thesis loop's structure, with the guide roll-in and the curriculum evaluation).
  - `run_baseline_arm`: dsp.arms' instance, seeding, reward, evaluation, checkpoints and row
    layout.
- **`dsp/arms.py`:**
  - the three arms are added to `ARMS` (after the seven earlier ones);
  - the `baselines_pilot` design is added to `REQUIRED_ARMS`;
  - `check_config` refuses B1–B3 outside that design;
  - `run_arm` dispatches B1–B3 to `dsp.baselines`.
  - Every earlier arm runs the unchanged code below the dispatch.
- **`dsp/baselines_summary.py`** (new): the registered summary (section 4).
- **`scripts/baselines_instances.py`** (new): the instances (section 2).
- **Unchanged for every earlier design, verified before registration:**
  - two of amendment 8's registered units were rerun in full with the new code (F2, d = 32,
    L = 2, seed 60, arms A3 and A4, 100 iterations);
  - each new row equals the committed unit's row in every field except the three timing fields
    (train_s, checkpoint_eval_s, iter_train_s). See section 7.
- **Tests:** `tests/test_amendment12.py`, 22 tests:
  - the config differences and the design check;
  - one-step labels rebuild the thesis Monte Carlo labels exactly, and the goal-entering
    transition is identical;
  - the mask on the next actions; symmetric batches;
  - the RLPD encoder equals the reference agent's for a seed; LayerNorm in every head; the
    ensemble mean is used for action selection; the batched heads equal the stand-alone heads;
    fresh target subsets drawn without replacement;
  - the JSRL stage sequence and curriculum rule; the guide follows the route for h steps and
    solves the task when h exceeds the route; H1 restores the graph;
  - each baseline unit runs with the reference row layout and is deterministic;
  - the summary's decision rule.
- **Full suite:** see section 7.

## 4. Registered checks and decision rule (descriptive; no hypothesis tests)

**Primary metric:** as for every arm, held-out reach from 40 new starts, mean over iterations
91–100 (`analysis.prepare`).

**Per baseline arm:**
- **(a) completes:** all 20 units of the arm (10 per cell) exist as clean experiment units of the
  registration in force. Each has one evaluation per iteration (100) and is listed, with its
  weights file, in its cell's manifest.
- **(b) learns:** the arm's mean primary reach is above 0.10 in at least one cell.
- **(c) cost:** train_s summed over the arm's 20 units, divided by A4's over the same 20
  (seed, cell) pairs. This is the pooled ratio; it is also reported per cell.
- **(d) not degenerate:** in at least one cell, the arm's cell-mean held-out reach curve exceeds
  0.01 at some evaluation, and its mean primary reach is at least 0.01 (it did not collapse to 0).

**Decision rule** (fixed before any run):
- A baseline arm enters the Paper 1 plan if it passes (a), (b) and (d) and its pooled cost ratio
  is at most 3.0. Otherwise it is reported as tried and excluded, with the reason.
- RLPD enters with each content (GE, FR) whose arm passes. JSRL enters with B3.

**Descriptive, with no readings:**
- per cell and arm: mean primary reach with a bootstrap 95% CI (10,000 resamples, seed
  20261206); the mean paired difference against A4 and against A3; train_s and wall_s per unit;
  the cell-mean learning curve; the number of units whose held-out reach was never above 0;
- RLPD: the demonstration share of batches and the final demonstration pool;
- JSRL: H1, the final h, how many units reached h = 0 and when, and the guide's share of training
  steps.

The summary refuses to run if any A3 or A4 unit is missing (the references must be complete).

## 5. CPU estimate

Measured on full-length (100-iteration) dev units, one per arm and cell (dev seed 1), run about
12 at a time on this machine (so somewhat slower than a lone unit):

| Cell | A3 | A4 | RLPD-GE | RLPD-FR | JSRL |
|---|---|---|---|---|---|
| F2, d = 32 (s) | 639 | 676 | 1087 (1.61× A4) | 1294 (1.91×) | 619 (0.92×) |
| F3, d = 16 (s) | 397 | 473 | 738 (1.56×) | 942 (1.99×) | 375 (0.79×) |

- **Units:** 100 (50 per cell).
- **Unit-hours:** F2 10 × 4315 s ≈ 12.0 h; F3 10 × 2925 s ≈ 8.1 h; about **20 CPU unit-hours**
  in all.
- **Wall time on 31 workers:** each cell's 50 units run in two waves. The longest unit is about
  22 min alone, and slower under full load. So about 1–1.5 h per cell, **about 2–3 h in all**.
- Every dev ratio is under the 3× threshold. Dev ratios do not enter the decision; only the
  registered units' ratios do.

## 6. Run order

1. Implement and test the code (section 3). Commit with the method notes, the configs and the
   instance script.
2. Build the instances (`scripts/baselines_instances.py f2`, `f3`). Commit.
3. Register:
   - add this text, the notes, `dsp/baselines.py`, `dsp/arms.py`, `dsp/baselines_summary.py`,
     the two configs and the two instance files to `prereg/SHA256SUMS`;
   - extend `prereg/accepted_prior.yaml`'s c82d53b entry by exactly the files whose hash then
     differs;
   - commit.
4. Run the units blind:
   `python -m dsp.run units --config configs/baselines_pilot_<cell>.yaml --workers 31`,
   F2 first, then F3.
5. Commit the units, the weight files and `units.sha256` per folder, listing both.
6. Run `python -m dsp.baselines_summary` once. Commit its output unchanged.
7. Report (`reports/amendment12_report.md`), then stop.

## 7. Checks before registration

- **Reproduction:** amendment 8's registered units F2, d = 32, L = 2, seed 60, A3_goal_adjacent and
  A4_full_route were rerun in full (100 iterations) with this amendment's code. Each row is
  **identical** to the committed unit's row in all 25 compared keys, the timing fields
  excluded. This includes every curve, the grad-step count and the demo counters.
- **Tests:** `tests/test_amendment12.py` 22 passed. The full suite (`tests/` and
  `tests_thesis/`) gave 419 passed, 6 skipped, 1 xfailed and 1 failed. The failure was
  `tests_thesis/test_batch_infer.py::test_batch_infer_gpu2_1000q_under_100ms`, a wall-clock
  latency bound, which failed while about 12 dev training processes loaded the machine. Rerun on
  an idle machine, `tests_thesis/test_batch_infer.py` gave 9 passed. That test does not touch any
  amendment 12 code.
- **Dev timings:** section 5.
- **Dev observation (not a test condition):** on the F3 dev place, the A* guide has no route in
  most perturbation states (the goal is cut off). There, JSRL has no roll-in to give, and A3 also
  scores 0. This is a property of the instance, checked by hand, not a code fault.

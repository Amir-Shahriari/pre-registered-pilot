# Pre-registration: demo-signal pilot, stage A

Registered 2026-11-22.

- **What counts as the registration:** the commit that adds this file, `prereg/pilot.yaml` and
  `prereg/SHA256SUMS`.
- **What SHA256SUMS covers:** both registration files, the config, the stage A instances, the
  environment lock, and every Python file under `dsp/`, `src/qwarm/` and
  `vendor/thesis_scripts/`.
  - The driver refuses experiment runs unless every listed file matches its hash and is
    committed.
- **Changes:** any later change is a dated amendment in `prereg/amendments/` that updates
  SHA256SUMS. It is committed before the runs it affects.

## 1. Question

Do solver demonstrations supply a **goal-reaching signal**, which goal-adjacent transitions alone
can provide, or **route knowledge**, which needs full routes? Does the answer change as the graph
diameter grows?

## 2. Motivating evidence

The matched diameter rerun (`C:\Users\amirh\projects\pdr-diameter\reports\matched_rerun.md`,
2026-11-04) used the thesis GNN-DQN on a 25x25 lattice with shortcuts. It ran 10 cells x 3 seeds
per arm and level, with a 2,000-episode budget. The table counts runs reaching the goal, out of 30:

| Median diameter | Cold | Full-route replay (PDR) | Goal-adjacent only | HER | Pretrain only |
|---|---|---|---|---|---|
| 6 | 24 | 30 | 30 | 19 | 24 |
| 15.5 | 3 | 25 | 22 | 13 | 8 |
| 30.5 | 0 | 16 | 18 | 9 | 0 |
| 48 | 0 | 12 | 8 | 15 | 0 |

What the rerun showed:
- Every arm that kept a goal-reaching signal in replay still reached goals at diameter 48. Cold
  start and pretrain-only reached none at 30.5 or 48.
- Full routes did not beat goal-adjacent replay on reach at any diameter, and their advantage did
  not grow with diameter (pre-registered trend tests, Holm p = 1.00).

Our reading: a persistent goal signal rescues long-horizon learning, but what exactly it
teaches is open.

The rerun leaves this question open for four reasons:
- It had three seeds per cell and evaluated only the trained query.
- At diameters 30.5 and 48, training reach was still rising when the budget ran out.
- Its goal-adjacent arm read goal-adjacent transitions from graph adjacency rather than from
  solver routes.
- That arm's small pool was sampled without replacement, so its expert share of each batch was
  smaller than full-route replay's.

Stage A fixes each of these:
- 30 paired seeds per cell.
- Held-out start nodes in the evaluation.
- A budget set from learning curves.
- Goal-adjacent transitions selected from the same solver routes as full-route replay.
- An equal expert share per batch.

## 3. Design

All settings are in `configs/stage_a.yaml`.

### Graphs (F1)

- **Base graph:** a 25x25 lattice (625 nodes, thesis weights) plus random shortcut edges, using
  the thesis `DynamicGraph` with `n_chords`.
  - Shortcut sets are nested within a grid seed, so the diameter falls as shortcuts are added.
  - Every iteration perturbs the graph (edges 0.15, nodes 0.05, cumulative weight drift) from
    the graph's own random stream, which no arm touches.
- **Target hop diameters:** 6, 16, 32 and 48, each hit exactly.
  - An instance uses the first grid seed in its seed index's sequence whose binary-searched
    shortcut count gives the exact target.
  - Its training query is a pair of nodes exactly one diameter apart.
- **The instance file:** all 120 instances are in `results/stage_a/instances.json`. They were
  built from a clean tree at commit `264e8e9`, topology only, before any training of this design.
- **Degree differs at d = 6.**
  - Mean degree is 3.84–4.06 at d = 16, 32 and 48, but 6.10–6.96 at d = 6: about 800 shortcuts
    are needed to reach diameter 6 at 625 nodes.
  - So **d = 6 is reported descriptively and never tested**. Its results carry the denser graph
    as well as the shorter horizon.
- **Every d = 48 instance is the bare lattice (0 shortcuts).**
  - Seed-to-seed variation at d = 48 comes only from the lattice's edge weights, the
    per-iteration perturbations, the choice of diametral corner pair, and training.
  - The 30 instances at d = 48 are therefore closer to repeated runs on one topology than at the
    other diameters.

### Arms

| Arm | Demonstrations |
|---|---|
| A0 cold | none |
| A1 HER | none; hindsight relabelling ("future", k = 4) |
| A2 pretrain-once | 1,000 DQfD steps on the full-route pre-seed pool, then the pool is removed |
| A3 goal-adjacent | the goal-entering (final) transition of every solver route, persistent |
| A4 full-route | every transition of every solver route, persistent (thesis PDR without the adjacency-read goal-adjacent block) |
| A5 matched-count | one uniformly random non-final transition per solver route, label kept, persistent |
| A3-native (secondary; d = 32, 48 only) | as A3, but sampled with the thesis sampler (no fill) |

- **Solver routes:** A2–A5 and A3-native share them.
  - The thesis pre-seed library: A* plus Yen k = 3 over 3 perturbation states.
  - Then one A* route on the current graph state per iteration.
  - Each route is converted by the thesis code into transitions labelled with the discounted
    Monte Carlo return, with done = True.
  - If the query cannot be solved in any of the 3 pre-seed states, which can happen when a
    corner goal is cut off, the library uses the smallest number of states (up to 20) that
    yields a route. No stage A instance needs this: all 120 have at least 3 routes in 3 states.
    One dev instance did.
  - A3 and A5 are subsets of A4 and keep exactly one transition per route.
- **What A5 controls for.** A5's transitions keep their Monte Carlo labels, which contain the
  discounted goal bonus, so A5 still carries a goal-reaching signal through its value labels.
  H3 therefore tests whether the goal-entering transition matters beyond an equal number of
  labelled route transitions. It does not test goal signal against no goal signal.
- **Persistent arms** (A3, A4, A5, A3-native) mix their pool into every batch at ratio 0.30,
  i.e. 19 of 64.
  - For A3, A4 and A5, a pool smaller than 19 is drawn with replacement (`expert_fill: true`), so
    each persistent primary arm spends 19 of 64 batch slots on demonstrations.
  - Pools of 19 or more use the thesis sampler, so A4 is the thesis PDR sampler.
  - A3-native keeps the thesis sampler. Its expert share is capped at the pool size, as in the
    rerun's goal-adjacent arm. It shows whether this choice changes the A3 vs A4 result.
- **Shared by every arm:**
  - the instance and its perturbations, the training query, and the training seed;
  - the thesis reward: a step cost (distance + 0.1 time + node penalty, scaled by the instance's
    mean step cost) plus a goal bonus of 5 x the instance's mean optimal path cost, calibrated on
    25 Dijkstra paths;
  - the visited-node mask in training and evaluation, with no revisit penalty: an episode that
    is boxed in just ends;
  - the agent (GraphSAGE GNN-DQN, L = 2, hidden 64, gamma 0.99, lr 1e-4, target update every
    100 steps; DQfD margin loss on expert transitions) and batch size 64;
  - the budget and the epsilon schedule (below).
  - No arm gets the thesis's adjacency-read goal-adjacent block.

### Seeds, budget, device

- **Seeds:** indices 0–29. Seed index i is one instance per diameter, and the training seed for
  every arm on it. That gives 30 x (4 x 6 + 2) = **780 units**.
- **Budget: 60 iterations of 200 episodes (12,000 episodes, 6x the thesis budget), 4 gradient
  steps per episode.**
  - It was set by the rule in `reports/m2_budget_rule.md`, committed at `6d92997` before any
    learning curve ran.
  - The curves used dev instances only (master seed 99991122, seeds 0–7, all arms, 60
    iterations; `results/dev/`), never this experiment's instances.
  - The rule gave 60, the largest budget it allows: at 55 iterations, 7 of its 9 cells were still
    more than 0.03 below their end level.
  - **Stage A results therefore describe a 12,000-episode budget, not converged agents.**
- **Epsilon schedule:** 0.40 to 0.05 linearly over the first 10 iterations (the thesis
  schedule), then held at 0.05.
- **Device: CPU, 31 worker processes, one thread each.**
  - The M2 benchmark (`results/benchmark.json`) ran the same 78 short units on each
    configuration.
    - CPU: 3,510 units/h with 31 workers, 3,343 with 24, 2,726 with 16.
    - CUDA on the idle RTX 5080: 257–260 units/h with 4, 8 or 16 workers.
  - Estimated wall time for stage A: 5.7 h (`results/runtime_estimate.json`).
  - Every unit file records the device the model actually ran on, the git commit, package
    versions, threads and seed.

### Evaluation

- **Held-out evaluation:** after every training iteration the agent is evaluated from 40 new
  start nodes per seed, all with the training goal.
  - Each start's base-graph hop distance to the goal lies in [0.5, 1.0] of the goal's
    eccentricity. The training start is excluded.
  - Each start is rolled out greedily (visited mask), and reach means reaching the goal within
    300 steps.
  - The evaluation state after iteration k is the first perturbation after it in which the goal
    is active and at least 40 band nodes can reach it. It is drawn from the graph's own stream,
    so every arm on a seed is evaluated on the same states from the same starts.
  - `tests/test_checkpoints.py` checks two things:
    - the evaluation after iteration k equals the final evaluation of a k-iteration run;
    - evaluating leaves training bit-identical.
- **Primary metric: the held-out reach rate per seed, averaged over the evaluations after each
  of the final 10 iterations (51–60).** That is 400 rollouts per seed.
  - Reason: in the dev runs a seed's greedy policy flipped, between consecutive iterations,
    between reaching from nearly every start and reaching from almost none. Within one seed,
    reach over iterations 51–60 had SD of about 0.4.
  - A single end-of-training evaluation therefore mostly measures where that oscillation
    happened to stop. Section 6 shows its power is close to zero.
- **Route cost:** the cost of the greedy route divided by the Dijkstra cost on that evaluation
  state, for reached queries.
- **Secondary metrics:**
  - the single final evaluation (held-out reach after iteration 60, the end-of-training metric
    used at M1);
  - the trained query's reach on the final training state (the thesis metric);
  - reach within 1,000 steps;
  - the learning curves.

## 4. Hypotheses

All tests are two-sided at alpha = 0.05 and paired over the 30 seeds. They use the primary
metric. The primary diameters are D ∈ {16, 32, 48}.

- **H1, reach (equivalence).** At each D, A3 and A4 are equivalent in held-out reach within
  ±0.10.
  - Test: TOST on the per-seed difference A3 − A4, two one-sided paired t tests, p_TOST = the
    larger of the two. Holm over the three diameters.
  - Equivalence is declared at D if the Holm-adjusted p_TOST < 0.05.
  - Reported alongside: the mean difference with its 95% paired-t CI.
- **H2, route cost.** At each D, A4's routes differ in cost from A3's.
  - The expected direction is A4 cheaper, but the test is two-sided.
  - Per seed: log(median cost ratio of A4 / median cost ratio of A3). Both medians are taken over
    the (evaluation, start) pairs in iterations 51–60 that both arms reached within 300 steps.
  - A seed enters only with at least 5 such pairs. H2 is tested at a diameter only if at least
    10 seeds enter.
  - Test: paired t on the per-seed log ratios, Holm over the tested diameters. Reported as the
    geometric-mean ratio with its 95% CI.
- **H3, goal end.** At each D, A3 and A5 differ in held-out reach.
  - Test: paired t on A3 − A5, Holm over the three diameters.
- **H4, persistence.** At each D, each persistent arm differs from each non-persistent
  comparator in held-out reach.
  - Contrasts: A3 − A0, A3 − A2, A4 − A0, A4 − A2.
  - Test: paired t, Holm over the 12 tests.

How the outcomes will be read:
- **Goal-reaching signal at diameter D:** H1 shows equivalence at D.
- **Route knowledge needed for reach at D:** H1 does not show equivalence, and the A3 − A4 95% CI
  lies below 0.
- **Neither:** H1 does not show equivalence and the CI includes 0. This is reported as
  inconclusive, not as evidence of either.
- **The diameter question:** answered by the pattern across D, plus the trend slope (secondary,
  section 5).
- **H2** speaks to route quality separately from reach.
- **H3** says whether the goal-entering transition itself matters, given A5's labels.
- **H4** checks whether the rerun's rescue replicates at this budget.

## 5. Analysis

The analysis is `dsp/analysis.py`; `analyse("results/stage_a")` gives every number below. Its
tests are in `tests/test_analysis.py`.

- **Robustness:** every primary p-value is recomputed with a Monte Carlo sign-flip test (100,000
  flips, seed 20261122) and Holm-adjusted the same way. The paired-t verdicts are primary. Any
  verdict that differs between the two is reported.
- **Secondary and descriptive, with no multiplicity correction and no confirmatory claims:**
  - H1, H3 and H4 repeated on the single final evaluation;
  - arm means with 95% CIs at every diameter;
  - trained-query reach with Wilson CIs;
  - all H1–H4 contrasts at d = 6;
  - A3-native vs A4 (difference, CI and TOST) and vs A3 at d = 32 and 48;
  - reach within 1,000 steps;
  - A1 (HER) against every arm;
  - learning curves;
  - the diameter trend of the H1 difference: the least-squares slope of the per-seed A3 − A4
    difference on D over 16, 32 and 48, with its 95% CI. Instances differ across D, so the
    seeds are treated as independent between diameters.

## 6. Power (planning)

**Sources:**
- Planning SDs come from the dev runs: 8 seeds, all arms, 60 iterations, dev instances (`results/dev/dev_summary.json`).
- Power figures come from `scripts/power_table.py` (exact noncentral-t and TOST formulas in `dsp/analysis.py`, checked against simulation), saved in `results/dev/power.json`.

**Assumptions:**
- n = 30.
- Each test is taken at its conservative Holm level: alpha/3 for H1–H3, alpha/12 for H4.
- An SD estimated from 8 seeds is uncertain, so the table also gives each H1 SD's one-sided 80% upper bound.

| D | dev SD, A3 − A4 (80% upper bound) | H1 power, true difference 0 / 0.05 | H1 power at the upper bound | dev SD, A3 − A5 | H3: difference detectable with 80% power | largest dev SD, H4 | H4: detectable difference | dev SD, H2 log ratio | H2: detectable ratio |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.076 (0.102) | 1.00 / 0.91 | 1.00 | 0.108 | 0.067 | 0.390 | 0.285 | 0.098 | < 0.94 or > 1.06 |
| 32 | 0.159 (0.215) | 0.76 / 0.32 | 0.27 | 0.190 | 0.118 | 0.162 | 0.118 | 0.087 | < 0.95 or > 1.06 |
| 48 | 0.156 (0.211) | 0.79 / 0.33 | 0.30 | 0.118 | 0.073 | 0.213 | 0.155 | 0.061 | < 0.96 or > 1.04 |

**The single final evaluation.** Its A3 − A4 SDs were 0.24, 0.63 and 0.64. H1 power on it would
be 0.11, 0.00 and 0.00. This is why the primary metric averages over the final 10 evaluations.

**General grid (n = 30):**

| SD of paired difference | TOST power, difference 0, alpha/3 | TOST power, difference 0.05, alpha/3 | detectable difference, alpha/3 | detectable difference, alpha/12 |
|---|---|---|---|---|
| 0.05 | 1.00 | 1.00 | 0.031 | 0.036 |
| 0.10 | 1.00 | 0.69 | 0.062 | 0.073 |
| 0.15 | 0.83 | 0.35 | 0.093 | 0.109 |
| 0.20 | 0.39 | 0.18 | 0.124 | 0.146 |
| 0.25 | 0.08 | 0.05 | 0.155 | 0.182 |
| 0.30 | 0.01 | 0.01 | 0.187 | 0.219 |

**Reading:**
- **H1 at d = 16** is well powered.
- **H1 at d = 32 and 48:**
  - Power is about 0.8 at the dev point estimate, but about 0.3 at the SD's 80% upper bound, or
    if the true difference is 0.05.
  - So a TOST that fails at d = 32 or 48 is weak evidence against equivalence. The CI is the
    informative quantity there.
  - About 55–57 seeds would give 80% power at the upper bound, roughly 10.5 h of CPU time.
  - This registration keeps 30 seeds, as specified.
- **H3, H4 and H2** are powered for differences well under the dev differences seen at
  d = 32 and 48.

## 7. Missing data and exclusions

- No unit is excluded for its outcome.
- A unit that crashes is rerun from scratch. It is deterministic given its seed and device, and
  the rerun is recorded.
- A unit that fails twice is reported. Its seed is then dropped only from the contrasts that
  involve that arm and diameter, and the reduced n is reported.
- A seed whose evaluation state cannot be drawn in 21 perturbations is reported and dropped the
  same way. In the dev runs no evaluation needed more than 3 redraws.

## 8. Execution

- **Before stage A:** tests must pass, and this registration must be committed.
- **Running:** `python -m dsp.run units --workers 31`. It refuses to run from a dirty tree, with
  any command-line override, or if any file listed in SHA256SUMS differs from its hash or is
  uncommitted.
- **Output:** one JSON file per unit, written atomically. A killed run resumes by skipping the
  existing files.
- **Stage B** (more diameters or seeds, or other graph families) is not covered by this
  registration. It needs approval and a dated amendment.

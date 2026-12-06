# Amendment 12, step 1: method notes for the two external baselines

Written before any amendment 12 code was run on a test instance. These notes fix what each
method requires, what carries over to this agent, and every adaptation and deviation. They are
part of the registration (`prereg/amendments/2026-12-06_baselines_pilot.md`).

**Sources (official only):**
- **RLPD.** Ball, Smith, Kostrikov and Levine, "Efficient Online Reinforcement Learning with
  Offline Data", ICML 2023, PMLR 202:1577–1594. Read as arXiv:2302.02948v4 (the HTML version).
  Section numbers below are the paper's. The authors' code, github.com/ikostrikov/rlpd (branch
  `main`, read 2026-12-06): `rlpd/networks/mlp.py`, `rlpd/networks/ensemble.py`,
  `rlpd/agents/sac/sac_learner.py`, `rlpd/agents/drq/drq_learner.py`, `train_finetuning.py`,
  `configs/td_config.py`, `configs/sac_config.py`, `configs/rlpd_config.py`, `README.md`.
- **JSRL.** Uchendu, Xiao, Lu, Zhu, Yan, Simon, Bennice, Fu, Ma, Jiao, Levine and Hausman,
  "Jump-Start Reinforcement Learning", ICML 2023. Read as arXiv:2204.02372v2 (HTML). No official
  code release was found: the project page (jumpstart-rl.github.io) and the arXiv page link none.
  Details the paper does not give are marked **not specified**, and the simplest option is used.

**Our setting, which every adaptation has to fit:**
- discrete actions: move to an active, not yet visited neighbour (visited-node mask in training
  and evaluation);
- a value-based agent, the GraphSAGE GNN-DQN (`dsp/fastdqn.py`): Q(s, a, g) from node embeddings
  through a two-layer head; one-step TD with a hard target network; AdamW, lr 1e-4; 4 gradient
  steps per episode, batch 64;
- one training query per instance; the graph is perturbed every iteration;
- the "expert" is an exact solver (A*) on the graph.

---

## 1. RLPD

### What the paper requires

RLPD is SAC with three "key" design choices and some environment-specific ones (section 4).

1. **Symmetric sampling** (section 4.1): "for each batch we sample 50% of the data from our
   replay buffer, and the remaining 50% from the offline data buffer". Code:
   `train_finetuning.py` draws `int(FLAGS.batch_size * FLAGS.utd_ratio * FLAGS.offline_ratio)`
   offline samples, with `offline_ratio` 0.5 by default.
2. **LayerNorm in the critic** (section 4.2): "we show that Layer Normalization (LayerNorm) can
   bound the extrapolation of networks but, crucially, does not explicitly constrain the policy
   to remain close to the offline data". Code (`rlpd/networks/mlp.py`): each hidden layer is
   Dense, then LayerNorm, then the activation; `configs/rlpd_config.py` sets
   `config.critic_layer_norm=True`.
3. **Sample-efficient RL** (section 4.3): "increase the number of updates we perform per
   environment step (also referred to as update-to-data (UTD) ratio)", regularised by "random
   ensemble distillation". Table 1 (appendix B.2): ensemble size E = 10, gradient steps
   (G, UTD) = 20, batch 128 online + 128 offline, γ 0.99, Adam 3e-4, critic EMA 0.005, width 256.
   - Code: `rlpd_config.py` sets `num_qs = 10` and `num_min_qs = 2`.
   - The README's AntMaze command (sparse goal reaching, the closest of the paper's domains to
     ours) adds `--config.num_min_qs=1`, `--config.backup_entropy=False` and a 3-layer MLP,
     with `--utd_ratio=20`.
4. **The target** (Algorithm 1, lines 15–19): "Sample set Z of Z indices from {1, …, E}";
   y = r + γ min_{i∈Z} Q_{θ'_i}(s', ã'), ã' ~ π_φ(·|s'); every critic minimises (y − Q_{θ_i}(s, a))².
   Code (`rlpd/networks/ensemble.py`): the subset is drawn
   `jax.random.choice(..., replace=False)`, fresh on every critic update.
5. **The policy** maximises the ensemble mean (Algorithm 1 line 23).
6. **Environment-specific choices** (section 4.4): clipped double Q (CDQ, i.e. Z = 2) or not,
   entropy backups or not, 2 or 3 layers. For sparse-reward tasks the workflow recommends
   "Subset 2 critics … Remove entropy … Utilize a deeper 3 layer MLP", and AntMaze uses Z = 1.
7. **How prior data enters:** "the incorporation of prior data is implicit through the use of
   online Bellman backups over offline transitions" (section 4.3). There is no pre-training, no
   behaviour cloning and no auxiliary loss ("without pre-training or explicit constraints",
   section 4).

### What carries over to a discrete-action DQN, and how

| RLPD component | Here | Faithful? |
|---|---|---|
| Symmetric sampling, 50/50 | Every batch of 64 holds 32 demonstration and 32 online transitions (`expert_ratio` 0.5). The goal-entering pool is drawn with replacement while it holds fewer than 32 transitions (`expert_fill`). | Yes |
| LayerNorm in the critic | LayerNorm on the Q head's hidden layer, before the ReLU (Dense → LayerNorm → ReLU → Dense, as `mlp.py` orders it). The encoder already has a LayerNorm after every message-passing layer (thesis encoder). | Yes |
| Critic ensemble, E = 10 | 10 Q heads on one shared GNN encoder. This is the pixel-based RLPD critic: `drq_learner.py` builds `PixelMultiplexer(encoder_cls=…, network_cls=Ensemble(…))`, i.e. one encoder and an ensemble of MLP heads. Our encoder plays the role of the image encoder. | Yes, as RLPD's pixel variant |
| Target subset Z | Z = 1, drawn fresh without replacement each update (the AntMaze setting). | Yes |
| ã' ~ π(·\|s') | Discrete counterpart: ã' = the greedy action of the online ensemble mean over the valid next actions; y = r + γ · min_{i∈Z} Q'_i(s', ã'). | Adaptation (no actor) |
| Entropy backup | None. DQN has no stochastic actor; RLPD's sparse-reward setting also removes it. | Matches the sparse-reward setting |
| Loss | Mean squared error over members and batch, one shared target. | Yes |
| Action selection | Greedy on the ensemble mean, ε-greedy in training as for every arm. | Adaptation (DQN) |
| Offline data | Demonstrations as plain one-step transitions (s, a, r, s'), backed up by TD. No Monte Carlo labels and no margin loss. | Yes |

### Adaptations and deviations, each justified

- **D-R1. UTD.** The paper's 20 gradient steps per environment step is not affordable. Our
  agent does 4 gradient steps per *episode* (episodes run up to 400 steps), and updates already
  take about 87% of a unit's time (a cProfile of a dev A4 unit: 29.2 s of 33.4 s in
  `learn_from_batch`). A UTD of 20 per step would cost about 100× an A4 unit, against the
  pilot's 3× inclusion threshold.
  - **Chosen:** a multiplier of 1.5 on our gradient steps (6 per episode instead of 4), with the
    10-member ensemble kept.
  - **Why 1.5:** RLPD's mechanism is "more updates, regularised by the ensemble". The ensemble
    alone makes each update about 1.8× as expensive (a dev timing with the members batched).
    Multipliers 2 and 1.5 were timed on dev instances for 10 iterations:
    - multiplier 2: 3.3× A4 (F2, d = 32);
    - multiplier 1.5: 1.6–2.0× A4 (F2, d = 32 and F3, d = 16).
    1.5 is the largest multiplier, in steps of 0.5, that keeps the recipe safely under the
    registered 3× threshold.
  - **Deviation:** named. The update-to-data ratio is far below RLPD's, so the "sample-efficient
    RL" component is present only in weakened form.
- **D-R2. Batch size 64 (32 + 32)**, not 256 (128 + 128). This keeps the same batch as A3 and A4.
- **D-R3. Network width 64 and the thesis's two-layer head**, not width 256 with 3 layers. The
  architecture is the agent under study; the pilot asks whether RLPD's *training recipe* works
  on it.
- **D-R4. Hard target update every 100 gradient steps** (the agent's), not an EMA with τ 0.005.
  τ 0.005 per step has a time constant of 200 steps, comparable to a hard update every 100.
  Keeping the agent's target schedule keeps the comparison with A3/A4 about the recipe.
- **D-R5. AdamW, lr 1e-4** (the agent's), not Adam 3e-4.
- **D-R6. The offline buffer grows.** RLPD's offline dataset is fixed. Here the demonstration
  buffer holds the same routes as A3/A4: the thesis pre-seed library (A* and Yen 3-shortest
  routes over 3 perturbation states), plus one A* route per iteration. So RLPD-GE and RLPD-FR
  differ from A3 and A4 only in the recipe, not in the routes.
- **D-R7. Start of training.** RLPD waits 5,000 environment steps (`--start_training 5000`).
  Here, as for every arm, updates start once the buffers hold a batch.
- **D-R8. Two contents.** The paper does not choose demonstration content. Running RLPD with
  goal-entering (RLPD-GE) and full-route (RLPD-FR) demonstrations is our question, not the
  paper's.
- **Not applicable:** the actor and temperature updates, entropy targets, image augmentation.

**One-step demonstration transitions.**
- They come from the thesis conversion's walk. The reward of each hop is the same.
  - The label is r_t (not the Monte Carlo return G_t).
  - `done` is set only on entering the goal.
  - The valid next actions are the active, not yet visited neighbours of the hop's target, with
    the route's prefix as the visited set.
- The goal-entering transition is identical to the thesis one, and rebuilding G_t from the r_t
  gives the thesis labels exactly (`tests/test_amendment12.py`).
- Pre-seed routes are converted on the perturbation state each route was found on (the thesis
  conversion is replaced inside `discover_all_paths` for these arms only).

---

## 2. JSRL

### What the paper requires

- **Two policies** (section 4.1): a fixed guide policy π^g, "it could be learned with imitation
  learning, RL, or it could be manually scripted", and an exploration policy π^e, "an RL policy
  that can adapt with online experience", here value-based.
- **The roll-in** (section 4.2, Algorithm 1): "At the beginning of each training episode, we
  roll out π^g for h steps, then π^e continues acting in the environment for the additional
  H − h steps."
- **The curriculum** (section 4.2): "With the curriculum strategy, we start with a large
  guide-step (ie. H_1 = H) and use policy evaluations of the combined policy π to progressively
  decrease H_n as π^e improves." Algorithm 1 line 7: "if EvaluatePolicy(π) ≥ β then Continue".
- **The data** (Algorithm 1 line 5): "Roll out the policy π to get trajectory
  {(s_1, a_1, r_1), …, (s_H, a_H, r_H)}; Append the trajectory to the dataset D." The whole
  combined trajectory, guide steps included, enters the replay data.
  - IQL+JSRL (appendix A.2.1) also keeps an offline buffer of demonstrations (25% of each batch).
  - QT-Opt+JSRL (appendix A.2.2): "The demonstrations are not added to the QT-Opt+JSRL replay
    buffer."
- **Start:** "Initialize exploration-policy from scratch or with the guide-policy" (Algorithm 1
  line 2). The headline results use "Cold-start results" (appendix A.2.1).
- **Hyperparameters** (appendix A.4):
  - "the initial number of guide-steps … (H_1)":
    - "we train the guide-policy … then evaluate it to determine how many steps it takes to solve
      the task on average … This average is then used as the initial number of guide-steps."
  - "the number of curriculum stages (n)":
    - "h varies from H_1 − H_1/n, H_1 − 2H_1/n, …, H_1 − (n − 1)H_1/n, 0".
    - n was set by search: "we decreased n … starting from n = H, until the curriculum became too
      difficult".
  - "the performance threshold … (β)":
    - "we evaluated π between fixed intervals and computed the moving average of these
      evaluations (5 for D4RL, 3 for grasping). If the current moving average is close enough to
      the best previous moving average, then we move from curriculum stage i to i + 1 … we set a
      tolerance that let the agent move to the next stage if the current moving average was
      within some percentage of the previous best."
    - Table 11 (antmaze-large-diverse, "We fix the number of curriculum stages at n = 10") varies
      the horizon (1, 5, 10) and the tolerance (0%, 5%, 15%). Horizon 5 with 5% gives 78.8.
    - The text adds: "larger tolerance slightly hurts performance."
  - Evaluation interval: "every 10,000 steps" (D4RL) and "every 1,000 steps" (grasping),
    appendix A.2.

### Our adaptation

| JSRL element | Here | Faithful? |
|---|---|---|
| Guide policy π^g | The solver: the A* route from the training start to the goal on the episode's graph state (computed once per iteration after the perturbation). The guide takes the route's next hop while the agent is on the route and that hop is a valid action. Otherwise it hands over early. | A scripted guide, which the paper allows |
| Exploration policy π^e | The GNN-DQN, cold-started, ε-greedy with the reference schedule. | Yes (cold start) |
| Roll-in | Guide for the first h steps of every training episode, then the learner until the goal, a dead end or 400 steps. | Yes |
| H_1 | The guide's mean solve length: the mean hop length of A* routes over the first 10 perturbation states of the run (graph and its random state restored afterwards). | Yes |
| Stages | h = round(H_1 − i·H_1/n), i = 1, …, n; the last is 0. | Yes (appendix A.4 sequence) |
| n | 10. | **Deviation** (D-J1) |
| Evaluation | After each iteration's 200 training episodes: one greedy episode (ε = 0) of the combined policy at the current h, on that iteration's graph. | Interval adapted (D-J2) |
| Threshold β | Moving average over the stage's last 5 evaluations. Advance if it is ≥ (1 − 0.05) × the best previous moving average of the run. | Yes (horizon 5, tolerance 5%, from A.4 and Table 11) |
| Data | Every transition of every combined trajectory (guide and learner steps) is stored in the online buffer as an ordinary transition. There is no demonstration pool and no margin loss; expert share 0. | Yes (Algorithm 1 line 5; the QT-Opt+JSRL buffer) |
| TrainPolicy | The reference DQN update, 4 gradient steps per episode, batch 64. The paper's example: "updating the exploration-policy via a Deep Q-Network … with ε-greedy". | Yes |
| Final policy | π^e alone; the held-out evaluation never uses the guide. | Yes |

### Adaptations and deviations, each justified

- **D-J1. n = 10, not searched.** The paper picked n by trying decreasing values "until the
  agent becomes stuck", a search over full training runs per task. That is a tuning budget this
  pilot does not have, and it would tune on test instances. n = 10 is the value the paper's own
  sensitivity study fixes (Table 11). With H_1 ≈ 32 (F2, d = 32) a stage is about 3 hops; with
  H_1 ≈ 16 (F3, d = 16) about 2.
- **D-J2. Evaluation every iteration (200 training episodes), one episode.**
  - The guide is deterministic and the learner is greedy at evaluation, on a graph that is fixed
    within an iteration (no real-time perturbation). So one episode gives the combined policy's
    exact outcome on that state, and more episodes would repeat it.
  - The paper evaluates every 1,000–10,000 environment steps. One iteration is 200 episodes,
    about 2,000–40,000 steps, so the interval is of the same order.
  - **Not specified:** whether the evaluation uses the training start or new starts. The
    training start is used: JSRL's roll-in starts there.
- **D-J3. "Best previous moving average" is taken over the whole run** (not reset at a stage
  change). The current moving average uses only the current stage's evaluations, so a stage
  cannot be passed on the previous stage's scores.
  - **Not specified:** the paper says neither. Appendix A.2.1 words the rule as "When the moving
    average of π^e's performance increases over a few samples". Appendix A.4 compares with "the
    best previous moving average". A.4's literal rule is used.
  - The first moving average of the run has no previous best and advances.
- **D-J4. A per-iteration guide on a changing graph.** The paper's guide acts in a fixed MDP.
  Here the graph changes every iteration, so the guide's route is recomputed on each iteration's
  state. It is the same solver the reference arms use, applied to the episode's own graph, not
  to the state before the perturbation (as for the reference arms' per-iteration routes).
- **D-J5. No offline demonstration buffer.** This follows the paper's QT-Opt+JSRL set-up, not
  IQL+JSRL's 25% offline buffer.
  - **Why:** JSRL's mechanism is the start-state curriculum. Adding a demonstration buffer would
    mix in persistent demonstration replay, the reference arms' mechanism, and the pilot could
    not tell the two apart.
  - Named as a choice between the paper's two variants.
- **D-J6. The random-switching variant (JSRL-Random) is not run.** The curriculum variant is
  what the paper calls JSRL.
- **D-J7. Episode budget.** The guide's steps count towards the episode's 400-step cap and the
  iteration's 200 episodes. Total episodes and gradient steps per episode equal the reference
  arms'.

---

## 3. What is the same for all five arms

- The instance, its perturbations (the graph's own stream), the training query, the training
  seed, 100 iterations × 200 episodes, the ε schedule, the reward with the instance's
  calibration, the visited-node mask, the encoder (GraphSAGE, 2 layers, width 64, the same
  initial weights for a seed) and the held-out evaluation (40 new starts, budget 300, iterations
  91–100 as the primary window).
- What differs: what enters the batch (RLPD: 50/50 one-step demonstrations; JSRL: guided online
  data only; A3/A4: 30% Monte Carlo-labelled demonstrations); the head (RLPD: an ensemble of 10
  with LayerNorm); the loss (no margin for RLPD and JSRL); the number of gradient steps (RLPD
  ×1.5).

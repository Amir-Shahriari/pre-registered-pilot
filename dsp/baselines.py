"""Amendment 12: two external demonstration-augmented baselines, adapted to this agent and graphs.

Implementation pilot only (prereg/amendments/2026-12-06_baselines_pilot.md). The method notes,
with page and section references and every deviation, are in
prereg/amendments/2026-12-06_baselines_pilot_notes.md. Nothing here is used by any earlier arm:
the five arms of dsp.arms (A0-A5) run through dsp.arms.run_arm unchanged, and these arms are
reachable only from the `baselines_pilot` design.

  B1_rlpd_goal_entering  RLPD-style (Ball et al., ICML 2023): symmetric 50/50 sampling of
                         demonstration and online transitions, LayerNorm in the Q head, an
                         ensemble of Q heads on one shared encoder with a random target subset,
                         an update-to-data multiplier, no margin loss, and demonstrations stored as
                         one-step transitions backed up by TD (no Monte Carlo labels).
                         Demonstration content: the goal-entering transition of every solver route.
  B2_rlpd_full_route     the same, with every transition of every solver route.
  B3_jsrl                JSRL-style (Uchendu et al., ICML 2023): the solver as guide policy for
                         the first h steps of each training episode, then the learner; h follows
                         the curriculum of the paper's appendix A.4 (H1 = the guide's mean solve
                         length, n stages, moving-average threshold with a tolerance). Every rolled
                         out transition, guide or learner, enters the online buffer; no
                         demonstration pool, no margin loss (the QT-Opt+JSRL set-up, appendix A.2.2).

The routes are the reference arms' routes: the thesis pre-seed library and one A* route per
iteration (RLPD arms); JSRL's guide is A* on the episode's graph state.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dsp  # noqa: F401
from dsp.demos import DemoBuffer
from dsp.fastdqn import FastGNNDQN, _padded
from qwarm.agents.gnn_dqn import QHead
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.replay.expert_replay_buffer import Transition
from qwarm.utils.seeding import set_global_seed

RLPD_ARMS = {"B1_rlpd_goal_entering": "goal_entering", "B2_rlpd_full_route": "full"}
JSRL_ARMS = ("B3_jsrl",)
BASELINE_ARMS = tuple(RLPD_ARMS) + JSRL_ARMS
SUBSET_SEED_OFFSET = 4111        # RLPD target-subset stream: seed + offset, separate from all others
HEAD_SEED_OFFSET = 6067          # RLPD ensemble-head initialisation stream


# ---------------------------------------------------------------------------- configuration
RLPD_DEFAULTS = {"offline_ratio": 0.5, "ensemble_size": 10, "target_subset": 1,
                 "utd_multiplier": 1.5, "layer_norm": True}
JSRL_DEFAULTS = {"n_stages": 10, "ma_horizon": 5, "tolerance": 0.05, "eval_episodes": 1,
                 "h1_states": 10}


def rlpd_settings(cfg: dict) -> dict:
    s = {**RLPD_DEFAULTS, **cfg.get("baselines", {}).get("rlpd", {})}
    if not 0.0 < s["offline_ratio"] < 1.0:
        raise ValueError("rlpd.offline_ratio in (0, 1)")
    if not 1 <= int(s["target_subset"]) <= int(s["ensemble_size"]):
        raise ValueError("1 <= rlpd.target_subset <= rlpd.ensemble_size")
    if float(s["utd_multiplier"]) < 1:
        raise ValueError("rlpd.utd_multiplier >= 1")
    return s


def rlpd_grad_steps(T: dict, S: dict) -> int:
    """Gradient steps per episode: the reference arms' count times utd_multiplier, which must give
    a whole number."""
    g = float(T["grad_steps_per_episode"]) * float(S["utd_multiplier"])
    if abs(g - round(g)) > 1e-9:
        raise ValueError(f"grad_steps_per_episode x utd_multiplier = {g}: not a whole number")
    return int(round(g))


def jsrl_settings(cfg: dict) -> dict:
    s = {**JSRL_DEFAULTS, **cfg.get("baselines", {}).get("jsrl", {})}
    if int(s["n_stages"]) < 1 or int(s["ma_horizon"]) < 1 or not 0 <= s["tolerance"] < 1:
        raise ValueError(f"jsrl settings {s}")
    return s


# ---------------------------------------------------------------------------- RLPD: demonstrations
def onestep_transitions(dyn_graph, path: list[str], iteration: int, goal_node: str | None = None,
                        env_kwargs: dict | None = None) -> list[Transition]:
    """A solver route as one-step transitions on the CURRENT graph state (RLPD's offline data:
    plain (s, a, r, s') tuples backed up by TD, section 4.3: "the incorporation of prior data is
    implicit through the use of online Bellman backups over offline transitions").

    Same walk, rewards and truncation as the thesis conversion
    (qwarm.training.expert_seeding._compute_transitions): a fresh environment, one hop at a time,
    stop at the first hop that does not move (inactive edge) or at the goal. The differences: the
    label is the step reward r_t, not the Monte Carlo return; done is True only on entering the
    goal; next_state is the hop's target; valid_next_actions are the active, not yet visited
    neighbours of the target, with the route's prefix as the visited set (the training
    environment's mask). The goal-entering transition is therefore identical to the thesis one.
    """
    if len(path) < 2:
        return []
    goal_node = goal_node or path[-1]
    kw = {k: v for k, v in (env_kwargs or {}).items() if k in ("goal_bonus", "cost_scale")}
    env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, path[0], path[-1], max_steps=9999,
                         lambda_shape=0.0, mask_visited=True, **kw)
    env.reset()
    out: list[Transition] = []
    for i in range(len(path) - 1):
        s, a = path[i], path[i + 1]
        env.current_node = s
        env.visited_nodes = set(path[: i + 1])
        next_state, reward, done = env.step(a)
        if next_state != a:                 # inactive edge (or a revisit): truncate, as the thesis does
            break
        reached = a == goal_node
        out.append(Transition(state_node=s, action_node=a, reward=float(reward), next_state_node=a,
                              done=bool(reached), valid_next_actions=[] if reached else env.get_valid_actions(),
                              is_expert=True, iteration_added=iteration, goal_node=goal_node))
        if done:
            break
    return out


@contextlib.contextmanager
def onestep_preseed():
    """discover_all_paths (the thesis pre-seed library) converts each route on its own
    perturbation state through expert_seeding._compute_transitions. Inside this context that
    conversion is onestep_transitions, so the RLPD arms get the SAME routes as A3/A4, labelled
    one-step, on the state each route was found on. Restored on exit."""
    import qwarm.training.expert_seeding as es
    orig = es._compute_transitions

    def _onestep(dyn_graph, path, iteration, goal_node=None, gamma=0.95, env_kwargs=None):
        return onestep_transitions(dyn_graph, path, iteration, goal_node, env_kwargs)

    es._compute_transitions = _onestep
    try:
        yield
    finally:
        es._compute_transitions = orig


class RLPDBuffer(DemoBuffer):
    """DemoBuffer whose per-iteration solver route is stored as one-step transitions. With
    expert_ratio = offline_ratio (0.5) and expert_fill, every batch is half demonstrations and
    half online data (symmetric sampling, RLPD section 4.1), the goal-entering pool drawn with
    replacement. The thesis backfill rule (a short online pool is topped up from the
    demonstrations) applies while the online pool holds fewer than half a batch."""

    def add_expert_path(self, dyn_graph, env_class, path, iteration, goal_node=None, gamma=0.95,
                        env_kwargs=None) -> int:
        return self.add_route(onestep_transitions(dyn_graph, path, iteration, goal_node, env_kwargs),
                              "refresh")


# ---------------------------------------------------------------------------- RLPD: agent
class LNHead(QHead):
    """The thesis Q head (fc1 -> ReLU -> fc2 on [h_cur || h_act || h_goal]) with LayerNorm on the
    hidden layer before the activation, as RLPD's MLP orders it (Dense, LayerNorm, activation;
    rlpd/networks/mlp.py). layer_norm=False gives the thesis head."""

    def __init__(self, hidden_dim: int, layer_norm: bool = True) -> None:
        super().__init__(hidden_dim, goal_relative=False)
        self.norm = nn.LayerNorm(hidden_dim) if layer_norm else nn.Identity()

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.norm(self.fc1(x)))).squeeze(-1)

    def forward(self, h_cur, h_actions, h_goal):
        k = h_actions.shape[0]
        x = self.build_features(h_cur.unsqueeze(0).expand(k, -1), h_actions,
                                h_goal.unsqueeze(0).expand(k, -1), False)
        return self.mlp(x)


class EnsembleHead(nn.Module):
    """E independent LNHeads on one shared encoder (the pixel-based RLPD critic: one encoder,
    Ensemble over the MLP heads; rlpd/agents/drq/drq_learner.py), held as stacked parameters so
    that all members run in one batched pass (as RLPD's vmapped Ensemble does). Each member is
    initialised as a separate LNHead would be (nn.Linear's default), then stacked. Called like a
    QHead it returns the ensemble mean, which is what action selection maximises (RLPD's actor
    maximises the ensemble mean, Algorithm 1 line 23)."""

    def __init__(self, hidden_dim: int, n: int, layer_norm: bool) -> None:
        super().__init__()
        members = [LNHead(hidden_dim, layer_norm) for _ in range(n)]
        self.n, self.layer_norm = n, bool(layer_norm)
        self.w1 = nn.Parameter(torch.stack([m.fc1.weight.detach().t() for m in members]))   # [E, 3H, H]
        self.b1 = nn.Parameter(torch.stack([m.fc1.bias.detach() for m in members]))         # [E, H]
        self.w2 = nn.Parameter(torch.stack([m.fc2.weight.detach().t() for m in members]))   # [E, H, 1]
        self.b2 = nn.Parameter(torch.stack([m.fc2.bias.detach() for m in members]))         # [E, 1]
        if self.layer_norm:
            self.ln_w = nn.Parameter(torch.ones(n, hidden_dim))
            self.ln_b = nn.Parameter(torch.zeros(n, hidden_dim))
        self.hidden_dim = hidden_dim

    def member(self, i: int) -> LNHead:
        """Member i as a stand-alone LNHead (copies; for tests and inspection)."""
        m = LNHead(self.hidden_dim, self.layer_norm)
        with torch.no_grad():
            m.fc1.weight.copy_(self.w1[i].t()); m.fc1.bias.copy_(self.b1[i])
            m.fc2.weight.copy_(self.w2[i].t()); m.fc2.bias.copy_(self.b2[i])
            if self.layer_norm:
                m.norm.weight.copy_(self.ln_w[i]); m.norm.bias.copy_(self.ln_b[i])
        return m

    def all(self, h_cur, h_act, h_goal) -> torch.Tensor:
        """Inputs already broadcast to [..., D]; returns [E, ...]."""
        x = QHead.build_features(h_cur, h_act, h_goal, False)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])                                             # [N, 3H]
        h = torch.einsum("nd,edh->enh", x2, self.w1) + self.b1.unsqueeze(1)          # [E, N, H]
        if self.layer_norm:
            h = F.layer_norm(h, (self.hidden_dim,)) * self.ln_w.unsqueeze(1) + self.ln_b.unsqueeze(1)
        q = torch.einsum("enh,eho->eno", F.relu(h), self.w2) + self.b2.unsqueeze(1)  # [E, N, 1]
        return q.squeeze(-1).reshape(self.n, *lead)

    def forward(self, h_cur, h_actions, h_goal):
        k = h_actions.shape[0]
        return self.all(h_cur.unsqueeze(0).expand(k, -1), h_actions,
                        h_goal.unsqueeze(0).expand(k, -1)).mean(0)


class RLPDGNNDQN(FastGNNDQN):
    """FastGNNDQN with RLPD's critic changes. The encoder is built exactly as FastGNNDQN builds it
    for the seed; the single thesis head is replaced by an EnsembleHead (initialised from its own
    stream, seed + HEAD_SEED_OFFSET), and the optimiser (the thesis AdamW, same lr and weight
    decay) is rebuilt over encoder + ensemble. No margin loss (imitation_lambda 0).

    Update (learn_from_batch): every member regresses to one shared target (Algorithm 1 lines
    16-19), y = r for terminal transitions and otherwise
        y = r + gamma * min_{i in Z} Q'_i(s', a~'),   a~' = argmax_{a' valid} mean_i Q_i(s', a'),
    with Z a fresh random subset of target_subset members drawn without replacement each update
    (rlpd/networks/ensemble.py subsample_ensemble) and a~' the greedy action of the online
    ensemble mean (the discrete counterpart of a~' ~ pi(.|s')). Loss: the mean squared error
    over members and batch. The thesis gradient clipping, hard target update every
    target_update_interval steps and post-update re-encode are kept."""

    def __init__(self, *args, ensemble_size: int = 10, target_subset: int = 1, layer_norm: bool = True,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if kwargs.get("goal_marker") is not None:
            raise ValueError("RLPD arms take no goal marker")
        seed = int(kwargs.get("seed", 0))
        lr = float(kwargs.get("lr", 1e-4))
        self.ensemble_size, self.target_subset = int(ensemble_size), int(target_subset)
        self.imitation_lambda = 0.0
        g = torch.random.fork_rng(devices=[])
        with g:
            torch.manual_seed(seed + HEAD_SEED_OFFSET)
            head = EnsembleHead(self.hidden_dim, self.ensemble_size, bool(layer_norm)).to(self.device)
        self._q_head_raw = head
        self.q_head = head
        self.target_q_head = copy.deepcopy(head).to(self.device)
        for p in self.target_q_head.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            list(self._encoder_raw.parameters()) + list(self._q_head_raw.parameters()),
            lr=lr, weight_decay=1e-5)
        self._subset_gen = torch.Generator().manual_seed(seed + SUBSET_SEED_OFFSET)
        self.subset_log: list[list[int]] = []      # kept short: only the first 20 draws (tests)

    def learn_from_batch(self, batch, data, gamma=None, goal_node=None, trace_iteration=-1,
                         trace_expert_buf_size=-1, trace_online_buf_size=-1) -> float:
        if self._trace_writer is not None:
            raise RuntimeError("the thesis trace path has no RLPD update")
        if not batch:
            return 0.0
        gamma = self.gamma if gamma is None else gamma
        m = data.node_id_to_idx
        rows = []
        for t in batch:                      # the thesis skip rules
            if t.state_node not in m or t.action_node not in m:
                continue
            goal = goal_node if goal_node is not None else getattr(t, "goal_node", None)
            if goal is None or goal not in m:
                continue
            rows.append((t, m[t.state_node], m[t.action_node], m[goal]))
        if not rows:
            return 0.0

        self._encoder_raw.train()
        self._q_head_raw.train()
        x = self.node_features(data).to(self.device)
        ei = data.edge_index.to(self.device)
        emb = self._encoder_raw(x, ei)
        with torch.no_grad():
            self.target_encoder.eval()
            t_emb = self.target_encoder(x, ei)
        dev = self.device
        s_idx = torch.tensor([r[1] for r in rows], dtype=torch.long, device=dev)
        a_idx = torch.tensor([r[2] for r in rows], dtype=torch.long, device=dev)
        g_idx = torch.tensor([r[3] for r in rows], dtype=torch.long, device=dev)
        q_pred = self._q_head_raw.all(emb[s_idx], emb[a_idx], emb[g_idx])                 # [E, B]

        reward = torch.tensor([float(r[0].reward) for r in rows], dtype=torch.float, device=dev)
        target = reward.clone()
        boot_rows, boot_next, boot_acts = [], [], []
        for i, (t, _s, _a, _g) in enumerate(rows):
            if t.done or not t.valid_next_actions:
                continue
            valid_next = [m[a] for a in t.valid_next_actions if a in m]
            if not valid_next or t.next_state_node not in m:
                continue
            boot_rows.append(i)
            boot_next.append(m[t.next_state_node])
            boot_acts.append(valid_next)
        subset = torch.randperm(self.ensemble_size, generator=self._subset_gen)[: self.target_subset]
        if len(self.subset_log) < 20:
            self.subset_log.append(subset.tolist())
        if boot_rows:
            with torch.no_grad():
                bi = torch.tensor(boot_rows, dtype=torch.long, device=dev)
                acts, amask = _padded(boot_acts, dev)                                      # [Bb, K]
                k = acts.shape[1]
                ns = torch.tensor(boot_next, dtype=torch.long, device=dev)
                # a~': greedy action of the online ensemble mean (current parameters, no gradient)
                e_d = emb.detach()
                q_on = self._q_head_raw.all(e_d[ns].unsqueeze(1).expand(-1, k, -1), e_d[acts],
                                            e_d[g_idx[bi]].unsqueeze(1).expand(-1, k, -1)).mean(0)
                a_star = q_on.masked_fill(~amask, float("-inf")).argmax(dim=1)             # [Bb]
                a_node = acts.gather(1, a_star.unsqueeze(1)).squeeze(1)
                q_t = self.target_q_head.all(t_emb[ns], t_emb[a_node], t_emb[g_idx[bi]])   # [E, Bb]
                q_next = q_t[subset.to(dev)].min(dim=0).values
                target[bi] = reward[bi] + gamma * q_next
        loss = F.mse_loss(q_pred, target.detach().unsqueeze(0).expand_as(q_pred))
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self._encoder_raw.parameters()) + list(self._q_head_raw.parameters()),
            self.grad_clip_norm)
        self.optimizer.step()
        self._step_count += 1
        if self._step_count % self.target_update_interval == 0:
            self.update_target()
        self.encode(data)
        return float(loss.item())


# ---------------------------------------------------------------------------- JSRL
def jsrl_stages(h1: int, n: int) -> list[int]:
    """Guide-step sequence of appendix A.4: h = H1 - H1/n, H1 - 2 H1/n, ..., H1 - (n-1) H1/n, 0,
    rounded to whole steps."""
    return [max(0, int(round(h1 - i * h1 / n))) for i in range(1, n + 1)]


class JSRLCurriculum:
    """The curriculum of appendix A.4. After every evaluation of the combined policy the score
    joins the current stage's list. Once the stage holds ma_horizon scores, the current moving
    average (the last ma_horizon scores of the stage) is compared with the best previous moving
    average of the whole run: if it is within the tolerance (>= (1 - tol) x best), the next stage
    starts. The very first moving average has no previous best and advances. The final stage
    (h = 0) is kept to the end."""

    def __init__(self, h1: int, n: int, horizon: int, tol: float) -> None:
        self.h1, self.stages, self.horizon, self.tol = int(h1), jsrl_stages(h1, n), int(horizon), float(tol)
        self.i = 0
        self.stage_scores: list[float] = []
        self.best_ma: float | None = None
        self.advanced_at: list[int] = []

    @property
    def h(self) -> int:
        return self.stages[self.i]

    def record(self, score: float, iteration: int) -> bool:
        self.stage_scores.append(float(score))
        if len(self.stage_scores) < self.horizon:
            return False
        ma = float(np.mean(self.stage_scores[-self.horizon:]))
        prev = self.best_ma
        self.best_ma = ma if prev is None else max(prev, ma)
        if self.i + 1 < len(self.stages) and (prev is None or ma >= (1.0 - self.tol) * prev):
            self.i += 1
            self.stage_scores = []
            self.advanced_at.append(int(iteration))
            return True
        return False


def guide_route(astar, src: str, dst: str) -> list[str] | None:
    """The guide policy's route on the graph's current state (A*, the reference arms' solver)."""
    try:
        cost, path, _ = astar.find_optimized_route(src, dst)
    except Exception:
        return None
    if cost == float("inf") or len(path) < 2 or path[-1] != dst:
        return None
    return list(path)


def guide_solve_length(g, astar, src: str, dst: str, n_states: int) -> tuple[int, list[int]]:
    """H1 (appendix A.4): the guide's mean number of steps to solve the task, over n_states
    perturbation states drawn as the training run will draw them (update_graph(iteration=k)),
    graph and its random state restored afterwards (as discover_all_paths does)."""
    st = g.save_state()
    lens = []
    for k in range(1, n_states + 1):
        g.update_graph(iteration=k)
        r = guide_route(astar, src, dst)
        if r is not None:
            lens.append(len(r) - 1)
    g.restore_state(st)
    if not lens:
        raise RuntimeError("the guide solves the task in none of the H1 states")
    return int(round(float(np.mean(lens)))), lens


def _rollout(env, agent, data, src, dst, route, h, epsilon, dyn_graph, store=None, iteration=0):
    """One episode of the combined policy: the guide's route for the first h steps (while the
    agent is on the route and the next route node is a valid action), then the learner
    (epsilon-greedy). Returns (reached, steps, guide_steps, data)."""
    state = env.reset()
    done, t, guided = False, 0, 0
    on_route = route is not None and h > 0
    while not done:
        valid = env.get_valid_actions()
        if not valid:
            break
        if on_route and t < h and t + 1 < len(route) and state == route[t] and route[t + 1] in valid:
            action = route[t + 1]
            guided += 1
        else:
            on_route = False
            action = agent.choose_action(state, valid, dst, data, epsilon=epsilon)
        next_state, reward, done = env.step(action)
        if getattr(env, "graph_changed", False):
            data = dynamic_graph_to_pyg(dyn_graph, device=agent.device)
            agent.encode(data)
            env.graph_changed = False
        if store is not None:
            store(Transition(state_node=state, action_node=action, reward=reward, next_state_node=next_state,
                             done=done, valid_next_actions=env.get_valid_actions() if not done else [],
                             is_expert=False, iteration_added=iteration, goal_node=dst))
        state = next_state
        t += 1
    return int(state == dst), t, guided, data


def train_jsrl(dyn_graph, agent, buffer, astar, src: str, dst: str, curriculum: JSRLCurriculum, *,
               n_iterations: int, episodes_per_iteration: int, grad_steps_per_episode: int, batch_size: int,
               epsilon_start: float, epsilon_end: float, epsilon_decay_iterations: int | None, seed: int,
               env_kwargs: dict, eval_episodes: int, episode_log: list, iteration_callback=None) -> dict:
    """train_gnn_dqn's loop (same seeding, perturbation per iteration, epsilon schedule, update
    schedule, re-encode on graph change, iteration callback) without demonstration seeding, with
    each training episode rolled in by the guide (Algorithm 1 lines 4-6) and, after the
    iteration's episodes, EvaluatePolicy(pi): eval_episodes greedy episodes of the combined
    policy on the iteration's graph state (Algorithm 1 line 7)."""
    set_global_seed(seed)
    logs = {k: [] for k in ("iteration", "goal_reach_rate", "mean_loss", "h", "eval_score",
                            "guide_share", "online_pool_size")}
    decay = n_iterations if epsilon_decay_iterations is None else epsilon_decay_iterations
    eps_decay = (epsilon_start - epsilon_end) / max(decay - 1, 1)
    epsilon = epsilon_start
    for iteration in range(n_iterations):
        dyn_graph.update_graph(iteration=iteration + 1)
        data = dynamic_graph_to_pyg(dyn_graph, device=agent.device)
        agent.encode(data)
        route = guide_route(astar, src, dst)
        h = curriculum.h
        goals, losses, steps_all, guided_all = [], [], 0, 0
        for _ in range(episodes_per_iteration):
            env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, src, dst, max_steps=400, **env_kwargs)
            reached, steps, guided, data = _rollout(env, agent, data, src, dst, route, h, epsilon, dyn_graph,
                                                    store=buffer.add_online_transition, iteration=iteration)
            goals.append(reached)
            episode_log.append(reached)
            steps_all += steps
            guided_all += guided
            if len(buffer) >= batch_size:
                for _ in range(grad_steps_per_episode):
                    losses.append(agent.learn_from_batch(buffer.sample(batch_size), data, goal_node=None))
        scores = []
        for _ in range(eval_episodes):
            env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, src, dst, max_steps=400, **env_kwargs)
            r, _st, _gd, data = _rollout(env, agent, data, src, dst, route, h, 0.0, dyn_graph)
            scores.append(r)
        score = float(np.mean(scores))
        curriculum.record(score, iteration)
        epsilon = max(epsilon_end, epsilon - eps_decay)
        logs["iteration"].append(iteration)
        logs["goal_reach_rate"].append(float(np.mean(goals)))
        logs["mean_loss"].append(float(np.mean(losses)) if losses else 0.0)
        logs["h"].append(h)
        logs["eval_score"].append(score)
        logs["guide_share"].append(guided_all / steps_all if steps_all else 0.0)
        logs["online_pool_size"].append(len(buffer.online_pool))
        if iteration_callback is not None:
            iteration_callback(iteration, agent, dyn_graph, logs)
    return logs


# ---------------------------------------------------------------------------- the unit
def run_baseline_arm(arm: str, inst: dict, cfg: dict, device: torch.device) -> dict:
    """One baseline unit, with dsp.arms.run_arm's instance, seeding, reward, evaluation,
    checkpoints and row layout (the same helpers), so its rows read like A3/A4 rows."""
    from dsp import arms as A
    from qwarm.oracles.pool import build_oracle_pool, pool_pre_seed_k_paths
    from qwarm.training.train_gnn_dqn import train_gnn_dqn
    from dsp.instances import build_instance_graph
    if arm not in BASELINE_ARMS:
        raise ValueError(arm)
    T, E = cfg["train"], cfg["eval"]
    seed = int(inst["seed_index"])
    calib = inst["calibration"]
    set_global_seed(seed)
    g = build_instance_graph(cfg, inst)
    src, dst = inst["start"], inst["goal"]
    n_layers = int(cfg.get("model", {}).get("n_layers", 2))
    common = dict(node_in_dim=4, hidden_dim=T["hidden_dim"], lr=T["lr"], gamma=T["gamma"],
                  target_update_interval=T["target_update_interval"], seed=seed, device=device,
                  n_layers=n_layers)
    env_kwargs = {"mask_visited": True, "goal_bonus": calib["goal_bonus"], "cost_scale": calib["cost_scale"]}
    log: list[int] = []
    extra: dict = {}
    every = int(E.get("checkpoint_every", 0))
    curve: list[dict] = []
    ckpt_s = [0.0]
    iter_train_s: list[float] = []

    def checkpoint(iteration, agent_, dyn_graph, logs_) -> None:
        n_done = iteration + 1
        iter_train_s.append(time.perf_counter() - t0 - ckpt_s[0])
        if every <= 0 or n_done % every or n_done >= T["n_iterations"]:
            return
        t_c = time.perf_counter()
        st = A._rng_states()
        ev_k = A.heldout_eval(agent_, copy.deepcopy(dyn_graph), inst, cfg, n_done)
        A._restore_rng_states(st)
        curve.append(A.checkpoint_summary(ev_k, n_done, list(E["budgets"])))
        ckpt_s[0] += time.perf_counter() - t_c

    t0 = time.perf_counter()
    if arm in RLPD_ARMS:
        S = rlpd_settings(cfg)
        agent = RLPDGNNDQN(**common, ensemble_size=int(S["ensemble_size"]),
                           target_subset=int(S["target_subset"]), layer_norm=bool(S["layer_norm"]))
        buf = RLPDBuffer(RLPD_ARMS[arm], select_seed=seed + A.SELECT_SEED_OFFSET,
                         expert_ratio=float(S["offline_ratio"]), expert_fill=True,
                         rng=np.random.default_rng(seed))
        oracles = build_oracle_pool(g.nodes, g.graph, T["oracle_pool"], seed)
        k_paths = pool_pre_seed_k_paths(T["oracle_pool"], T["pre_seed_k_paths"])
        with onestep_preseed():
            lib, n_states = A.preseed_routes(g, oracles, [(src, dst)], T, k_paths, env_kwargs,
                                             max_states=A.preseed_cap(T))
        for entry in lib:
            buf.add_route(entry["transitions"], "preseed")
        grad_steps = rlpd_grad_steps(T, S)
        extra.update({"preseed_routes": len(lib), "preseed_states": n_states, "rlpd": S,
                      "grad_steps_per_episode": grad_steps})
        logs = train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, [(src, dst)],
                             n_iterations=T["n_iterations"], episodes_per_iteration=T["episodes_per_iteration"],
                             grad_steps_per_episode=grad_steps, batch_size=T["batch_size"],
                             epsilon_start=T["epsilon_start"], epsilon_end=T["epsilon_end"],
                             re_seed_experts_each_iteration=True, seed=seed, pre_seed_n_states=0,
                             pre_seed_k_paths=k_paths, gamma=T["gamma"], env_kwargs=env_kwargs, her_k=0,
                             goal_adjacent_seeding=False, episode_log=log,
                             epsilon_decay_iterations=T.get("epsilon_decay_iterations"),
                             iteration_callback=checkpoint)
        ratio = float(S["offline_ratio"])
        demo = {"expert_ratio": ratio, "expert_fill": True, **buf.counts, **extra,
                "final_expert_pool": len(buf.expert_pool)}
        train_curve = logs["goal_reach_rate"]
        arm_log = {}
    else:
        S = jsrl_settings(cfg)
        agent = FastGNNDQN(**common)
        agent.imitation_lambda = 0.0          # no demonstrations in the batch; stated, not relied on
        buf = DemoBuffer(None, select_seed=seed + A.SELECT_SEED_OFFSET, expert_ratio=0.0,
                         expert_fill=False, rng=np.random.default_rng(seed))
        astar = build_oracle_pool(g.nodes, g.graph, "classical_only", seed)[0]
        h1, h1_lens = guide_solve_length(g, astar, src, dst, int(S["h1_states"]))
        cur = JSRLCurriculum(h1, int(S["n_stages"]), int(S["ma_horizon"]), float(S["tolerance"]))
        logs = train_jsrl(g, agent, buf, astar, src, dst, cur, n_iterations=T["n_iterations"],
                          episodes_per_iteration=T["episodes_per_iteration"],
                          grad_steps_per_episode=int(T["grad_steps_per_episode"]), batch_size=T["batch_size"],
                          epsilon_start=T["epsilon_start"], epsilon_end=T["epsilon_end"],
                          epsilon_decay_iterations=T.get("epsilon_decay_iterations"), seed=seed,
                          env_kwargs=env_kwargs, eval_episodes=int(S["eval_episodes"]), episode_log=log,
                          iteration_callback=checkpoint)
        demo = {"expert_ratio": 0.0, "expert_fill": False, **buf.counts, "final_expert_pool": 0, "jsrl": S}
        train_curve = logs["goal_reach_rate"]
        arm_log = {"jsrl": {"h1": h1, "h1_route_lengths": h1_lens, "stages": cur.stages,
                            "advanced_at": cur.advanced_at, "final_stage": cur.i, "final_h": cur.h,
                            "h_by_iteration": logs["h"], "eval_score_by_iteration": logs["eval_score"],
                            "guide_share_by_iteration": logs["guide_share"]}}
    train_s = time.perf_counter() - t0 - ckpt_s[0]

    ev = A.heldout_eval(agent, g, inst, cfg, int(T["n_iterations"]))
    curve.append(A.checkpoint_summary(ev, int(T["n_iterations"]), list(E["budgets"])))
    row = {"arm": arm, "seed": seed, "target_diameter": inst["target_diameter"], "diameter": inst["diameter"],
           "n_nodes": inst["n_nodes"], "family": cfg.get("family", "F1"), "n_layers": agent.n_layers,
           **ev, "steps_to_first_success": A.first_success(log), "train_reach_episodes": "".join(map(str, log)),
           "train_reach_by_iteration": train_curve, "demo": demo, **arm_log,
           "grad_steps_total": agent._step_count, "train_s": train_s, "checkpoint_eval_s": ckpt_s[0],
           "iter_train_s": iter_train_s, "curve": curve,
           "device_used": str(next(agent._encoder_raw.parameters()).device)}
    if cfg.get("save", {}).get("final_weights"):
        w = A.final_weights(agent, g, src, dst, ev)
        w["q_head_kind"] = ("rlpd_ensemble" if arm in RLPD_ARMS else "thesis")
        if arm in RLPD_ARMS:
            w["ensemble_size"] = agent.ensemble_size
        row["_weights"] = w
    del agent
    gc.collect()
    return row

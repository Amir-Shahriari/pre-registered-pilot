"""FastGNNDQN against the thesis GNNDQN: same losses, parameters and greedy actions."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

import dsp  # noqa: F401
from dsp.fastdqn import FastGNNDQN
from dsp.graphs import GRID_DEFAULTS, build_f1
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.replay.expert_replay_buffer import Transition
from qwarm.training.expert_seeding import _compute_transitions, _build_nx_graph

import networkx as nx


def _setup(device: str = "cpu", n_chords: int = 60):
    g = build_f1(GRID_DEFAULTS, 11, n_chords)
    g.update_graph(iteration=5)            # some edges and nodes inactive, as in training
    data = dynamic_graph_to_pyg(g, device=device)
    return g, data


def _transitions(g, rng: np.random.Generator, goal: str, n_walks: int = 12) -> list[Transition]:
    """Online random-walk transitions (some terminal, some with empty next sets), HER-style
    transitions toward other goals, and expert MC-return transitions from a solver route."""
    out: list[Transition] = []
    ids = [n for n in g.nodes if g.nodes[n]["active"]]
    for w in range(n_walks):
        src = str(rng.choice(ids))
        env = PathfindingEnv(g.graph, g.nodes, src, goal, max_steps=40, mask_visited=True,
                             goal_bonus=7.0, cost_scale=20.0)
        s = env.reset()
        done = False
        while not done:
            va = env.get_valid_actions()
            if not va:
                break
            a = str(rng.choice(va))
            ns, r, done = env.step(a)
            nv = env.get_valid_actions() if not done else []
            other_goal = goal if w % 3 else str(rng.choice(ids))      # every third walk: HER-like goal
            out.append(Transition(s, a, r, ns, done, nv, False, 0, other_goal))
            s = ns
    G = _build_nx_graph(g)
    src = next(n for n in ids if n != goal and nx.has_path(G, n, goal))
    path = nx.shortest_path(G, src, goal, weight="weight")
    out += _compute_transitions(g, path, 0, goal_node=goal, gamma=0.99,
                                env_kwargs={"goal_bonus": 7.0, "cost_scale": 20.0})
    out.append(Transition(path[0], path[1], -1.0, path[1], False, [], False, 0, goal))  # no next set
    out.append(Transition(path[0], path[1], -1.0, path[1], False, [path[0]], True, 0, ""))  # skipped
    return out


def _agents(device: str, **kw):
    a = GNNDQN(node_in_dim=4, hidden_dim=64, gamma=0.99, seed=3, device=device,
               target_update_interval=5, **kw)
    b = FastGNNDQN(node_in_dim=4, hidden_dim=64, gamma=0.99, seed=3, device=device,
                   target_update_interval=5, **kw)
    for (n1, p1), (n2, p2) in zip(a._encoder_raw.state_dict().items(), b._encoder_raw.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2)
    return a, b


def _params(agent) -> list[torch.Tensor]:
    return [p.detach().clone() for m in (agent._encoder_raw, agent._q_head_raw,
                                         agent.target_encoder, agent.target_q_head)
            for p in m.parameters()]


def _compare_updates(device: str, steps: int, rtol: float, atol: float, goal_node_mode: bool):
    g, data = _setup(device)
    goal = "Node_625" if g.nodes["Node_625"]["active"] else "Node_600"
    rng = np.random.default_rng(0)
    pool = _transitions(g, rng, goal)
    assert any(t.is_expert for t in pool) and any(not t.done and t.valid_next_actions for t in pool)
    a, b = _agents(device)
    a.encode(data)
    b.encode(data)
    for k in range(steps):
        idx = rng.choice(len(pool), size=64, replace=len(pool) < 64)
        batch = [pool[i] for i in idx]
        gn = batch[0].goal_node if goal_node_mode else None
        torch.manual_seed(100 + k)                 # same dropout mask in both encoders
        la = a.learn_from_batch(batch, data, goal_node=gn)
        torch.manual_seed(100 + k)
        lb = b.learn_from_batch(batch, data, goal_node=gn)
        assert lb == pytest.approx(la, rel=rtol, abs=atol), f"step {k}: loss {lb} vs {la}"
        for pa, pb in zip(_params(a), _params(b)):
            torch.testing.assert_close(pb, pa, rtol=rtol, atol=atol)
    assert a._step_count == b._step_count == steps
    torch.testing.assert_close(b._cached_embeddings, a._cached_embeddings, rtol=rtol, atol=atol)


def test_learn_from_batch_matches_thesis_cpu():
    _compare_updates("cpu", steps=25, rtol=1e-4, atol=1e-5, goal_node_mode=False)


def test_learn_from_batch_matches_thesis_with_fixed_goal_cpu():
    """The DQfD pretraining helper passes goal_node=batch[0].goal_node."""
    _compare_updates("cpu", steps=10, rtol=1e-4, atol=1e-5, goal_node_mode=True)


@pytest.mark.gpu
def test_learn_from_batch_matches_thesis_cuda():
    _compare_updates("cuda", steps=25, rtol=1e-3, atol=1e-4, goal_node_mode=False)


def test_empty_and_all_skipped_batches_match():
    g, data = _setup()
    a, b = _agents("cpu")
    bad = [Transition("Node_1", "Node_2", 0.0, "Node_2", True, [], False, 0, "")]
    assert a.learn_from_batch([], data) == b.learn_from_batch([], data) == 0.0
    assert a.learn_from_batch(bad, data) == b.learn_from_batch(bad, data) == 0.0
    assert a._step_count == b._step_count == 0


def test_greedy_actions_match_thesis():
    g, data = _setup()
    a, b = _agents("cpu")
    a.encode(data)
    b.encode(data)
    rng = np.random.default_rng(1)
    ids = [n for n in g.nodes if g.nodes[n]["active"]]
    n_checked = 0
    for _ in range(300):
        s, goal = str(rng.choice(ids)), str(rng.choice(ids))
        va = [nb for nb, e in g.graph[s].items() if e["active"] and g.nodes[nb]["active"]]
        if not va:
            continue
        qa = a.q_values(s, va, goal, data)
        qb = b.q_values(s, va, goal, data)
        torch.testing.assert_close(qb, qa, rtol=0, atol=0)
        random.seed(0)
        ca = a.choose_action(s, va, goal, data, epsilon=0.0)
        random.seed(0)
        assert b.choose_action(s, va, goal, data, epsilon=0.0) == ca
        n_checked += 1
    assert n_checked > 250

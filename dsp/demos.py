"""Which transitions of the solver routes enter the persistent expert pool (A3, A4, A5).

All three arms get the SAME solver routes: the thesis pre-seed library (A* plus Yen
k-shortest paths over perturbed graph states, `discover_all_paths`) and the thesis
per-iteration refresh (one A* route per iteration on the current graph state). Each route
is converted to transitions by the thesis code (full discounted Monte Carlo return as the
label, done=True), and then one selection rule is applied per route:

  full             every transition of the route                         (A4, full-route replay)
  goal_entering    the route's final transition, which enters the goal   (A3, goal-adjacent replay)
  random_nonfinal  one transition drawn uniformly from the route's
                   non-final transitions, label kept                     (A5, count-matched control)

So A3 and A5 are subsets of A4, and A3 and A5 keep exactly one transition per route. A route
whose last transition does not enter the goal (truncated by an inactive edge) gives A3 and A5
nothing; a goal-reaching route with fewer than two transitions is an error, because A5 could
not match it.
"""
from __future__ import annotations

import numpy as np

import dsp  # noqa: F401
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer, Transition
from qwarm.training.expert_seeding import discover_all_paths

SELECTIONS = ("full", "goal_entering", "random_nonfinal")


def select_route(trans: list[Transition], mode: str, rng: np.random.Generator) -> list[Transition]:
    if mode not in SELECTIONS:
        raise ValueError(mode)
    if not trans:
        return []
    if mode == "full":
        return list(trans)
    last = trans[-1]
    if last.action_node != last.goal_node:
        return []
    if len(trans) < 2:
        raise ValueError("goal-reaching route with one transition: A5 cannot be count-matched")
    if mode == "goal_entering":
        return [last]
    return [trans[int(rng.integers(len(trans) - 1))]]


class DemoBuffer(ExpertReplayBuffer):
    """ExpertReplayBuffer that applies one selection rule per solver route and counts what it
    keeps and what batches draw from the expert pool. With selection=None it is a plain
    thesis buffer (A0, A1, A2) that only counts."""

    def __init__(self, selection: str | None, select_seed: int, **kw) -> None:
        super().__init__(**kw)
        if selection is not None and selection not in SELECTIONS:
            raise ValueError(selection)
        self.selection = selection
        self.select_rng = np.random.default_rng(select_seed)
        self.counts = {"routes": 0, "routes_reaching_goal": 0, "route_transitions": 0,
                       "kept_transitions": 0, "kept_preseed": 0, "kept_refresh": 0,
                       "expert_sampled": 0, "batches_sampled": 0}

    def add_route(self, trans: list[Transition], phase: str) -> int:
        if self.selection is None:
            raise RuntimeError("this buffer takes no demonstrations")
        kept = select_route(trans, self.selection, self.select_rng)
        self.expert_pool.extend(kept)
        c = self.counts
        c["routes"] += 1
        c["routes_reaching_goal"] += int(bool(trans) and trans[-1].action_node == trans[-1].goal_node)
        c["route_transitions"] += len(trans)
        c["kept_transitions"] += len(kept)
        c["kept_" + phase] += len(kept)
        return len(kept)

    def add_expert_path(self, dyn_graph, env_class, path, iteration, goal_node=None, gamma=0.95,
                        env_kwargs=None) -> int:
        """The trainer's per-iteration refresh: thesis conversion, then this arm's selection."""
        scratch = ExpertReplayBuffer(expert_ratio=0.0, rng=np.random.default_rng(0))
        scratch.add_expert_path(dyn_graph, env_class, path, iteration, goal_node=goal_node,
                                gamma=gamma, env_kwargs=env_kwargs)
        return self.add_route(list(scratch.expert_pool), "refresh")

    def sample(self, batch_size: int) -> list[Transition]:
        batch = super().sample(batch_size)
        self.counts["batches_sampled"] += 1
        self.counts["expert_sampled"] += sum(t.is_expert for t in batch)
        return batch


def preseed_library(g, oracles, queries, n_states: int, k_paths: int, gamma: float,
                    env_kwargs: dict) -> list[dict]:
    """The thesis pre-seed library (train_gnn_dqn's own call, same arguments, same order)."""
    return discover_all_paths(g, oracles, queries, n_perturbation_states=n_states,
                              n_shortest_paths=k_paths, base_iteration=0, gamma=gamma,
                              env_kwargs=env_kwargs)

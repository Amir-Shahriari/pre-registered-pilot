"""Thesis reward calibration on one instance: step cost plus goal bonus.

Reward per step = -(distance + 0.1 * time + node_penalty) / cost_scale, plus goal_bonus on
the step that enters the goal (PathfindingEnv). Calibration as in the thesis
(scripts/analysis/blockers.py, step23_calibrate.py) and the matched rerun
(pdr-diameter/pilot/design.py, commit 3efddc2), copied here unchanged:
cost_scale = mean step cost along n_paths random Dijkstra paths on the base graph;
goal_bonus = beta * E[C*], with C* the optimal path cost in cost_scale units.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

import dsp  # noqa: F401
from qwarm.env.dynamic_graph import DynamicGraph


def step_cost(g: DynamicGraph, u: str, v: str) -> float:
    e = g.graph[u][v]
    return e["distance"] + 0.1 * e["time"] + g.nodes[v]["node_penalty"]


def dijkstra_path(g: DynamicGraph, s: str, d: str) -> list[str] | None:
    """Cheapest path over active edges and nodes, with the environment's step cost."""
    dist, prev, pq, seen = {s: 0.0}, {}, [(0.0, s)], set()
    while pq:
        c, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        if u == d:
            break
        for v, e in g.graph[u].items():
            if not (e["active"] and g.nodes[v]["active"]):
                continue
            nc = c + step_cost(g, u, v)
            if nc < dist.get(v, math.inf):
                dist[v], prev[v] = nc, u
                heapq.heappush(pq, (nc, v))
    if d not in dist:
        return None
    path, u = [d], d
    while u != s:
        u = prev[u]
        path.append(u)
    return path[::-1]


def calibrate(g: DynamicGraph, beta: float, n_paths: int = 25, rng_seed: int = 7) -> dict:
    rng = np.random.default_rng(rng_seed)
    nodes = list(g.nodes)
    paths: list[list[str]] = []
    for _ in range(100 * n_paths):
        if len(paths) == n_paths:
            break
        s, d = rng.choice(nodes, 2, replace=False)
        p = dijkstra_path(g, str(s), str(d))
        if p:
            paths.append(p)
    ms = float(np.mean([step_cost(g, u, v) for p in paths for u, v in zip(p, p[1:])]))
    cstar = float(np.mean([sum(step_cost(g, u, v) for u, v in zip(p, p[1:])) / ms for p in paths]))
    return {"cost_scale": ms, "E_Cstar_norm": cstar, "goal_bonus": beta * cstar, "beta": beta,
            "n_paths": n_paths, "rng_seed": rng_seed}

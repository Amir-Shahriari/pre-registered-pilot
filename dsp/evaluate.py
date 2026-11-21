"""Greedy evaluation with the thesis rule (run_sweep_50x50._eval_dual_budget).

From the start node the agent repeatedly takes its greedy action among active, unvisited
neighbours; it stops on reaching the goal, when no such neighbour is left, or at the step
budget. The policy is deterministic, so the rollout at budget 300 is a prefix of the rollout
at budget 1000: one rollout to max(budgets) gives both outcomes.
"""
from __future__ import annotations

import math

import dsp  # noqa: F401
from dsp.reward import dijkstra_path, step_cost
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg


def greedy_rollout(agent, g, data, src: str, dst: str, max_steps: int) -> dict:
    visited = {src}
    cur, cost, steps = src, 0.0, 0
    while steps < max_steps and cur != dst:
        valid = [nb for nb, e in g.graph[cur].items()
                 if e["active"] and g.nodes[nb]["active"] and nb not in visited]
        if not valid:
            break
        a = agent.choose_action(cur, valid, dst, data, epsilon=0.0)
        cost += step_cost(g, cur, a)
        visited.add(a)
        cur = a
        steps += 1
    return {"reached": cur == dst, "steps": steps, "cost": cost if cur == dst else None}


def evaluate_queries(agent, g, queries: list[tuple[str, str]], budgets: list[int]) -> list[dict]:
    """One row per query on the graph's CURRENT state, with the Dijkstra cost on that state."""
    data = dynamic_graph_to_pyg(g, device=agent.device)
    agent.encode(data)
    rows = []
    for src, dst in queries:
        r = greedy_rollout(agent, g, data, src, dst, max(budgets))
        p = dijkstra_path(g, src, dst)
        dij = sum(step_cost(g, u, v) for u, v in zip(p, p[1:])) if p else None
        row = {"start": src, "goal": dst, "steps": r["steps"], "cost": r["cost"],
               "dijkstra_cost": dij, "dijkstra_hops": len(p) - 1 if p else None,
               "solvable": p is not None}
        for b in budgets:
            ok = bool(r["reached"] and r["steps"] <= b)
            row[f"reach_{b}"] = ok
            row[f"cost_ratio_{b}"] = (r["cost"] / dij) if (ok and dij and math.isfinite(dij)) else None
        rows.append(row)
    return rows


def graph_state_digest(g) -> str:
    """Hash of the graph's mutable state (edge weights, activity, node penalties)."""
    import hashlib
    import json
    blob = json.dumps([[u, sorted((v, round(e["distance"], 9), round(e["time"], 9), e["active"])
                                  for v, e in nb.items())] for u, nb in sorted(g.graph.items())]
                      + [[n, i["active"], round(i["node_penalty"], 9)] for n, i in sorted(g.nodes.items())])
    return hashlib.sha256(blob.encode()).hexdigest()

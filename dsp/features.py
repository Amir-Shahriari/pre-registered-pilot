"""Amendment 5: structural features of one instance (topology and perturbation only, no training).

  articulation_share   articulation points / nodes, every edge active
  dead_end_share       nodes of degree 1 / nodes
  betweenness_gini     Gini coefficient of exact, unweighted node betweenness
  goal_reachability    share of N_STATES perturbation states, drawn from the instance graph's own
                       random stream (update_graph at iterations 1..N_STATES, the stream training
                       uses), in which the training query start -> goal has a path over active
                       nodes and edges; the rates are those of the instance's config (amendment 4)
  goal_degree          degree of the training goal
  route_cut_vertices   nodes other than start and goal that every start-goal path passes through
Covariates: n_nodes, mean_degree, D (the instance's target diameter).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

import dsp  # noqa: F401  (sys.path set-up)
from dsp.instances import build_instance_graph

FEATURES = ("articulation_share", "dead_end_share", "betweenness_gini", "goal_reachability",
            "goal_degree", "route_cut_vertices")
COVARIATES = ("n_nodes", "mean_degree", "D")
N_STATES = 200


def base_graph(g) -> nx.Graph:
    """Undirected topology of a DynamicGraph with every node and edge, as built."""
    G = nx.Graph()
    G.add_nodes_from(g.nodes)
    G.add_edges_from((u, v) for u, nb in g.graph.items() for v in nb)
    return G


def gini(x) -> float:
    """Gini coefficient of non-negative values (0: all equal; 0 for an all-zero vector)."""
    x = np.sort(np.asarray(list(x), float))
    n, s = len(x), float(np.sum(x))
    if n == 0 or s == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float(2.0 * np.sum(i * x) / (n * s) - (n + 1) / n)


def route_cut_vertices(G: nx.Graph, s, t) -> int:
    """Nodes other than s and t whose removal disconnects s from t (every s-t path uses them)."""
    if not nx.has_path(G, s, t):
        raise ValueError("start and goal are not connected")
    n = 0
    for v in nx.articulation_points(G):
        if v in (s, t):
            continue
        if not nx.has_path(nx.restricted_view(G, [v], []), s, t):
            n += 1
    return n


def goal_reachability(cfg: dict, inst: dict, n_states: int = N_STATES) -> float:
    from qwarm.training.expert_seeding import _build_nx_graph
    g = build_instance_graph(cfg, inst)
    s, t = inst["start"], inst["goal"]
    ok = 0
    for k in range(n_states):
        g.update_graph(iteration=k + 1)
        H = _build_nx_graph(g)
        ok += bool(H.has_node(s) and H.has_node(t) and nx.has_path(H, s, t))
    return ok / n_states


def features(cfg: dict, inst: dict, n_states: int = N_STATES) -> dict:
    G = base_graph(build_instance_graph(cfg, inst))
    n, m = G.number_of_nodes(), G.number_of_edges()
    deg = dict(G.degree())
    s, t = inst["start"], inst["goal"]
    return {"articulation_share": len(list(nx.articulation_points(G))) / n,
            "dead_end_share": sum(1 for d in deg.values() if d == 1) / n,
            "betweenness_gini": gini(nx.betweenness_centrality(G).values()),
            "goal_reachability": goal_reachability(cfg, inst, n_states),
            "goal_degree": int(deg[t]),
            "route_cut_vertices": route_cut_vertices(G, s, t),
            "n_nodes": n, "n_edges": m, "mean_degree": 2.0 * m / n, "D": int(inst["target_diameter"])}

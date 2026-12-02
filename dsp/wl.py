"""Amendment 9: structural redundancy and curvature of one instance (base graph only: no training,
no outcomes).

The base graph is the instance graph as built (every node and edge active, no perturbation), taken
as an undirected simple graph (dsp.routes.undirected). t is the training query's goal.

  wl_rho_L          1 - (number of colour classes after L rounds of 1-WL colour refinement) / |V|,
                    for L in WL_ROUNDS. The initial colour marks the goal only (1 at t, 0 elsewhere):
                    the topology with the goal marked, and nothing else (no coordinates, no costs).
  bfc_mean, bfc_min, bfc_p10
                    mean, minimum and 10th percentile over edges of the Balanced Forman curvature
                    (Topping et al., ICLR 2022, Definition 1)
  n_nodes, n_edges, diameter, deg_mean, deg_std, deg_min, deg_max
"""
from __future__ import annotations

import networkx as nx
import numpy as np

import dsp  # noqa: F401  (sys.path set-up)

WL_ROUNDS = (2, 4, 8)
WL_FEATURES = tuple(f"wl_rho_{L}" for L in WL_ROUNDS)
BFC_FEATURES = ("bfc_mean", "bfc_min", "bfc_p10")
FEATURES = WL_FEATURES + BFC_FEATURES


# ---------------------------------------------------------------- 1-WL colour refinement
def wl_classes(G: nx.Graph, goal, rounds: int) -> int:
    """Number of colour classes after `rounds` rounds of 1-WL refinement, the goal marked."""
    colour = {v: (1 if v == goal else 0) for v in G}
    for _ in range(rounds):
        sig = {v: (colour[v], tuple(sorted(colour[u] for u in G[v]))) for v in G}
        table = {s: i for i, s in enumerate(sorted(set(sig.values())))}
        colour = {v: table[sig[v]] for v in G}
    return len(set(colour.values()))


def wl_rho(G: nx.Graph, goal, rounds: int) -> float:
    return 1.0 - wl_classes(G, goal, rounds) / G.number_of_nodes()


# ---------------------------------------------------------------- Balanced Forman curvature
def bfc_edge(G: nx.Graph, i, j) -> float:
    """Balanced Forman curvature of edge (i, j) (Topping et al. 2022, Definition 1)."""
    di, dj = G.degree(i), G.degree(j)
    if min(di, dj) == 1:
        return 0.0
    Ni, Nj = set(G[i]), set(G[j])
    tri = len(Ni & Nj)
    # 4-cycles based at i: neighbours k of i (k != j, not adjacent to j) with a w != i that is a
    # common neighbour of k and j and not adjacent to i; the count of such w per k, minus nothing
    # (i itself is excluded from w explicitly).
    def squares(a, b, Na, Nb):
        ks, gam = 0, 0
        for k in Na:
            if k == b or k in Nb:
                continue
            ws = [w for w in (set(G[k]) & Nb) if w != a and w not in Na]
            if ws:
                ks += 1
                gam = max(gam, len(ws))
        return ks, gam
    si, gi = squares(i, j, Ni, Nj)
    sj, gj = squares(j, i, Nj, Ni)
    ric = 2.0 / di + 2.0 / dj - 2.0 + 2.0 * tri / max(di, dj) + tri / min(di, dj)
    gmax = max(gi, gj)
    if gmax > 0:
        ric += (si + sj) / (gmax * max(di, dj))
    return ric


def bfc_summary(G: nx.Graph) -> dict:
    c = np.array([bfc_edge(G, u, v) for u, v in G.edges()], float)
    return {"bfc_mean": float(c.mean()), "bfc_min": float(c.min()), "bfc_p10": float(np.percentile(c, 10))}


# ---------------------------------------------------------------- one instance
def graph_features(G: nx.Graph, goal) -> dict:
    deg = np.array([d for _, d in G.degree()], float)
    return {**{f"wl_rho_{L}": wl_rho(G, goal, L) for L in WL_ROUNDS}, **bfc_summary(G),
            "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
            "diameter": int(nx.diameter(G)), "deg_mean": float(deg.mean()), "deg_std": float(deg.std()),
            "deg_min": int(deg.min()), "deg_max": int(deg.max())}


def features(cfg: dict, inst: dict) -> dict:
    from dsp.instances import build_instance_graph
    from dsp.routes import undirected
    G = undirected(build_instance_graph(cfg, inst))
    return {**graph_features(G, inst["goal"]), "D": int(inst["target_diameter"])}

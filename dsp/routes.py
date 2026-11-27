"""Amendment 6: route-level features of one instance (base graph only: no training, no outcomes).

The base graph is the instance graph as built: every node and edge active, base weights, no
perturbation (nothing is deactivated at build). s, t are the training query's start and goal (a
diametral pair, hop distance D). Step costs are the environment's (dsp.reward.step_cost:
distance + 0.1 * time + the entered node's penalty), so they are directed.

  log10_shortest_paths    log10 of the number of hop-shortest s-t paths (exact count)
  near_optimal_corridor   nodes v with c(s, v) + c(v, t) <= (1 + SLACK) * c(s, t), divided by
                          D + 1 (the node count of one shortest route); c is the cheapest step
                          cost. The width of the band of routes within 10% of the optimal cost
  edge_disjoint_paths     maximum number of edge-disjoint s-t paths (local edge connectivity)
  heldout_route_sharing   share of held-out start candidates whose cheapest route to t uses at
                          least one non-final transition of the training route (the cheapest s-t
                          route): a transition A4 replays and A3 does not. Candidates follow the
                          evaluation's band rule on the base graph: hop distance to t in
                          [ceil(0.5 * ecc(t)), ecc(t)], excluding s and t
"""
from __future__ import annotations

import heapq
import math

import networkx as nx
import numpy as np

import dsp  # noqa: F401  (sys.path set-up)
from dsp.instances import build_instance_graph
from dsp.reward import step_cost

ROUTE_FEATURES = ("log10_shortest_paths", "near_optimal_corridor", "edge_disjoint_paths",
                  "heldout_route_sharing")
SLACK = 0.10
BAND = (0.5, 1.0)
EPS = 1e-9


def undirected(g) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(g.nodes)
    G.add_edges_from((u, v) for u, nb in g.graph.items() for v in nb)
    return G


def costs(g) -> dict[str, dict[str, float]]:
    """Directed step cost of every edge, both directions, at the built state."""
    return {u: {v: step_cost(g, u, v) for v in nb} for u, nb in g.graph.items()}


def dijkstra(adj: dict[str, dict[str, float]], src: str) -> tuple[dict[str, float], dict[str, str]]:
    """Cheapest cost from src over adj, and the predecessor of each node on its cheapest path.
    Ties go to the lexicographically smallest predecessor, so the tree is deterministic."""
    dist, pred, pq, done = {src: 0.0}, {}, [(0.0, src)], set()
    while pq:
        c, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        for v, w in adj[u].items():
            nc = c + w
            if v not in dist or nc < dist[v] - EPS or (abs(nc - dist[v]) <= EPS and v not in done and u < pred.get(v, u)):
                dist[v], pred[v] = nc, u
                heapq.heappush(pq, (nc, v))
    return dist, pred


def reverse(adj: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    r = {u: {} for u in adj}
    for u, nb in adj.items():
        for v, w in nb.items():
            r[v][u] = w
    return r


def count_shortest_paths(G: nx.Graph, s, t) -> tuple[int, int]:
    """Number of hop-shortest s-t paths (exact, arbitrary precision) and their length."""
    dist, count, frontier = {s: 0}, {s: 1}, [s]
    while frontier and t not in dist:
        nxt = []
        for u in frontier:
            for v in G[u]:
                if v not in dist:
                    dist[v], count[v] = dist[u] + 1, 0
                    nxt.append(v)
                if dist[v] == dist[u] + 1:
                    count[v] += count[u]
        frontier = nxt
    if t not in dist:
        raise ValueError("start and goal are not connected")
    return count[t], dist[t]


def path_to(pred_rev: dict[str, str], v: str, t: str) -> list[str]:
    """Cheapest v -> t route from the predecessor map of a Dijkstra run from t on the reversed
    graph (pred_rev[x] is the next node after x towards t)."""
    p = [v]
    while p[-1] != t:
        p.append(pred_rev[p[-1]])
    return p


def band_candidates(G: nx.Graph, s, t, band=BAND) -> list:
    d = nx.single_source_shortest_path_length(G, t)
    ecc = max(d.values())
    lo, hi = math.ceil(band[0] * ecc), band[1] * ecc
    return sorted(v for v, h in d.items() if lo <= h <= hi and v not in (s, t))


def route_features(G: nx.Graph, adj: dict, s, t, D: int) -> dict:
    n_sp, hops = count_shortest_paths(G, s, t)
    ds, _ = dijkstra(adj, s)
    dt, nxt = dijkstra(reverse(adj), t)
    opt = ds[t]
    corridor = sum(1 for v in G if v in ds and v in dt and ds[v] + dt[v] <= (1 + SLACK) * opt + EPS)
    train = path_to(nxt, s, t)
    nonfinal = set(zip(train[:-2], train[1:-1]))
    cand = band_candidates(G, s, t)
    shares = [any(e in nonfinal for e in zip(p[:-1], p[1:])) for p in (path_to(nxt, v, t) for v in cand)]
    return {"log10_shortest_paths": math.log10(n_sp),
            "near_optimal_corridor": corridor / (D + 1),
            "edge_disjoint_paths": int(nx.edge_connectivity(G, s, t)),
            "heldout_route_sharing": float(np.mean(shares)) if shares else float("nan"),
            "n_shortest_paths_hops": hops, "training_route_hops": len(train) - 1,
            "n_heldout_candidates": len(cand), "corridor_nodes": corridor}


def features(cfg: dict, inst: dict) -> dict:
    g = build_instance_graph(cfg, inst)
    G = undirected(g)
    D = int(inst["target_diameter"])
    n, m = G.number_of_nodes(), G.number_of_edges()
    return {**route_features(G, costs(g), inst["start"], inst["goal"], D),
            "n_nodes": n, "n_edges": m, "mean_degree": 2.0 * m / n, "D": D}

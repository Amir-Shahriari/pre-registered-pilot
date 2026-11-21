"""F1 graph family: a 25x25 lattice plus random shortcut edges, at fixed node count (625).

This is the thesis DynamicGraph with its `n_chords` knob (Newman-Watts style: lattice edges
are kept and shortcuts are added), the same mechanism as the matched diameter rerun. For one
grid seed the lattice and its edge weights are identical at every chord count, and the
chord sets are nested (the graph with c chords is a subgraph of the graph with c + 1), so the
hop diameter is non-increasing in c. Each instance's chord count is chosen by search on the
exact hop diameter of the built graph.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

import dsp  # noqa: F401  (sys.path set-up)
from qwarm.env.dynamic_graph import DynamicGraph

GRID_DEFAULTS = {"width": 25, "height": 25, "max_distance": 30.0, "max_time": 15.0,
                 "deactivate_prob": 0.15, "node_deactivate_prob": 0.05}


def build_f1(grid: dict, grid_seed: int, n_chords: int) -> DynamicGraph:
    return DynamicGraph(grid_width=int(grid["width"]), grid_height=int(grid["height"]),
                        extra_edges=0, max_distance=float(grid["max_distance"]),
                        max_time=float(grid["max_time"]),
                        deactivate_prob=float(grid["deactivate_prob"]),
                        node_deactivate_prob=float(grid["node_deactivate_prob"]),
                        seed=int(grid_seed), n_chords=int(n_chords))


def _csr(g: DynamicGraph, active_only: bool) -> tuple[csr_matrix, list[str]]:
    ids = list(g.nodes)
    idx = {n: i for i, n in enumerate(ids)}
    rows, cols = [], []
    for u, nbrs in g.graph.items():
        if active_only and not g.nodes[u]["active"]:
            continue
        for v, e in nbrs.items():
            if active_only and not (e["active"] and g.nodes[v]["active"]):
                continue
            rows.append(idx[u])
            cols.append(idx[v])
    n = len(ids)
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), ids


def hop_matrix(g: DynamicGraph, active_only: bool = False) -> tuple[np.ndarray, list[str]]:
    """All-pairs hop distances (inf where unreachable). active_only=False uses every edge."""
    m, ids = _csr(g, active_only)
    return shortest_path(m, method="D", directed=True, unweighted=True), ids


def hop_diameter(g: DynamicGraph) -> int:
    """Exact hop diameter of the graph as built (all edges; nothing is deactivated at build)."""
    d, _ = hop_matrix(g)
    if not np.isfinite(d).all():
        raise ValueError("graph is disconnected")
    return int(d.max())


def graph_summary(g: DynamicGraph) -> dict:
    n_edges = sum(len(v) for v in g.graph.values()) // 2
    return {"n_nodes": len(g.nodes), "n_edges": n_edges,
            "mean_degree": 2.0 * n_edges / len(g.nodes)}


def chords_for_diameter(grid: dict, grid_seed: int, target: int, max_chords: int = 8000) -> dict:
    """Chord count whose built graph has hop diameter closest to `target` (ties: fewer chords).

    Binary search for the smallest c with diameter(c) <= target, then compare it with c - 1.
    Valid because diameter is non-increasing in c for a fixed grid seed (nested chord sets).
    """
    cache: dict[int, int] = {}

    def diam(c: int) -> int:
        if c not in cache:
            cache[c] = hop_diameter(build_f1(grid, grid_seed, c))
        return cache[c]

    if diam(0) <= target:
        c = 0
    else:
        if diam(max_chords) > target:
            raise ValueError(f"target diameter {target} not reached with {max_chords} chords")
        lo, hi = 0, max_chords          # diam(lo) > target >= diam(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if diam(mid) <= target:
                hi = mid
            else:
                lo = mid
        c = hi if abs(diam(hi) - target) <= abs(diam(lo) - target) else lo
        if abs(diam(lo) - target) == abs(diam(hi) - target):
            c = lo                      # tie -> fewer chords
    return {"n_chords": c, "diameter": diam(c), "target": target, "exact": diam(c) == target,
            "probes": len(cache)}


def diametral_pair(g: DynamicGraph, rng: np.random.Generator) -> tuple[str, str, int]:
    """A (start, goal) pair at hop distance equal to the diameter, drawn uniformly."""
    d, ids = hop_matrix(g)
    dmax = d.max()
    us, vs = np.nonzero(d == dmax)
    k = int(rng.integers(len(us)))
    return ids[us[k]], ids[vs[k]], int(dmax)


def heldout_starts(g_base: DynamicGraph, g_eval: DynamicGraph, goal: str, exclude: set[str],
                   k: int, band: tuple[float, float], rng: np.random.Generator) -> list[str]:
    """k start nodes for the held-out queries to `goal`.

    Candidates: nodes whose hop distance to the goal on the base graph lies in
    [ceil(band[0] * D_goal), band[1] * D_goal], where D_goal is the goal's eccentricity, that
    are active on the evaluation graph and can reach the goal on it. Drawn without
    replacement, in a seed-fixed order, so every arm sees the same starts.
    """
    d_base, ids = hop_matrix(g_base)
    j = ids.index(goal)
    to_goal = d_base[:, j]
    ecc = to_goal.max()
    lo, hi = math.ceil(band[0] * ecc), band[1] * ecc
    d_eval, _ = hop_matrix(g_eval, active_only=True)
    cand = [ids[i] for i in range(len(ids))
            if lo <= to_goal[i] <= hi and ids[i] not in exclude and ids[i] != goal
            and g_eval.nodes[ids[i]]["active"] and np.isfinite(d_eval[i, j])]
    if len(cand) < k:
        raise ValueError(f"only {len(cand)} held-out start candidates, need {k}")
    pick = rng.choice(len(cand), size=k, replace=False)
    return [cand[i] for i in sorted(pick)]

"""Stage B graph families F2 and F3 (amendment 2): hop-ball subgraphs at fixed local structure.

F1 (dsp/graphs.py) varies the hop diameter at a fixed 625 nodes by adding shortcuts. F2 and F3
keep the local structure of a large base graph fixed and vary the extent instead:

  F2  random geometric graph: a Poisson point process of unit density in a square of side
      `rgg.side`, nodes joined within radius r = sqrt(k / pi), so the expected mean degree is k.
  F3  an OpenStreetMap drive network of one Australian place (data/f3/places/<id>.json, from
      scripts/f3_fetch.py), undirected and simple, largest connected component.

An instance is the subgraph induced by the nodes within R hops of a centre node. R is searched
upward from ceil(D / 2); the instance takes the first R whose induced subgraph has hop
diameter exactly D, and the search stops at the first overshoot. The subgraph is connected by
construction. Its node count grows with D.

Centres:
- F2: the node nearest the square's centre. Attempt a uses its own point set, drawn from the
  seed sequence [master_seed, seed_index, a].
- F3: the a-th nearest node to the place's gazetteer point.
Every diameter of a seed index tries the same attempts in order, so its instances share the
base graph whenever the same attempt hits: always for F3, which uses one place per seed index.

The instance graph is the thesis DynamicGraph on that topology (GeoDynamicGraph):
- the same edge-weight draws (distance U(1, 30), time U(1, 15), in a canonical edge order), the
  same per-iteration perturbations and the same node penalties, all from the instance's weight
  seed;
- coordinates rescaled so the longest edge has length 1, so the thesis A* heuristic (Euclidean
  distance) is admissible: every edge costs at least its length.
The instance record stores the subgraph explicitly (coordinates and edges), so the instance
file alone defines every graph.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree

import dsp  # noqa: F401  (sys.path set-up)
from dsp import ROOT
from qwarm.env.dynamic_graph import DynamicGraph

MAX_BALL_NODES = 6000            # a ball this large is abandoned (far beyond any target here)


class GeoDynamicGraph(DynamicGraph):
    """The thesis DynamicGraph on a given topology: same node and edge records, same weight
    draws per edge, inherited perturbation (update_graph), state save/restore and penalties."""

    def __init__(self, coords, edges, max_distance: float, max_time: float,
                 deactivate_prob: float, node_deactivate_prob: float, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.deactivate_prob = deactivate_prob
        self.node_deactivate_prob = node_deactivate_prob
        self.grid_width = None
        self.grid_height = None
        self.max_distance = max_distance
        self.max_time = max_time
        self.nodes: dict[str, dict] = {}
        for i, (x, y) in enumerate(coords):
            self.nodes[f"Node_{i + 1}"] = {"coords": (float(x), float(y)), "active": True,
                                           "node_penalty": 0.0}
        self.graph: dict[str, dict] = {n: {} for n in self.nodes}
        self.num_nodes = len(self.nodes)
        names = list(self.nodes)
        for i, j in edges:
            self._add_edge(names[int(i)], names[int(j)])


# ---------------------------------------------------------------- hop balls
def adjacency(n: int, edges) -> csr_matrix:
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def hops_from(adj: csr_matrix, centre: int) -> np.ndarray:
    return shortest_path(adj, method="D", unweighted=True, directed=False, indices=centre)


def induced(adj: csr_matrix, nodes: np.ndarray) -> csr_matrix:
    return adj[nodes][:, nodes]


def hop_diameter_csr(adj: csr_matrix) -> float:
    d = shortest_path(adj, method="D", unweighted=True, directed=False)
    return float(d.max())


def hop_ball(adj: csr_matrix, centre: int, target: int) -> dict | None:
    """First R >= ceil(target / 2) whose ball has hop diameter exactly `target`, or None (an
    overshoot, a ball that stops growing, or one larger than MAX_BALL_NODES)."""
    hop = hops_from(adj, centre)
    probes = []
    prev_size = -1
    for R in range(math.ceil(target / 2), target + 1):
        nodes = np.flatnonzero(hop <= R)
        if len(nodes) > MAX_BALL_NODES or len(nodes) == prev_size:
            return None
        prev_size = len(nodes)
        d = hop_diameter_csr(induced(adj, nodes))
        probes.append([R, int(len(nodes)), int(d)])
        if d == target:
            return {"R": R, "nodes": nodes, "diameter": int(d), "probes": probes}
        if d > target:
            return None
    return None


def subgraph_record(xy: np.ndarray, adj: csr_matrix, nodes: np.ndarray) -> dict:
    """Coordinates rescaled so the longest edge has length 1, and the induced edge list, in a
    canonical order (nodes by base index, edges (i < j) lexicographic)."""
    sub = induced(adj, nodes).tocoo()
    e = sorted({(int(min(i, j)), int(max(i, j))) for i, j in zip(sub.row, sub.col) if i != j})
    p = xy[nodes].astype(float)
    p = p - p.min(axis=0)
    lens = [math.dist(p[i], p[j]) for i, j in e]
    p = p / max(lens)
    return {"coords": [[float(a), float(b)] for a, b in p], "edges": [list(x) for x in e]}


# ---------------------------------------------------------------- F2
def rgg_base(seed_seq: list[int], mean_degree: float, side: float) -> tuple[np.ndarray, csr_matrix, int]:
    rng = np.random.default_rng(seed_seq)
    n = int(rng.poisson(side * side))
    pts = rng.uniform(0.0, side, size=(n, 2))
    r = math.sqrt(mean_degree / math.pi)
    pairs = cKDTree(pts).query_pairs(r, output_type="ndarray")
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))] if len(pairs) else pairs
    centre = int(np.argmin(((pts - side / 2.0) ** 2).sum(axis=1)))
    return pts, adjacency(n, pairs), centre


# ---------------------------------------------------------------- F3
def load_place(geonameid: str) -> dict:
    """data/f3/places/ first (every registered place); else data/f3/places_paper1/ (paper 1's
    extension of the walk, scripts/f3_extend_places.py), so registered places read as before."""
    p = ROOT / "data" / "f3" / "places" / f"{geonameid}.json"
    if not p.exists():
        p = ROOT / "data" / "f3" / "places_paper1" / f"{geonameid}.json"
    return json.load(open(p, encoding="utf-8"))


def place_centres(place: dict, k: int) -> list[int]:
    """The k nodes nearest the place's gazetteer point (ties by index)."""
    xy = np.asarray(place["xy"], dtype=float)
    d = ((xy - np.asarray(place["centre_xy"], dtype=float)) ** 2).sum(axis=1)
    return [int(i) for i in np.lexsort((np.arange(len(d)), d))[:k]]


def f3_order(cfg: dict) -> list[str]:
    """Candidate places, in walk order: the manifest's walk for the configured direction,
    keeping places that passed the separation rule and have a network file."""
    man = json.load(open(ROOT / "data" / "f3" / "manifest.json", encoding="utf-8"))
    walk = man["walks"][cfg["places"]["direction"]]
    return [e["geonameid"] for e in walk if "file_sha256" in e]


def f3_balls(geonameid: str, D: int, max_attempts: int):
    """Exact-diameter balls of one place at D, one per centre attempt that hits, in order:
    yields (attempt, centre, R, graph record, base node indices)."""
    place = load_place(geonameid)
    xy = np.asarray(place["xy"], dtype=float)
    adj = adjacency(len(xy), place["edges"])
    for a, c in enumerate(place_centres(place, max_attempts)):
        res = hop_ball(adj, c, D)
        if res:
            yield a, c, res["R"], subgraph_record(xy, adj, res["nodes"]), [int(i) for i in res["nodes"]]


def eval_feasibility(g, start: str, goal: str, k: int, band: tuple[float, float],
                     n_states: int, seed: int) -> dict:
    """Whether held-out evaluation can be drawn on this instance (amendment 2).

    The band candidates are nodes whose base-graph hop distance to the goal lies in
    [ceil(band[0] * ecc), band[1] * ecc], excluding the start and the goal: the rule of
    dsp.graphs.heldout_starts. On `n_states` perturbation states, drawn by the thesis
    update_graph on a copy of the graph with its random stream re-seeded from `seed`, it counts
    the candidates that are active and can reach the goal over active edges. The experiment
    draws an evaluation state up to 21 times per evaluation and needs k of these.
    """
    import copy
    ids = list(g.nodes)
    n = len(ids)
    idx = {v: i for i, v in enumerate(ids)}
    j = idx[goal]
    rows = [idx[u] for u, nb in g.graph.items() for v in nb]
    cols = [idx[v] for u, nb in g.graph.items() for v in nb]
    base = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    to_goal = shortest_path(base.T.tocsr(), method="D", unweighted=True, indices=j)
    ecc = to_goal.max()
    band_mask = (to_goal >= math.ceil(band[0] * ecc)) & (to_goal <= band[1] * ecc)
    band_mask[[idx[start], j]] = False
    gc = copy.deepcopy(g)
    gc._rng = np.random.default_rng(seed)
    counts = []
    for it in range(n_states):
        gc.update_graph(iteration=1000 + it)
        act = np.array([gc.nodes[v]["active"] for v in ids])
        r, c = [], []
        for u, nb in gc.graph.items():
            if not gc.nodes[u]["active"]:
                continue
            for v, e in nb.items():
                if e["active"] and gc.nodes[v]["active"]:
                    r.append(idx[u])
                    c.append(idx[v])
        m = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        reach = np.isfinite(shortest_path(m.T.tocsr(), method="D", unweighted=True, indices=j)) & act
        counts.append(int((band_mask & reach).sum()) if act[j] else 0)
    return {"band_candidates_base": int(band_mask.sum()), "state_counts": counts,
            "share_states_ok": float(np.mean([x >= k for x in counts]))}

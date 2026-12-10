"""Paper 1 public benchmark: hop-ball instances of the 9th DIMACS Challenge road networks
(New York City "NY" and San Francisco Bay Area "BAY"; data/dimacs/, scripts/dimacs_fetch.py).

Base graph (load_region)
- `.gr` arc lines `a U V W` (1-based ids), one file with distance weights (USA-road-d) and one
  with travel-time weights (USA-road-t); `.co` lines `v id x y`, longitude and latitude times
  10^6. The challenge says graphs "can be interpreted as directed or undirected, depending on
  the problem being studied". Here, as for F3 (OSM made undirected), the graph is undirected
  and simple: an edge {u, v} for every pair with an arc in either direction, self-loops
  dropped, and for parallel or antiparallel arcs the minimum weight, separately for distance
  and travel time. The two files must have the same undirected pair set. The largest
  connected component is kept (as F3). The number of pairs with an arc in one direction only
  is recorded (`one_way_pairs`).
- Coordinates are projected to metres by a local equirectangular projection about the
  region's mean latitude (only used for angles and for the per-ball normalisation).

Hop balls (mirrors dsp/families.py, stage B F3)
- `hop_ball` of dsp.families is used unchanged: the first R >= ceil(D / 2) whose induced ball
  has hop diameter exactly D, stopping at the first overshoot.
- Centres: a deterministic walk over a seeded permutation of the base nodes (seed
  [order_seed, region code]). The experiment walks it forward and dev walks it backward, as F3
  walks its place permutation. A centre is skipped at once if it lies in an accepted ball;
  a ball sharing any node with an accepted ball of the same walk is rejected. Balls are
  therefore pairwise node-disjoint within a (region, D) cell.

Instance (decision D6)
- Edge weights are the real DIMACS weights, scaled by one constant per region and weight so
  that the mean over the region's undirected edges equals the F3 mean of the thesis draws
  (distance U(1, max_distance): (1 + 30) / 2 = 15.5; time U(1, max_time): 8.0). The step
  cost distance + 0.1 time + node penalty then has the same mix as on F3.
- Node penalty: a constant (`dimacs.node_penalty`, default 0.0). F3 starts every node at 0.0
  (GeoDynamicGraph) and the thesis update_graph redraws it U(0, 5) every iteration;
  calibration runs on the unperturbed graph, so it sees 0.0 on F3 too. Here update_graph
  keeps the thesis edge and node perturbation (deactivation, drift, peak) but resets every
  penalty to the constant.
- Coordinates: the ball's projected coordinates min-max normalised per axis to [0, 1], which
  is what the thesis node features of F3 are (qwarm.env.pyg_adapter normalises per axis), so
  the adapter's normalisation is the identity here.
- Query, acceptance and calibration as F3: a diametral pair (rng [master_seed, region code,
  centre, D, 1]), dsp.families.eval_feasibility with the config's eval band and states
  (seed _weight_seed(master_seed, region code, centre, D, 4)), and dsp.reward.calibrate.

Grid-likeness covariates (grid_covariates)
- deg4_share: share of ball nodes with degree 4 in the ball.
- right_angle_share: at every intersection (ball degree >= 3), over all pairs of incident
  edges, the share whose angle is within `tol` degrees (default 10) of 90 or 180. Chance level
  for uniform angles is 30 / 180 = 1/6; a lattice scores 1. It is invariant to degree-2
  shape points, which DIMACS keeps and which make hop-based measures (degree shares, 4-cycles)
  depend on digitisation density.
"""
from __future__ import annotations

import gzip
import math
import pathlib
import time

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

import dsp  # noqa: F401
from dsp import ROOT
from dsp.families import GeoDynamicGraph, adjacency, hop_ball, induced

DATA = ROOT / "data" / "dimacs"
REGION_CODE = {"NY": 1, "BAY": 2}
F3_MEAN_DISTANCE = (1.0 + 30.0) / 2.0
F3_MEAN_TIME = (1.0 + 15.0) / 2.0
M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0


# ---------------------------------------------------------------- parsing
def _open(path: pathlib.Path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def read_gr(path) -> tuple[int, np.ndarray]:
    """(n, arcs[m, 3] int64: tail, head, weight, 1-based ids) of a DIMACS .gr file."""
    n = m = None
    rows = []
    with _open(pathlib.Path(path)) as f:
        for line in f:
            t = line[:1]
            if t == b"a":
                rows.append(line[2:])
            elif t == b"p":
                p = line.split()
                if p[1] != b"sp":
                    raise ValueError(f"{path}: not a shortest-path graph: {line!r}")
                n, m = int(p[2]), int(p[3])
    if n is None:
        raise ValueError(f"{path}: no problem line")
    arcs = np.array(b" ".join(rows).split(), dtype=np.int64).reshape(-1, 3)
    if len(arcs) != m:
        raise ValueError(f"{path}: {len(arcs)} arcs, problem line says {m}")
    if len(arcs) and (arcs[:, :2].min() < 1 or arcs[:, :2].max() > n):
        raise ValueError(f"{path}: node id out of range 1..{n}")
    return n, arcs


def read_co(path) -> np.ndarray:
    """xy[n, 2] float (x, y as in the file; DIMACS: longitude, latitude times 10^6), row i is
    node id i + 1."""
    n = None
    rows = []
    with _open(pathlib.Path(path)) as f:
        for line in f:
            t = line[:1]
            if t == b"v":
                rows.append(line[2:])
            elif t == b"p":
                p = line.split()
                if p[1:4] != [b"aux", b"sp", b"co"]:
                    raise ValueError(f"{path}: not a coordinate file: {line!r}")
                n = int(p[4])
    if n is None:
        raise ValueError(f"{path}: no problem line")
    v = np.array(b" ".join(rows).split(), dtype=np.int64).reshape(-1, 3)
    if len(v) != n:
        raise ValueError(f"{path}: {len(v)} coordinate lines, problem line says {n}")
    xy = np.full((n, 2), np.nan)
    xy[v[:, 0] - 1] = v[:, 1:]
    if np.isnan(xy).any():
        raise ValueError(f"{path}: missing node coordinates")
    return xy


def undirected_simple(n: int, arcs: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(pairs[k, 2] 0-based i < j sorted lexicographically, min weight per pair, number of
    pairs with an arc in one direction only). Self-loops dropped."""
    a = arcs[arcs[:, 0] != arcs[:, 1]]
    u, v = a[:, 0] - 1, a[:, 1] - 1
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    key = lo * n + hi
    order = np.lexsort((a[:, 2], key))
    key_s, w_s = key[order], a[order, 2]
    first = np.ones(len(key_s), bool)
    first[1:] = key_s[1:] != key_s[:-1]
    keys, w = key_s[first], w_s[first]             # min weight per pair (sorted by weight within key)
    fwd = set((u * n + v).tolist())
    one_way = sum(1 for x in (u * n + v).tolist() if (x % n) * n + x // n not in fwd)
    pairs = np.stack([keys // n, keys % n], axis=1)
    return pairs, w.astype(float), int(one_way)


def project_m(lonlat_e6: np.ndarray, lat0: float | None = None) -> np.ndarray:
    lon, lat = lonlat_e6[:, 0] / 1e6, lonlat_e6[:, 1] / 1e6
    lat0 = float(np.mean(lat)) if lat0 is None else lat0
    return np.stack([lon * M_PER_DEG_LON * math.cos(math.radians(lat0)), lat * M_PER_DEG_LAT], axis=1)


def build_region(d_gr, t_gr, co, name: str = "") -> dict:
    """Base graph of one region from the three files: largest connected component, undirected
    simple, with distance and time per edge and projected coordinates. Node index k of the
    result is DIMACS node id `ids[k]`."""
    n, ad = read_gr(d_gr)
    n_t, at = read_gr(t_gr)
    xy = read_co(co)
    if n_t != n or len(xy) != n:
        raise ValueError(f"{name}: node counts differ (d {n}, t {n_t}, co {len(xy)})")
    pd_, wd, one_way = undirected_simple(n, ad)
    pt_, wt, _ = undirected_simple(n, at)
    if not np.array_equal(pd_, pt_):
        raise ValueError(f"{name}: distance and travel-time graphs have different edge sets")
    adj = adjacency(n, pd_)
    _, lab = connected_components(adj, directed=False)
    big = np.argmax(np.bincount(lab))
    keep = np.flatnonzero(lab == big)
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(len(keep))
    ek = (remap[pd_[:, 0]] >= 0) & (remap[pd_[:, 1]] >= 0)
    edges = remap[pd_[ek]]
    return {"name": name, "n_file_nodes": n, "n_file_arcs": int(len(ad)), "one_way_pairs": one_way,
            "ids": keep + 1, "lonlat_e6": xy[keep], "xy_m": project_m(xy[keep]),
            "edges": edges, "distance": wd[ek], "time": wt[ek],
            "adj": adjacency(len(keep), edges)}


def load_region(region: str, cache: bool = True) -> dict:
    """NY or BAY from data/dimacs/raw (cached as data/dimacs/work/<region>.npz)."""
    raw, work = DATA / "raw", DATA / "work"
    npz = work / f"{region}.npz"
    if cache and npz.exists():
        z = np.load(npz)
        r = {k: z[k] for k in z.files}
        r["name"] = region
        for k in ("n_file_nodes", "n_file_arcs", "one_way_pairs"):
            r[k] = int(r[k])
        r["adj"] = adjacency(len(r["ids"]), r["edges"])
        return r
    r = build_region(raw / f"USA-road-d.{region}.gr.gz", raw / f"USA-road-t.{region}.gr.gz",
                     raw / f"USA-road-d.{region}.co.gz", region)
    if cache:
        work.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **{k: v for k, v in r.items() if k not in ("adj", "name")})
    return r


def weight_scales(region: dict) -> dict:
    """One constant per weight and region: mean edge distance -> 15.5, mean time -> 8.0."""
    return {"distance": F3_MEAN_DISTANCE / float(np.mean(region["distance"])),
            "time": F3_MEAN_TIME / float(np.mean(region["time"]))}


# ---------------------------------------------------------------- centres and balls
def centre_order(n: int, order_seed: int, region: str, direction: str) -> np.ndarray:
    perm = np.random.default_rng([int(order_seed), REGION_CODE.get(region, 0)]).permutation(n)
    if direction == "forward":
        return perm
    if direction == "backward":
        return perm[::-1]
    raise ValueError(f"direction {direction!r}")


def disjoint_balls(adj: csr_matrix, order, D: int, max_accept: int, max_tried: int | None = None):
    """Walk the centres in `order`; yield (k, centre, ball) for each exact-diameter ball sharing
    no node with an earlier yielded ball, until `max_accept` balls or the walk ends. A ball is
    counted as used only if the caller sends True back (generator.send) or the caller does not
    send; sending False (e.g. a later acceptance check failed) frees its nodes."""
    used = np.zeros(adj.shape[0], bool)
    n_acc = 0
    for k, c in enumerate(order):
        if max_tried is not None and k >= max_tried:
            return
        if used[c]:
            continue
        res = hop_ball(adj, int(c), D)
        if not res or used[res["nodes"]].any():
            continue
        verdict = yield k, int(c), res
        if verdict is False:
            continue
        used[res["nodes"]] = True
        n_acc += 1
        if n_acc >= max_accept:
            return


def minmax(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    return (p - lo) / np.maximum(hi - lo, 1e-12)


def ball_record(region: dict, nodes: np.ndarray, scales: dict) -> dict:
    """The instance graph of one ball: per-axis min-max coordinates, the induced edges in a
    canonical order (nodes by base index, edges (i < j) lexicographic, as F3) and their scaled
    DIMACS distance and travel time."""
    nodes = np.sort(np.asarray(nodes))
    pos = -np.ones(region["adj"].shape[0], np.int64)
    pos[nodes] = np.arange(len(nodes))
    e = region["edges"]
    m = (pos[e[:, 0]] >= 0) & (pos[e[:, 1]] >= 0)
    loc = pos[e[m]]
    loc = np.stack([loc.min(axis=1), loc.max(axis=1)], axis=1)
    o = np.lexsort((loc[:, 1], loc[:, 0]))
    loc = loc[o]
    dist = region["distance"][m][o] * scales["distance"]
    tim = region["time"][m][o] * scales["time"]
    return {"coords": [[float(a), float(b)] for a, b in minmax(region["xy_m"][nodes])],
            "edges": loc.tolist(), "distance": [float(x) for x in dist], "time": [float(x) for x in tim]}


# ---------------------------------------------------------------- dynamic graph
class DimacsDynamicGraph(GeoDynamicGraph):
    """GeoDynamicGraph with the given (DIMACS) edge weights and a constant node penalty. The
    random stream (weight_seed) drives only the thesis perturbation of update_graph."""

    def __init__(self, coords, edges, distance, time_, node_penalty: float,
                 deactivate_prob: float, node_deactivate_prob: float, seed: int,
                 max_distance: float = 30.0, max_time: float = 15.0) -> None:
        self._rng = np.random.default_rng(seed)
        self.deactivate_prob = deactivate_prob
        self.node_deactivate_prob = node_deactivate_prob
        self.grid_width = None
        self.grid_height = None
        self.max_distance = max_distance
        self.max_time = max_time
        self.node_penalty_const = float(node_penalty)
        self.nodes = {f"Node_{i + 1}": {"coords": (float(x), float(y)), "active": True,
                                        "node_penalty": self.node_penalty_const}
                      for i, (x, y) in enumerate(coords)}
        self.graph = {n: {} for n in self.nodes}
        self.num_nodes = len(self.nodes)
        names = list(self.nodes)
        for (i, j), d, t in zip(edges, distance, time_):
            a, b = names[int(i)], names[int(j)]
            self.graph[a][b] = {"distance": float(d), "time": float(t), "active": True}
            self.graph[b][a] = {"distance": float(d), "time": float(t), "active": True}

    def update_graph(self, factor: float = 0.2, iteration: int = 1, peak_range=(2, 3)) -> None:
        super().update_graph(factor=factor, iteration=iteration, peak_range=peak_range)
        for info in self.nodes.values():
            info["node_penalty"] = self.node_penalty_const


def build_dimacs_graph(cfg: dict, inst: dict) -> DimacsDynamicGraph:
    W, G = cfg["weights"], inst["graph"]
    return DimacsDynamicGraph(G["coords"], G["edges"], G["distance"], G["time"],
                              node_penalty=float(inst["node_penalty"]),
                              deactivate_prob=float(W["deactivate_prob"]),
                              node_deactivate_prob=float(W["node_deactivate_prob"]),
                              seed=int(inst["weight_seed"]),
                              max_distance=float(W["max_distance"]), max_time=float(W["max_time"]))


# ---------------------------------------------------------------- covariates
def grid_covariates(xy: np.ndarray, edges, n: int | None = None, tol: float = 10.0) -> dict:
    """Grid-likeness of one graph (coordinates in any isotropic unit; edges 0-based)."""
    xy = np.asarray(xy, float)
    n = len(xy) if n is None else n
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    nb: list[list[int]] = [[] for _ in range(n)]
    for i, j in e:
        nb[i].append(int(j))
        nb[j].append(int(i))
    deg = np.array([len(x) for x in nb])
    hits = pairs = 0
    for v in np.flatnonzero(deg >= 3):
        vec = xy[nb[v]] - xy[v]
        ang = np.arctan2(vec[:, 1], vec[:, 0])
        iu, ju = np.triu_indices(len(ang), 1)
        d = np.degrees(np.abs(ang[iu] - ang[ju])) % 360.0
        d = np.minimum(d, 360.0 - d)                              # angle between the two edges, [0, 180]
        hits += int(((np.abs(d - 90.0) <= tol) | (d >= 180.0 - tol)).sum())
        pairs += len(d)
    n_int = int((deg >= 3).sum())
    return {"deg4_share": float((deg == 4).mean()) if n else float("nan"),
            "deg4_share_intersections": float((deg == 4).sum() / n_int) if n_int else float("nan"),
            "deg2_share": float((deg == 2).mean()) if n else float("nan"),
            "right_angle_share": hits / pairs if pairs else float("nan"),
            "right_angle_pairs": pairs, "n_intersections": n_int, "angle_tol_deg": tol}


# ---------------------------------------------------------------- instances
def weight_seed(*seq: int) -> int:
    return int(np.random.default_rng(list(seq)).integers(0, 2**31))


def make_instance(cfg: dict, region: dict, scales: dict, k: int, centre: int, res: dict, D: int) -> dict:
    """Instance record of one exact ball, with query, F3 acceptance check and covariates (no
    calibration; see calibrate_instance)."""
    from dsp.families import eval_feasibility
    from dsp.graphs import diametral_pair, graph_summary
    ic, E, X = cfg["instances"], cfg["eval"], cfg["dimacs"]
    rc = REGION_CODE[region["name"]]
    nodes = np.sort(res["nodes"])
    rec = {"family": "DIMACS", "region": region["name"], "target_diameter": D, "walk_position": k,
           "centre": centre, "centre_dimacs_id": int(region["ids"][centre]), "R": res["R"],
           "diameter": res["diameter"], "probes": res["probes"],
           "graph": ball_record(region, nodes, scales),
           "base_node_index": [int(i) for i in nodes],
           "base_dimacs_id": [int(region["ids"][i]) for i in nodes],
           "weight_scales": scales, "node_penalty": float(X["node_penalty"]),
           "weight_seed": weight_seed(ic["master_seed"], rc, centre, 3),
           "master_seed": ic["master_seed"]}
    g = build_dimacs_graph(cfg, rec)
    rng = np.random.default_rng([ic["master_seed"], rc, centre, D, 1])
    start, goal, hops = diametral_pair(g, rng)
    inst = {**rec, **graph_summary(g), "start": start, "goal": goal, "query_hops": hops}
    kk = int(E["n_heldout_starts"])
    ev = eval_feasibility(g, start, goal, kk, tuple(E["heldout_band"]), int(ic["eval_check_states"]),
                          weight_seed(ic["master_seed"], rc, centre, D, 4))
    ev["ok"] = bool(ev["band_candidates_base"] >= kk and ev["share_states_ok"] >= float(ic["eval_min_share"]))
    inst["eval_feasibility"] = ev
    inst["covariates"] = grid_covariates(region["xy_m"][nodes], inst["graph"]["edges"], len(nodes))
    return inst


def calibrate_instance(cfg: dict, inst: dict) -> dict:
    from dsp.reward import calibrate
    R = cfg["reward"]
    return calibrate(build_dimacs_graph(cfg, inst), R["beta"], R["calib_paths"], R["calib_rng_seed"])


def make_cell(cfg: dict, region: dict, D: int, n: int, direction: str) -> tuple[list[dict], list[dict]]:
    """The first n accepted instances of one (region, D) cell along the centre walk: exact
    ball, disjoint from earlier accepted balls, passing the F3 acceptance rule. Returns
    (instances, log of every exact disjoint ball tried)."""
    X = cfg["dimacs"]
    scales = weight_scales(region)
    order = centre_order(region["adj"].shape[0], X["order_seed"], region["name"], direction)
    gen = disjoint_balls(region["adj"], order, D, n, X.get("max_centres_tried"))
    out, log = [], []
    try:
        k, c, res = next(gen)
        while True:
            t0 = time.perf_counter()
            inst = make_instance(cfg, region, scales, k, c, res, D)
            ok = inst["eval_feasibility"]["ok"]
            if ok:
                inst["calibration"] = calibrate_instance(cfg, inst)
            inst["build_seconds"] = time.perf_counter() - t0
            log.append({"walk_position": k, "centre": c, "n_nodes": inst["n_nodes"], "ok": ok,
                        "share_states_ok": inst["eval_feasibility"]["share_states_ok"],
                        "band_candidates_base": inst["eval_feasibility"]["band_candidates_base"]})
            if ok:
                out.append(inst)
            k, c, res = gen.send(ok)
    except StopIteration:
        pass
    return out, log

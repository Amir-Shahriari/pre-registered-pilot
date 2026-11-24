"""Stage B families (amendment 2): hop balls, the thesis graph on a given topology, F2 instances,
and that stage A's F1 instances are unchanged."""
import copy
import json
import math

import numpy as np
import pytest
import yaml

from dsp import ROOT
from dsp.families import (GeoDynamicGraph, adjacency, hop_ball, hop_diameter_csr, induced,
                          place_centres, rgg_base, subgraph_record)
from dsp.graphs import build_f1, hop_diameter, hop_matrix
from dsp.instances import build_instance_graph, make_instance
from qwarm.env.dynamic_graph import DynamicGraph

W = {"max_distance": 30.0, "max_time": 15.0, "deactivate_prob": 0.15, "node_deactivate_prob": 0.05}


def _lattice(w, h):
    xy = np.array([[c, r] for r in range(h) for c in range(w)], dtype=float)
    e = [(r * w + c, r * w + c + 1) for r in range(h) for c in range(w - 1)]
    e += [(r * w + c, (r + 1) * w + c) for r in range(h - 1) for c in range(w)]
    return xy, sorted(e)


def test_geo_graph_on_the_lattice_equals_the_thesis_lattice():
    """Same topology and edge order as DynamicGraph's grid: same weights, perturbations, states."""
    xy, e = _lattice(25, 25)
    order = []                                # DynamicGraph's own edge order (right, then down)
    for r in range(25):
        for c in range(25):
            i = r * 25 + c
            if c < 24:
                order.append((i, i + 1))
            if r < 24:
                order.append((i, i + 25))
    geo = GeoDynamicGraph(xy, order, seed=11, **W)
    ref = DynamicGraph(grid_width=25, grid_height=25, extra_edges=0, seed=11, n_chords=0, **W)
    assert geo.graph == ref.graph and geo.nodes == ref.nodes
    for it in range(1, 4):
        geo.update_graph(iteration=it)
        ref.update_graph(iteration=it)
    assert geo.graph == ref.graph and geo.nodes == ref.nodes
    st = geo.save_state()
    geo.update_graph(iteration=9)
    geo.restore_state(st)
    assert geo.graph == ref.graph


def test_hop_ball_hits_the_exact_diameter_and_is_connected():
    xy, e = _lattice(41, 41)
    adj = adjacency(len(xy), e)
    centre = 20 * 41 + 20
    for D in (8, 16, 20):
        res = hop_ball(adj, centre, D)
        assert res is not None and res["diameter"] == D
        sub = induced(adj, res["nodes"])
        assert hop_diameter_csr(sub) == D           # finite, so connected
        assert all(p[2] <= D for p in res["probes"])


def test_hop_ball_returns_none_when_the_ball_stops_growing():
    xy, e = _lattice(5, 5)
    adj = adjacency(len(xy), e)
    assert hop_ball(adj, 12, 30) is None


def test_subgraph_record_rescales_the_longest_edge_to_one_and_keeps_canonical_order():
    for a in range(20):                              # the first point set that hits, as the builder does
        pts, adj, centre = rgg_base([1, 2, a], 6.0, 40.0)
        res = hop_ball(adj, centre, 10)
        if res:
            break
    rec = subgraph_record(pts, adj, res["nodes"])
    p = np.asarray(rec["coords"])
    lens = [math.dist(p[i], p[j]) for i, j in rec["edges"]]
    assert max(lens) == pytest.approx(1.0) and p.min() == pytest.approx(0.0)
    assert rec["edges"] == sorted(rec["edges"]) and all(i < j for i, j in rec["edges"])
    g = GeoDynamicGraph(rec["coords"], rec["edges"], seed=5, **W)
    assert hop_diameter(g) == 10
    # every edge costs at least its Euclidean length: the thesis A* heuristic is admissible
    names = list(g.nodes)
    for i, j in rec["edges"]:
        assert g.graph[names[i]][names[j]]["distance"] >= math.dist(p[i], p[j])


def test_rgg_base_is_seeded_and_has_the_configured_mean_degree():
    a, adj_a, ca = rgg_base([7, 0, 0], 6.0, 60.0)
    b, adj_b, cb = rgg_base([7, 0, 0], 6.0, 60.0)
    assert np.array_equal(a, b) and (adj_a != adj_b).nnz == 0 and ca == cb
    deg = adj_a.sum() / len(a)
    assert 5.0 < deg < 6.2                           # border effect lowers it slightly


def _f2_cfg():
    cfg = yaml.safe_load(open(ROOT / "configs" / "stage_b_f2.yaml"))
    cfg = copy.deepcopy(cfg)
    cfg["instances"]["master_seed"] = 4242          # test-only seed, never an experiment's
    return cfg


def test_f2_instance_hits_its_diameter_and_rebuilds_from_its_record():
    cfg = _f2_cfg()
    inst = make_instance(cfg, 0, 16)
    assert inst["family"] == "F2" and inst["diameter"] == 16 == inst["query_hops"]
    g = build_instance_graph(cfg, inst)
    assert hop_diameter(g) == 16 and len(g.nodes) == inst["n_nodes"]
    d, ids = hop_matrix(g)
    assert d[ids.index(inst["start"]), ids.index(inst["goal"])] == 16
    again = json.loads(json.dumps(inst))
    assert build_instance_graph(cfg, again).graph == g.graph


def test_place_centres_are_the_nearest_nodes_to_the_gazetteer_point():
    place = {"xy": [[0, 0], [10, 0], [1, 1], [5, 5]], "centre_xy": [0.9, 0.9]}
    assert place_centres(place, 3) == [2, 0, 3]


def test_stage_a_f1_instances_are_unchanged():
    """The F1 path of dsp.instances still rebuilds the registered stage A instances exactly."""
    cfg = yaml.safe_load(open(ROOT / "configs" / "stage_a.yaml"))
    reg = {(i["target_diameter"], i["seed_index"]): i
           for i in json.load(open(ROOT / "results" / "stage_a" / "instances.json"))["instances"]}
    for D, s in ((16, 0), (48, 3)):
        inst = make_instance(cfg, s, D)
        want = {k: v for k, v in reg[(D, s)].items() if k != "calibration"}
        assert inst == want
        assert build_instance_graph(cfg, inst).graph == build_f1(cfg["grid"], inst["grid_seed"],
                                                                 inst["n_chords"]).graph

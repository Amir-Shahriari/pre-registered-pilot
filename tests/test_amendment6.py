"""Amendment 6: route-level features and their exploratory analysis (no training)."""
import copy
import json
import math

import networkx as nx
import numpy as np
import pytest
import yaml

from dsp import ROOT, followup, route_analysis as ra
from dsp.instances import build_instance_graph, make_instance
from dsp.reward import dijkstra_path
from dsp.routes import (ROUTE_FEATURES, band_candidates, costs, count_shortest_paths, dijkstra, features,
                        reverse, route_features, undirected)


@pytest.fixture(scope="module")
def dev_f1s_instance():
    cfg = copy.deepcopy(yaml.safe_load(open(ROOT / "configs" / "followup_f1_sized.yaml")))
    cfg["instances"]["master_seed"] = cfg["profiles"]["smoke"]["master_seed"]      # dev seed, never a test condition
    return cfg, make_instance(cfg, 0, 16)


# ------------------------------------------------------------ features on known graphs
def test_count_shortest_paths_on_a_grid_is_binomial():
    G = nx.relabel_nodes(nx.grid_2d_graph(4, 5), lambda v: f"{v[0]}-{v[1]}")
    n, hops = count_shortest_paths(G, "0-0", "3-4")
    assert (n, hops) == (math.comb(7, 3), 7)
    assert count_shortest_paths(nx.path_graph(5), 0, 4) == (1, 4)
    assert count_shortest_paths(nx.cycle_graph(8), 0, 4) == (2, 4)


def test_count_shortest_paths_refuses_disconnected_pairs():
    G = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(ValueError):
        count_shortest_paths(G, 0, 3)


def _ring(cheap=1.0, dear=3.0):
    """Eight-node ring 0..7, start 0, goal 4; the side 0-1-2-3-4 is cheap, 4-5-6-7-0 is dear."""
    names = [str(i) for i in range(8)]
    G = nx.cycle_graph(8)
    G = nx.relabel_nodes(G, dict(enumerate(names)))
    w = {}
    for i in range(8):
        u, v = names[i], names[(i + 1) % 8]
        c = cheap if i < 4 else dear
        w.setdefault(u, {})[v] = c
        w.setdefault(v, {})[u] = c
    return G, w


def test_route_features_on_a_ring_with_a_cheap_side():
    G, w = _ring()
    f = route_features(G, w, "0", "4", D=4)
    assert f["log10_shortest_paths"] == pytest.approx(math.log10(2))
    assert f["corridor_nodes"] == 5 and f["near_optimal_corridor"] == pytest.approx(1.0)
    assert f["edge_disjoint_paths"] == 2
    # candidates at hop distance 2-4 from the goal, without the start: 1, 2, 6, 7
    assert band_candidates(G, "0", "4") == ["1", "2", "6", "7"]
    # 1 and 2 ride the training route 0-1-2-3-4; 7 joins it through 0 -> 1; 6 goes 6-5-4
    assert f["heldout_route_sharing"] == pytest.approx(0.75)
    assert f["training_route_hops"] == 4


def test_the_final_transition_does_not_count_as_sharing():
    # star into a goal of degree 1: every route ends 'h' -> 'goal'
    G = nx.Graph([("s", "a"), ("a", "h"), ("b", "h"), ("c", "b"), ("h", "goal")])
    w = {u: {v: 1.0 for v in G[u]} for u in G}
    f = route_features(G, w, "s", "goal", D=3)
    # candidates (hop distance 2-3 from the goal): a, b, c; only a uses the non-final transition a -> h
    assert f["heldout_route_sharing"] == pytest.approx(1 / 3)
    assert f["edge_disjoint_paths"] == 1


def test_corridor_widens_with_slack_alternatives():
    G, w = _ring(cheap=1.0, dear=1.05)            # the dear side is within 10% of the optimum
    assert route_features(G, w, "0", "4", D=4)["corridor_nodes"] == 8


def test_dijkstra_matches_networkx_and_reverse_gives_routes_to_the_goal():
    rng = np.random.default_rng(3)
    G = nx.connected_watts_strogatz_graph(60, 4, 0.3, seed=3)
    G = nx.relabel_nodes(G, {v: f"n{v:02d}" for v in G})
    w = {u: {} for u in G}
    for u, v in G.edges:
        w[u][v], w[v][u] = float(rng.uniform(1, 2)), float(rng.uniform(1, 2))
    D = nx.DiGraph()
    D.add_weighted_edges_from((u, v, c) for u, nb in w.items() for v, c in nb.items())
    dist, _ = dijkstra(w, "n00")
    ref = nx.single_source_dijkstra_path_length(D, "n00")
    assert all(dist[v] == pytest.approx(ref[v]) for v in G)
    dt, _ = dijkstra(reverse(w), "n30")
    ref_t = nx.single_source_dijkstra_path_length(D.reverse(), "n30")
    assert all(dt[v] == pytest.approx(ref_t[v]) for v in G)


def test_features_of_a_dev_lattice_use_the_environment_costs(dev_f1s_instance):
    cfg, inst = dev_f1s_instance
    f = features(cfg, inst)
    assert set(ROUTE_FEATURES) <= set(f)
    assert f["n_nodes"] == 144 and f["D"] == 16 and f["n_shortest_paths_hops"] == 16
    assert f["near_optimal_corridor"] >= 1.0 and f["edge_disjoint_paths"] >= 1
    assert 0.0 <= f["heldout_route_sharing"] <= 1.0
    g = build_instance_graph(cfg, inst)
    ref = dijkstra_path(g, inst["start"], inst["goal"])       # the environment's own solver
    assert f["training_route_hops"] == len(ref) - 1
    assert costs(g)[ref[0]][ref[1]] > 0
    assert undirected(g).number_of_edges() == f["n_edges"]


# ------------------------------------------------------------ analysis: the same as amendment 5
def _rows(n_per_cell=30, slope=0.5, seed=0, cell_sd=0.1):
    rng = np.random.default_rng(seed)
    out = []
    for fam, cells in (("F1", ("F1@16", "F1S@16")), ("F2", ("F2@16",)), ("F3", ("F3@16", "F3T@16"))):
        for c in cells:
            base = rng.normal(0, cell_sd)
            for s in range(n_per_cell):
                lp = rng.uniform(0, 5)
                out.append({"cell": c, "family": fam, "set": c.split("@")[0], "D": 16, "seed": s,
                            "log10_shortest_paths": lp, "near_optimal_corridor": rng.uniform(1, 6),
                            "edge_disjoint_paths": 1, "heldout_route_sharing": rng.uniform(0, 1),
                            "dead_end_share": rng.uniform(0, 0.3), "articulation_share": 0.0,
                            "betweenness_gini": rng.uniform(0.3, 0.6), "goal_reachability": rng.uniform(0.5, 1),
                            "goal_degree": int(rng.integers(1, 5)), "route_cut_vertices": int(rng.integers(0, 4)),
                            "n_nodes": int(rng.integers(100, 200)), "mean_degree": rng.uniform(2.5, 4),
                            "gap": base - slope * lp / 5 + rng.normal(0, 0.02), "floor_cell": False})
    return out


def test_parametrised_analyses_reproduce_amendment5_exactly():
    rows = _rows()
    cols5 = followup.FEATURES + followup.COVARIATES
    same = lambda x, y: json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)   # NaN-safe
    assert same(ra.correlations(rows, cols5, B=300, seed=11), followup.correlations(rows, B=300, seed=11))
    fe_cols = followup.FEATURES + ("n_nodes", "mean_degree")
    assert same(ra.fe_regression(rows, fe_cols, B=200, seed=11), followup.fe_regression(rows, B=200, seed=11))
    assert same(ra.leave_one_family_out(rows, cols5), followup.leave_one_family_out(rows))


def test_a_planted_route_relation_is_recovered_within_cells():
    rows = _rows()
    a = ra.correlations(rows, ra.ROUTE_FEATURES, B=300)
    assert a["log10_shortest_paths"]["within_mean"] < -0.8
    assert a["log10_shortest_paths"]["within_mean_ci95"][1] < -0.5
    assert a["edge_disjoint_paths"]["cells_defined"] == []
    b = ra.fe_regression(rows, ra.ROUTE_FEATURES + ("n_nodes", "mean_degree"), B=200)
    assert "edge_disjoint_paths" in b["dropped_constant_within_cells"]
    assert b["coef_ci95"]["log10_shortest_paths"][1] < 0


def _main(signal_feature=None, sign=-1, mae=(0.05, 0.05, 0.05)):
    a = {k: {"within_mean_ci95": [-0.1, 0.1]} for k in ra.ROUTE_FEATURES}
    b = {"coef_ci95": {k: [-0.01, 0.01] for k in ra.ROUTE_FEATURES}}
    if signal_feature:
        a[signal_feature]["within_mean_ci95"] = [0.2, 0.4] if sign > 0 else [-0.4, -0.2]
        b["coef_ci95"][signal_feature] = [0.01, 0.03] if sign > 0 else [-0.03, -0.01]
    c = {f: {"mae_cell_means": m} for f, m in zip(("F1", "F2", "F3"), mae)}
    return {"a_correlations": a, "b_fe_regression": b, "c_leave_one_family_out": c}


A5_MAE = {"F1": 0.095, "F2": 0.073, "F3": 0.210}


def test_reading_needs_signal_in_the_predicted_direction_and_transfer():
    assert ra.reading(_main("log10_shortest_paths", -1), A5_MAE)["reading"] == ra.READINGS[0]
    assert ra.reading(_main("log10_shortest_paths", -1, mae=(0.05, 0.08, 0.05)), A5_MAE)["reading"] == ra.READINGS[1]
    assert ra.reading(_main("log10_shortest_paths", +1), A5_MAE)["reading"] == ra.READINGS[2]   # wrong sign
    assert ra.reading(_main("heldout_route_sharing", +1), A5_MAE)["reading"] == ra.READINGS[0]
    assert ra.reading(_main(None), A5_MAE)["reading"] == ra.READINGS[2]


def test_reading_needs_both_the_fixed_effect_and_the_within_cell_correlation():
    m = _main("near_optimal_corridor", -1)
    m["b_fe_regression"]["coef_ci95"]["near_optimal_corridor"] = [-0.02, 0.01]
    assert ra.reading(m, A5_MAE)["reading"] == ra.READINGS[2]
    m = _main("near_optimal_corridor", -1)
    del m["b_fe_regression"]["coef_ci95"]["near_optimal_corridor"]          # dropped as constant
    assert ra.reading(m, A5_MAE)["within_cell_signal"]["near_optimal_corridor"] is False


def test_join_refuses_outcomes_without_both_feature_sets():
    out = [{"set": "F2", "D": 16, "seed": 0, "gap": 0.1, "cell": "F2@16", "floor_cell": False, "family": "F2"}]
    route = [{"set": "F2", "D": 16, "seed": 0, **{k: 1.0 for k in ra.ROUTE_FEATURES}, "n_nodes": 100, "mean_degree": 3.0}]
    with pytest.raises(SystemExit):
        ra.join(out, route, [])
    with pytest.raises(SystemExit):
        ra.join(out, [], [])


def test_analyse_end_to_end_on_planted_tables():
    rng = np.random.default_rng(2)
    tabs, route_rows, a5_rows = {}, [], []
    for name, Ds in followup.CELLS.items():
        tab = {}
        for D in Ds:
            for arm in (followup.A3, followup.A4):
                tab[(D, arm)] = {}
            for s in range(12):
                lp = float(rng.uniform(0, 5))
                gap = 0.2 - 0.04 * lp + float(rng.normal(0, 0.01))
                tab[(D, followup.A3)][s] = {"primary_reach": 0.5}
                tab[(D, followup.A4)][s] = {"primary_reach": 0.5 + gap}
                route_rows.append({"set": name, "D": D, "seed": s, "log10_shortest_paths": lp,
                                   "near_optimal_corridor": float(rng.uniform(1, 6)), "edge_disjoint_paths": int(rng.integers(1, 4)),
                                   "heldout_route_sharing": float(rng.uniform(0, 1)), "n_nodes": int(rng.integers(100, 300)),
                                   "mean_degree": float(rng.uniform(2.5, 4))})
                a5_rows.append({"set": name, "D": D, "seed": s, **{k: float(rng.uniform(0, 1)) for k in followup.FEATURES}})
        tabs[name] = tab
    doc = ra.analyse(tabs, route_rows, a5_rows, A5_MAE, B=100)
    assert doc["n_instances"] == len(route_rows) and doc["floor_cells_excluded"] == []
    assert doc["main"]["a_correlations"]["log10_shortest_paths"]["within_mean"] < -0.8
    assert doc["reading"]["within_cell_signal"]["log10_shortest_paths"] is True
    assert set(doc["main"]["d_overlap_with_amendment5"]) == set(ra.ROUTE_FEATURES)
    assert "Registered reading" in ra.summary({**doc, "meta": {"analysed_utc": "t", "git_commit": "c"}})

"""Amendment 9: WL structural redundancy and Balanced Forman curvature (known values)."""
import networkx as nx
import numpy as np
import pytest

from dsp import wl
from dsp import wl_analysis as wa


def _grid_interior_edge_curvature(n=7):
    G = nx.grid_2d_graph(n, n)
    return wl.bfc_edge(G, (3, 3), (4, 3))


def test_bfc_flat_grid_interior_is_zero():
    assert _grid_interior_edge_curvature() == pytest.approx(0.0)


def test_bfc_complete_graph():
    for n in (3, 4, 6):
        G = nx.complete_graph(n)
        assert wl.bfc_edge(G, 0, 1) == pytest.approx(n / (n - 1))


def test_bfc_cycles():
    assert wl.bfc_edge(nx.cycle_graph(4), 0, 1) == pytest.approx(1.0)
    assert wl.bfc_edge(nx.cycle_graph(7), 0, 1) == pytest.approx(0.0)


def test_bfc_tree_and_leaf():
    G = nx.balanced_tree(2, 3)          # root degree 2, internal degree 3
    assert wl.bfc_edge(G, 1, 3) == pytest.approx(2 / 3 + 2 / 3 - 2)
    leaf = max(G.nodes)
    assert wl.bfc_edge(G, leaf, next(iter(G[leaf]))) == 0.0


def test_bfc_summary_keys_and_order():
    s = wl.bfc_summary(nx.grid_2d_graph(5, 5))
    assert set(s) == set(wl.BFC_FEATURES) and s["bfc_min"] <= s["bfc_p10"] <= s["bfc_mean"] + 1e-12


def test_wl_path_goal_at_end():
    G = nx.path_graph(7)                 # goal at 0: classes are distances, capped by the rounds
    assert wl.wl_classes(G, 0, 0) == 2
    assert wl.wl_classes(G, 0, 2) == 6   # {0}, {1}, {2}, {3, 4}, {5}, {6}: the far end refines too
    assert wl.wl_classes(G, 0, 8) == 7
    assert wl.wl_rho(G, 0, 8) == pytest.approx(0.0)


def test_wl_symmetry_kept_by_goal():
    G = nx.cycle_graph(8)                # goal marked: mirror pairs stay together
    assert wl.wl_classes(G, 0, 8) == 5
    assert wl.wl_rho(G, 0, 8) == pytest.approx(1 - 5 / 8)


def test_wl_refines_monotonically():
    G = nx.random_geometric_graph(60, 0.25, seed=3)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    g = next(iter(G))
    c = [wl.wl_classes(G, g, L) for L in (0, 1, 2, 4, 8)]
    assert c == sorted(c)


def test_graph_features_keys():
    G = nx.grid_2d_graph(4, 4)
    f = wl.graph_features(G, (0, 0))
    for k in wl.FEATURES + ("n_nodes", "n_edges", "diameter", "deg_mean", "deg_std", "deg_min", "deg_max"):
        assert k in f
    assert f["diameter"] == 6 and f["n_nodes"] == 16


def test_cliffs_delta():
    assert wa.cliffs_delta([2, 3], [0, 1]) == 1.0
    assert wa.cliffs_delta([0, 1], [2, 3]) == -1.0
    assert wa.cliffs_delta([1, 2], [1, 2]) == 0.0


def test_ranking_reading_labels():
    rows = []
    rng = np.random.default_rng(0)
    for s, base in (("F1", 0.9), ("F1S", 0.85), ("F2", 0.5), ("F3", 0.1)):
        for D in wa.PRED_DIAMETERS:
            for i in range(20):
                rows.append({"set": s, "D": D, "seed": i,
                             **{k: base + 0.01 * rng.standard_normal() for k in wl.WL_FEATURES}})
    r = wa.ranking(rows, B=500)
    assert r["reading"] == "ranking confirmed" and r["n_holds"] == 9
    for row in rows:
        if row["set"] == "F3":
            row.update({k: 0.95 for k in wl.WL_FEATURES})
    assert wa.ranking(rows, B=500)["reading"] == "ranking not confirmed"


def test_instance_features_on_a_real_instance():
    import json
    import yaml
    from dsp import ROOT
    cfg = yaml.safe_load(open(ROOT / "configs/stage_a.yaml"))
    inst = json.loads((ROOT / "results/stage_a/instances.json").read_text())["instances"][0]
    f = wl.features(cfg, inst)
    assert 0.0 <= f["wl_rho_8"] <= f["wl_rho_4"] <= f["wl_rho_2"] < 1.0
    assert f["D"] == int(inst["target_diameter"]) and f["n_nodes"] == inst["n_nodes"]

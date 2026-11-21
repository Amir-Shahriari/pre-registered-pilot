"""F1 generator: fixed node count, nested shortcuts, exact diameter targeting, query sets."""
from __future__ import annotations

import numpy as np
import pytest

import dsp  # noqa: F401
from dsp.graphs import (GRID_DEFAULTS, build_f1, chords_for_diameter, graph_summary, heldout_starts,
                        hop_diameter, hop_matrix)
from dsp.instances import build_instance_graph, make_instance

CFG = {"grid": GRID_DEFAULTS, "instances": {"master_seed": 4242, "max_attempts": 50, "max_chords": 8000}}


def test_node_count_fixed_and_lattice_kept():
    base = build_f1(GRID_DEFAULTS, 5, 0)
    assert len(base.nodes) == 625 and graph_summary(base)["n_edges"] == 2 * 25 * 24
    for c in (3, 60, 900):
        g = build_f1(GRID_DEFAULTS, 5, c)
        assert len(g.nodes) == 625
        for u, nb in base.graph.items():          # every lattice edge kept, same weights
            for v, e in nb.items():
                assert g.graph[u][v]["distance"] == e["distance"]
                assert g.graph[u][v]["time"] == e["time"]


def test_shortcuts_nested_and_diameter_monotone():
    prev_edges, prev_d = None, None
    for c in (0, 2, 5, 10, 60, 700):
        g = build_f1(GRID_DEFAULTS, 9, c)
        edges = {(u, v) for u, nb in g.graph.items() for v in nb}
        d = hop_diameter(g)
        if prev_edges is not None:
            assert prev_edges <= edges and d <= prev_d
        prev_edges, prev_d = edges, d
    assert hop_diameter(build_f1(GRID_DEFAULTS, 9, 0)) == 48


def test_chord_search_reports_the_built_diameter():
    assert chords_for_diameter(GRID_DEFAULTS, 3, 48)["n_chords"] == 0
    for target in (6, 16):
        r = chords_for_diameter(GRID_DEFAULTS, 3, target)
        assert hop_diameter(build_f1(GRID_DEFAULTS, 3, r["n_chords"])) == r["diameter"]
        assert abs(r["diameter"] - target) <= 1
        if r["n_chords"] > 0:   # one chord fewer is strictly further from the target, or tied-above
            assert hop_diameter(build_f1(GRID_DEFAULTS, 3, r["n_chords"] - 1)) > target or not r["exact"]


@pytest.mark.parametrize("target", [6, 16, 32, 48])
def test_instance_hits_target_exactly_with_diametral_query(target):
    inst = make_instance(CFG, 0, target)
    assert inst["diameter"] == target and inst["query_hops"] == target and inst["n_nodes"] == 625
    g = build_instance_graph(CFG, inst)
    d, ids = hop_matrix(g)
    assert d[ids.index(inst["start"]), ids.index(inst["goal"])] == target
    assert make_instance(CFG, 0, target) == inst               # reproducible


def test_heldout_starts():
    inst = make_instance(CFG, 1, 16)
    base = build_instance_graph(CFG, inst)
    ev = build_instance_graph(CFG, inst)
    ev.update_graph(iteration=11)
    s1 = heldout_starts(base, ev, inst["goal"], {inst["start"]}, 40, (0.5, 1.0), np.random.default_rng(7))
    s2 = heldout_starts(base, ev, inst["goal"], {inst["start"]}, 40, (0.5, 1.0), np.random.default_rng(7))
    assert s1 == s2 and len(set(s1)) == 40
    assert inst["start"] not in s1 and inst["goal"] not in s1
    d_base, ids = hop_matrix(base)
    d_eval, _ = hop_matrix(ev, active_only=True)
    j = ids.index(inst["goal"])
    ecc = d_base[:, j].max()
    for s in s1:
        i = ids.index(s)
        assert np.ceil(0.5 * ecc) <= d_base[i, j] <= ecc
        assert ev.nodes[s]["active"] and np.isfinite(d_eval[i, j])

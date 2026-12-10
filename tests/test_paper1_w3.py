"""Paper 1 W3: DIMACS loader, exact-diameter balls, non-overlap, covariates, coordinates.
Synthetic .gr/.co fixtures only (no dependence on the downloaded data)."""
from __future__ import annotations

import gzip
import math

import numpy as np
import pytest

import dsp  # noqa: F401
from dsp.dimacs import (DimacsDynamicGraph, ball_record, build_region, centre_order,
                        disjoint_balls, grid_covariates, minmax, read_co, read_gr,
                        undirected_simple, weight_scales)
from dsp.families import hop_diameter_csr, induced


def _grid(w: int, h: int):
    """w x h lattice, 1-based ids row-major; both arc directions, plus one parallel arc and
    one self-loop to exercise simplification. Coordinates in DIMACS micro-degrees."""
    ids = lambda r, c: r * w + c + 1  # noqa: E731
    arcs = []
    for r in range(h):
        for c in range(w):
            if c < w - 1:
                arcs += [(ids(r, c), ids(r, c + 1), 10 + c), (ids(r, c + 1), ids(r, c), 10 + c)]
            if r < h - 1:
                arcs += [(ids(r, c), ids(r + 1, c), 20 + r), (ids(r + 1, c), ids(r, c), 20 + r)]
    arcs += [(1, 2, 3), (5, 5, 7)]                 # parallel arc with a smaller weight; self-loop
    co = [(ids(r, c), -74_000_000 + 100 * c, 40_700_000 + 100 * r) for r in range(h) for c in range(w)]
    return w * h, arcs, co


def _write(tmp_path, name, n, arcs, co, scale=1, gz=False):
    op = gzip.open if gz else open
    gr = tmp_path / f"{name}.gr{'.gz' if gz else ''}"
    with op(gr, "wt") as f:
        f.write(f"c synthetic\np sp {n} {len(arcs)}\n")
        for u, v, w_ in arcs:
            f.write(f"a {u} {v} {w_ * scale}\n")
    cof = tmp_path / f"{name}.co"
    with open(cof, "w") as f:
        f.write(f"c synthetic\np aux sp co {len(co)}\n")
        for i, x, y in co:
            f.write(f"v {i} {x} {y}\n")
    return gr, cof


@pytest.fixture
def region(tmp_path):
    n, arcs, co = _grid(12, 12)
    d, cof = _write(tmp_path, "d", n, arcs, co, gz=True)
    t, _ = _write(tmp_path, "t", n, arcs, co, scale=3)
    return build_region(d, t, cof, "NY")


def test_parser(tmp_path):
    n, arcs, co = _grid(3, 2)
    gr, cof = _write(tmp_path, "x", n, arcs, co, gz=True)
    nn, a = read_gr(gr)
    assert nn == 6 and a.shape == (len(arcs), 3) and tuple(a[0]) == (1, 2, 10)
    xy = read_co(cof)
    assert xy.shape == (6, 2) and tuple(xy[4]) == (-74_000_000 + 100, 40_700_000 + 100)
    pairs, w, one_way = undirected_simple(nn, a)
    assert len(pairs) == 7 and one_way == 0                  # 3x2 lattice: 7 edges, loop dropped
    assert (pairs[:, 0] < pairs[:, 1]).all()
    assert w[(pairs[:, 0] == 0) & (pairs[:, 1] == 1)][0] == 3   # min over parallel arcs
    _, _, ow = undirected_simple(3, np.array([[1, 2, 5], [2, 3, 5], [3, 2, 5]]))
    assert ow == 1
    bad = tmp_path / "bad.gr"
    bad.write_text("p sp 2 2\na 1 2 1\n")
    with pytest.raises(ValueError):
        read_gr(bad)


def test_region_weights(region):
    assert len(region["ids"]) == 144 and len(region["edges"]) == 2 * 12 * 11
    assert np.allclose(region["time"], 3 * region["distance"])
    s = weight_scales(region)
    assert math.isclose(np.mean(region["distance"]) * s["distance"], 15.5)
    assert math.isclose(np.mean(region["time"]) * s["time"], 8.0)


@pytest.mark.parametrize("D", [4, 6, 8])
def test_exact_diameter_ball(region, D):
    order = centre_order(144, 1, "NY", "forward")
    k, c, res = next(disjoint_balls(region["adj"], order, D, 1))
    assert res["diameter"] == D
    assert hop_diameter_csr(induced(region["adj"], res["nodes"])) == D


def test_non_overlap_and_order(region):
    order = centre_order(144, 7, "NY", "backward")
    assert np.array_equal(order, centre_order(144, 7, "NY", "forward")[::-1])
    balls = [res["nodes"] for _, _, res in disjoint_balls(region["adj"], order, 4, 1000)]
    assert len(balls) >= 3
    allnodes = np.concatenate(balls)
    assert len(allnodes) == len(set(allnodes.tolist()))
    # a rejected ball (send False) does not block its nodes
    two = np.array([65, 66] + list(range(144)))              # 66 neighbours 65 on the lattice
    gen = disjoint_balls(region["adj"], two, 4, 1000)
    _, c0, r0 = next(gen)
    _, c1, r1 = gen.send(False)
    assert (c0, c1) == (65, 66) and np.intersect1d(r0["nodes"], r1["nodes"]).size > 0
    gen = disjoint_balls(region["adj"], two, 4, 1000)
    next(gen)
    _, c1, r1 = gen.send(True)
    assert c1 != 66 and np.intersect1d(r0["nodes"], r1["nodes"]).size == 0


def test_covariates():
    w = h = 6
    xy = np.array([(c, r) for r in range(h) for c in range(w)], float)
    e = [(r * w + c, r * w + c + 1) for r in range(h) for c in range(w - 1)] + \
        [(r * w + c, (r + 1) * w + c) for r in range(h - 1) for c in range(w)]
    g = grid_covariates(xy, e)
    assert math.isclose(g["deg4_share"], 16 / 36) and g["right_angle_share"] == 1.0
    # a star with three edges at 120 degrees: no right or straight angles
    star = np.array([[0, 0], [1, 0], [math.cos(2.0944), math.sin(2.0944)], [math.cos(4.1888), math.sin(4.1888)]])
    s = grid_covariates(star, [(0, 1), (0, 2), (0, 3)])
    assert s["right_angle_share"] == 0.0 and s["deg4_share"] == 0.0 and s["n_intersections"] == 1


def test_coordinate_normalisation_and_graph(region):
    order = centre_order(144, 1, "NY", "forward")
    _, c, res = next(disjoint_balls(region["adj"], order, 6, 1))
    rec = ball_record(region, res["nodes"], weight_scales(region))
    p = np.array(rec["coords"])
    assert np.allclose(p.min(axis=0), 0) and np.allclose(p.max(axis=0), 1)
    assert np.allclose(minmax(p), p)                           # adapter's per-axis min-max is the identity
    e = np.array(rec["edges"])
    assert (e[:, 0] < e[:, 1]).all() and len(rec["distance"]) == len(e) == len(rec["time"])
    assert [tuple(x) for x in e] == sorted(tuple(x) for x in e)
    g = DimacsDynamicGraph(rec["coords"], rec["edges"], rec["distance"], rec["time"], node_penalty=1.5,
                           deactivate_prob=0.075, node_deactivate_prob=0.025, seed=3)
    i, j = e[0]
    assert g.graph[f"Node_{i + 1}"][f"Node_{j + 1}"]["distance"] == rec["distance"][0]
    g.update_graph(iteration=1)
    assert {v["node_penalty"] for v in g.nodes.values()} == {1.5}

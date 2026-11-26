"""Amendment 5: F1-S lattices sized per diameter, the F3-L budget, the floor guard, the primary
readings (a) structure and (b) size, the F3-L readings, structural features and the exploratory
analysis."""
import copy
import hashlib
import json

import networkx as nx
import numpy as np
import pytest
import yaml
from scipy import stats

from dsp import ROOT, analysis, arms, followup
from dsp.features import base_graph, features, gini, goal_reachability, route_cut_vertices
from dsp.instances import build_instance_graph, f1_grid, make_instance

A3, A4, A5, A0 = "A3_goal_adjacent", "A4_full_route", "A5_matched_count", "A0_cold"


def _cfg(name):
    return yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml"))


# ------------------------------------------------------------ F1-S lattices
def test_stage_a_grid_is_unchanged_at_every_diameter():
    cfg = _cfg("stage_a")
    for D in (6, 16, 32, 48):
        assert f1_grid(cfg, D) == cfg["grid"]


def test_f1s_lattice_side_per_diameter():
    cfg = _cfg("followup_f1_sized")
    for D, side in ((16, 12), (32, 23), (48, 35)):
        g = f1_grid(cfg, D)
        assert g["width"] == g["height"] == side
        assert "side_by_diameter" not in g
        assert g["deactivate_prob"] == 0.15 and g["node_deactivate_prob"] == 0.05


def test_only_the_f1s_config_sizes_the_lattice_per_diameter():
    for name in ("stage_a", "stage_b_depth_L4", "stage_b_depth_L8"):
        assert "side_by_diameter" not in _cfg(name)["grid"], name
    for name in ("stage_b_f2", "stage_b_f3", "stage_b_f3_thesis", "followup_f3_long"):
        assert "grid" not in _cfg(name) or "side_by_diameter" not in _cfg(name)["grid"], name


@pytest.fixture(scope="module")
def dev_f1s_instance():
    cfg = copy.deepcopy(_cfg("followup_f1_sized"))
    cfg["instances"]["master_seed"] = cfg["profiles"]["smoke"]["master_seed"]      # dev seed, never a test condition
    return cfg, make_instance(cfg, 0, 16)


def test_f1s_instance_hits_the_diameter_and_records_its_lattice(dev_f1s_instance):
    cfg, inst = dev_f1s_instance
    assert inst["diameter"] == inst["target_diameter"] == 16 == inst["query_hops"]
    assert inst["n_nodes"] == 144 and inst["grid_side"] == 12
    assert len(build_instance_graph(cfg, inst).nodes) == 144
    bad = dict(inst, grid_side=13)
    with pytest.raises(ValueError, match="lattice side"):
        build_instance_graph(cfg, bad)


def test_stage_a_instances_build_as_before():
    cfg = _cfg("stage_a")
    inst = json.loads((ROOT / "results" / "stage_a" / "instances.json").read_text())["instances"][0]
    assert "grid_side" not in inst
    g = build_instance_graph(cfg, inst)
    assert len(g.nodes) == 625 == inst["n_nodes"]
    assert sum(len(v) for v in g.graph.values()) // 2 == inst["n_edges"]


SAME_AS_STAGE_A = ("train", "reward", "eval", "device", "runtime")


def test_f1s_config_differs_from_stage_a_only_where_registered():
    a, s = _cfg("stage_a"), _cfg("followup_f1_sized")
    for k in SAME_AS_STAGE_A:
        assert a[k] == s[k], k
    ga = {k: v for k, v in a["grid"].items() if k not in ("width", "height")}
    gs = {k: v for k, v in s["grid"].items() if k != "side_by_diameter"}
    assert ga == gs
    assert s["diameters"] == [16, 32, 48] and s["seeds"] == {"first": 0, "n": 60}
    assert s["instances"]["master_seed"] == 20261126 != a["instances"]["master_seed"]
    assert s["instances"]["max_attempts"] == 100 and s["instances"]["max_chords"] == a["instances"]["max_chords"]
    assert s["arms"] == [A0, A3, A4, A5] and s["design"] == "F1_sized"


def test_f3l_config_differs_from_f3_only_in_budget_arms_and_diameters():
    f3, L = _cfg("stage_b_f3"), _cfg("followup_f3_long")
    assert {k: v for k, v in L["train"].items() if k != "n_iterations"} == \
           {k: v for k, v in f3["train"].items() if k != "n_iterations"}
    assert L["train"]["n_iterations"] == 200 and f3["train"]["n_iterations"] == 100
    for k in ("weights", "places", "reward", "eval", "device", "runtime", "model", "family", "seeds"):
        assert L[k] == f3[k], k
    assert L["instances"]["master_seed"] == f3["instances"]["master_seed"]
    assert L["instances_file"] == "results/stage_b_f3/instances.json"
    assert L["diameters"] == [16] and L["arms"] == [A3, A4] and L["design"] == "F3_long"


def test_followup_designs_require_their_arms():
    for name in ("followup_f1_sized", "followup_f3_long"):
        cfg = _cfg(name)
        arms.check_config(cfg)
        short = dict(cfg, arms=cfg["arms"][1:])
        with pytest.raises(ValueError):
            arms.check_config(short)


# ------------------------------------------------------------ floor guard and Welch
def _h1row(m3, m4, equivalent, hi):
    return {"mean_A3": m3, "mean_A4": m4, "equivalent": equivalent, "difference": {"ci95": [hi - 0.05, hi]}}


def test_floor_overrides_an_equivalence_verdict():
    assert followup.h1_label(_h1row(0.001, 0.051, True, -0.03)) == followup.FLOOR_H1
    assert followup.h1_label(_h1row(0.013, 0.098, False, -0.066)) == followup.FLOOR_H1


def test_off_the_floor_the_registered_reading_stands():
    assert followup.h1_label(_h1row(0.5, 0.52, True, 0.01)) == "goal-reaching signal (equivalent)"
    assert followup.h1_label(_h1row(0.18, 0.31, False, -0.09)) == "route knowledge needed (A3 below A4)"
    assert followup.h1_label(_h1row(0.05, 0.155, False, -0.07)) == "route knowledge needed (A3 below A4)"


def test_welch_matches_scipy():
    rng = np.random.default_rng(3)
    x, y = rng.normal(0.1, 0.1, 60), rng.normal(0.0, 0.2, 45)
    w = followup.welch(x, y)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert w["p"] == pytest.approx(ref.pvalue)
    assert w["diff"] == pytest.approx(x.mean() - y.mean())
    assert w["ci95"][0] < w["diff"] < w["ci95"][1]


# ------------------------------------------------------------ primary readings
def _tab(levels, n=60, sd=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return {k: {s: {"primary_reach": float(np.clip(m + rng.normal(0, sd), 0, 1)), "seed": s, "arm": k[1],
                    "target_diameter": k[0]} for s in range(n)} for k, m in levels.items()}


def _levels(pairs):
    return {(D, arm): v for D, (a3, a4) in pairs.items() for arm, v in ((A3, a3), (A4, a4))}


def test_structure_reading_floor_and_holm():
    f1s = _tab(_levels({16: (0.5, 0.5), 32: (0.5, 0.5), 48: (0.5, 0.5)}), seed=1)
    f2 = _tab(_levels({16: (0.6, 0.62), 32: (0.2, 0.33), 48: (0.01, 0.05)}), sd=0.02, seed=2)
    r = followup.structure_reading(f1s, f2)
    assert r[48]["floor"] and r[48]["reading"] == followup.FLOOR_GAP and r[48]["p_holm"] is None
    assert r[32]["reading"] == "structure: larger gap on F2"
    raw = {D: r[D]["welch_F2_minus_F1S"]["p"] for D in (16, 32)}
    assert {D: r[D]["p_holm"] for D in (16, 32)} == pytest.approx(analysis.holm(raw))


def test_size_reading_labels():
    f1 = _tab(_levels({48: (0.47, 0.47)}), seed=4)
    bigger_gap = _tab(_levels({48: (0.30, 0.45)}), seed=5)
    assert followup.size_reading(bigger_gap, f1)["reading"] == "size: larger gap at 1,225 nodes"
    same = _tab(_levels({48: (0.47, 0.47)}), seed=6)
    assert followup.size_reading(same, f1)["reading"] == "no size difference detected"
    floor = _tab(_levels({48: (0.02, 0.05)}), sd=0.01, seed=7)
    assert followup.size_reading(floor, f1)["reading"] == followup.FLOOR_GAP


def test_priority1_post_hoc_table_relabels_only_floor_cells():
    lv = {16: (0.6, 0.64), 32: (0.18, 0.31), 48: (0.013, 0.098)}
    f2 = _tab(_levels(lv), sd=0.03, seed=8)
    f3 = _tab(_levels(lv), sd=0.03, seed=9)
    t = followup.priority1_floor_table(f2, f3)
    assert t["F2@48"]["with_floor_guard"] == followup.FLOOR_H1
    assert t["F2@32"]["with_floor_guard"] == t["F2@32"]["registered_reading"]


# ------------------------------------------------------------ F3-L
def _raw_row(arm, seed, curve, n_starts=40):
    cps = [{"iterations": i + 1, "heldout_reach_rate": float(r),
            "reach_1000": "1" * int(round(r * n_starts)) + "0" * (n_starts - int(round(r * n_starts)))}
           for i, r in enumerate(curve)]
    return {"arm": arm, "seed": seed, "target_diameter": 16, "curve": cps,
            "heldout_reach_rate": float(curve[-1]), "trained_query_reach_final_state": True}


def _f3l_tabs(a3_fn, a4_fn, n_iter=200, seeds=range(30), noise=0.02):
    rng = np.random.default_rng(11)
    long_rows, short_rows = [], []
    for s in seeds:
        for arm, fn in ((A3, a3_fn), (A4, a4_fn)):
            c = np.clip([fn(i) + rng.normal(0, noise) for i in range(1, n_iter + 1)], 0, 1)
            long_rows.append(analysis.prepare(_raw_row(arm, s, c), n_iter))
            short_rows.append(analysis.prepare(_raw_row(arm, s, c[:100]), 100))
    return analysis.table(long_rows), analysis.table(short_rows)


def test_window_mean_needs_every_iteration():
    row = _raw_row(A3, 0, [0.1] * 150 + [0.5] * 50)
    assert followup.window_mean(row, 191, 200) == pytest.approx(0.5)
    assert followup.window_mean(row, 91, 100) == pytest.approx(0.1)
    row["curve"] = [c for c in row["curve"] if c["iterations"] != 195]
    with pytest.raises(ValueError):
        followup.window_mean(row, 191, 200)


def test_f3l_gap_closes_with_training_and_runs_reproduce():
    tab, f3 = _f3l_tabs(lambda i: 0.4 + 0.2 * min(i, 150) / 150, lambda i: 0.6)
    r = followup.f3l_analyse(tab, f3)
    assert r["H1"]["equivalent"]
    assert r["gap_A3_minus_A4"]["91-100"]["mean"] < -0.05
    assert r["reading"] == "gap closes with training"
    assert r["reproducibility_vs_F3"]["share"] == 1.0


def test_f3l_gap_persists_at_convergence():
    tab, f3 = _f3l_tabs(lambda i: 0.4, lambda i: 0.6)
    r = followup.f3l_analyse(tab, f3)
    assert not any(c["still_rising"] for c in r["convergence"].values())
    assert r["reading"] == "gap persists at convergence"


def test_f3l_gap_persists_while_an_arm_still_rises():
    tab, f3 = _f3l_tabs(lambda i: 0.2 + 0.001 * i, lambda i: 0.3 + 0.002 * i)
    r = followup.f3l_analyse(tab, f3)
    assert r["convergence"][A4]["still_rising"]
    assert r["reading"] == "gap persists, training not converged"


def test_f3l_floor_and_unresolved():
    conv = {A3: {"still_rising": False}, A4: {"still_rising": False}}
    h = {"mean_A3": 0.02, "mean_A4": 0.05, "equivalent": True, "difference": {"ci95": [-0.05, -0.01]}}
    assert followup.f3l_reading(h, conv, {"mean": 0.0, "ci95": [-0.01, 0.01]}, -0.03) == followup.FLOOR_GAP
    h = {"mean_A3": 0.45, "mean_A4": 0.50, "equivalent": False, "difference": {"ci95": [-0.12, 0.02]}}
    assert followup.f3l_reading(h, conv, {"mean": 0.0, "ci95": [-0.03, 0.03]}, -0.05) == "unresolved"


# ------------------------------------------------------------ features
def test_gini_known_values():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert gini([0, 0]) == 0.0 and gini([]) == 0.0


def test_route_cut_vertices():
    P = nx.path_graph(["a", "b", "c", "d"])
    assert route_cut_vertices(P, "a", "d") == 2
    assert route_cut_vertices(nx.cycle_graph(6), 0, 3) == 0
    G = nx.cycle_graph(4)
    G.add_edge(0, "tail")                      # 0 is a cut vertex, but not between 1 and 3
    assert route_cut_vertices(G, 1, 3) == 0
    assert route_cut_vertices(G, 2, "tail") == 1


def test_features_of_a_small_lattice(dev_f1s_instance):
    cfg, inst = dev_f1s_instance
    f = features(cfg, inst, n_states=5)
    assert f["n_nodes"] == 144 and f["D"] == 16
    assert f["articulation_share"] == 0 and f["dead_end_share"] == 0 and f["route_cut_vertices"] == 0
    assert 0.0 <= f["goal_reachability"] <= 1.0 and f["goal_degree"] >= 2
    assert 0.0 < f["betweenness_gini"] < 1.0
    G = base_graph(build_instance_graph(cfg, inst))
    assert G.number_of_edges() == f["n_edges"]


def test_goal_reachability_is_one_without_perturbation(dev_f1s_instance):
    cfg, inst = dev_f1s_instance
    still = copy.deepcopy(cfg)
    still["grid"]["deactivate_prob"] = still["grid"]["node_deactivate_prob"] = 0.0
    assert goal_reachability(still, inst, n_states=5) == 1.0


# ------------------------------------------------------------ exploratory analysis
def test_rowwise_spearman_matches_scipy():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=40), rng.normal(size=40)
    assert followup.spearman(x, y) == pytest.approx(stats.spearmanr(x, y).correlation)
    assert np.isnan(followup.spearman(np.ones(10), y[:10]))


def _rows(n_per_cell=40, slope=0.5, seed=0, cell_sd=0.1):
    rng = np.random.default_rng(seed)
    out = []
    for fam, cells in (("F1", ("F1@16", "F1S@16")), ("F2", ("F2@16",)), ("F3", ("F3@16", "F3T@16"))):
        for c in cells:
            base = rng.normal(0, cell_sd)
            for s in range(n_per_cell):
                de = rng.uniform(0, 0.3)
                out.append({"cell": c, "family": fam, "set": c.split("@")[0], "D": 16, "seed": s,
                            "dead_end_share": de, "articulation_share": 0.0, "betweenness_gini": rng.uniform(0.3, 0.6),
                            "goal_reachability": rng.uniform(0.5, 1), "goal_degree": int(rng.integers(1, 5)),
                            "route_cut_vertices": int(rng.integers(0, 4)), "n_nodes": int(rng.integers(100, 200)),
                            "mean_degree": rng.uniform(2.5, 4), "gap": base + slope * de + rng.normal(0, 0.02),
                            "floor_cell": False})
    return out


def test_correlations_recover_a_planted_relation_and_skip_constant_features():
    r = followup.correlations(_rows(), B=200)
    assert r["dead_end_share"]["within_mean"] > 0.8
    assert r["dead_end_share"]["within_mean_ci95"][0] > 0.5
    assert r["articulation_share"]["cells_defined"] == [] and "within_mean" not in r["articulation_share"]


def test_fe_regression_drops_constant_features_and_recovers_the_slope():
    rows = _rows()
    r = followup.fe_regression(rows, B=200)
    assert "articulation_share" in r["dropped_constant_within_cells"]
    sd = np.std([x["dead_end_share"] for x in rows])
    assert r["coef_per_sd"]["dead_end_share"] / sd == pytest.approx(0.5, abs=0.05)
    lo, hi = r["coef_ci95"]["dead_end_share"]
    assert lo > 0


def test_leave_one_family_out_predicts_a_planted_relation():
    r = followup.leave_one_family_out(_rows(cell_sd=0.0))      # a relation shared by every family
    assert set(r) == {"F1", "F2", "F3"}
    assert all(v["spearman_instances"] > 0.8 for v in r.values())


def test_join_refuses_outcomes_without_features():
    out = [{"set": "F2", "D": 16, "seed": 0, "gap": 0.1, "cell": "F2@16", "floor_cell": False, "family": "F2"}]
    with pytest.raises(SystemExit):
        followup.join_features(out, [])


# ------------------------------------------------------------ reused units by manifest
def test_manifest_rows_verify_every_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(followup, "ROOT", tmp_path)
    rel = "results/x/units/d16/s0_A3_goal_adjacent.json"
    unit = {"mode": "experiment", "stack": {"git_dirty": False}, "config": {"train": {"n_iterations": 10}},
            "row": _raw_row(A3, 0, [0.3] * 10)}
    p = tmp_path / rel
    p.parent.mkdir(parents=True)
    p.write_bytes(json.dumps(unit).encode())
    (tmp_path / "m.sha256").write_text(f"{hashlib.sha256(p.read_bytes()).hexdigest()} *{rel}\n")
    rows = followup.manifest_rows("m.sha256")
    assert len(rows) == 1 and rows[0]["primary_reach"] == pytest.approx(0.3)
    assert followup.manifest_rows("m.sha256", lambda D, a: a == A4) == []
    p.write_bytes(json.dumps({**unit, "mode": "dev"}).encode())
    with pytest.raises(SystemExit, match="differs"):
        followup.manifest_rows("m.sha256")

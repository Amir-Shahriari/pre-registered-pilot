"""Stage B plumbing (amendment 2): configs, results folders, the H5 analysis, and the report
runner on a family config."""
import copy
import json
import pathlib

import numpy as np
import pytest
import yaml

from dsp import ROOT, analysis, arms, depth, depth_report, report
from dsp.run import instances_path, load_config, results_tag

CONFIGS = ["configs/stage_b_f2.yaml", "configs/stage_b_f3.yaml",
           "configs/stage_b_depth_L4.yaml", "configs/stage_b_depth_L8.yaml"]


def _cfg(name):
    return yaml.safe_load(open(ROOT / name))


@pytest.mark.parametrize("name", CONFIGS)
def test_stage_b_configs_pass_the_arm_check_and_keep_stage_a_training(name):
    cfg, a = _cfg(name), _cfg("configs/stage_a.yaml")
    arms.check_config(cfg)
    for sec in ("train", "reward", "eval"):
        assert cfg[sec] == a[sec], sec
    assert cfg["device"] == a["device"] and cfg["runtime"] == a["runtime"]
    assert cfg["seeds"] == {"first": 0, "n": 60}


def test_family_configs_differ_from_stage_a_only_where_declared():
    a = _cfg("configs/stage_a.yaml")
    for name, fam, own in (("configs/stage_b_f2.yaml", "F2", "rgg"), ("configs/stage_b_f3.yaml", "F3", "places")):
        c = _cfg(name)
        assert c["family"] == fam and own in c and "grid" not in c
        assert c["diameters"] == [16, 32, 48]
        assert c["arms"] == ["A0_cold", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count"]
        same = ("max_distance", "max_time") if fam == "F3" else tuple(c["weights"])
        assert {k: c["weights"][k] for k in same} == {k: a["grid"][k] for k in same}
        if fam == "F3":                                 # half the thesis perturbation rates (amendment 2)
            assert c["weights"]["deactivate_prob"] == a["grid"]["deactivate_prob"] / 2
            assert c["weights"]["node_deactivate_prob"] == a["grid"]["node_deactivate_prob"] / 2
        assert c["model"] == {"n_layers": 2}
        assert c["instances"]["master_seed"] not in (a["instances"]["master_seed"], a["profiles"]["dev"]["master_seed"])


def test_depth_configs_are_stage_a_with_L_layers_on_stage_a_instances():
    a = _cfg("configs/stage_a.yaml")
    for L in (4, 8):
        c = _cfg(f"configs/stage_b_depth_L{L}.yaml")
        assert c["model"] == {"n_layers": L} and c["grid"] == a["grid"] and c["instances"] == a["instances"]
        assert c["diameters"] == [16, 48] and c["arms"] == ["A0_cold", "A3_goal_adjacent", "A4_full_route"]
        assert c["instances_file"] == "results/stage_a/instances.json"


def test_results_folders_never_collide_with_stage_a():
    a = _cfg("configs/stage_a.yaml")
    assert results_tag(a, None) == "stage_a" and results_tag(a, "dev") == "dev"
    f2 = _cfg("configs/stage_b_f2.yaml")
    assert results_tag(f2, None) == "stage_b_f2" and results_tag(f2, "bench") == "stage_b_f2_bench"
    d4 = _cfg("configs/stage_b_depth_L4.yaml")
    assert instances_path(d4, ROOT / "results" / "x", None) == ROOT / "results" / "stage_a" / "instances.json"
    cfg, ov = load_config("configs/stage_b_depth_L4.yaml", "bench")
    assert cfg["instances_file"] == "results/dev/instances.json" and ov["instances_file"]
    cfg, ov = load_config("configs/stage_b_f3.yaml", "bench")
    assert cfg["places"]["direction"] == "backward" and ov["places.direction"] == "backward"


# ---------------------------------------------------------------- H5
def _tab(effect_per_doubling=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = {}
    for L in depth.LAYERS:
        for D in depth.DIAMETERS:
            for arm in depth.ARMS:
                base = {"A0_cold": 0.1, "A3_goal_adjacent": 0.5, "A4_full_route": 0.5}[arm]
                if arm == "A4_full_route" and D == 48:
                    base += effect_per_doubling * np.log2(L / 2)
                t[(L, D, arm)] = {s: base + rng.normal(0, 0.02) for s in range(60)}
    return t


def test_h5_slope_is_the_change_per_doubling_of_depth():
    r = depth.h5(_tab(effect_per_doubling=0.05))
    s = r["slopes"]
    assert s["A4-A0@48"]["mean"] == pytest.approx(0.05, abs=0.01)
    assert s["A4-A3@48"]["mean"] == pytest.approx(0.05, abs=0.01) and s["A4-A3@48"]["p"] < 1e-6
    assert abs(s["A4-A3@16"]["mean"]) < 0.01
    w = r["slope_difference_48_minus_16"]["A4-A3"]
    assert w["diff"] == pytest.approx(0.05, abs=0.01) and w["p"] < 1e-6
    assert r["gap_means"]["A4-A0@16"]["2"]["mean"] == pytest.approx(0.4, abs=0.01)
    assert set(r["holm_descriptive"]) == {f"slope {c}@{D}" for c in ("A4-A0", "A4-A3") for D in (16, 48)} | \
        {"slope difference A4-A0", "slope difference A4-A3"}


def test_h5_refuses_unpaired_seeds():
    t = _tab()
    del t[(8, 48, "A0_cold")][3]
    with pytest.raises(ValueError):
        depth.h5(t)


def test_stage_a_L2_units_match_the_committed_manifest():
    paths = depth_report.stage_a_units()
    assert len(paths) == 2 * 60 * 3


def test_stage_a_manifest_check_refuses_a_changed_unit(tmp_path):
    man = ROOT / "results" / "stage_a" / "units.sha256"
    lines = man.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.endswith("results/stage_a/units/d16/s0_A0_cold.json"))
    lines[i] = "0" * 64 + lines[i][64:]
    bad = tmp_path / "units.sha256"
    bad.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit):
        depth_report.stage_a_units(bad)


# ---------------------------------------------------------------- report on a family config
def _unit(arm, D, seed, cfg, reg, rng):
    n = cfg["train"]["n_iterations"]
    p = {"A0_cold": 0.05, "A2_pretrain_once": 0.1, "A3_goal_adjacent": 0.5, "A4_full_route": 0.52,
         "A5_matched_count": 0.4}[arm]
    curve = []
    for k in range(1, n + 1):
        rv = (rng.random(40) < p).astype(int)
        curve.append({"iterations": k, "heldout_reach_rate": float(rv.mean()),
                      "heldout_starts": [f"S{i}" for i in range(40)], "eval_state_digest": f"{D}_{seed}_{k}",
                      "reach_300": "".join(map(str, rv)), "reach_1000": "".join(map(str, rv)),
                      "cost": [1.1 if r else None for r in rv], "dijkstra_cost": [1.0] * 40})
    row = {"arm": arm, "target_diameter": D, "seed": seed, "curve": curve, "device_used": "cpu",
           "heldout_reach_rate": curve[-1]["heldout_reach_rate"], "trained_query_reach_final_state": True}
    return {"mode": "experiment", "prereg": reg, "config_sha256": reg["configs/stage_b_f2.yaml"],
            "config": cfg, "stack": {"git_commit": "x", "git_dirty": False}, "row": row, "wall_s": 1.0}


def test_report_runs_a_family_config_without_stage_a_only_parts(tmp_path):
    cfg = copy.deepcopy(_cfg("configs/stage_b_f2.yaml"))
    cfg["seeds"] = {"first": 0, "n": 12}
    reg = {"configs/stage_b_f2.yaml": "h"}
    rng = np.random.default_rng(0)
    for D, s, arm in report.expected_units(cfg):
        p = report.unit_path(tmp_path, D, s, arm)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_unit(arm, D, s, cfg, reg, rng)))
    doc = report.run(tmp_path, cfg, reg, tmp_path / "figs", {"git_commit": "t"}, config_name="configs/stage_b_f2.yaml")
    assert set(doc["H1"]) == {"16", "32", "48"} and len(doc["H4"]) == 12
    sec = doc["secondary"]
    assert sec["registered_60"] is None and sec["her_vs_all"] == {} and sec["a3_native"] == {} and sec["d6"] == {}
    assert sec["h1_trend"] is not None
    assert (tmp_path / "figs" / "stage_b_f2_curves.png").exists()
    assert (tmp_path / "figs" / "stage_b_f2_contrasts.png").exists()
    assert (tmp_path / "analysis_summary.md").read_text(encoding="utf-8").startswith("# Stage B, F2")
    with pytest.raises(SystemExit):
        report.run(tmp_path, cfg, reg, tmp_path / "figs", {}, config_name="configs/stage_b_f2.yaml")

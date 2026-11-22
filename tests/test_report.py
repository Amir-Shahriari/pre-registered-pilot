"""The registered analysis run (dsp.report): completeness and provenance checks, runs once, figures."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import yaml

from dsp import ROOT, report

CFG = yaml.safe_load(open(ROOT / "configs" / "stage_a.yaml"))
PRIMARY = ["A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count"]
REG = {"configs/stage_a.yaml": "cfgsha", "prereg/pilot.yaml": "yamlsha"}


def _cfg(diameters=(16,), n_seeds=2, n_iter=10) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["diameters"] = list(diameters)
    cfg["seeds"] = {"first": 0, "n": n_seeds}
    cfg["arms"] = list(PRIMARY)
    cfg["arm_diameters"] = {}
    cfg["train"]["n_iterations"] = n_iter
    return cfg


def _row(arm, D, seed, n_iter, rng) -> dict:
    p = {"A3_goal_adjacent": 0.6, "A4_full_route": 0.62, "A5_matched_count": 0.4}.get(arm, 0.1)
    curve = []
    for k in range(1, n_iter + 1):
        rv = (rng.random(40) < p).astype(int)
        curve.append({"iterations": k, "heldout_reach_rate": float(rv.mean()),
                      "heldout_starts": [f"S{i}" for i in range(40)], "eval_state_digest": f"{D}_{seed}_{k}",
                      "reach_300": "".join(map(str, rv)), "reach_1000": "".join(map(str, rv)),
                      "cost": [1.2 if r else None for r in rv], "dijkstra_cost": [1.0] * 40})
    return {"arm": arm, "target_diameter": D, "seed": seed, "curve": curve, "device_used": "cpu",
            "heldout_reach_rate": curve[-1]["heldout_reach_rate"], "trained_query_reach_final_state": True}


def _write_units(folder, cfg, registered=REG, **change) -> None:
    rng = np.random.default_rng(0)
    for D, s, arm in report.expected_units(cfg):
        u = {"mode": "experiment", "prereg": registered, "config_sha256": registered["configs/stage_a.yaml"],
             "config": cfg, "stack": {"git_commit": "abc", "git_dirty": False},
             "row": _row(arm, D, s, cfg["train"]["n_iterations"], rng), "wall_s": 10.0}
        for k, v in change.items():
            if (D, s, arm) == (cfg["diameters"][0], 0, "A0_cold"):
                sec, key = k.split("__") if "__" in k else (None, k)
                (u[sec] if sec else u)[key] = v
        p = report.unit_path(folder, D, s, arm)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(u))


def test_expected_units_of_the_amended_design():
    units = report.expected_units(CFG)
    assert len(units) == 1560 and {s for _, s, _ in units} == set(range(60))
    assert {D for D, _, a in units if a == "A3_native"} == {32, 48}


def test_check_units_accepts_a_complete_registered_run(tmp_path):
    cfg = _cfg()
    _write_units(tmp_path, cfg)
    s = report.check_units(tmp_path, cfg, REG)
    assert s["n_units"] == 12 and s["unit_git_commits"] == {"abc": 12} and s["devices"] == {"cpu": 12}


@pytest.mark.parametrize("change,msg", [
    ({"mode": "dev"}, "not an experiment unit"),
    ({"prereg": {"configs/stage_a.yaml": "cfgsha"}}, "different registration"),
    ({"config_sha256": "other"}, "config"),
    ({"stack__git_dirty": True}, "dirty"),
    ({"row__device_used": "cuda:0"}, "device"),
    ({"row__seed": 1}, "does not match its file"),
])
def test_check_units_refuses_units_not_run_under_the_registration(tmp_path, change, msg):
    cfg = _cfg()
    _write_units(tmp_path, cfg, **change)
    with pytest.raises(SystemExit, match=msg):
        report.check_units(tmp_path, cfg, REG)


def test_check_units_refuses_missing_and_extra_units(tmp_path):
    cfg = _cfg()
    with pytest.raises(SystemExit, match="12 of 12 units missing"):
        report.check_units(tmp_path, cfg, REG)
    _write_units(tmp_path, cfg)
    extra = report.unit_path(tmp_path, 16, 5, "A0_cold")
    extra.write_text("{}")
    with pytest.raises(SystemExit, match="unexpected unit files"):
        report.check_units(tmp_path, cfg, REG)


def test_run_writes_the_analysis_and_figures_once(tmp_path):
    cfg = _cfg(diameters=(16, 32, 48), n_seeds=4)
    _write_units(tmp_path, cfg)
    figs = tmp_path / "figs"
    doc = report.run(tmp_path, cfg, REG, figs, meta={"git_commit": "def"})
    saved = json.loads((tmp_path / "analysis.json").read_text())
    assert saved["meta"]["git_commit"] == "def" and saved["meta"]["units"]["n_units"] == 72
    assert set(saved["H1"]) == {"16", "32", "48"} and "auc" in saved["secondary"]
    assert doc["H1"]["16"]["equivalent"] in (True, False)
    for name in report.FIGURES:
        assert (figs / name).stat().st_size > 10_000
    md = (tmp_path / "analysis_summary.md").read_text(encoding="utf-8")
    assert "H1" in md and "| 48 |" in md
    with pytest.raises(SystemExit, match="runs once"):
        report.run(tmp_path, cfg, REG, figs)

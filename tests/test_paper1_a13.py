"""Amendment 13: per-config arms, training-seed copies, registered-place d = 24 builds and the
registered analysis's assembly (synthetic reach only; no unit outcome is read)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from dsp import ROOT
from dsp import paper1_a13 as A
from dsp.arms import check_config
from dsp.instances import with_train_seeds

CONFIGS = ["configs/paper1_t12_f2.yaml", "configs/paper1_t12_f3_s1.yaml", "configs/paper1_t12_f3_s2.yaml",
           "configs/paper1_roads_d24.yaml", "configs/paper1_dimacs_ny.yaml", "configs/paper1_dimacs_bay.yaml"]


@pytest.mark.parametrize("path", CONFIGS)
def test_configs_valid(path):
    check_config(yaml.safe_load(open(ROOT / path)))


def test_required_arms_must_equal_arms():
    cfg = yaml.safe_load(open(ROOT / CONFIGS[0]))
    cfg["required_arms"] = cfg["required_arms"][:-1]
    with pytest.raises(ValueError):
        check_config(cfg)
    del cfg["required_arms"]
    with pytest.raises(ValueError):
        check_config(cfg)


def test_unit_counts():
    n = {}
    for p in CONFIGS:
        c = yaml.safe_load(open(ROOT / p))
        n[p] = len(c["arms"]) * c["seeds"]["n"] * len(c["diameters"]) * len(c.get("train_seed_offsets") or [0])
    assert n == {CONFIGS[0]: 600, CONFIGS[1]: 240, CONFIGS[2]: 420, CONFIGS[3]: 360, CONFIGS[4]: 480, CONFIGS[5]: 480}


def test_seed2_range_unused():
    """Training seed 2 (300-359) avoids every F3 seed range used before (0-59, 200-209)."""
    used = set(range(60)) | set(range(200, 210))
    assert not used & set(range(A.SEED2_OFFSET, A.SEED2_OFFSET + 60))


def test_with_train_seeds_keeps_instance():
    insts = [{"seed_index": 3, "target_diameter": 32, "graph": {"x": 1}, "weight_seed": 9}]
    out = with_train_seeds(insts, [0, 300])
    assert [o["seed_index"] for o in out] == [3, 303]
    assert all(o["instance_index"] == 3 and o["graph"] == {"x": 1} and o["weight_seed"] == 9 for o in out)
    assert insts[0] == {"seed_index": 3, "target_diameter": 32, "graph": {"x": 1}, "weight_seed": 9}


def test_graph_independent_of_seed_index():
    from dsp.instances import build_instance_graph
    cfg = yaml.safe_load(open(ROOT / CONFIGS[2]))
    inst = json.loads((ROOT / "results/stage_b_f3/instances.json").read_text())["instances"][0]
    a, b = (build_instance_graph(cfg, i) for i in with_train_seeds([inst], [0, 300]))
    for it in range(1, 4):
        a.update_graph(iteration=it)
        b.update_graph(iteration=it)
    from dsp.evaluate import graph_state_digest
    assert graph_state_digest(a) == graph_state_digest(b)


def test_place_of():
    assert [A.place_of(s) for s in (0, 59, 300, 359)] == [0, 59, 0, 59]


# ---------------------------------------------------------------- analysis on synthetic data
def _cell(rng, units, arms, base=0.5, shift=None):
    shift = shift or {}
    return {a: {s: float(np.clip(base + shift.get(a, 0.0) + rng.normal(0, 0.05), 0, 1)) for s in units} for a in arms}


def _data(rng, f2_shift=None, f3_shift=None, d24_shift=None, dimacs_shift=None, low=()):
    road = list(range(60)) + list(range(300, 360))
    d = {"F2": _cell(rng, range(120), A.T12_ARMS, shift=f2_shift),
         "F3": _cell(rng, road, A.T12_ARMS, shift=f3_shift),
         "D24": _cell(rng, road, (A.A3, A.A4, A.A5), shift=d24_shift)}
    for c in ("NY16", "NY32", "BAY16", "BAY32"):
        d[c] = _cell(rng, range(120), (A.A3, A.A4), base=0.03 if c in low else 0.5,
                     shift=None if c in low else dimacs_shift)
    return d


def test_analyse_equivalent_and_positive():
    rng = np.random.default_rng(0)
    up = {A.A4: 0.15, A.A4_1S: 0.15, A.A4_M0: 0.15}
    doc = A.analyse(_data(rng, up, up, {A.A4: 0.15}, {A.A4: 0.15}))
    t = doc["tests"]
    assert t["T1"]["reading"]["key"] == "equivalent" and t["T2"]["reading"]["key"] == "equivalent"
    assert t["T4"]["reading"]["key"] == "difference" and t["T4"]["reading"]["sign"] == "+"
    assert t["T5"]["reading"]["key"] == "difference" and t["T5"]["result"]["margin"] == pytest.approx(0.075)
    assert doc["holm_family"] == ["T1", "T2", "T4", "T5"]
    assert t["T4"]["cells"]["D24"]["n"] == 60          # analysed by place
    assert t["T1"]["cells"]["F3"]["n"] == 60 and t["T1"]["cells"]["F2"]["n"] == 120


def test_analyse_label_share_negative():
    rng = np.random.default_rng(1)
    doc = A.analyse(_data(rng, {A.A4: 0.15, A.A4_M0: 0.15}, {A.A4: 0.15, A.A4_M0: 0.15}))
    r = doc["tests"]["T1"]
    assert r["result"]["mean"] == pytest.approx(-0.15, abs=0.02)
    assert r["reading"]["key"] == "difference" and r["reading"]["text"] == A.READING_TEXT["T1"]["difference-"]


def test_floor_rule_d9():
    rng = np.random.default_rng(2)
    doc = A.analyse(_data(rng, dimacs_shift={A.A4: 0.15}, low=("NY32",)))
    t5 = doc["tests"]["T5"]
    assert t5["cells_used"] == ["NY16", "BAY16", "BAY32"]
    assert t5["result"]["margin"] == pytest.approx((0.10 + 0.10 + 0.05) / 3)
    assert "NY32 below the floor" in t5["label"]
    doc = A.analyse(_data(rng, dimacs_shift={A.A4: 0.15}, low=("NY16", "NY32", "BAY16")))
    t5 = doc["tests"]["T5"]
    assert t5["label"].startswith("single cell BAY32, margin 0.05")


def test_t4_floor_uninformative_leaves_holm():
    rng = np.random.default_rng(3)
    d = _data(rng)
    road = list(range(60)) + list(range(300, 360))
    d["D24"] = _cell(rng, road, (A.A3, A.A4, A.A5), base=0.02)
    doc = A.analyse(d)
    assert doc["tests"]["T4"]["informative"] is False
    assert doc["holm_family"] == ["T1", "T2", "T5"]


def test_place_mean_equals_mean_of_seed_diffs():
    cell = {A.A3: {0: 0.1, 300: 0.3}, A.A4: {0: 0.5, 300: 0.4}}
    assert A.group_means(A.unit_diffs(cell, (A.A4,), (A.A3,))) == {0: pytest.approx(0.25)}


def test_unit_diffs_refuses_mismatched_units():
    with pytest.raises(ValueError):
        A.unit_diffs({A.A3: {0: 0.1}, A.A4: {1: 0.2}}, (A.A4,), (A.A3,))

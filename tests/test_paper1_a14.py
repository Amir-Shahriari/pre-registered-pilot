"""Amendment 14: configs, seed ranges, matched-width GIN, saved-agent loading, transfer targets and the
analysis helpers (synthetic data only; no unit outcome is read)."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT
from dsp import paper1_a14 as A
from dsp.arms import check_config

TRAIN = sorted(A.CONFIGS.values())


@pytest.mark.parametrize("path", TRAIN)
def test_configs_valid(path):
    check_config(yaml.safe_load(open(ROOT / path)))


def test_total_units_2400():
    n = 0
    for p in TRAIN:
        c = yaml.safe_load(open(ROOT / p))
        n += len(c["arms"]) * c["seeds"]["n"] * len(c["diameters"]) * len(c.get("train_seed_offsets") or [0])
    assert n == 2400


def _seeds(c):
    idx = range(c["seeds"]["first"], c["seeds"]["first"] + c["seeds"]["n"])
    return {i + o for o in (c.get("train_seed_offsets") or [0]) for i in idx}


def test_new_seed_ranges_avoid_registered():
    """New F2 instances/seeds avoid 0-189 at d32 and 0-59 at d16; F3 training seeds avoid 0-59, 200-209,
    300-359; F1 avoids 0-59; amendment 14 cells do not overlap each other (except E4's shared seeds)."""
    used = {"F1": set(range(60)), "F2": set(range(190)), "F3": set(range(60)) | set(range(200, 210)) | set(range(300, 360))}
    seen = {}
    for k, p in A.CONFIGS.items():
        if k.startswith("E1"):
            continue                                   # E1 deliberately reuses amendment 8's seeds 0-119
        c = yaml.safe_load(open(ROOT / p))
        fam = c.get("family", "F1")
        s = _seeds(c)
        assert not s & used[fam], p
        tag = k.replace("r010_", "").replace("r050_", "")
        for other, (ofam, os_) in seen.items():
            if ofam == fam and other != tag:
                assert not s & os_, (p, other)
        seen[tag] = (fam, s)
    t = yaml.safe_load(open(ROOT / A.E5_CONFIG))["families"]["F2"]
    targets = set(range(t["target_seed_first"], t["target_seed_first"] + t["n_targets"]))
    assert not targets & set().union(*(s for f, s in seen.values() if f == "F2")) and not targets & used["F2"]


def test_e3_uses_amendment12_settings():
    ref = yaml.safe_load(open(ROOT / "configs/baselines_pilot_f2.yaml"))["baselines"]
    for k in ("E3_F2", "E3_F3"):
        assert yaml.safe_load(open(ROOT / A.CONFIGS[k]))["baselines"] == ref


def test_gin_matched_width():
    from dsp.encoders import agent_param_count, matched_width, param_counts
    from dsp.fastdqn import FastGNNDQN
    w = matched_width("gin", 4, 64, 2)
    assert w == 59
    a = FastGNNDQN(node_in_dim=4, hidden_dim=64, lr=1e-4, gamma=0.99, target_update_interval=100, seed=0,
                   device=torch.device("cpu"), n_layers=2, encoder="gin_matched")
    assert a.hidden_dim == 59 and param_counts(a)["total"] == agent_param_count("gin", 4, 59, 2)["total"] == 21713


@pytest.mark.parametrize("kind", ["sage", "gin_matched"])
def test_load_agent_round_trip(tmp_path, kind):
    from dsp.fastdqn import FastGNNDQN
    from dsp.transfer_eval import load_agent
    kw = {} if kind == "sage" else {"encoder": kind}
    a = FastGNNDQN(node_in_dim=4, hidden_dim=64, lr=1e-4, gamma=0.99, target_update_interval=100, seed=7,
                   device=torch.device("cpu"), n_layers=2, **kw)
    cpu = lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()}  # noqa: E731
    w = {"encoder": cpu(a._encoder_raw), "q_head": cpu(a._q_head_raw), "n_layers": 2, "hidden_dim": int(a.hidden_dim),
         "eval_state": {"x": torch.zeros(3, 4)}}
    if kind != "sage":
        w["encoder_kind"] = kind
    p = tmp_path / "w.pt"
    torch.save(w, p)
    b = load_agent(p)
    for m_a, m_b in ((a._encoder_raw, b._encoder_raw), (a._q_head_raw, b._q_head_raw)):
        sa, sb = m_a.state_dict(), m_b.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_transfer_targets_deterministic_and_shared():
    from dsp.transfer_eval import target_states
    c = yaml.safe_load(open(ROOT / "configs/stage_b_f2.yaml"))
    inst = [i for i in json.loads((ROOT / "results/stage_b_f2_bench/instances.json").read_text())["instances"]
            if i["target_diameter"] == 32][0]
    a = target_states(c, inst, 3, 10, [0.5, 1.0], 50)
    b = target_states(c, inst, 3, 10, [0.5, 1.0], 50)
    assert [(k, s) for k, _, s in a] == [(k, s) for k, _, s in b] and len(a) == 3


def test_margin_rule():
    assert A.margin_rule(0.1) == 0.05 and A.margin_rule(0.4) == pytest.approx(0.08) and A.margin_rule(0.9) == 0.10


def test_contrast_floor_and_reading():
    rng = np.random.default_rng(0)
    a = {i: 0.02 + rng.normal(0, 0.01) for i in range(60)}
    b = {i: 0.03 + rng.normal(0, 0.01) for i in range(60)}
    assert A.contrast(a, b, 0.05)["reading"] == "uninformative (floor)"
    a = {i: 0.6 + rng.normal(0, 0.05) for i in range(60)}
    b = {i: 0.3 + rng.normal(0, 0.05) for i in range(60)}
    r = A.contrast(a, b, 0.05)
    assert r["mean"] == pytest.approx(0.3, abs=0.03) and r["reading"].endswith("(exploratory, uncorrected)")
    with pytest.raises(ValueError):
        A.contrast({0: 0.1}, {1: 0.1})


def test_spearman_boot_stratified():
    x = np.arange(40.0)
    r = A._spearman_boot(x, 2 * x + 1, n_boot=200)
    assert r["rho"] == pytest.approx(1.0)
    s = np.repeat([0, 1], 20)
    y = np.concatenate([np.arange(20.0), 100 - np.arange(20.0)])      # rising in one stratum, falling in the other
    assert abs(A._spearman_boot(np.concatenate([np.arange(20.0)] * 2), y, s, n_boot=200)["rho"]) < 1e-9


def test_e7_aggregates_rows():
    rows = {"E9": {(32, "A4_full_route"): {0: {"train_s": 10.0, "demo": {"routes": 5, "final_expert_pool": 100},
                                             "heldout_median_cost_ratio": 1.5, "heldout_reach_rate": 0.5},
                                         1: {"train_s": 20.0, "demo": {"routes": 7, "final_expert_pool": 300},
                                             "heldout_median_cost_ratio": None, "heldout_reach_rate": 0.7}}}}
    # primary reach differs from the rows' final-evaluation heldout_reach_rate: E7 must use the primary one
    reach = {"E9": {(32, "A4_full_route"): {0: 0.2, 1: 0.4}}}
    u = A.e7(rows, {"cells": {}}, reach)["units"]["E9|d32|A4_full_route"]
    assert u == {"n": 2, "source": "amendment 14", "train_s": 15.0, "train_s_median": 15.0, "astar_calls": 6.0,
                 "stored_transitions": 200.0, "median_route_cost_ratio": 1.5, "reach": pytest.approx(0.3)}


def test_e7_includes_registered_defaults_and_tolerates_old_rows():
    rows = {"E9": {(32, "A3_goal_adjacent"): {0: {"train_s": 4.0, "demo": {"routes": 3, "final_expert_pool": 3}}}},
            "default:stage_b_F2_d32": {(32, "A3_goal_adjacent"): {0: {"train_s": 6.0}, 1: {"train_s": 8.0}}}}
    reach = {"E9": {(32, "A3_goal_adjacent"): {0: 0.5}},
             "default:stage_b_F2_d32": {(32, "A3_goal_adjacent"): {0: 0.1, 1: 0.3}}}
    doc = A.e7(rows, {"cells": {}}, reach, defaults={"default:stage_b_F2_d32"})
    d = doc["units"]["default:stage_b_F2_d32|d32|A3_goal_adjacent"]
    assert d["source"] == "registered default" and d["n"] == 2
    assert d["reach"] == pytest.approx(0.2) and d["train_s"] == pytest.approx(7.0)
    assert d["astar_calls"] is None and d["stored_transitions"] is None          # rows without a demo block
    assert doc["units"]["E9|d32|A3_goal_adjacent"]["source"] == "amendment 14"
    assert doc["reach_metric"].startswith("primary")


def test_registered_rows_match_manifest_reach():
    """E7's default rows come from the same manifest-verified units as their primary reach (stage B F2 d16)."""
    from dsp.paper1_a13 import manifest_reach
    m, D, arms, seeds = A.REG["stage_b_F2_d16"]
    rows = A.registered_rows("stage_b_F2_d16")
    reach = manifest_reach(m, D, arms, seeds)
    assert set(rows) == {(D, a) for a in arms}
    for a in arms:
        assert set(rows[(D, a)]) == set(reach[a]) == set(seeds)
        for s in seeds:
            r = rows[(D, a)][s]
            assert r["arm"] == a and "train_s" in r


def test_e6_saves_one_row_per_ball(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    fake = {}
    for R in ("NY", "BAY"):
        insts = [{"seed_index": s, "target_diameter": D,
                  "covariates": {"deg4_share": float(rng.random()), "right_angle_share": float(rng.random())}}
                 for D in (16, 32) for s in range(120)]
        p = tmp_path / f"{R}.json"
        p.write_text(json.dumps({"instances": insts}))
        fake[R] = str(p)
    reach = {(m, D): {arm: {s: (float(rng.random()), {}) for s in range(120)} for arm in (A.A3, A.A4)}
             for m, D in A.A13_T5.values()}
    monkeypatch.setattr(A, "A13_T5_INSTANCES", fake)
    monkeypatch.setattr(A, "manifest_reach", lambda m, D, arms, seeds: reach[(m, D)])
    monkeypatch.setattr(A, "_spearman_boot", lambda x, y, strata=None, **k: {"rho": 0.0, "ci95": [0.0, 0.0]})
    doc, pooled = A.e6()
    balls = doc["balls"]
    assert len(balls) == 4 * 120
    assert {(b["region"], b["d"]) for b in balls} == {(R, D) for R in ("NY", "BAY") for D in (16, 32)}
    b = next(x for x in balls if x["region"] == "BAY" and x["d"] == 32 and x["ball"] == 7)
    m, D = A.A13_T5["BAY32"]
    assert b["reach_A3"] == reach[(m, D)][A.A3][7][0] and b["reach_A4"] == reach[(m, D)][A.A4][7][0]
    assert b["delta"] == pytest.approx(b["reach_A4"] - b["reach_A3"])
    assert set(b) == {"region", "d", "ball", "reach_A3", "reach_A4", "delta", "deg4_share", "right_angle_share"}
    json.dumps(doc)                                                               # serialisable into analysis.json


def test_overlap_check_detects_trained_instances():
    from dsp.transfer_eval import overlap_check
    f = "results/stage_b_f2/instances.json"
    insts = json.loads((ROOT / f).read_text())["instances"][:2]
    assert len(overlap_check(insts, [f])["overlaps"]) >= 2
    f3 = json.loads((ROOT / "results/stage_b_f3/instances.json").read_text())["instances"][:1]
    other = {**f3[0], "graph": {"coords": [[0, 0]], "edges": []}}          # same place, different ball
    assert overlap_check([other], ["results/stage_b_f3/instances.json"])["overlaps"]

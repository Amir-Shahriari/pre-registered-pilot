"""Amendment 11: goal marker (fifth node feature) against a zero-marker control."""
import copy
import json

import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT, arms
from dsp import marker_analysis as ma
from dsp.fastdqn import FastGNNDQN
from dsp.run import seed_indices

DEV = "results/stage_b_f2_bench/instances.json"


def _cfg(path):
    return yaml.safe_load(open(ROOT / path))


def _tiny(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(n_iterations=2, episodes_per_iteration=4)
    cfg["eval"]["checkpoint_every"] = 1
    return cfg


def _dev_inst():
    return next(i for i in json.loads((ROOT / DEV).read_text())["instances"]
                if i["target_diameter"] == 32 and i["seed_index"] == 0)


def _agent(marker, L, seed=3, goal="n0"):
    return FastGNNDQN(node_in_dim=5 if marker else 4, hidden_dim=16, lr=1e-4, gamma=0.99,
                      target_update_interval=100, seed=seed, device=torch.device("cpu"), n_layers=L,
                      goal_marker=marker, marker_goal=goal if marker else None)


class _Data:
    def __init__(self, n=4):
        self.x = torch.arange(n * 4, dtype=torch.float).reshape(n, 4)
        self.node_id_to_idx = {f"n{i}": i for i in range(n)}


# ------------------------------------------------------------ configs
@pytest.mark.parametrize("cond", ["on", "zero"])
@pytest.mark.parametrize("L", [2, 4, 8])
def test_config_differs_from_amendment8_only_where_registered(cond, L):
    new, old = _cfg(f"configs/followup_marker_{cond}_L{L}.yaml"), _cfg(f"configs/followup_depth_f2_L{L}.yaml")
    differ = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
    assert differ == {"name", "design", "results_dir", "model", "save"} | ({"seeds"} if L == 2 else set())
    assert new["model"] == {"n_layers": L, "goal_marker": cond}
    assert new["save"] == {"final_weights": True} and new["instances_file"] == ma.INSTANCES
    assert seed_indices(new, None) == list(range(120))
    arms.check_config(new)


def test_check_config_refuses_a_marker_outside_its_design():
    cfg = _cfg("configs/followup_marker_on_L4.yaml")
    bad = copy.deepcopy(cfg); bad["model"]["goal_marker"] = True
    with pytest.raises(ValueError):
        arms.check_config(bad)
    bad = copy.deepcopy(cfg); bad["design"] = "depth_followup"
    with pytest.raises(ValueError):
        arms.check_config(bad)
    bad = copy.deepcopy(cfg); bad["arms"] = ["A0_cold", "A3_goal_adjacent", "A4_full_route"]
    with pytest.raises(ValueError):
        arms.check_config(bad)


# ------------------------------------------------------------ the marker column
def test_without_marker_the_input_is_data_x_itself():
    d = _Data()
    assert _agent(None, 2).node_features(d) is d.x


def test_marker_column_values():
    d = _Data()
    on = _agent("on", 4, goal="n2").node_features(d)
    zero = _agent("zero", 4, goal="n2").node_features(d)
    assert on.shape == zero.shape == (4, 5)
    assert torch.equal(on[:, :4], d.x) and torch.equal(zero[:, :4], d.x)
    assert on[:, 4].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert zero[:, 4].tolist() == [0.0] * 4


def test_marker_arguments_are_checked():
    with pytest.raises(ValueError):
        _agent("maybe", 2)
    with pytest.raises(ValueError):
        FastGNNDQN(node_in_dim=4, hidden_dim=16, seed=0, device=torch.device("cpu"), goal_marker="on", marker_goal="n0")
    with pytest.raises(ValueError):
        FastGNNDQN(node_in_dim=5, hidden_dim=16, seed=0, device=torch.device("cpu"), goal_marker="on")


@pytest.mark.parametrize("L", [2, 4, 8])
def test_marked_and_control_start_from_identical_weights(L):
    """Same input shape and seed: identical initial encoder, Q head and target networks."""
    a, b = _agent("on", L), _agent("zero", L)
    for x, y in ((a._encoder_raw, b._encoder_raw), (a._q_head_raw, b._q_head_raw),
                 (a.target_encoder, b.target_encoder), (a.target_q_head, b.target_q_head)):
        sx, sy = x.state_dict(), y.state_dict()
        assert sx.keys() == sy.keys() and all(torch.equal(sx[k], sy[k]) for k in sx)
    first = next(iter(a._encoder_raw.parameters()))
    assert 5 in first.shape                                    # the first layer reads 5 features


# ------------------------------------------------------------ runs and saved weights
@pytest.mark.parametrize("L", [2, 8])
def test_runs_save_marked_inputs_and_weights_reproduce_the_live_encoder(L, monkeypatch):
    inst = _dev_inst()
    live = {}
    orig = arms.final_weights

    def spy(agent, g, src, dst, ev):
        w = orig(agent, g, src, dst, ev)
        enc = agent._encoder_raw
        was = enc.training
        enc.eval()
        with torch.no_grad():
            live[agent.goal_marker] = enc(w["eval_state"]["x"], w["eval_state"]["edge_index"]).numpy()
        enc.train(was)
        return w

    monkeypatch.setattr(arms, "final_weights", spy)
    rows = {}
    for cond in ("on", "zero"):
        row = arms.run_arm("A4_full_route", inst, _tiny(_cfg(f"configs/followup_marker_{cond}_L{L}.yaml")),
                           torch.device("cpu"))
        w = row["_weights"]
        x = w["eval_state"]["x"]
        g = w["eval_state"]["node_ids"].index(inst["goal"])
        assert w["goal_marker"] == cond and x.shape[1] == 5
        assert x[:, 4].sum().item() == (1.0 if cond == "on" else 0.0)
        if cond == "on":
            assert x[g, 4].item() == 1.0
        H = ma.encoder_from(w)(x.float(), w["eval_state"]["edge_index"].long()).detach().numpy()
        assert np.allclose(H, live[cond], atol=1e-6)
        assert np.isfinite(ma.unit_kappa(w))
        rows[cond] = row
    assert rows["on"]["eval_state_digest"] == rows["zero"]["eval_state_digest"]   # graph stream unchanged


def test_four_feature_weights_still_load():
    """Amendment 10's saved weights (4 features, no marker key) rebuild through encoder_from."""
    a = _agent(None, 4)
    w = {"encoder": a._encoder_raw.state_dict(), "hidden_dim": 16, "n_layers": 4, "goal": "n0",
         "eval_state": {"x": torch.zeros(3, 4), "edge_index": torch.zeros(2, 0, dtype=torch.long)}}
    ma.encoder_from(w)


# ------------------------------------------------------------ statistics and readings
def _m(slope_on=0.0, slope_zero=0.03, kappa_slope=-0.1, n=120, seed=0, a3=0.15):
    rng = np.random.default_rng(seed)
    x = np.log2(np.array(ma.LAYERS, float)); x -= x.mean()
    base = rng.normal(0.17, 0.1, n)
    m = {}
    for c, sl in (("on", slope_on), ("zero", slope_zero), ("a8", slope_zero)):
        for i, L in enumerate(ma.LAYERS):
            gap = base + sl * x[i] + rng.normal(0, 0.02, n)
            r3 = np.full(n, a3)
            m[(c, L)] = {"reach_A3": r3, "reach_A4": r3 + gap, "gap": gap}
            if c != "a8":
                k = 1.4 + kappa_slope * x[i] + rng.normal(0, 0.05, n)
                m[(c, L)].update(kappa=k, kappa_A3=k, kappa_A4=k)
    return m


def test_readings():
    assert ma.analyse(_m(slope_on=0.0))["primary"]["reading_key"] == "removes"
    assert ma.analyse(_m(slope_on=0.015, slope_zero=0.05))["primary"]["reading_key"] == "reduces"
    assert ma.analyse(_m(slope_on=0.06, slope_zero=0.03))["primary"]["reading_key"] == "widens"
    assert ma.analyse(_m(slope_on=0.03, slope_zero=0.03))["primary"]["reading_key"] == "none"
    assert ma.analyse(_m())["secondary"]["S1"]["reading_key"] == "falls"
    assert ma.analyse(_m(kappa_slope=0.1))["secondary"]["S1"]["reading_key"] == "rises"
    assert ma.analyse(_m(kappa_slope=0.0))["secondary"]["S1"]["reading_key"] == "none"


def test_floor_makes_the_primary_uninformative():
    m = _m(a3=0.0)
    for c in ("on", "zero"):
        for L in ma.LAYERS:
            m[(c, L)]["reach_A4"] = np.zeros(120)
    assert ma.analyse(m)["primary"]["reading_key"] == "uninformative"


def test_summary_renders():
    doc = {"meta": {"analysed_utc": "t", "git_commit": "c"}, **ma.analyse(_m())}
    assert "Primary (H3)" in ma.summary(doc)

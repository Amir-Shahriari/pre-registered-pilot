"""Amendment 12: implementation pilot of RLPD-style and JSRL-style baselines (dsp/baselines.py)."""
import copy
import json

import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT, arms
from dsp import baselines as B
from dsp.demos import DemoBuffer
from dsp.fastdqn import FastGNNDQN
from dsp.instances import build_instance_graph
from dsp.run import seed_indices
from qwarm.replay.expert_replay_buffer import Transition
from qwarm.training.expert_seeding import _compute_transitions

F2 = "configs/baselines_pilot_f2.yaml"
F3 = "configs/baselines_pilot_f3.yaml"
DEV = "results/stage_b_f2_bench/instances.json"


def _cfg(path):
    return yaml.safe_load(open(ROOT / path))


def _dev(cfg_path=F2, D=32):
    cfg = _cfg(cfg_path)
    inst = next(i for i in json.loads((ROOT / DEV).read_text())["instances"]
                if i["target_diameter"] == D and i["seed_index"] == 0)
    cfg["instances"]["master_seed"] = inst["master_seed"]
    return cfg, inst


def _tiny(cfg, it=2, eps=4):
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(n_iterations=it, episodes_per_iteration=eps)
    cfg["eval"]["checkpoint_every"] = 1
    return cfg


def _route(cfg, inst):
    """An A* route on the instance graph after one perturbation, and that graph."""
    from qwarm.oracles.pool import build_oracle_pool
    g = build_instance_graph(cfg, inst)
    astar = build_oracle_pool(g.nodes, g.graph, "classical_only", 0)[0]
    for k in range(1, 20):                  # the first perturbation state in which the goal is reachable
        g.update_graph(iteration=k)
        route = B.guide_route(astar, inst["start"], inst["goal"])
        if route is not None:
            return g, route
    raise AssertionError("no route in 19 states")


def _kw(inst):
    c = inst["calibration"]
    return {"mask_visited": True, "goal_bonus": c["goal_bonus"], "cost_scale": c["cost_scale"]}


# ------------------------------------------------------------ configs
def test_f2_config_differs_from_amendment8_only_where_registered():
    new, old = _cfg(F2), _cfg("configs/followup_depth_f2_L2.yaml")
    differ = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
    assert differ == {"name", "design", "results_dir", "instances_file", "seeds", "arms", "baselines", "save"}
    assert seed_indices(new, None) == list(range(180, 190))
    arms.check_config(new)


def test_f3_config_differs_from_stage_b_only_where_registered():
    new, old = _cfg(F3), _cfg("configs/stage_b_f3.yaml")
    differ = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
    assert differ == {"name", "design", "results_dir", "instances_file", "diameters", "seeds", "arms",
                      "baselines", "profiles", "save"}
    assert new["diameters"] == [16] and seed_indices(new, None) == list(range(200, 210))
    arms.check_config(new)


def test_baseline_arms_only_in_their_design_and_defaults_unchanged():
    cfg = _cfg("configs/followup_depth_f2_L2.yaml")
    bad = copy.deepcopy(cfg); bad["arms"] = bad["arms"] + ["B3_jsrl"]
    with pytest.raises(ValueError):
        arms.check_config(bad)
    assert arms.ARMS[:7] == ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route",
                             "A5_matched_count", "A3_native")
    assert arms.PRIMARY_ARMS == arms.ARMS[:6] and set(arms.BASELINE_ARMS) == set(B.BASELINE_ARMS)


def test_settings_match_the_notes():
    cfg = _cfg(F2)
    assert B.rlpd_settings(cfg) == {"offline_ratio": 0.5, "ensemble_size": 10, "target_subset": 1,
                                    "utd_multiplier": 1.5, "layer_norm": True}
    assert B.jsrl_settings(cfg) == {"n_stages": 10, "ma_horizon": 5, "tolerance": 0.05, "eval_episodes": 1,
                                    "h1_states": 10}
    assert _cfg(F3)["baselines"] == cfg["baselines"]


def test_pilot_instances_are_new():
    f2 = json.loads((ROOT / "results/baselines_pilot_f2/instances.json").read_text())["instances"]
    assert sorted(i["seed_index"] for i in f2) == list(range(180, 190))
    f3 = json.loads((ROOT / "results/baselines_pilot_f3/instances.json").read_text())
    used = {i["geonameid"] for i in json.loads((ROOT / "results/stage_b_f3/instances.json").read_text())["instances"]}
    assert len(f3["instances"]) == 10 and not ({i["geonameid"] for i in f3["instances"]} & used)
    assert all(i["target_diameter"] == 16 for i in f3["instances"])


# ------------------------------------------------------------ RLPD: one-step demonstrations
def test_onestep_labels_rebuild_the_thesis_monte_carlo_labels():
    cfg, inst = _dev()
    g, route = _route(cfg, inst)
    gamma = cfg["train"]["gamma"]
    mc = _compute_transitions(g, route, 1, goal_node=inst["goal"], gamma=gamma, env_kwargs=_kw(inst))
    one = B.onestep_transitions(g, route, 1, inst["goal"], _kw(inst))
    assert len(one) == len(mc) >= 2
    assert [(t.state_node, t.action_node) for t in one] == [(t.state_node, t.action_node) for t in mc]
    G = 0.0
    for t, m in zip(reversed(one), reversed(mc)):      # G_t = r_t + gamma G_{t+1}
        G = t.reward + gamma * G
        assert G == pytest.approx(m.reward, rel=1e-9, abs=1e-9)
    # the goal-entering transition is the thesis one
    assert one[-1].done and mc[-1].done and one[-1].reward == pytest.approx(mc[-1].reward)
    assert all(not t.done for t in one[:-1]) and all(t.is_expert for t in one)


def test_onestep_next_actions_mask_the_route_prefix():
    cfg, inst = _dev()
    g, route = _route(cfg, inst)
    one = B.onestep_transitions(g, route, 1, inst["goal"], _kw(inst))
    for i, t in enumerate(one[:-1]):
        assert t.next_state_node == route[i + 1]
        assert not set(t.valid_next_actions) & set(route[: i + 2])
        assert route[i + 2] in t.valid_next_actions          # the route's own next hop is admissible


def test_onestep_preseed_patch_is_restored():
    import qwarm.training.expert_seeding as es
    orig = es._compute_transitions
    with B.onestep_preseed():
        assert es._compute_transitions is not orig
    assert es._compute_transitions is orig


def test_rlpd_buffer_is_symmetric():
    buf = B.RLPDBuffer("goal_entering", select_seed=1, expert_ratio=0.5, expert_fill=True,
                       rng=np.random.default_rng(0))
    t = lambda e: Transition("a", "b", 0.0, "b", True, [], e, 0, "b")
    buf.expert_pool.extend([t(True)] * 3)
    for _ in range(200):
        buf.add_online_transition(t(False))
    b = buf.sample(64)
    assert sum(x.is_expert for x in b) == 32 and len(b) == 64


# ------------------------------------------------------------ RLPD: agent
def _rlpd(seed=3, E=10, Z=1):
    return B.RLPDGNNDQN(node_in_dim=4, hidden_dim=16, lr=1e-4, gamma=0.99, target_update_interval=100,
                        seed=seed, device=torch.device("cpu"), n_layers=2, ensemble_size=E, target_subset=Z)


def test_rlpd_encoder_equals_the_reference_agents_and_heads_have_layernorm():
    a, ref = _rlpd(), FastGNNDQN(node_in_dim=4, hidden_dim=16, lr=1e-4, gamma=0.99, target_update_interval=100,
                                 seed=3, device=torch.device("cpu"), n_layers=2)
    for (k, v), (k2, v2) in zip(a._encoder_raw.state_dict().items(), ref._encoder_raw.state_dict().items()):
        assert k == k2 and torch.equal(v, v2)
    assert a._q_head_raw.n == 10 and a.imitation_lambda == 0.0
    assert all(isinstance(a._q_head_raw.member(i).norm, torch.nn.LayerNorm) for i in range(10))
    n_opt = sum(p.numel() for gr in a.optimizer.param_groups for p in gr["params"])
    assert n_opt == sum(p.numel() for p in a._encoder_raw.parameters()) + sum(p.numel() for p in a._q_head_raw.parameters())
    # members differ (independent initialisation)
    assert not torch.equal(a._q_head_raw.w1[0], a._q_head_raw.w1[1])


def test_rlpd_q_values_are_the_ensemble_mean():
    a = _rlpd()
    h = torch.randn(5, 16)
    q = a._q_head_raw(h[0], h[1:4], h[4])
    allq = torch.stack([a._q_head_raw.member(i)(h[0], h[1:4], h[4]) for i in range(10)])
    assert torch.allclose(q, allq.mean(0), atol=1e-6)
    # the batched pass equals running each member as a stand-alone LayerNorm head
    x = torch.randn(7, 16)
    allb = a._q_head_raw.all(x[:2].unsqueeze(1).expand(-1, 3, -1), torch.randn(2, 3, 16), x[2:4].unsqueeze(1).expand(-1, 3, -1))
    assert allb.shape == (10, 2, 3)
    hc, ha, hg = torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16)
    feats = torch.cat([hc, ha, hg], dim=-1)
    batched = a._q_head_raw.all(hc, ha, hg)
    for i in range(10):
        assert torch.allclose(batched[i], a._q_head_raw.member(i).mlp(feats), atol=1e-5)


def test_rlpd_update_runs_and_target_subsets_are_fresh():
    cfg, inst = _dev()
    g, route = _route(cfg, inst)
    from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
    data = dynamic_graph_to_pyg(g, device=torch.device("cpu"))
    a = B.RLPDGNNDQN(node_in_dim=4, hidden_dim=16, lr=1e-3, gamma=0.99, target_update_interval=100, seed=3,
                     device=torch.device("cpu"), n_layers=2, ensemble_size=10, target_subset=2)
    batch = B.onestep_transitions(g, route, 1, inst["goal"], _kw(inst))
    before = [p.clone() for p in a._q_head_raw.parameters()]
    losses = [a.learn_from_batch(batch, data) for _ in range(5)]
    assert all(np.isfinite(losses)) and a._step_count == 5
    assert any(not torch.equal(p, q) for p, q in zip(before, a._q_head_raw.parameters()))
    assert all(len(s) == 2 and len(set(s)) == 2 for s in a.subset_log)
    assert len({tuple(s) for s in a.subset_log}) > 1


# ------------------------------------------------------------ JSRL
def test_jsrl_stages_follow_appendix_a4():
    assert B.jsrl_stages(30, 10) == [27, 24, 21, 18, 15, 12, 9, 6, 3, 0]
    assert B.jsrl_stages(16, 10)[-1] == 0 and B.jsrl_stages(16, 10)[0] == 14


def test_jsrl_curriculum_rule():
    c = B.JSRLCurriculum(30, 10, horizon=5, tol=0.05)
    for it in range(4):
        assert not c.record(1.0, it)
    assert c.record(1.0, 4) and c.h == 24                      # first moving average: no previous best
    for it in range(5, 9):
        c.record(0.0, it)
    assert not c.record(1.0, 9) and c.h == 24                 # MA 0.2 < 0.95 x 1.0: stays
    for it in range(10, 14):
        c.record(1.0, it)
    assert c.h == 21 and c.advanced_at == [4, 13]              # MA back to 1.0 at iteration 13
    c2 = B.JSRLCurriculum(10, 2, horizon=1, tol=0.0)
    c2.record(1.0, 0); c2.record(1.0, 1); c2.record(1.0, 2)
    assert c2.h == 0 and c2.i == 1                             # the last stage is kept


def test_jsrl_rollout_follows_the_guide_for_h_steps():
    cfg, inst = _dev()
    g, route = _route(cfg, inst)
    from qwarm.env.pathfinding_env import PathfindingEnv
    from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
    data = dynamic_graph_to_pyg(g, device=torch.device("cpu"))
    agent = FastGNNDQN(node_in_dim=4, hidden_dim=16, lr=1e-4, gamma=0.99, target_update_interval=100, seed=1,
                       device=torch.device("cpu"), n_layers=2)
    agent.encode(data)
    stored = []
    env = PathfindingEnv(g.graph, g.nodes, inst["start"], inst["goal"], max_steps=400, **_kw(inst))
    reached, steps, guided, _ = B._rollout(env, agent, data, inst["start"], inst["goal"], route, 5, 0.0, g,
                                           store=stored.append)
    assert guided == 5 and [t.action_node for t in stored[:5]] == route[1:6]
    assert all(not t.is_expert for t in stored)
    env = PathfindingEnv(g.graph, g.nodes, inst["start"], inst["goal"], max_steps=400, **_kw(inst))
    reached, steps, guided, _ = B._rollout(env, agent, data, inst["start"], inst["goal"], route, 10_000, 0.0, g)
    assert reached == 1 and guided == steps == len(route) - 1     # h beyond the route: the guide solves it


def test_guide_solve_length_restores_the_graph():
    cfg, inst = _dev()
    from qwarm.oracles.pool import build_oracle_pool
    from dsp.evaluate import graph_state_digest
    g1, g2 = build_instance_graph(cfg, inst), build_instance_graph(cfg, inst)
    astar = build_oracle_pool(g1.nodes, g1.graph, "classical_only", 0)[0]
    h1, lens = B.guide_solve_length(g1, astar, inst["start"], inst["goal"], 4)
    assert h1 >= 32 and len(lens) >= 1
    g1.update_graph(iteration=1); g2.update_graph(iteration=1)
    assert graph_state_digest(g1) == graph_state_digest(g2)


# ------------------------------------------------------------ units
@pytest.mark.parametrize("arm", ["B1_rlpd_goal_entering", "B2_rlpd_full_route", "B3_jsrl"])
def test_baseline_unit_runs_with_the_reference_row_layout(arm):
    cfg, inst = _dev()
    cfg = _tiny(cfg)
    row = arms.run_arm(arm, inst, cfg, torch.device("cpu"))
    ref = arms.run_arm("A4_full_route", inst, cfg, torch.device("cpu"))
    assert set(ref) - {"_weights"} <= set(row) - {"_weights"}
    assert row["arm"] == arm and len(row["curve"]) == 2 and 0.0 <= row["heldout_reach_rate"] <= 1.0
    w = row["_weights"]
    assert w["q_head_kind"] == ("thesis" if arm == "B3_jsrl" else "rlpd_ensemble")
    if arm != "B3_jsrl":
        assert row["demo"]["expert_ratio"] == 0.5 and row["demo"]["grad_steps_per_episode"] == 6
        assert row["demo"]["expert_sampled"] > 0
        if arm == "B1_rlpd_goal_entering":
            assert row["demo"]["kept_transitions"] == row["demo"]["routes_reaching_goal"]
    else:
        j = row["jsrl"]
        assert j["stages"] == B.jsrl_stages(j["h1"], 10) and j["h_by_iteration"][0] == j["stages"][0]
        assert row["demo"]["expert_sampled"] == 0


def test_baseline_unit_is_deterministic():
    cfg, inst = _dev()
    cfg = _tiny(cfg, it=2, eps=3)
    drop = lambda r: {k: v for k, v in r.items() if k not in ("train_s", "checkpoint_eval_s", "iter_train_s", "_weights")}
    for arm in ("B2_rlpd_full_route", "B3_jsrl"):
        a = arms.run_arm(arm, inst, cfg, torch.device("cpu"))
        b = arms.run_arm(arm, inst, cfg, torch.device("cpu"))
        assert drop(a) == drop(b)


# ------------------------------------------------------------ the registered summary
def _m(reach_b, cost_b, curve_max=0.5):
    """Synthetic measure() output: A3, A4 and one baseline per cell, 10 seeds."""
    from dsp import baselines_summary as S
    m = {}
    for fam, (_c, _D, seeds) in S.CELLS.items():
        for arm, r, cost in ((S.A3, 0.2, 1.0), (S.A4, 0.3, 1.0), ("B3_jsrl", reach_b[fam], cost_b)):
            m[(fam, arm)] = {"seeds": list(seeds), "primary_reach": {s: r for s in seeds},
                             "curve_mean": [0.0] * 99 + [curve_max if arm == "B3_jsrl" else 0.3],
                             "train_s": {s: 100.0 * cost for s in seeds}, "wall_s": {s: 1.0 for s in seeds},
                             "units_never_above_zero": 0}
    return m


def _cells(missing=()):
    from dsp import baselines_summary as S
    return {fam: ({}, {f"s{s}_{a}": "missing" for s, a in missing if fam == "F2"}) for fam in S.CELLS}


def test_summary_decision_rule():
    from dsp import baselines_summary as S
    doc = S.analyse(_cells(), _m({"F2": 0.05, "F3": 0.15}, 2.5))
    c, d = doc["checks"]["B3_jsrl"], doc["decisions"]["B3_jsrl"]
    assert c["b_learns"] and c["d_not_degenerate"] and c["c_cost_ratio_pooled"] == pytest.approx(2.5)
    assert d["enters_paper1"]
    assert doc["table"]["F2|B3_jsrl"]["diff_vs_A4_mean"] == pytest.approx(-0.25)
    doc = S.analyse(_cells(), _m({"F2": 0.05, "F3": 0.15}, 3.2))
    assert not doc["decisions"]["B3_jsrl"]["enters_paper1"] and "cost" in doc["decisions"]["B3_jsrl"]["reasons"][0]
    doc = S.analyse(_cells(), _m({"F2": 0.05, "F3": 0.10}, 1.0))      # 0.10 is not above 0.10
    assert not doc["checks"]["B3_jsrl"]["b_learns"]
    doc = S.analyse(_cells(), _m({"F2": 0.2, "F3": 0.2}, 1.0, curve_max=0.0))
    assert not doc["checks"]["B3_jsrl"]["d_not_degenerate"]


def test_summary_counts_incomplete_arms():
    from dsp import baselines_summary as S
    m = _m({"F2": 0.2, "F3": 0.2}, 1.0)
    m[("F2", "B3_jsrl")]["seeds"] = list(range(180, 189))
    del m[("F2", "B3_jsrl")]["train_s"][189]
    doc = S.analyse(_cells([(189, "B3_jsrl")]), m)
    assert not doc["checks"]["B3_jsrl"]["a_completes"] and not doc["decisions"]["B3_jsrl"]["enters_paper1"]

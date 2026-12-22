"""Paper 1, workstream W1: margin-weight switch, one-step demonstration labels, the variant arms
A4-1s, A5-1s, A3-m0, A4-m0, and D8 (the goal-entering transition does not depend on the labels).

Dev instances only (results/stage_b_f2_bench, the bench profile's master seed): never a test condition."""
import copy
import json

import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT, arms
from dsp import baselines as B
from dsp.demos import DemoBuffer, preseed_library
from dsp.instances import build_instance_graph
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.oracles.pool import build_oracle_pool
from qwarm.training.expert_seeding import _compute_transitions

CFG = "configs/stage_b_f2.yaml"
DEV = "results/stage_b_f2_bench/instances.json"
CPU = torch.device("cpu")
TIMING = ("train_s", "checkpoint_eval_s", "iter_train_s")


def _dev(D=16, seed=0):
    cfg = yaml.safe_load(open(ROOT / CFG))
    inst = next(i for i in json.loads((ROOT / DEV).read_text())["instances"]
                if i["target_diameter"] == D and i["seed_index"] == seed)
    cfg["instances"]["master_seed"] = inst["master_seed"]
    cfg["train"].update(n_iterations=2, episodes_per_iteration=4)
    return cfg, inst


def _kw(inst):
    c = inst["calibration"]
    return {"mask_visited": True, "goal_bonus": c["goal_bonus"], "cost_scale": c["cost_scale"]}


def _drop(row, also=()):
    return {k: v for k, v in row.items() if k not in TIMING + tuple(also)}


def _library(cfg, inst, labels):
    g = build_instance_graph(cfg, inst)
    T = cfg["train"]
    oracles = build_oracle_pool(g.nodes, g.graph, T["oracle_pool"], 0)
    lib = preseed_library(g, oracles, [(inst["start"], inst["goal"])], T["pre_seed_n_states"],
                          T["pre_seed_k_paths"], T["gamma"], _kw(inst), labels=labels)
    return g, oracles, lib


def _refresh_routes(cfg, inst, n=4):
    """(graph copy, A* route) on the first n training states, as the trainer's refresh sees them."""
    g = build_instance_graph(cfg, inst)
    astar = build_oracle_pool(g.nodes, g.graph, cfg["train"]["oracle_pool"], 0)[0]
    out = []
    for k in range(n):
        cost, path, _ = astar.find_optimized_route(inst["start"], inst["goal"])
        if cost != float("inf") and len(path) >= 2:
            out.append((copy.deepcopy(g), path))
        g.update_graph(iteration=k + 1)
    assert out
    return out


# ------------------------------------------------------------ defaults unchanged
def test_arm_list_and_existing_indices_unchanged():
    assert arms.ARMS[:10] == ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route",
                              "A5_matched_count", "A3_native", "B1_rlpd_goal_entering", "B2_rlpd_full_route",
                              "B3_jsrl")
    assert set(arms.BASELINE_ARMS) == set(B.BASELINE_ARMS) and arms.PRIMARY_ARMS == arms.ARMS[:6]
    assert arms.PAPER1_ARMS == ("A4_full_route_1s", "A5_matched_count_1s", "A3_goal_adjacent_m0",
                                "A4_full_route_m0")
    for a in arms.ARMS[:7]:
        assert arms.arm_settings(a, yaml.safe_load(open(ROOT / CFG))["train"]) == {}


@pytest.mark.parametrize("arm", ["A3_goal_adjacent", "A4_full_route"])
def test_default_row_identical_with_explicit_default_switches(arm):
    """Absent switches vs the same values written out: the rows are equal, and the default row
    carries no new field."""
    cfg, inst = _dev()
    plain = arms.run_arm(arm, inst, copy.deepcopy(cfg), CPU)
    assert "variant" not in plain
    cfg2 = copy.deepcopy(cfg)
    cfg2["train"].update(demo_labels="return", imitation_lambda=1.0, imitation_margin=0.8)
    explicit = arms.run_arm(arm, inst, cfg2, CPU)
    assert explicit["variant"] == {"parent_arm": arm, "demo_labels": "return", "imitation_lambda": 1.0,
                                   "imitation_margin": 0.8, "agent_imitation_lambda": 1.0,
                                   "agent_imitation_margin": 0.8}
    assert _drop(plain) == _drop(explicit, ("variant",))
    assert plain["demo"]["expert_sampled"] > 0


# ------------------------------------------------------------ the switches reach the agent
class _Stop(Exception):
    pass


def _agent_kwargs(monkeypatch, arm, train_extra=None):
    seen = {}

    def spy(*a, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(arms, "FastGNNDQN", spy)
    cfg, inst = _dev()
    cfg["train"].update(train_extra or {})
    with pytest.raises(_Stop):
        arms.run_arm(arm, inst, cfg, CPU)
    return seen


def test_imitation_switches_reach_the_agent(monkeypatch):
    kw = _agent_kwargs(monkeypatch, "A4_full_route")
    assert "imitation_lambda" not in kw and "imitation_margin" not in kw        # thesis defaults
    kw = _agent_kwargs(monkeypatch, "A4_full_route", {"imitation_lambda": 0.5, "imitation_margin": 0.2})
    assert kw["imitation_lambda"] == 0.5 and kw["imitation_margin"] == 0.2
    kw = _agent_kwargs(monkeypatch, "A3_goal_adjacent_m0")
    assert kw["imitation_lambda"] == 0.0 and "imitation_margin" not in kw
    kw = _agent_kwargs(monkeypatch, "A4_full_route_m0", {"imitation_lambda": 2.0})
    assert kw["imitation_lambda"] == 0.0                                       # the arm's own setting wins
    kw = _agent_kwargs(monkeypatch, "A4_full_route_1s")
    assert "imitation_lambda" not in kw


def test_switch_values_checked():
    with pytest.raises(ValueError):
        arms.arm_settings("A4_full_route", {"demo_labels": "mc"})
    with pytest.raises(ValueError):
        arms.arm_settings("A4_full_route", {"imitation_lambda": -1})
    with pytest.raises(ValueError):
        DemoBuffer("full", select_seed=0, labels="mc")


# ------------------------------------------------------------ one-step labels
def test_onestep_refresh_route_is_amendment12s_conversion():
    cfg, inst = _dev()
    gamma = cfg["train"]["gamma"]
    for g, route in _refresh_routes(cfg, inst):
        one = DemoBuffer("full", select_seed=0, labels="onestep", expert_ratio=0.3)
        one.add_expert_path(g, PathfindingEnv, route, 1, goal_node=inst["goal"], gamma=gamma, env_kwargs=_kw(inst))
        ret = DemoBuffer("full", select_seed=0, expert_ratio=0.3)
        ret.add_expert_path(g, PathfindingEnv, route, 1, goal_node=inst["goal"], gamma=gamma, env_kwargs=_kw(inst))
        o, r = list(one.expert_pool), list(ret.expert_pool)
        assert o == B.onestep_transitions(g, route, 1, inst["goal"], _kw(inst))
        assert [(t.state_node, t.action_node) for t in o] == [(t.state_node, t.action_node) for t in r]
        G = 0.0
        for t, m in zip(reversed(o), reversed(r)):                    # MC return rebuilt from one-step
            G = t.reward + gamma * G
            assert G == pytest.approx(m.reward, rel=1e-9, abs=1e-9)
        for i, t in enumerate(o):
            last = t.action_node == inst["goal"]
            assert t.done == last and t.next_state_node == t.action_node and t.is_expert
            if not last:                                              # bootstrapped: next actions present
                assert route[i + 2] in t.valid_next_actions
                assert not set(t.valid_next_actions) & set(route[: i + 2])


def test_onestep_preseed_library_same_routes_onestep_labels():
    import qwarm.training.expert_seeding as es
    cfg, inst = _dev()
    gamma = cfg["train"]["gamma"]
    orig = es._compute_transitions
    _, _, mc = _library(cfg, inst, "return")
    _, _, one = _library(cfg, inst, "onestep")
    assert es._compute_transitions is orig                        # the conversion patch is restored
    assert [(e["path"], e["state"], e["oracle"]) for e in one] == [(e["path"], e["state"], e["oracle"]) for e in mc]
    for e1, em in zip(one, mc):
        o, r = e1["transitions"], em["transitions"]
        assert [(t.state_node, t.action_node) for t in o] == [(t.state_node, t.action_node) for t in r]
        assert all(t.done == (t.action_node == inst["goal"]) for t in o)
        G = 0.0
        for t, m in zip(reversed(o), reversed(r)):
            G = t.reward + gamma * G
            assert G == pytest.approx(m.reward, rel=1e-9, abs=1e-9)


def test_a5_onestep_draws_the_same_transition_per_route():
    cfg, inst = _dev()
    _, _, mc = _library(cfg, inst, "return")
    _, _, one = _library(cfg, inst, "onestep")
    b5 = DemoBuffer("random_nonfinal", select_seed=7, expert_ratio=0.3)
    b5s = DemoBuffer("random_nonfinal", select_seed=7, expert_ratio=0.3, labels="onestep")
    for em, e1 in zip(mc, one):
        b5.add_route(em["transitions"], "preseed")
        b5s.add_route(e1["transitions"], "preseed")
    assert [(t.state_node, t.action_node) for t in b5.expert_pool] == \
           [(t.state_node, t.action_node) for t in b5s.expert_pool]
    assert b5.counts == b5s.counts and len(b5.expert_pool) > 0
    assert not any(t.done for t in b5s.expert_pool) and all(t.done for t in b5.expert_pool)


# ------------------------------------------------------------ the new arms
def test_new_arms_only_in_the_paper1_design():
    cfg = yaml.safe_load(open(ROOT / CFG))
    arms.check_config(cfg)
    for a in arms.PAPER1_ARMS:
        bad = copy.deepcopy(cfg); bad["arms"] = bad["arms"] + [a]
        with pytest.raises(ValueError, match="paper1"):
            arms.check_config(bad)
    ok = copy.deepcopy(cfg); ok["design"] = "paper1"; ok["arms"] = list(arms.PAPER1_ARMS)
    ok["required_arms"] = list(ok["arms"])          # amendment 13: a paper1 config names its arms
    arms.check_config(ok)
    ok["arms"] = list(arms.PAPER1_ARMS) + ["A3_goal_adjacent", "A4_full_route", "A5_matched_count"]
    ok["required_arms"] = list(ok["arms"])
    arms.check_config(ok)
    b3 = copy.deepcopy(ok); b3["arms"] = b3["arms"] + ["B3_jsrl"]; b3["required_arms"] = list(b3["arms"])
    arms.check_config(b3)                       # amendment 14 (E3): B arms allowed in the paper1 design
    bad = copy.deepcopy(ok); bad["train"]["demo_labels"] = "mc"
    with pytest.raises(ValueError):
        arms.check_config(bad)
    assert arms.REQUIRED_ARMS["paper1"] == ()


@pytest.mark.parametrize("arm", ["A4_full_route_1s", "A5_matched_count_1s", "A3_goal_adjacent_m0",
                                 "A4_full_route_m0"])
def test_variant_uses_its_parents_routes_and_streams(arm):
    cfg, inst = _dev()
    cfg["design"] = "paper1"
    parent = arms.VARIANTS[arm][0]
    row = arms.run_arm(arm, inst, copy.deepcopy(cfg), CPU)
    ref = arms.run_arm(parent, inst, copy.deepcopy(cfg), CPU)
    assert row["arm"] == arm and row["variant"]["parent_arm"] == parent
    assert set(row) - {"variant"} == set(ref)
    same = ("routes", "routes_reaching_goal", "route_transitions", "kept_transitions", "kept_preseed",
            "kept_refresh", "preseed_routes", "preseed_states", "final_expert_pool", "expert_ratio",
            "expert_fill", "batches_sampled")      # expert_sampled follows the online pool, i.e. behaviour
    assert {k: row["demo"][k] for k in same} == {k: ref["demo"][k] for k in same}
    assert row["seed"] == ref["seed"] and row["eval_state_digest"] == ref["eval_state_digest"]
    assert row["final_state_digest"] == ref["final_state_digest"]
    if arm.endswith("_m0"):
        assert row["variant"]["agent_imitation_lambda"] == 0.0
    else:
        assert row["variant"]["demo_labels"] == "onestep" and row["variant"]["agent_imitation_lambda"] == 1.0


# ------------------------------------------------------------ D8
def _fields(t):
    return (t.state_node, t.action_node, t.reward, t.done, t.next_state_node, tuple(t.valid_next_actions))


def d8_table(cfg, inst) -> list[dict]:
    """A3's stored transition for every solver route (pre-seed library and refresh routes) under
    return labels and one-step labels, side by side."""
    _, _, mc = _library(cfg, inst, "return")
    _, _, one = _library(cfg, inst, "onestep")
    pairs = [("preseed", em["transitions"], e1["transitions"]) for em, e1 in zip(mc, one)]
    for g, route in _refresh_routes(cfg, inst):
        pairs.append(("refresh", _compute_transitions(g, route, 1, inst["goal"], cfg["train"]["gamma"], _kw(inst)),
                      B.onestep_transitions(g, route, 1, inst["goal"], _kw(inst))))
    rows = []
    for phase, r, o in pairs:
        a = DemoBuffer("goal_entering", select_seed=0, expert_ratio=0.3)
        b = DemoBuffer("goal_entering", select_seed=0, expert_ratio=0.3, labels="onestep")
        a.add_route(r, phase); b.add_route(o, phase)
        (ta,), (tb,) = list(a.expert_pool), list(b.expert_pool)
        rows.append({"phase": phase, "hops": len(r), "return": _fields(ta), "onestep": _fields(tb),
                     "one_step_reward": o[-1].reward, "identical": ta == tb})
    return rows


def test_d8_goal_entering_transition_identical_under_both_labels(capsys):
    cfg, inst = _dev()
    rows = d8_table(cfg, inst)
    assert len(rows) >= 2 and any(r["phase"] == "refresh" for r in rows)
    for r in rows:
        assert r["identical"] and r["return"] == r["onestep"]
        assert r["return"][2] == r["one_step_reward"] and r["return"][3] is True      # G_T = r_T, done
        assert r["return"][1] == r["return"][4] == inst["goal"] and r["return"][5] == ()
    with capsys.disabled():
        print("\nD8: A3 stored transition, return labels vs one-step labels (dev instance F2 D16 seed 0)")
        print(f"{'phase':8} {'hops':>4} {'state':>8} {'action':>8} {'label_ret':>12} {'label_1s':>12} "
              f"{'done':>5} {'next':>8} identical")
        for r in rows:
            a, b = r["return"], r["onestep"]
            print(f"{r['phase']:8} {r['hops']:>4} {a[0]:>8} {a[1]:>8} {a[2]:>12.6f} {b[2]:>12.6f} "
                  f"{str(a[3] and b[3]):>5} {a[4]:>8} {r['identical']}")


def test_d8_a3_unit_identical_under_onestep_labels():
    """The whole A3 unit: one-step labels change nothing (same pool, same batches, same row)."""
    cfg, inst = _dev()
    ret = arms.run_arm("A3_goal_adjacent", inst, copy.deepcopy(cfg), CPU)
    cfg1 = copy.deepcopy(cfg); cfg1["train"]["demo_labels"] = "onestep"
    one = arms.run_arm("A3_goal_adjacent", inst, cfg1, CPU)
    assert one["variant"]["demo_labels"] == "onestep"
    assert _drop(ret) == _drop(one, ("variant",))

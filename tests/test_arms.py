"""The arms: demonstration content, nesting, shared conditions, thesis equivalence."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

import dsp  # noqa: F401
from dsp import ROOT, arms
from dsp.demos import DemoBuffer, preseed_library, select_route
from dsp.instances import build_instance_graph, make_instance
from dsp.reward import calibrate
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.oracles.pool import build_oracle_pool
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer, Transition
from qwarm.training.train_gnn_dqn import train_gnn_dqn

CFG = yaml.safe_load(open(ROOT / "configs" / "stage_a.yaml"))


def _tiny_cfg() -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["instances"]["master_seed"] = 31337          # test instances, never the experiment's
    cfg["train"].update(n_iterations=2, episodes_per_iteration=3, n_pretrain=20)
    cfg["eval"]["n_heldout_starts"] = 10
    return cfg


def _inst(cfg: dict, D: int = 16, i: int = 0) -> dict:
    inst = make_instance(cfg, i, D)
    R = cfg["reward"]
    inst["calibration"] = calibrate(build_instance_graph(cfg, inst), R["beta"], R["calib_paths"],
                                    R["calib_rng_seed"])
    return inst


def _route(n: int, goal: str = "G", reach: bool = True) -> list[Transition]:
    nodes = [f"N{i}" for i in range(n)] + [goal if reach else "X"]
    return [Transition(nodes[i], nodes[i + 1], float(-i), nodes[i + 1], True, [], True, 0, goal)
            for i in range(n)]


def test_selection_rules():
    rng = np.random.default_rng(0)
    r = _route(6)
    assert select_route(r, "full", rng) == r
    assert select_route(r, "goal_entering", rng) == [r[-1]] and r[-1].action_node == "G"
    for _ in range(50):
        (t,) = select_route(r, "random_nonfinal", rng)
        assert t in r[:-1] and t.action_node != "G"       # label untouched: same object
    truncated = _route(4, reach=False)
    assert select_route(truncated, "goal_entering", rng) == []
    assert select_route(truncated, "random_nonfinal", rng) == []
    assert select_route(truncated, "full", rng) == truncated
    with pytest.raises(ValueError):
        select_route(_route(1), "random_nonfinal", rng)


def test_a3_a5_nested_in_a4_and_count_matched_on_a_real_library():
    cfg = _tiny_cfg()
    inst = _inst(cfg, 32)
    g = build_instance_graph(cfg, inst)
    T = cfg["train"]
    ek = {"mask_visited": True, **{k: inst["calibration"][k] for k in ("goal_bonus", "cost_scale")}}
    oracles = build_oracle_pool(g.nodes, g.graph, "classical_only", 0)
    lib = preseed_library(g, oracles, [(inst["start"], inst["goal"])], T["pre_seed_n_states"],
                          T["pre_seed_k_paths"], T["gamma"], ek)
    assert len(lib) >= 3
    bufs = {m: DemoBuffer(m, select_seed=5, expert_ratio=0.3) for m in ("full", "goal_entering", "random_nonfinal")}
    for e in lib:
        for b in bufs.values():
            b.add_route(e["transitions"], "preseed")
    full = [id(t) for t in bufs["full"].expert_pool]
    for m in ("goal_entering", "random_nonfinal"):
        assert all(id(t) in full for t in bufs[m].expert_pool)               # nested in A4
    n_goal = sum(e["transitions"][-1].action_node == inst["goal"] for e in lib)
    assert len(bufs["goal_entering"].expert_pool) == len(bufs["random_nonfinal"].expert_pool) == n_goal
    assert all(t.action_node == inst["goal"] for t in bufs["goal_entering"].expert_pool)
    assert not any(t.action_node == inst["goal"] for t in bufs["random_nonfinal"].expert_pool)
    assert len(bufs["full"].expert_pool) == sum(len(e["transitions"]) for e in lib)


@pytest.mark.parametrize("fill", [False, True])
def test_every_arm_gets_the_same_conditions(monkeypatch, fill):
    """Structural: mask on, no adjacency goal-adjacent block, trainer pre-seed off, HER only in
    A1, ratio 0.30 for the persistent arms, the expert_fill setting only for A3/A4/A5 (never
    A3_native), same seed, query, budget, epsilon schedule; checkpoint hook attached."""
    cfg = _tiny_cfg()
    cfg["train"]["expert_fill"] = fill
    inst = _inst(cfg)
    seen = {}

    def fake_train(g, env_class, agent, buf, oracles, queries, **kw):
        seen[cur] = dict(kw, ratio=buf.expert_ratio, n_oracles=len(oracles), queries=queries,
                         pool=len(buf.expert_pool), selection=buf.selection, fill=buf.expert_fill)
        return {"goal_reach_rate": [0.0] * kw["n_iterations"]}

    monkeypatch.setattr(arms, "train_gnn_dqn", fake_train)
    monkeypatch.setattr(arms.pa, "pretrain_dqfd", lambda *a, **k: {"pretrain_steps": 0})
    for cur in arms.ARMS:
        arms.run_arm(cur, inst, cfg, __import__("torch").device("cpu"))
    for arm, kw in seen.items():
        assert kw["env_kwargs"]["mask_visited"] is True
        assert kw["goal_adjacent_seeding"] is False and kw["pre_seed_n_states"] == 0
        assert kw["seed"] == inst["seed_index"] and kw["queries"] == [(inst["start"], inst["goal"])]
        assert kw["n_iterations"] == 2 and kw["episodes_per_iteration"] == 3
        assert kw["epsilon_decay_iterations"] == 10 and callable(kw["iteration_callback"])
        assert kw["her_k"] == (4 if arm == "A1_her" else 0)
        persistent = arm in arms.SELECTION
        assert kw["ratio"] == (0.30 if persistent else 0.0)
        assert kw["re_seed_experts_each_iteration"] is persistent and (kw["n_oracles"] > 0) == persistent
        assert (kw["pool"] > 0) == persistent                  # A2's pool is emptied before RL
        assert kw["fill"] == (fill and arm in arms.FILL_ARMS)
    assert seen["A3_native"]["fill"] is False and seen["A3_native"]["selection"] == "goal_entering"
    assert {seen[a]["selection"] for a in arms.SELECTION} == {"goal_entering", "full", "random_nonfinal"}


def test_a4_equals_thesis_pdr_without_the_adjacency_block():
    """A4's route path (library pre-seeded outside the trainer, refresh through DemoBuffer)
    reproduces the thesis trainer's own PDR path with goal_adjacent_seeding=False exactly."""
    cfg = _tiny_cfg()
    inst = _inst(cfg)
    T = cfg["train"]
    ek = {"mask_visited": True, **{k: inst["calibration"][k] for k in ("goal_bonus", "cost_scale")}}
    q = [(inst["start"], inst["goal"])]
    common = dict(n_iterations=2, episodes_per_iteration=3, grad_steps_per_episode=4, batch_size=64,
                  seed=0, pre_seed_k_paths=3, gamma=T["gamma"], env_kwargs=ek)
    out = {}
    for path in ("thesis", "a4"):
        g = build_instance_graph(cfg, inst)
        agent = GNNDQN(node_in_dim=4, hidden_dim=64, gamma=T["gamma"], seed=0, device="cpu")
        oracles = build_oracle_pool(g.nodes, g.graph, "classical_only", 0)
        log: list = []
        if path == "thesis":
            buf = ExpertReplayBuffer(expert_ratio=0.3, rng=np.random.default_rng(0))
            train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, q, pre_seed_n_states=3,
                          goal_adjacent_seeding=False, episode_log=log, **common)
        else:
            buf = DemoBuffer("full", select_seed=1, expert_ratio=0.3, rng=np.random.default_rng(0))
            for e in preseed_library(g, oracles, q, 3, 3, T["gamma"], ek):
                buf.add_route(e["transitions"], "preseed")
            train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, q, pre_seed_n_states=0,
                          goal_adjacent_seeding=False, episode_log=log, **common)
        out[path] = ([(t.state_node, t.action_node, t.reward, t.iteration_added) for t in buf.expert_pool],
                     log, [p.detach().clone() for p in agent._encoder_raw.parameters()])
    assert out["a4"][0] == out["thesis"][0] and len(out["a4"][0]) > 0
    assert out["a4"][1] == out["thesis"][1]
    for a, b in zip(out["a4"][2], out["thesis"][2]):
        assert (a == b).all()


@pytest.mark.slow
def test_all_arms_end_to_end_tiny_budget():
    import torch
    cfg = _tiny_cfg()
    inst = _inst(cfg)
    rows = {a: arms.run_arm(a, inst, cfg, torch.device("cpu")) for a in arms.ARMS}
    digests = {(r["final_state_digest"], r["eval_state_digest"]) for r in rows.values()}
    assert len(digests) == 1                       # every arm trained and was evaluated on the same graph states
    starts = {tuple(h["start"] for h in r["heldout"]) for r in rows.values()}
    assert len(starts) == 1                        # same held-out starts
    for a, r in rows.items():
        assert r["heldout_n"] == 10 and r["device_used"] == "cpu"
        assert all(h["solvable"] for h in r["heldout"]) and r["eval_state_redraws"] >= 0
        assert len(r["train_reach_episodes"]) == 6
        d = r["demo"]
        if a in ("A0_cold", "A1_her"):
            assert d["expert_sampled"] == 0 and d["kept_transitions"] == 0
        if a == "A2_pretrain_once":
            assert d["pretrain_pool"] > 0 and d["final_expert_pool"] == 0 and d["expert_sampled"] == 0
    a3, a4, a5 = rows["A3_goal_adjacent"]["demo"], rows["A4_full_route"]["demo"], rows["A5_matched_count"]["demo"]
    assert a3["routes"] == a4["routes"] == a5["routes"]
    assert a3["kept_transitions"] == a5["kept_transitions"] == a3["routes_reaching_goal"]
    assert a4["kept_transitions"] == a4["route_transitions"] > a3["kept_transitions"]
    assert rows["A2_pretrain_once"]["demo"]["pretrain_pool"] == a4["kept_preseed"]
    nat = rows["A3_native"]["demo"]
    assert nat["kept_transitions"] == a3["kept_transitions"] and nat["routes"] == a3["routes"]
    assert nat["expert_fill"] is False and a3["expert_fill"] is True
    # a pool under 19: the fill gives at least 19 expert slots per batch, the thesis sampler at most the pool
    assert a3["batches_sampled"] > 0 and nat["batches_sampled"] > 0
    assert a3["expert_sampled"] >= 19 * a3["batches_sampled"]
    assert nat["expert_sampled"] <= nat["final_expert_pool"] * nat["batches_sampled"]


def test_preseed_extends_only_when_the_thesis_library_is_empty():
    """Dev instance d = 32, seed 3: the corner goal is cut off in perturbation states 1-4, so the
    thesis 3-state library is empty; the extension takes the smallest n that yields a route. On a
    normal instance the library is the thesis one (n = 3, same routes)."""
    import json
    from qwarm.oracles.pool import build_oracle_pool
    cfg = copy.deepcopy(CFG)
    cfg["instances"]["master_seed"] = 99991122
    insts = json.load(open(ROOT / "results" / "dev" / "instances.json"))["instances"]
    T = cfg["train"]
    for D, seed, n_expected in ((32, 3, 5), (16, 0, 3)):
        inst = [i for i in insts if i["target_diameter"] == D and i["seed_index"] == seed][0]
        g = build_instance_graph(cfg, inst)
        ek = {"mask_visited": True, **{k: inst["calibration"][k] for k in ("goal_bonus", "cost_scale")}}
        oracles = build_oracle_pool(g.nodes, g.graph, "classical_only", seed)
        q = [(inst["start"], inst["goal"])]
        before = g.save_state()
        lib, n = arms.preseed_routes(g, oracles, q, T, 3, ek)
        assert n == n_expected and len(lib) > 0
        assert g.save_state()["rng_state"] == before["rng_state"]          # graph stream untouched
        thesis = preseed_library(g, oracles, q, 3, 3, T["gamma"], ek)
        if n_expected == 3:
            assert [e["path"] for e in lib] == [e["path"] for e in thesis]
        else:
            assert thesis == []

"""Checkpoint evaluation and the epsilon schedule that makes a learning curve exact.

1. Checkpoints are observational: training with them is bit-identical to training without.
2. With train.epsilon_decay_iterations fixed, the checkpoint after k iterations of a longer run
   equals the final evaluation of a k-iteration run, so the dev learning curve is the result
   of every shorter budget, not an approximation of it.
3. epsilon_decay_iterations=None is the thesis schedule.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

import dsp  # noqa: F401
from dsp import arms
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
from qwarm.training.train_gnn_dqn import train_gnn_dqn
from dsp.instances import build_instance_graph
from tests.test_arms import _inst, _tiny_cfg

CPU = torch.device("cpu")
VOLATILE = ("train_s", "checkpoint_eval_s", "iter_train_s", "curve")


def _cfg(n_iter: int, every: int, decay: int | None = 2) -> dict:
    cfg = _tiny_cfg()
    cfg["train"].update(n_iterations=n_iter, epsilon_decay_iterations=decay)
    cfg["eval"]["checkpoint_every"] = every
    return cfg


@pytest.mark.parametrize("arm", ["A1_her", "A4_full_route", "A3_native"])
def test_checkpoints_leave_training_bit_identical(arm):
    inst = _inst(_tiny_cfg())
    plain = arms.run_arm(arm, inst, _cfg(3, 0), CPU)
    ckpt = arms.run_arm(arm, inst, _cfg(3, 1), CPU)
    assert [c["iterations"] for c in plain["curve"]] == [3]
    assert [c["iterations"] for c in ckpt["curve"]] == [1, 2, 3]
    assert ckpt["curve"][-1] == plain["curve"][-1]
    for k in plain:
        if k not in VOLATILE:
            assert ckpt[k] == plain[k], k


@pytest.mark.parametrize("arm", ["A0_cold", "A2_pretrain_once", "A4_full_route", "A5_matched_count"])
def test_checkpoint_after_k_iterations_is_a_k_iteration_run(arm):
    inst = _inst(_tiny_cfg())
    long = arms.run_arm(arm, inst, _cfg(4, 1), CPU)
    for k in (2, 3):
        short = arms.run_arm(arm, inst, _cfg(k, 0), CPU)
        (ck,) = [c for c in long["curve"] if c["iterations"] == k]
        assert ck == short["curve"][-1]
        assert ck["heldout_reach_rate"] == short["heldout_reach_rate"]
        n_ep = k * _tiny_cfg()["train"]["episodes_per_iteration"]
        assert long["train_reach_episodes"][:n_ep] == short["train_reach_episodes"]
        assert long["train_reach_by_iteration"][:k] == short["train_reach_by_iteration"]


def test_checkpoint_states_are_shared_across_arms():
    inst = _inst(_tiny_cfg())
    curves = {a: arms.run_arm(a, inst, _cfg(3, 1), CPU)["curve"] for a in ("A0_cold", "A3_goal_adjacent")}
    for c0, c3 in zip(curves["A0_cold"], curves["A3_goal_adjacent"]):
        assert c0["iterations"] == c3["iterations"]
        assert c0["eval_state_digest"] == c3["eval_state_digest"]
        assert c0["heldout_starts"] == c3["heldout_starts"]
        assert c0["dijkstra_cost"] == c3["dijkstra_cost"]


def _epsilons(tmp_path, n_iter: int, decay: int | None) -> list[float]:
    cfg = _tiny_cfg()
    inst = _inst(cfg)
    g = build_instance_graph(cfg, inst)
    agent = GNNDQN(node_in_dim=4, hidden_dim=16, gamma=0.99, seed=0, device="cpu")
    buf = ExpertReplayBuffer(expert_ratio=0.0, rng=np.random.default_rng(0))
    d = tmp_path / f"t{n_iter}_{decay}"
    train_gnn_dqn(g, PathfindingEnv, agent, buf, [], [(inst["start"], inst["goal"])],
                  n_iterations=n_iter, episodes_per_iteration=1, batch_size=10_000, seed=0,
                  pre_seed_n_states=0, trace_dir=d, epsilon_decay_iterations=decay,
                  env_kwargs={"mask_visited": True})
    return [json.loads(x)["epsilon"] for x in open(d / "episodes.jsonl")]


def test_epsilon_schedule(tmp_path):
    thesis = _epsilons(tmp_path, 4, None)
    assert thesis == pytest.approx([0.40, 0.40 - 0.35 / 3, 0.40 - 0.70 / 3, 0.05])
    assert _epsilons(tmp_path, 4, 4) == thesis                    # decay over the budget = thesis
    assert _epsilons(tmp_path, 5, 2) == pytest.approx([0.40, 0.05, 0.05, 0.05, 0.05])
    assert _epsilons(tmp_path, 6, 4)[:4] == thesis                # longer budget: same start, then held
    assert _epsilons(tmp_path, 6, 4)[4:] == pytest.approx([0.05, 0.05])


def test_config_runs_a3_native_only_at_32_and_48():
    cfg = copy.deepcopy(_tiny_cfg())
    arms.check_config(cfg)
    assert [D for D in cfg["diameters"] if arms.arm_runs_at(cfg, "A3_native", D)] == [32, 48]
    assert all(arms.arm_runs_at(cfg, a, D) for a in arms.PRIMARY_ARMS for D in cfg["diameters"])
    bad = copy.deepcopy(cfg)
    bad["arm_diameters"]["A3_native"] = [33]
    with pytest.raises(ValueError):
        arms.check_config(bad)

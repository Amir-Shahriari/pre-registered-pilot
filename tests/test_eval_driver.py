"""Evaluator against the thesis evaluator; result files carry the full stack; experiment guard."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import dsp  # noqa: F401
import run_sweep_50x50 as base
from dsp import run
from dsp.evaluate import evaluate_queries
from dsp.fastdqn import FastGNNDQN
from dsp.graphs import GRID_DEFAULTS, build_f1
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from tests.test_arms import _inst, _tiny_cfg


def test_evaluator_matches_thesis_dual_budget():
    g = build_f1(GRID_DEFAULTS, 21, 40)
    g.update_graph(iteration=4)
    agent = FastGNNDQN(node_in_dim=4, hidden_dim=64, gamma=0.99, seed=2, device="cpu")
    rng = np.random.default_rng(3)
    ids = [n for n in g.nodes if g.nodes[n]["active"]]
    qs = [(str(rng.choice(ids)), str(rng.choice(ids))) for _ in range(40)]
    qs = [(s, d) for s, d in qs if s != d]
    mine = evaluate_queries(agent, g, qs, [300, 1000])
    data = dynamic_graph_to_pyg(g, device="cpu")
    for (s, d), r in zip(qs, mine):
        ref = base._eval_dual_budget(agent, g, s, d, data)
        for b in (300, 1000):
            assert r[f"reach_{b}"] == ref[b]["strict"]
            if ref[b]["strict"]:
                assert r["cost"] == pytest.approx(ref[b]["cost"], rel=1e-12)
        dij = base._dijkstra(g.graph, g.nodes, s, d)
        assert (r["dijkstra_cost"] is None) == (not np.isfinite(dij))
        if r["dijkstra_cost"] is not None:
            assert r["dijkstra_cost"] == pytest.approx(dij, rel=1e-12)


def test_experiment_refused_without_preregistration(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="no pre-registration"):
        run.check_preregistered()
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "pilot.yaml").write_text("x: 1\n")
    (tmp_path / "prereg" / "SHA256SUMS").write_text("0" * 64 + "  prereg/pilot.yaml\n")
    with pytest.raises(SystemExit, match="differs from its pre-registered hash"):
        run.check_preregistered()


def test_experiment_needs_config_and_instances_registered(tmp_path, monkeypatch):
    from dsp import stack
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(stack, "_git", lambda *a: "")            # pretend everything is committed
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "pilot.yaml").write_bytes(b"x: 1\n")
    h = stack.sha256_file(tmp_path / "prereg" / "pilot.yaml")
    (tmp_path / "prereg" / "SHA256SUMS").write_bytes(f"{h}  prereg/pilot.yaml\n".encode())
    assert run.check_preregistered(("prereg/pilot.yaml",)) == {"prereg/pilot.yaml": h}
    with pytest.raises(SystemExit, match="not covered by the pre-registration"):
        run.check_preregistered(("prereg/pilot.yaml", "configs/stage_a.yaml"))


def test_profiles_never_touch_the_experiment_instances():
    cfg, _ = run.load_config(run.CONFIG, None)
    for prof in ("smoke", "dev", "bench"):
        pc, ov = run.load_config(run.CONFIG, prof)
        assert pc["instances"]["master_seed"] != cfg["instances"]["master_seed"]
        assert ov["instances.master_seed"] == pc["instances"]["master_seed"]
        assert ov["seeds"] == run.seed_indices(pc, prof)
    dev, _ = run.load_config(run.CONFIG, "dev")
    assert dev["eval"]["checkpoint_every"] == 1 and dev["train"]["n_iterations"] == 60
    # amendment 1 (prereg/amendments/2026-11-22_seeds60_budget100.md): 60 seeds, 100 iterations
    assert run.seed_indices(cfg, None) == list(range(60)) and cfg["train"]["n_iterations"] == 100


@pytest.mark.slow
def test_unit_file_records_stack_device_and_seed(tmp_path):
    cfg = _tiny_cfg()
    inst = _inst(cfg)
    run._init_worker(1, "cpu")
    out = tmp_path / "u.json"
    run._work((cfg, {}, "cfgsha", inst, "A3_goal_adjacent", str(out), "smoke", None))
    u = json.load(open(out))
    st = u["stack"]
    for k in ("git_commit", "git_dirty", "python", "packages", "env_lock_sha256", "device",
              "torch", "torch_cuda_build", "device_name", "seeds", "torch_threads", "thread_env"):
        assert k in st, k
    assert st["device"] == "cpu" and st["seeds"] == [inst["seed_index"]] and st["torch_threads"] == 1
    assert u["row"]["device_used"] == "cpu" and u["config_sha256"] == "cfgsha"
    assert u["instance"]["diameter"] == u["row"]["diameter"] == 16
    torch.set_num_threads(max(1, torch.get_num_threads()))

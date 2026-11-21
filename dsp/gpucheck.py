"""Prove that a real training run puts the model and the replay-batch computation on the device.

Runs the thesis training loop (train_gnn_dqn) for a few episodes with persistent expert replay on
a 25x25 grid and records, through forward pre-hooks, the device of every tensor that enters the
online encoder, the online Q-head, and both target networks. Also counts the expert transitions
that actually appear in sampled replay batches.
"""
from __future__ import annotations

import os
import time
from collections import Counter

import numpy as np
import torch

import dsp  # noqa: F401  (sys.path, masked action space)
from dsp.device import require_device


def run_gpu_check(device: str = "cuda", iterations: int = 2, episodes: int = 6, seed: int = 0) -> dict:
    os.environ["QWARM_DEBUG"] = "1"   # turns on qwarm's assert_on() inside learn_from_batch
    dev = require_device(device)

    from qwarm.agents.gnn_dqn import GNNDQN
    from qwarm.env.dynamic_graph import DynamicGraph
    from qwarm.env.pathfinding_env import PathfindingEnv
    from qwarm.oracles.pool import build_oracle_pool, pool_pre_seed_k_paths
    from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
    from qwarm.training.train_gnn_dqn import train_gnn_dqn

    g = DynamicGraph(grid_width=25, grid_height=25, extra_edges=0, deactivate_prob=0.15,
                     node_deactivate_prob=0.05, seed=seed, n_chords=60)
    agent = GNNDQN(node_in_dim=4, hidden_dim=64, gamma=0.99, seed=seed, device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    seen: Counter = Counter()

    def hook(name):
        def f(_mod, args):
            for a in args:
                if torch.is_tensor(a):
                    seen[f"{name}:{a.device.type}"] += 1
        return f

    modules = {"encoder": agent._encoder_raw, "q_head": agent._q_head_raw.fc1,
               "target_encoder": agent.target_encoder, "target_q_head": agent.target_q_head.fc1}
    handles = [m.register_forward_pre_hook(hook(n)) for n, m in modules.items()]

    batch_stats = Counter()
    data_devices: Counter = Counter()
    orig = agent.learn_from_batch

    def counted(batch, data, **kw):
        batch_stats["batches"] += 1
        batch_stats["transitions"] += len(batch)
        batch_stats["expert_transitions"] += sum(t.is_expert for t in batch)
        data_devices[data.x.device.type] += 1
        return orig(batch, data, **kw)

    agent.learn_from_batch = counted
    buf = ExpertReplayBuffer(expert_ratio=0.30, rng=np.random.default_rng(seed))
    oracles = build_oracle_pool(g.nodes, g.graph, "classical_only", seed)
    t0 = time.perf_counter()
    try:
        train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, [("Node_1", "Node_625")],
                      n_iterations=iterations, episodes_per_iteration=episodes,
                      grad_steps_per_episode=4, batch_size=64, re_seed_experts_each_iteration=True,
                      seed=seed, pre_seed_n_states=2, pre_seed_k_paths=pool_pre_seed_k_paths("classical_only", 3),
                      gamma=0.99, env_kwargs={"mask_visited": True})
    finally:
        for h in handles:
            h.remove()
    wall = time.perf_counter() - t0

    params = {n: sorted({p.device.type for p in m.parameters()}) for n, m in
              {"encoder": agent._encoder_raw, "q_head": agent._q_head_raw,
               "target_encoder": agent.target_encoder, "target_q_head": agent.target_q_head}.items()}
    return {
        "requested_device": str(dev),
        "param_devices": params,
        "forward_input_devices": dict(seen),
        "learn_from_batch_data_devices": dict(data_devices),
        "replay_batches": dict(batch_stats),
        "expert_pool_size": len(buf.expert_pool),
        "peak_cuda_mem_mb": (torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None,
        "wall_s": wall,
        "note": "wall time is indicative only; the GPU may be shared with other processes",
    }


def assert_all_on(result: dict, device_type: str) -> None:
    """Raise if anything in the check ran somewhere other than device_type."""
    for name, devs in result["param_devices"].items():
        if devs != [device_type]:
            raise AssertionError(f"{name} parameters on {devs}, expected {device_type}")
    off = {k: v for k, v in result["forward_input_devices"].items() if not k.endswith(f":{device_type}")}
    if off:
        raise AssertionError(f"forward inputs off-device: {off}")
    for name in ("encoder", "q_head", "target_encoder", "target_q_head"):
        if result["forward_input_devices"].get(f"{name}:{device_type}", 0) == 0:
            raise AssertionError(f"{name} never ran on {device_type}")
    if set(result["learn_from_batch_data_devices"]) != {device_type}:
        raise AssertionError(f"replay batches computed on {result['learn_from_batch_data_devices']}")
    rb = result["replay_batches"]
    if rb.get("batches", 0) == 0 or rb.get("expert_transitions", 0) == 0:
        raise AssertionError(f"no expert transitions reached a gradient batch: {rb}")

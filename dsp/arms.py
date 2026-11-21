"""The six arms. One call trains one arm on one instance with one seed and evaluates it.

Shared by every arm: the instance graph and its per-iteration perturbations (the graph's own
random stream, which no arm touches), the training query, the seed, the thesis trainer and
budget, the thesis reward with this instance's calibration, the visited-node mask in training
and evaluation (no revisit penalty; a boxed-in episode just ends), batch size and the
agent (FastGNNDQN, numerically the thesis GNN-DQN).

  A0_cold            no demonstrations; expert ratio 0
  A1_her             A0 + hindsight relabelling ("future", k = 4)
  A2_pretrain_once   1,000 DQfD steps on the full-route pre-seed pool, then the pool is
                     removed and RL runs at expert ratio 0
  A3_goal_adjacent   persistent pool of the goal-entering transition of every solver route
  A4_full_route      persistent pool of every transition of every solver route (PDR)
  A5_matched_count   persistent pool of one random non-final transition per solver route
A3, A4 and A5: same routes (pre-seed library + one A* route per iteration), pool mixed into
every batch at ratio 0.30. No arm gets the thesis's adjacency-read goal-adjacent block.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import torch

import dsp  # noqa: F401
import run_persistence_ablation as pa
from dsp.demos import DemoBuffer, preseed_library
from dsp.evaluate import evaluate_queries, graph_state_digest
from dsp.fastdqn import FastGNNDQN
from dsp.graphs import heldout_starts
from dsp.instances import build_instance_graph
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.oracles.pool import build_oracle_pool, pool_pre_seed_k_paths
from qwarm.training.train_gnn_dqn import train_gnn_dqn
from qwarm.utils.seeding import set_global_seed

ARMS = ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route",
        "A5_matched_count")
SELECTION = {"A3_goal_adjacent": "goal_entering", "A4_full_route": "full",
             "A5_matched_count": "random_nonfinal"}
SELECT_SEED_OFFSET = 7919        # A5's draw stream: seed + offset, separate from every other stream


def check_config(cfg: dict) -> None:
    """Thesis helpers reused here read their own constants; refuse a silent mismatch."""
    T = cfg["train"]
    if T["batch_size"] != pa.TC["batch_size"]:
        raise ValueError("pretrain_dqfd uses the thesis batch size; config differs")
    if not cfg["reward"]["mask_visited"]:
        raise ValueError("this design uses the visited-node mask for every arm")
    if sorted(cfg["arms"]) != sorted(ARMS):
        raise ValueError(f"arms {cfg['arms']} != {ARMS}")


def first_success(log: list[int]) -> int | None:
    """1-based training episode of the first goal reach, or None."""
    return log.index(1) + 1 if 1 in log else None


def run_arm(arm: str, inst: dict, cfg: dict, device: torch.device) -> dict:
    if arm not in ARMS:
        raise ValueError(arm)
    T, R, E = cfg["train"], cfg["reward"], cfg["eval"]
    seed = int(inst["seed_index"])
    calib = inst["calibration"]
    set_global_seed(seed)
    g = build_instance_graph(cfg, inst)
    src, dst = inst["start"], inst["goal"]
    queries = [(src, dst)]
    agent = FastGNNDQN(node_in_dim=4, hidden_dim=T["hidden_dim"], lr=T["lr"], gamma=T["gamma"],
                       target_update_interval=T["target_update_interval"], seed=seed, device=device)
    env_kwargs = {"mask_visited": True, "goal_bonus": calib["goal_bonus"],
                  "cost_scale": calib["cost_scale"]}
    k_paths = pool_pre_seed_k_paths(T["oracle_pool"], T["pre_seed_k_paths"])
    ratio = T["expert_ratio"] if arm in SELECTION else 0.0
    buf = DemoBuffer(SELECTION.get(arm, "full" if arm == "A2_pretrain_once" else None),
                     select_seed=seed + SELECT_SEED_OFFSET, expert_ratio=ratio,
                     expert_fill=bool(T["expert_fill"]) and arm in SELECTION,
                     rng=np.random.default_rng(seed))
    log: list[int] = []
    extra: dict = {}

    def train(oracles: list, re_seed: bool, her_k: int = 0) -> dict:
        return train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, queries,
                             n_iterations=T["n_iterations"],
                             episodes_per_iteration=T["episodes_per_iteration"],
                             grad_steps_per_episode=T["grad_steps_per_episode"],
                             batch_size=T["batch_size"], epsilon_start=T["epsilon_start"],
                             epsilon_end=T["epsilon_end"], re_seed_experts_each_iteration=re_seed,
                             seed=seed, pre_seed_n_states=0, pre_seed_k_paths=k_paths,
                             gamma=T["gamma"], env_kwargs=env_kwargs, her_k=her_k,
                             goal_adjacent_seeding=False, episode_log=log)

    t0 = time.perf_counter()
    if arm == "A0_cold":
        logs = train([], False)
    elif arm == "A1_her":
        logs = train([], False, her_k=T["her_k"])
    else:
        oracles = build_oracle_pool(g.nodes, g.graph, T["oracle_pool"], seed)
        lib = preseed_library(g, oracles, queries, T["pre_seed_n_states"], k_paths, T["gamma"],
                              env_kwargs)
        for entry in lib:
            buf.add_route(entry["transitions"], "preseed")
        extra["preseed_routes"] = len(lib)
        if arm == "A2_pretrain_once":
            extra["pretrain_pool"] = len(buf.expert_pool)
            extra.update(pa.pretrain_dqfd(agent, g, buf, T["n_pretrain"], seed))
            buf.expert_pool.clear()          # demonstrations removed entirely
            logs = train([], False)
        else:
            logs = train(oracles, True)      # thesis per-iteration A* refresh through buf
    train_s = time.perf_counter() - t0

    # Secondary, thesis-comparable: trained query on the final training graph state.
    budgets = list(E["budgets"])
    trained_final = evaluate_queries(agent, g, queries, budgets)[0]
    final_digest = graph_state_digest(g)
    # Primary: held-out starts to the same goal on a fresh perturbation after training: the
    # first one in which the goal is active and enough band nodes can reach it. The graph's
    # own stream draws it, so it is the same state for every arm.
    g_base = build_instance_graph(cfg, inst)
    for redraw in range(int(E["max_eval_redraws"]) + 1):
        g.update_graph(iteration=T["n_iterations"] + 1 + redraw)
        rng = np.random.default_rng([inst["master_seed"], seed, inst["target_diameter"], 2])
        try:
            starts = heldout_starts(g_base, g, dst, {src}, int(E["n_heldout_starts"]),
                                    tuple(E["heldout_band"]), rng)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError(f"no usable evaluation state in {E['max_eval_redraws'] + 1} draws")
    eval_digest = graph_state_digest(g)
    rows = evaluate_queries(agent, g, [(s, dst) for s in starts] + [(src, dst)], budgets)
    heldout, trained_eval = rows[:-1], rows[-1]
    pb = int(E["primary_budget"])
    ratios = [r[f"cost_ratio_{pb}"] for r in heldout if r[f"cost_ratio_{pb}"] is not None]

    row = {
        "arm": arm, "seed": seed, "target_diameter": inst["target_diameter"],
        "diameter": inst["diameter"], "n_nodes": inst["n_nodes"],
        "heldout_reach_rate": float(np.mean([r[f"reach_{pb}"] for r in heldout])),
        "heldout_n": len(heldout),
        "heldout_median_cost_ratio": float(np.median(ratios)) if ratios else None,
        "trained_query_reach_final_state": trained_final[f"reach_{pb}"],
        "trained_query_reach_eval_state": trained_eval[f"reach_{pb}"],
        "steps_to_first_success": first_success(log),
        "train_reach_episodes": "".join(map(str, log)),
        "train_reach_by_iteration": logs["goal_reach_rate"],
        "demo": {"expert_ratio": ratio, **buf.counts, **extra,
                 "final_expert_pool": len(buf.expert_pool)},
        "grad_steps_total": agent._step_count, "train_s": train_s,
        "final_state_digest": final_digest, "eval_state_digest": eval_digest,
        "eval_state_redraws": redraw,
        "heldout": heldout, "trained_final": trained_final, "trained_eval": trained_eval,
        "device_used": str(next(agent._encoder_raw.parameters()).device),
    }
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row

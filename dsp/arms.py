"""The arms. One call trains one arm on one instance with one seed and evaluates it.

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
  A3_native          secondary (d = 32, 48 only): A3 with the thesis sampler, whose
                     without-replacement draw caps the expert share at the pool size, as in
                     the matched rerun's goal-adjacent arm
A3, A4, A5 and A3_native: same routes (pre-seed library + one A* route per iteration), pool
mixed into every batch at ratio 0.30; with train.expert_fill, A3/A4/A5 draw a small pool with
replacement so every batch holds round(0.30 x batch) expert transitions. No arm gets the
thesis's adjacency-read goal-adjacent block.

Paper 1 variants (paper1 design only): a parent arm run unchanged (same instance, seeding and
demonstration routes) except for one setting.
  A4_full_route_1s     A4 with one-step demonstration labels (dsp.demos, labels="onestep")
  A5_matched_count_1s  A5 with one-step demonstration labels
  A3_goal_adjacent_m0  A3 with the margin loss off (imitation_lambda 0)
  A4_full_route_m0     A4 with the margin loss off
Config switches, absent in every earlier config (absent = the thesis behaviour, bit for bit):
train.imitation_lambda, train.imitation_margin (passed to the agent only when present) and
train.demo_labels ("return" | "onestep"). A variant arm's own setting overrides the train block.

Checkpoints (eval.checkpoint_every = c > 0): after every c-th training iteration the agent is
evaluated exactly as the final evaluation of a run with that many iterations would evaluate it
(a copy of the graph is advanced to the evaluation state). The global Python, numpy and torch
random states are restored afterwards, so checkpoints leave training bit-identical; with
train.epsilon_decay_iterations fixed, the checkpoint after k iterations IS the result of a
k-iteration run (tests/test_checkpoints.py).
"""
from __future__ import annotations

import copy
import gc
import random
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
        "A5_matched_count", "A3_native",
        # amendment 12: external baselines, dsp/baselines.py (baselines_pilot design only)
        "B1_rlpd_goal_entering", "B2_rlpd_full_route", "B3_jsrl",
        # paper 1: variants of A3, A4, A5 (paper1 design only)
        "A4_full_route_1s", "A5_matched_count_1s", "A3_goal_adjacent_m0", "A4_full_route_m0")
BASELINE_ARMS = ARMS[7:10]
PAPER1_ARMS = ARMS[10:]
# variant -> (parent arm, the settings it overrides)
VARIANTS = {"A4_full_route_1s": ("A4_full_route", {"demo_labels": "onestep"}),
            "A5_matched_count_1s": ("A5_matched_count", {"demo_labels": "onestep"}),
            "A3_goal_adjacent_m0": ("A3_goal_adjacent", {"imitation_lambda": 0.0}),
            "A4_full_route_m0": ("A4_full_route", {"imitation_lambda": 0.0})}
SETTING_KEYS = ("demo_labels", "imitation_lambda", "imitation_margin")
PRIMARY_ARMS = ARMS[:6]
SELECTION = {"A3_goal_adjacent": "goal_entering", "A4_full_route": "full",
             "A5_matched_count": "random_nonfinal", "A3_native": "goal_entering"}
FILL_ARMS = ("A3_goal_adjacent", "A4_full_route", "A5_matched_count")   # expert_fill applies
# paper 1 variants: their parent's selection and fill rule
SELECTION.update({v: SELECTION[p] for v, (p, _) in VARIANTS.items()})
FILL_ARMS = FILL_ARMS + tuple(v for v, (p, _) in VARIANTS.items() if p in FILL_ARMS)
SELECT_SEED_OFFSET = 7919        # A5's draw stream: seed + offset, separate from every other stream
# Arms each design must include (amendment 2): stage A (F1) all primary arms; stage B families F2
# and F3 drop HER and A3-native; the depth axis (F1 at n_layers != 2) runs A0, A3, A4.
REQUIRED_ARMS = {"F1": PRIMARY_ARMS,
                 "F2": ("A0_cold", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count"),
                 "F3": ("A0_cold", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count"),
                 "depth": ("A0_cold", "A3_goal_adjacent", "A4_full_route"),
                 # amendment 3: F3 at the thesis perturbation rates, secondary
                 "F3_thesis_rates": ("A3_goal_adjacent", "A4_full_route"),
                 # amendment 5: F1 lattices at F2's node counts, and F3 d = 16 at 200 iterations
                 "F1_sized": ("A0_cold", "A3_goal_adjacent", "A4_full_route", "A5_matched_count"),
                 "F3_long": ("A3_goal_adjacent", "A4_full_route"),
                 # amendment 8: the depth axis retargeted to F2 and F1-S at d = 32
                 "depth_followup": ("A3_goal_adjacent", "A4_full_route"),
                 # amendment 10: amendment 8's subset with final weights saved
                 "embed_followup": ("A3_goal_adjacent", "A4_full_route"),
                 # amendment 11: goal marker (or zero-marker control) on F2 at d = 32, weights saved
                 "marker_followup": ("A3_goal_adjacent", "A4_full_route"),
                 # amendment 12: implementation pilot of RLPD- and JSRL-style baselines
                 "baselines_pilot": ("A3_goal_adjacent", "A4_full_route", "B1_rlpd_goal_entering",
                                     "B2_rlpd_full_route", "B3_jsrl"),
                 # paper 1: the variant arms (and any earlier A-arm); which arms the paper1
                 # configs must list is fixed by its amendment, not here
                 "paper1": ()}


def parent_arm(arm: str) -> str:
    """The arm whose code path, selection, fill rule and streams a variant uses (itself otherwise)."""
    return VARIANTS[arm][0] if arm in VARIANTS else arm


def arm_settings(arm: str, T: dict) -> dict:
    """The non-thesis settings this unit runs with: the train block's switches when present,
    overridden by the variant arm's own. Empty for every earlier arm under every earlier config."""
    s = {k: T[k] for k in SETTING_KEYS if k in T}
    s.update(VARIANTS.get(arm, (None, {}))[1])
    if s.get("demo_labels", "return") not in ("return", "onestep"):
        raise ValueError(f"train.demo_labels {s['demo_labels']!r}: 'return' or 'onestep'")
    if float(s.get("imitation_lambda", 0.0)) < 0 or float(s.get("imitation_margin", 0.0)) < 0:
        raise ValueError(f"imitation settings {s}: must be >= 0")
    return s


def check_config(cfg: dict) -> None:
    """Thesis helpers reused here read their own constants; refuse a silent mismatch."""
    T = cfg["train"]
    if T["batch_size"] != pa.TC["batch_size"]:
        raise ValueError("pretrain_dqfd uses the thesis batch size; config differs")
    if not cfg["reward"]["mask_visited"]:
        raise ValueError("this design uses the visited-node mask for every arm")
    design = cfg.get("design") or ("depth" if int(cfg.get("model", {}).get("n_layers", 2)) != 2
                                   else cfg.get("family", "F1"))
    need = REQUIRED_ARMS[design]
    if design == "paper1":              # amendment 13: each paper1 config names its own arms exactly
        need = tuple(cfg.get("required_arms", ()))
        if not need or set(need) != set(cfg["arms"]):
            raise ValueError(f"paper1: required_arms {list(need)} must equal arms {cfg['arms']}")
    if not set(need) <= set(cfg["arms"]) <= set(ARMS):
        raise ValueError(f"arms {cfg['arms']}: need {need}, allowed {ARMS}")
    if int(cfg.get("model", {}).get("n_layers", 2)) < 1:
        raise ValueError("model.n_layers >= 1")
    marker = cfg.get("model", {}).get("goal_marker")
    if marker is not None:              # amendment 11
        if marker not in ("on", "zero") or design != "marker_followup":
            raise ValueError(f"model.goal_marker {marker!r}: 'on' or 'zero', marker_followup design only")
        if set(cfg["arms"]) - {"A3_goal_adjacent", "A4_full_route"}:
            raise ValueError("goal_marker: arms A3 and A4 only (one goal per instance)")
    if set(cfg["arms"]) & set(BASELINE_ARMS) and design not in ("baselines_pilot", "paper1"):
        raise ValueError("arms B1-B3: baselines_pilot and paper1 designs only")   # paper1: amendment 14 E3
    if design == "baselines_pilot" and marker is not None:
        raise ValueError("baselines_pilot: no goal marker")
    if set(cfg["arms"]) & set(PAPER1_ARMS) and design != "paper1":
        raise ValueError("arms A4-1s, A5-1s, A3-m0, A4-m0: paper1 design only")
    if design == "paper1" and marker is not None:
        raise ValueError("paper1: no goal marker")
    enc = cfg.get("model", {}).get("encoder")
    if enc is not None:
        from dsp.encoders import ENCODERS
        if enc not in ENCODERS:
            raise ValueError(f"model.encoder {enc!r}: one of {ENCODERS}")
        if enc != "sage" and design != "paper1":
            raise ValueError("model.encoder other than sage: paper1 design only")
    for arm in cfg["arms"]:
        arm_settings(arm, T)
    for arm, ds in cfg.get("arm_diameters", {}).items():
        if arm not in cfg["arms"] or not set(ds) <= set(cfg["diameters"]):
            raise ValueError(f"arm_diameters[{arm}] = {ds}")


def arm_runs_at(cfg: dict, arm: str, D: int) -> bool:
    """Arms listed in arm_diameters run only at those diameters (A3_native: 32, 48)."""
    return D in cfg.get("arm_diameters", {}).get(arm, cfg["diameters"])


MAX_PRESEED_STATES = 20


def preseed_cap(T: dict) -> int:
    """The fallback cap: MAX_PRESEED_STATES unless the train block sets max_preseed_states
    (amendment 4: the F3 thesis-rate arm only, 200)."""
    cap = int(T.get("max_preseed_states", MAX_PRESEED_STATES))
    if cap < int(T["pre_seed_n_states"]):
        raise ValueError(f"max_preseed_states {cap} < pre_seed_n_states {T['pre_seed_n_states']}")
    return cap


def preseed_routes(g, oracles, queries, T: dict, k_paths: int, env_kwargs: dict,
                   max_states: int = MAX_PRESEED_STATES, labels: str = "return") -> tuple[list, int]:
    """The thesis pre-seed library over T["pre_seed_n_states"] perturbation states. If it is
    empty (the query is unsolvable in all of them, e.g. a corner goal cut off), the smallest
    larger number of states, up to max_states, that yields at least one route. A no-op
    whenever the thesis library is non-empty (every stage A instance). discover_all_paths
    restores the graph and its random state, so the training stream is unaffected. labels:
    dsp.demos.preseed_library's (paper 1); the routes, so the state count, do not depend on it."""
    extra = {} if labels == "return" else {"labels": labels}
    for n in range(int(T["pre_seed_n_states"]), max_states + 1):
        lib = preseed_library(g, oracles, queries, n, k_paths, T["gamma"], env_kwargs, **extra)
        if lib:
            return lib, n
    raise RuntimeError(f"no solver route in {max_states} perturbation states")


def first_success(log: list[int]) -> int | None:
    """1-based training episode of the first goal reach, or None."""
    return log.index(1) + 1 if 1 in log else None


def _rng_states() -> tuple:
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda


def _restore_rng_states(st: tuple) -> None:
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])
    if st[3] is not None:
        torch.cuda.set_rng_state_all(st[3])


def heldout_eval(agent, g, inst: dict, cfg: dict, n_done: int) -> dict:
    """Evaluation after n_done training iterations. Advances g (the live graph after the final
    iteration, a copy at a checkpoint) to the evaluation state: the first post-training
    perturbation in which the goal is active and enough band nodes can reach it. The graph's
    own stream draws it, so it is the same state for every arm."""
    E = cfg["eval"]
    seed, src, dst = int(inst["seed_index"]), inst["start"], inst["goal"]
    budgets, pb = list(E["budgets"]), int(E["primary_budget"])
    # Secondary, thesis-comparable: the trained query on the final training graph state.
    trained_final = evaluate_queries(agent, g, [(src, dst)], budgets)[0]
    final_digest = graph_state_digest(g)
    g_base = build_instance_graph(cfg, inst)
    for redraw in range(int(E["max_eval_redraws"]) + 1):
        g.update_graph(iteration=n_done + 1 + redraw)
        rng = np.random.default_rng([inst["master_seed"], seed, inst["target_diameter"], 2])
        try:
            starts = heldout_starts(g_base, g, dst, {src}, int(E["n_heldout_starts"]),
                                    tuple(E["heldout_band"]), rng)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError(f"no usable evaluation state in {E['max_eval_redraws'] + 1} draws")
    rows = evaluate_queries(agent, g, [(s, dst) for s in starts] + [(src, dst)], budgets)
    heldout, trained_eval = rows[:-1], rows[-1]
    ratios = [r[f"cost_ratio_{pb}"] for r in heldout if r[f"cost_ratio_{pb}"] is not None]
    return {"heldout_reach_rate": float(np.mean([r[f"reach_{pb}"] for r in heldout])),
            "heldout_n": len(heldout),
            "heldout_median_cost_ratio": float(np.median(ratios)) if ratios else None,
            "trained_query_reach_final_state": trained_final[f"reach_{pb}"],
            "trained_query_reach_eval_state": trained_eval[f"reach_{pb}"],
            "final_state_digest": final_digest, "eval_state_digest": graph_state_digest(g),
            "eval_state_redraws": redraw,
            "heldout": heldout, "trained_final": trained_final, "trained_eval": trained_eval}


def checkpoint_summary(ev: dict, n_done: int, budgets: list[int]) -> dict:
    """Compact per-checkpoint record: rates, per-start reach strings and costs, digests."""
    h = ev["heldout"]
    return {"iterations": n_done,
            **{k: ev[k] for k in ("heldout_reach_rate", "heldout_median_cost_ratio",
                                  "trained_query_reach_final_state", "trained_query_reach_eval_state",
                                  "eval_state_digest", "eval_state_redraws")},
            "heldout_starts": [r["start"] for r in h],
            **{f"reach_{b}": "".join(str(int(r[f"reach_{b}"])) for r in h) for b in budgets},
            "steps": [r["steps"] for r in h],
            "cost": [r["cost"] for r in h], "dijkstra_cost": [r["dijkstra_cost"] for r in h]}


def final_weights(agent, g, src: str, dst: str, ev: dict) -> dict:
    """Amendment 10: the trained networks and the evaluation state, for embedding measures later.

    Called after the final evaluation, so g is at the evaluation state (its digest is recorded and
    checked). Building the PyG view draws no random numbers, so outcomes are unchanged. The
    run driver pops this from the row and writes it next to the unit file (dsp.run._work)."""
    from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
    from dsp.evaluate import graph_state_digest
    if graph_state_digest(g) != ev["eval_state_digest"]:
        raise RuntimeError("graph is not at the evaluation state")
    data = dynamic_graph_to_pyg(g, device=torch.device("cpu"))
    cpu = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    w = {"encoder": cpu(agent._encoder_raw), "q_head": cpu(agent._q_head_raw),
         "n_layers": int(agent.n_layers), "hidden_dim": int(agent.hidden_dim),
         "eval_state": {"node_ids": list(data.idx_to_node_id), "x": agent.node_features(data).clone(),
                        "edge_index": data.edge_index.clone()},
         "eval_state_digest": ev["eval_state_digest"], "start": src, "goal": dst,
         "heldout_starts": [r["start"] for r in ev["heldout"]]}
    if agent.goal_marker is not None:   # amendment 11: x above already carries the marker column
        w["goal_marker"] = agent.goal_marker
    if getattr(agent, "encoder_kind", "sage") != "sage":   # paper 1 (dsp/encoders.py)
        w["encoder_kind"] = agent.encoder_kind
    return w


def run_arm(arm: str, inst: dict, cfg: dict, device: torch.device) -> dict:
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in BASELINE_ARMS:            # amendment 12; every earlier arm continues below unchanged
        from dsp.baselines import run_baseline_arm
        return run_baseline_arm(arm, inst, cfg, device)
    T, R, E = cfg["train"], cfg["reward"], cfg["eval"]
    settings = arm_settings(arm, T)     # paper 1; {} for every earlier arm and config
    base = parent_arm(arm)              # a variant runs its parent's code path below
    labels = settings.get("demo_labels", "return")
    agent_kw = {k: float(settings[k]) for k in ("imitation_lambda", "imitation_margin") if k in settings}
    seed = int(inst["seed_index"])
    calib = inst["calibration"]
    set_global_seed(seed)
    g = build_instance_graph(cfg, inst)
    src, dst = inst["start"], inst["goal"]
    queries = [(src, dst)]
    marker = cfg.get("model", {}).get("goal_marker")     # amendment 11; None for every earlier design
    agent = FastGNNDQN(node_in_dim=5 if marker else 4, hidden_dim=T["hidden_dim"], lr=T["lr"], gamma=T["gamma"],
                       target_update_interval=T["target_update_interval"], seed=seed, device=device,
                       n_layers=int(cfg.get("model", {}).get("n_layers", 2)),
                       goal_marker=marker, marker_goal=dst if marker else None, **agent_kw,
                       **({"encoder": cfg["model"]["encoder"]} if cfg.get("model", {}).get("encoder") else {}))
    env_kwargs = {"mask_visited": True, "goal_bonus": calib["goal_bonus"],
                  "cost_scale": calib["cost_scale"]}
    k_paths = pool_pre_seed_k_paths(T["oracle_pool"], T["pre_seed_k_paths"])
    ratio = T["expert_ratio"] if base in SELECTION else 0.0
    buf = DemoBuffer(SELECTION.get(base, "full" if base == "A2_pretrain_once" else None),
                     select_seed=seed + SELECT_SEED_OFFSET, expert_ratio=ratio,
                     expert_fill=bool(T["expert_fill"]) and base in FILL_ARMS,
                     rng=np.random.default_rng(seed), labels=labels)
    log: list[int] = []
    extra: dict = {}
    every = int(E.get("checkpoint_every", 0))
    curve: list[dict] = []
    ckpt_s = [0.0]
    iter_train_s: list[float] = []      # cumulative training time at the end of each iteration

    def checkpoint(iteration, agent_, dyn_graph, logs_) -> None:
        n_done = iteration + 1
        iter_train_s.append(time.perf_counter() - t0 - ckpt_s[0])
        if every <= 0 or n_done % every or n_done >= T["n_iterations"]:
            return                                  # the last iteration gets the final evaluation
        t_c = time.perf_counter()
        st = _rng_states()
        ev_k = heldout_eval(agent_, copy.deepcopy(dyn_graph), inst, cfg, n_done)
        _restore_rng_states(st)
        curve.append(checkpoint_summary(ev_k, n_done, list(E["budgets"])))
        ckpt_s[0] += time.perf_counter() - t_c

    def train(oracles: list, re_seed: bool, her_k: int = 0) -> dict:
        return train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, queries,
                             n_iterations=T["n_iterations"],
                             episodes_per_iteration=T["episodes_per_iteration"],
                             grad_steps_per_episode=T["grad_steps_per_episode"],
                             batch_size=T["batch_size"], epsilon_start=T["epsilon_start"],
                             epsilon_end=T["epsilon_end"], re_seed_experts_each_iteration=re_seed,
                             seed=seed, pre_seed_n_states=0, pre_seed_k_paths=k_paths,
                             gamma=T["gamma"], env_kwargs=env_kwargs, her_k=her_k,
                             goal_adjacent_seeding=False, episode_log=log,
                             epsilon_decay_iterations=T.get("epsilon_decay_iterations"),
                             iteration_callback=checkpoint)

    t0 = time.perf_counter()
    if base == "A0_cold":
        logs = train([], False)
    elif base == "A1_her":
        logs = train([], False, her_k=T["her_k"])
    else:
        oracles = build_oracle_pool(g.nodes, g.graph, T["oracle_pool"], seed)
        lib, n_states = preseed_routes(g, oracles, queries, T, k_paths, env_kwargs,
                                       max_states=preseed_cap(T), labels=labels)
        for entry in lib:
            buf.add_route(entry["transitions"], "preseed")
        extra["preseed_routes"] = len(lib)
        extra["preseed_states"] = n_states
        if base == "A2_pretrain_once":
            extra["pretrain_pool"] = len(buf.expert_pool)
            extra.update(pa.pretrain_dqfd(agent, g, buf, T["n_pretrain"], seed))
            buf.expert_pool.clear()          # demonstrations removed entirely
            logs = train([], False)
        else:
            logs = train(oracles, True)      # thesis per-iteration A* refresh through buf
    train_s = time.perf_counter() - t0 - ckpt_s[0]      # checkpoint evaluations excluded

    ev = heldout_eval(agent, g, inst, cfg, int(T["n_iterations"]))
    curve.append(checkpoint_summary(ev, int(T["n_iterations"]), list(E["budgets"])))

    row = {
        "arm": arm, "seed": seed, "target_diameter": inst["target_diameter"],
        "diameter": inst["diameter"], "n_nodes": inst["n_nodes"],
        "family": cfg.get("family", "F1"), "n_layers": agent.n_layers,
        **ev,
        "steps_to_first_success": first_success(log),
        "train_reach_episodes": "".join(map(str, log)),
        "train_reach_by_iteration": logs["goal_reach_rate"],
        "demo": {"expert_ratio": ratio, "expert_fill": buf.expert_fill, **buf.counts, **extra,
                 "final_expert_pool": len(buf.expert_pool)},
        "grad_steps_total": agent._step_count, "train_s": train_s,
        "checkpoint_eval_s": ckpt_s[0], "iter_train_s": iter_train_s, "curve": curve,
        "device_used": str(next(agent._encoder_raw.parameters()).device),
    }
    if settings:                        # paper 1 only: absent from every earlier row
        row["variant"] = {"parent_arm": base, **settings,
                          "agent_imitation_lambda": float(agent.imitation_lambda),
                          "agent_imitation_margin": float(agent.imitation_margin)}
    if getattr(agent, "encoder_kind", "sage") != "sage":   # paper 1 (dsp/encoders.py); default rows unchanged
        from dsp.encoders import param_counts
        row["encoder"] = agent.encoder_kind
        row["width"] = int(agent.hidden_dim)
        row["param_counts"] = param_counts(agent)
    if cfg.get("save", {}).get("final_weights"):
        row["_weights"] = final_weights(agent, g, src, dst, ev)
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row

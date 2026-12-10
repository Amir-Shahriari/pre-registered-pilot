"""Instances per (seed index, target diameter), shared by every arm.

F1 (stage A, cfg family absent or "F1"): the seed index i fixes a sequence of grid seeds. For
target diameter D the instance uses the first grid seed in that sequence whose chord search hits
D exactly, so the achieved diameter equals the target for every instance; the number of grid
seeds tried is recorded. Because the sequence depends only on i, instances of one seed index
share the same lattice and edge weights at every diameter whenever their first grid seed hits
(always at D = 48, where the graph is the bare lattice).

F2 and F3 (stage B, amendment 2; dsp/families.py): hop-ball subgraphs.
- F2: attempt a of seed index i draws its own random geometric point set from
  [master_seed, i, a]. The instance at D uses the first attempt whose centre ball hits D exactly.
- F3: seed index i is the i-th place, along the configured walk of the place frame, whose
  network yields an exact ball at every configured diameter (centre attempts: the nearest nodes
  to the place's gazetteer point). Places that fail are skipped and recorded.

The training query is a diametral pair drawn on the instance graph, so its hop distance is D.
"""
from __future__ import annotations

import json

import numpy as np

import dsp  # noqa: F401
from dsp.graphs import build_f1, chords_for_diameter, diametral_pair, graph_summary


def family(cfg: dict) -> str:
    return cfg.get("family", "F1")


def f1_grid(cfg: dict, target: int) -> dict:
    """The F1 lattice for target diameter `target`. Stage A and the depth axis: cfg["grid"] at
    every diameter (25 x 25). Amendment 5 (F1-S): `grid.side_by_diameter` gives a square lattice
    per diameter (12, 23, 35 at 16, 32, 48)."""
    grid = dict(cfg["grid"])
    sides = grid.pop("side_by_diameter", None)
    if sides is None:
        return grid
    side = int({int(k): v for k, v in sides.items()}[int(target)])
    return {**grid, "width": side, "height": side}


def grid_seed_sequence(master_seed: int, seed_index: int, n: int) -> list[int]:
    return [int(x) for x in np.random.default_rng([master_seed, seed_index]).integers(0, 2**31, size=n)]


def _weight_seed(*seq: int) -> int:
    return int(np.random.default_rng(list(seq)).integers(0, 2**31))


def _finish(cfg: dict, rec: dict, key: int, target: int) -> dict:
    """Training query and graph summary, the same for every family. `key` is the seed index
    (F2) or the place's geonameid (F3)."""
    g = build_instance_graph(cfg, rec)
    rng = np.random.default_rng([cfg["instances"]["master_seed"], key, target, 1])
    start, goal, hops = diametral_pair(g, rng)
    return {**rec, **graph_summary(g), "start": start, "goal": goal, "query_hops": hops}


def _eval_ok(cfg: dict, inst: dict, key: int) -> dict:
    """Stage B acceptance rule (amendment 2): at least n_heldout_starts band candidates on the
    base graph, and in at least `instances.eval_min_share` of `instances.eval_check_states`
    perturbation states (a separate seeded stream), at least n_heldout_starts of them active and
    able to reach the goal."""
    from dsp.families import eval_feasibility
    E, ic = cfg["eval"], cfg["instances"]
    k = int(E["n_heldout_starts"])
    r = eval_feasibility(build_instance_graph(cfg, inst), inst["start"], inst["goal"], k,
                         tuple(E["heldout_band"]), int(ic["eval_check_states"]),
                         _weight_seed(ic["master_seed"], key, inst["target_diameter"], 4))
    r["ok"] = bool(r["band_candidates_base"] >= k and r["share_states_ok"] >= float(ic["eval_min_share"]))
    return r


def make_instance(cfg: dict, seed_index: int, target: int) -> dict:
    ic = cfg["instances"]
    if family(cfg) == "F2":
        from dsp.families import hop_ball, rgg_base, subgraph_record
        G = cfg["rgg"]
        tried = []
        for attempt in range(int(ic["max_attempts"])):
            pts, adj, centre = rgg_base([ic["master_seed"], seed_index, attempt],
                                        float(G["mean_degree"]), float(G["side"]))
            res = hop_ball(adj, centre, target)
            t = {"attempt": attempt, "n_base_nodes": len(pts), "probes": res["probes"] if res else None}
            tried.append(t)
            if not res:
                continue
            rec = {"family": "F2", "seed_index": seed_index, "target_diameter": target,
                   "attempt": attempt, "attempts": tried, "centre": centre, "R": res["R"],
                   "diameter": res["diameter"], "graph": subgraph_record(pts, adj, res["nodes"]),
                   "weight_seed": _weight_seed(ic["master_seed"], seed_index, attempt, 3),
                   "master_seed": ic["master_seed"]}
            inst = _finish(cfg, rec, seed_index, target)
            ev = _eval_ok(cfg, inst, seed_index)
            t["eval_feasibility"] = {k_: ev[k_] for k_ in ("band_candidates_base", "share_states_ok", "ok")}
            if ev["ok"]:
                inst["eval_feasibility"] = ev
                return inst
        raise RuntimeError(f"F2 seed index {seed_index}: no accepted instance at diameter {target} "
                           f"in {ic['max_attempts']} attempts")
    if family(cfg) != "F1":
        raise ValueError(f"make_instance: family {family(cfg)} is built per place (make_instances)")
    grid = f1_grid(cfg, target)
    tried = []
    for attempt, gs in enumerate(grid_seed_sequence(ic["master_seed"], seed_index, ic["max_attempts"])):
        res = chords_for_diameter(grid, gs, target, max_chords=ic["max_chords"])
        tried.append({"grid_seed": gs, "n_chords": res["n_chords"], "diameter": res["diameter"]})
        if res["exact"]:
            break
    else:
        raise RuntimeError(f"seed index {seed_index}: no exact diameter {target} in "
                           f"{ic['max_attempts']} grid seeds")
    g = build_f1(grid, gs, res["n_chords"])
    rng = np.random.default_rng([ic["master_seed"], seed_index, target, 1])
    start, goal, hops = diametral_pair(g, rng)
    inst = {"seed_index": seed_index, "target_diameter": target, "grid_seed": gs,
            "attempt": attempt, "grid_seeds_tried": tried, "n_chords": res["n_chords"],
            "diameter": res["diameter"], **graph_summary(g), "start": start, "goal": goal,
            "query_hops": hops, "master_seed": ic["master_seed"]}
    if "side_by_diameter" in cfg["grid"]:          # amendment 5: the instance records its lattice
        inst["grid_side"] = int(grid["width"])
    return inst


def _f3_place(cfg: dict, gid: str) -> tuple[dict[int, dict] | None, dict]:
    """The accepted instance of one place at every configured diameter (the first centre
    attempt with an exact ball that passes _eval_ok), or None if a diameter has none. The
    graph's random draws (weights, query, feasibility states) are keyed by the place."""
    from dsp.families import f3_balls
    ic = cfg["instances"]
    key = int(gid)
    out, log = {}, {}
    for D in cfg["diameters"]:
        log[D] = []
        for a, c, R, graph, base in f3_balls(gid, D, int(ic["max_attempts"])):
            rec = {"family": "F3", "target_diameter": D, "geonameid": gid, "attempt": a,
                   "centre": c, "R": R, "diameter": D, "graph": graph, "base_node_index": base,
                   "weight_seed": _weight_seed(ic["master_seed"], key, 3),
                   "master_seed": ic["master_seed"]}
            inst = _finish(cfg, rec, key, D)
            ev = _eval_ok(cfg, inst, key)
            log[D].append({"attempt": a, **{k_: ev[k_] for k_ in ("band_candidates_base", "share_states_ok", "ok")}})
            if ev["ok"]:
                inst["eval_feasibility"] = ev
                out[D] = inst
                break
        if D not in out:
            return None, log
    return out, log


def make_f3_instances(cfg: dict, idxs: list[int]) -> tuple[list[dict], list[dict]]:
    """F3: walk the place frame; the i-th accepted place (an accepted instance at every
    diameter) is seed index i. Returns (instances for idxs, the walk log)."""
    from dsp.families import f3_order
    need = max(idxs) + 1
    accepted: dict[int, tuple[str, dict]] = {}
    walk_log = []
    for gid in f3_order(cfg)[: int(cfg["places"]["max_places_tried"])]:
        res, log = _f3_place(cfg, gid)
        walk_log.append({"geonameid": gid, "accepted_as_seed": len(accepted) if res else None,
                         "attempts": {str(D): v for D, v in log.items()}})
        if res:
            accepted[len(accepted)] = (gid, res)
            if len(accepted) >= need:
                break
    if len(accepted) < need:
        raise RuntimeError(f"F3: only {len(accepted)} accepted places, need {need}; build more networks")
    out = []
    for D in cfg["diameters"]:
        for i in idxs:
            gid, res = accepted[i]
            out.append({**res[D], "seed_index": i})
    return out, walk_log


def make_f3_instances_at_places(cfg: dict, idxs: list[int], source: str) -> tuple[list[dict], list[dict]]:
    """Paper 1 (amendment 13), F3 at a new diameter on registered places: seed index i keeps the
    place it has in `source` (a committed instances file, e.g. stage B's). Each place is tried at
    every configured diameter with stage B's rule (_f3_place); a place without an accepted ball
    is dropped and logged. Returns (instances, the per-place log)."""
    from dsp import ROOT
    src = {}
    for inst in json.loads((ROOT / source).read_text())["instances"]:
        if src.setdefault(int(inst["seed_index"]), inst["geonameid"]) != inst["geonameid"]:
            raise ValueError(f"{source}: seed index {inst['seed_index']} names two places")
    out, log = [], []
    for i in idxs:
        gid = src[i]
        res, lg = _f3_place(cfg, gid)
        log.append({"seed_index": i, "geonameid": gid, "accepted": res is not None,
                    "attempts": {str(D): v for D, v in lg.items()}})
        if res:
            out.extend({**res[D], "seed_index": i} for D in cfg["diameters"])
    return out, log


def with_train_seeds(insts: list[dict], offsets: list[int]) -> list[dict]:
    """Paper 1 (amendment 13), several training seeds per instance: one copy of each instance per
    offset, seed_index = the instance's index + offset (the runner seeds training and draws the
    held-out starts from seed_index), instance_index = the original index. The graph, query,
    weights and calibration are the instance's own and do not depend on seed_index."""
    return [{**inst, "instance_index": int(inst["seed_index"]), "seed_index": int(inst["seed_index"]) + int(o)}
            for o in offsets for inst in insts]


def build_instance_graph(cfg: dict, inst: dict):
    if family(cfg) == "DIMACS":         # paper 1 (dsp/dimacs.py); every earlier family below unchanged
        from dsp.dimacs import build_dimacs_graph
        return build_dimacs_graph(cfg, inst)
    if family(cfg) == "F1":
        grid = f1_grid(cfg, inst["target_diameter"])
        if "grid_side" in inst and int(inst["grid_side"]) != int(grid["width"]):
            raise ValueError(f"instance lattice side {inst['grid_side']} differs from the config's {grid['width']}")
        return build_f1(grid, inst["grid_seed"], inst["n_chords"])
    from dsp.families import GeoDynamicGraph
    W = cfg["weights"]
    return GeoDynamicGraph(inst["graph"]["coords"], inst["graph"]["edges"],
                           max_distance=float(W["max_distance"]), max_time=float(W["max_time"]),
                           deactivate_prob=float(W["deactivate_prob"]),
                           node_deactivate_prob=float(W["node_deactivate_prob"]),
                           seed=int(inst["weight_seed"]))

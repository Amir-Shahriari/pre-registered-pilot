"""One F1 instance per (seed index, target diameter), shared by every arm.

The seed index i fixes a sequence of grid seeds. For target diameter D the instance uses the
first grid seed in that sequence whose chord search hits D exactly (so the achieved diameter
equals the target for every instance; the number of grid seeds tried is recorded). Because
the sequence depends only on i, instances of one seed index share the same lattice and edge
weights at every diameter whenever their first grid seed hits (always at D = 48, where the
graph is the bare lattice). The training query is a diametral pair drawn on the instance, so
its hop distance equals D.
"""
from __future__ import annotations

import numpy as np

import dsp  # noqa: F401
from dsp.graphs import build_f1, chords_for_diameter, diametral_pair, graph_summary


def grid_seed_sequence(master_seed: int, seed_index: int, n: int) -> list[int]:
    return [int(x) for x in np.random.default_rng([master_seed, seed_index]).integers(0, 2**31, size=n)]


def make_instance(cfg: dict, seed_index: int, target: int) -> dict:
    ic = cfg["instances"]
    tried = []
    for attempt, gs in enumerate(grid_seed_sequence(ic["master_seed"], seed_index, ic["max_attempts"])):
        res = chords_for_diameter(cfg["grid"], gs, target, max_chords=ic["max_chords"])
        tried.append({"grid_seed": gs, "n_chords": res["n_chords"], "diameter": res["diameter"]})
        if res["exact"]:
            break
    else:
        raise RuntimeError(f"seed index {seed_index}: no exact diameter {target} in "
                           f"{ic['max_attempts']} grid seeds")
    g = build_f1(cfg["grid"], gs, res["n_chords"])
    rng = np.random.default_rng([ic["master_seed"], seed_index, target, 1])
    start, goal, hops = diametral_pair(g, rng)
    return {"seed_index": seed_index, "target_diameter": target, "grid_seed": gs,
            "attempt": attempt, "grid_seeds_tried": tried, "n_chords": res["n_chords"],
            "diameter": res["diameter"], **graph_summary(g), "start": start, "goal": goal,
            "query_hops": hops, "master_seed": ic["master_seed"]}


def build_instance_graph(cfg: dict, inst: dict):
    return build_f1(cfg["grid"], inst["grid_seed"], inst["n_chords"])

"""Paper 1 DIMACS benchmark, DEV instances only (dsp/dimacs.py). Not a registered build.

Cells NY x D16, NY x D32, BAY x D16, BAY x D32. Everything not under `dimacs` comes from
configs/stage_b_f3.yaml (half perturbation rates, eval band and acceptance rule, reward
calibration), so a DIMACS instance is checked exactly as an F3 one.

Dev convention (as the F3 dev profiles, which walk the place permutation backward): the centre
permutation of each region is walked BACKWARD here; an experiment walks it forward. The dev
master seed below is used for dev only.

  .venv/Scripts/python.exe scripts/dimacs_instances.py [--per-cell 4] [--capacity-cap 300]

1. Builds --per-cell accepted instances per cell (exact ball, node-disjoint from earlier
   accepted balls of the cell, F3 acceptance rule, calibration, grid covariates), timing each.
2. Capacity: walks the same backward centre order with the structural check only (exact
   diameter, node-disjoint) until --capacity-cap balls are accepted or the walk ends.
Writes results/dev_paper1/dimacs/{instances_<R>_d<D>.json, summary.json} (LF).
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402
from dsp.dimacs import (centre_order, disjoint_balls, load_region, make_cell,  # noqa: E402
                        weight_scales)

OUT = ROOT / "results" / "dev_paper1" / "dimacs"
REGIONS = ["NY", "BAY"]
DIAMETERS = [16, 32]
DIMACS_DEFAULTS = {
    "order_seed": 20261210,       # centre permutation per region ([order_seed, region code])
    "direction": "backward",      # dev; the experiment walks forward
    "node_penalty": 0.0,          # D6 constant; = F3's initial (and calibration-time) penalty
    "max_centres_tried": None,
}
DEV_MASTER_SEED = 20261210        # dev only (weight seeds, queries, feasibility states)


def dev_cfg() -> dict:
    cfg = copy.deepcopy(yaml.safe_load(open(ROOT / "configs" / "stage_b_f3.yaml")))
    cfg["family"] = "DIMACS"
    cfg["diameters"] = DIAMETERS
    cfg["instances"]["master_seed"] = DEV_MASTER_SEED
    cfg["dimacs"] = dict(DIMACS_DEFAULTS)
    return cfg


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())} if len(x) else {}


def capacity(region: dict, D: int, cfg: dict, cap: int) -> dict:
    X = cfg["dimacs"]
    order = centre_order(region["adj"].shape[0], X["order_seed"], region["name"], X["direction"])
    t0 = time.perf_counter()
    sizes, last_k = [], None
    for k, _, res in disjoint_balls(region["adj"], order, D, cap):
        sizes.append(len(res["nodes"]))
        last_k = k
    return {"accepted": len(sizes), "cap": cap, "exhausted": len(sizes) < cap,
            "walk_positions_used": None if last_k is None else last_k + 1,
            "n_base_nodes": int(region["adj"].shape[0]),
            "nodes_covered": int(sum(sizes)), "ball_nodes": stats(sizes),
            "seconds": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--capacity-cap", type=int, default=300)
    a = ap.parse_args()
    cfg = dev_cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"meta": {"dev_only": True, "direction": cfg["dimacs"]["direction"],
                        "order_seed": cfg["dimacs"]["order_seed"], "master_seed": DEV_MASTER_SEED,
                        "node_penalty": cfg["dimacs"]["node_penalty"], "weights": cfg["weights"],
                        "eval": cfg["eval"], "instances": cfg["instances"],
                        "git_commit": stack.git_commit(), "git_dirty": stack.git_dirty()},
               "regions": {}, "cells": {}}
    for R in REGIONS:
        t0 = time.perf_counter()
        region = load_region(R)
        summary["regions"][R] = {"load_seconds": time.perf_counter() - t0,
                                 "n_nodes": int(len(region["ids"])), "n_file_nodes": region["n_file_nodes"],
                                 "n_edges": int(len(region["edges"])), "n_file_arcs": region["n_file_arcs"],
                                 "one_way_pairs": region["one_way_pairs"],
                                 "weight_scales": weight_scales(region)}
        for D in DIAMETERS:
            cell = f"{R}_d{D}"
            insts, log = make_cell(cfg, region, D, a.per_cell, cfg["dimacs"]["direction"])
            (OUT / f"instances_{cell}.json").write_bytes(
                json.dumps({"instances": insts, "walk_log": log, "dev_only": True}, indent=1).encode())
            cap = capacity(region, D, cfg, a.capacity_cap)
            cov = [i["covariates"] for i in insts]
            summary["cells"][cell] = {
                "n_accepted": len(insts), "n_exact_disjoint_tried": len(log),
                "n_rejected_eval": sum(not x["ok"] for x in log),
                "ball_nodes": stats([i["n_nodes"] for i in insts]),
                "ball_edges": stats([i["n_edges"] for i in insts]),
                "R": stats([i["R"] for i in insts]),
                "build_seconds_per_ball": stats([i["build_seconds"] for i in insts]),
                "share_states_ok": stats([i["eval_feasibility"]["share_states_ok"] for i in insts]),
                "cost_scale": stats([i["calibration"]["cost_scale"] for i in insts]),
                "goal_bonus": stats([i["calibration"]["goal_bonus"] for i in insts]),
                "deg4_share": stats([c["deg4_share"] for c in cov]),
                "deg4_share_intersections": stats([c["deg4_share_intersections"] for c in cov]),
                "right_angle_share": stats([c["right_angle_share"] for c in cov]),
                "capacity": cap}
            print(cell, json.dumps(summary["cells"][cell]), flush=True)
    (OUT / "summary.json").write_bytes(json.dumps(summary, indent=1).encode())


if __name__ == "__main__":
    main()

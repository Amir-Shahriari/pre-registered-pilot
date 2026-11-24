"""Evidence for the F3 perturbation rates (amendment 2): how often the goal can be reached, and
how often a held-out evaluation could be drawn, under several perturbation levels, on F1, F2
and F3 instance topologies. Topology only: no training, no outcome.

  .venv/Scripts/python.exe scripts/f3_connectivity.py   (writes results/f3_connectivity.json)

Instances:
- F1: stage A's instances, seeds 0-3, at d = 16, 32 and 48.
- F2: built with a test-only master seed (777), seeds 0-3, without the acceptance rule.
- F3: the first 10 places of the forward walk, centre attempt 0, without the acceptance rule.
For each instance and level, dsp.families.eval_feasibility counts on 20 perturbation states
(its own seeded stream):
- goal_reachable: the share of states with the goal active and reachable from at least one
  band candidate;
- usable: the share of states with at least 40 band candidates active and able to reach the
  goal, which is what one evaluation needs.
Medians over instances are reported per family and diameter. Decision (2026-11-25, before any
F3 instance was built): F3 runs at half the thesis rates, which brings its goal reachability
to about F1's under the thesis rates. F2 keeps the thesis rates.
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp.families import eval_feasibility, f3_balls, f3_order  # noqa: E402
from dsp.instances import _finish, _weight_seed, build_instance_graph, make_instance  # noqa: E402

LEVELS = [(0.15, 0.05), (0.075, 0.025), (0.05, 0.05), (0.05, 0.01)]


def measure(g, s, t, pe, pn, seed) -> tuple[float, float]:
    g = copy.deepcopy(g)
    g.deactivate_prob, g.node_deactivate_prob = pe, pn
    ev = eval_feasibility(g, s, t, 40, (0.5, 1.0), 20, seed)
    return ev["share_states_ok"], float(np.mean(np.array(ev["state_counts"]) > 0))


def main() -> None:
    a = yaml.safe_load(open(ROOT / "configs" / "stage_a.yaml"))
    f1 = {(i["target_diameter"], i["seed_index"]): i
          for i in json.load(open(ROOT / "results" / "stage_a" / "instances.json"))["instances"]}
    f2c = copy.deepcopy(yaml.safe_load(open(ROOT / "configs" / "stage_b_f2.yaml")))
    f2c["instances"]["master_seed"] = 777
    f2c["instances"]["eval_min_share"] = 0.0
    f3c = yaml.safe_load(open(ROOT / "configs" / "stage_b_f3.yaml"))
    ic = f3c["instances"]
    raw: dict = {}
    for D in (16, 32, 48):
        for s in range(4):
            i = f1[(D, s)]
            g = build_instance_graph(a, i)
            for lv in LEVELS:
                raw.setdefault(f"F1|{D}|{lv}", []).append(measure(g, i["start"], i["goal"], *lv, 100 + s))
            i2 = make_instance(f2c, s, D)
            g2 = build_instance_graph(f2c, i2)
            for lv in LEVELS:
                raw.setdefault(f"F2|{D}|{lv}", []).append(measure(g2, i2["start"], i2["goal"], *lv, 200 + s))
        for gid in f3_order(f3c)[:10]:
            key = int(gid)
            for a_, c, R, graph, base in f3_balls(gid, D, 1):
                rec = {"family": "F3", "target_diameter": D, "geonameid": gid, "attempt": a_, "centre": c,
                       "R": R, "diameter": D, "graph": graph,
                       "weight_seed": _weight_seed(ic["master_seed"], key, 3), "master_seed": ic["master_seed"]}
                inst = _finish(f3c, rec, key, D)
                g3 = build_instance_graph(f3c, inst)
                for lv in LEVELS:
                    raw.setdefault(f"F3|{D}|{lv}", []).append(measure(g3, inst["start"], inst["goal"], *lv, 300 + key % 1000))
    table = {k: {"n": len(v), "usable_median": float(np.median([x[0] for x in v])),
                 "goal_reachable_median": float(np.median([x[1] for x in v]))} for k, v in raw.items()}
    out = {"levels_edge_node": LEVELS, "table": table, "raw": raw, "method": __doc__.strip()}
    (ROOT / "results" / "f3_connectivity.json").write_bytes(json.dumps(out, indent=1).encode())
    for lv in LEVELS:
        print(f"edge {lv[0]} node {lv[1]}: " + " | ".join(
            f"{fam} d{D} {table[f'{fam}|{D}|{lv}']['goal_reachable_median']:.2f}"
            for fam in ("F1", "F2", "F3") for D in (16, 32, 48)))


if __name__ == "__main__":
    main()

"""Amendment 1: checks the rebuilt 60-seed instance file against the registered 30-seed one.

1. Seeds 0-29: every instance equals the registered one (results/stage_a/instances.json at
   a3e7c50) field for field, so the rebuild used the same generator rules.
2. Every instance: achieved diameter = target, training query one diameter apart, built from a
   clean tree; d = 48 instances are the bare lattice; mean-degree ranges per diameter.
3. Pre-seed: the thesis 3-state library (A* + Yen k = 3) has at least one route for every
   instance, so the registered fallback (more states) is never needed. Topology only, no training.
Usage: .venv/Scripts/python.exe scripts/check_instances_a1.py   (writes results/stage_a/instances_check_a1.json)
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402

from dsp.demos import preseed_library  # noqa: E402
from dsp.instances import build_instance_graph  # noqa: E402
from qwarm.oracles.pool import build_oracle_pool  # noqa: E402

REGISTERED_COMMIT = "a3e7c50"


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "configs" / "stage_a.yaml"))
    new = json.load(open(ROOT / "results" / "stage_a" / "instances.json"))
    old = json.loads(subprocess.run(["git", "show", f"{REGISTERED_COMMIT}:results/stage_a/instances.json"],
                                    cwd=ROOT, capture_output=True, check=True).stdout)
    key = lambda i: (i["target_diameter"], i["seed_index"])  # noqa: E731
    nmap, omap = {key(i): i for i in new["instances"]}, {key(i): i for i in old["instances"]}
    assert len(nmap) == len(new["instances"]) == 4 * 60 and len(omap) == 4 * 30
    identical = [k for k in omap if nmap[k] == omap[k]]
    if len(identical) != len(omap):
        raise SystemExit(f"seeds 0-29 differ from the registered instances: "
                         f"{sorted(set(omap) - set(identical))[:5]}")
    assert set(nmap) == {(D, s) for D in cfg["diameters"] for s in range(60)}
    assert new["git_dirty"] is False
    deg: dict = {}
    for (D, s), i in nmap.items():
        assert i["diameter"] == D == i["query_hops"] and i["master_seed"] == cfg["instances"]["master_seed"]
        if D == 48:
            assert i["n_chords"] == 0
        deg.setdefault(D, []).append(i["mean_degree"])
    T = cfg["train"]
    routes = {}
    for (D, s), i in sorted(nmap.items()):
        g = build_instance_graph(cfg, i)
        ek = {"mask_visited": True, **{k: i["calibration"][k] for k in ("goal_bonus", "cost_scale")}}
        oracles = build_oracle_pool(g.nodes, g.graph, T["oracle_pool"], s)
        lib = preseed_library(g, oracles, [(i["start"], i["goal"])], T["pre_seed_n_states"],
                              T["pre_seed_k_paths"], T["gamma"], ek)
        routes[f"d{D}_s{s}"] = len(lib)
    need_fallback = sorted(k for k, n in routes.items() if n == 0)
    out = {"registered_commit": REGISTERED_COMMIT, "instances_git_commit": new["git_commit"],
           "n_instances": len(nmap), "seeds_0_29_identical_to_registered": len(identical),
           "mean_degree_range": {D: [min(v), max(v)] for D, v in sorted(deg.items())},
           "attempts_max": max(i["attempt"] for i in nmap.values()),
           "preseed_routes_3_states": {"min": min(routes.values()), "max": max(routes.values()),
                                       "instances_with_fewer_than_3": sorted(k for k, n in routes.items() if n < 3),
                                       "instances_needing_fallback": need_fallback},
           "preseed_routes_by_instance": routes}
    (ROOT / "results" / "stage_a" / "instances_check_a1.json").write_bytes(json.dumps(out, indent=1).encode())
    print(json.dumps({k: v for k, v in out.items() if k != "preseed_routes_by_instance"}, indent=1))


if __name__ == "__main__":
    main()

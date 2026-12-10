"""Amendment 14, E7: solver timing on the agents' own workloads (Dijkstra and A*; no D* Lite).

Per cell (configs/paper1_e7_cost.yaml): the first `n_instances` instances of the cell's registered
instances file. On each, the graph is rebuilt and moved to perturbation state 1; `n_starts` held-out
starts are drawn exactly as the units draw them (dsp.graphs.heldout_starts, band [0.5, 1.0], rng
[master_seed, seed_index, D, 4]); every (start, goal) query is solved by the repository's
ClassicalDijkstra and ClassicalAStar (the demonstration oracle) and timed with perf_counter. The graph
then moves to state 2 and the same queries are re-solved (re-solve time after a perturbation;
queries whose start became inactive are skipped). Where the cell has a saved default-setting agent
(`agent_unit`), its inference is timed on the same state-1 queries: one encode per state plus the
greedy rollouts, per query.
Run single-threaded on an otherwise idle machine, after every training unit (section 8).

  python -m dsp.cost_bench [--profile smoke]    -> results/paper1_e7/cost_bench.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

import numpy as np
import yaml

from dsp import ROOT

CONFIG = "configs/paper1_e7_cost.yaml"
STREAM_TAG = 4


def _timed(fn, *a) -> tuple[float, object]:
    t = time.perf_counter()
    r = fn(*a)
    return time.perf_counter() - t, r


def bench_cell(cell: dict, n_instances: int, n_starts: int, band, allow_missing_agent: bool = False) -> dict:
    from dsp.graphs import heldout_starts
    from dsp.instances import build_instance_graph
    from qwarm.oracles.classical_astar import ClassicalAStar
    from qwarm.oracles.classical_dijkstra import ClassicalDijkstra
    cfg = yaml.safe_load(open(ROOT / cell["config"]))
    D = int(cell["diameter"])
    insts = [i for i in json.loads((ROOT / cell["instances"]).read_text())["instances"]
             if int(i["target_diameter"]) == D][:n_instances]
    agent = None
    if cell.get("agent_unit") and not (allow_missing_agent and not (ROOT / cell["agent_unit"]).exists()):
        from dsp.transfer_eval import load_agent
        agent = load_agent(ROOT / cell["agent_unit"])
    T = {"dijkstra": [], "astar": [], "dijkstra_resolve": [], "astar_resolve": [], "inference": [],
         "astar_path_hops": [], "n_nodes": []}
    for inst in insts:
        g_base = build_instance_graph(cfg, inst)
        g = build_instance_graph(cfg, inst)
        starts = None
        for k in range(1, 30):
            g.update_graph(iteration=k)
            if not g.nodes[inst["goal"]]["active"]:
                continue
            rng = np.random.default_rng([inst["master_seed"], int(inst["seed_index"]), D, STREAM_TAG])
            try:
                starts = heldout_starts(g_base, g, inst["goal"], set(), n_starts, tuple(band), rng)
                break
            except ValueError:
                continue
        if starts is None:
            continue
        T["n_nodes"].append(len(g.nodes))
        dij, ast = ClassicalDijkstra(g.nodes, g.graph), ClassicalAStar(g.nodes, g.graph)
        for s in starts:
            t, _ = _timed(dij.find_optimized_route, s, inst["goal"])
            T["dijkstra"].append(t)
            t, r = _timed(ast.find_optimized_route, s, inst["goal"])
            T["astar"].append(t)
            if r and r[1]:
                T["astar_path_hops"].append(len(r[1]) - 1)
        if agent is not None:
            from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
            from dsp.evaluate import greedy_rollout
            t0 = time.perf_counter()
            data = dynamic_graph_to_pyg(g, device=agent.device)
            agent.encode(data)
            for s in starts:
                greedy_rollout(agent, g, data, s, inst["goal"], 300)
            T["inference"].append((time.perf_counter() - t0) / len(starts))
        g.update_graph(iteration=k + 1)
        dij, ast = ClassicalDijkstra(g.nodes, g.graph), ClassicalAStar(g.nodes, g.graph)
        for s in starts:
            if not g.nodes[s]["active"]:
                continue
            T["dijkstra_resolve"].append(_timed(dij.find_optimized_route, s, inst["goal"])[0])
            T["astar_resolve"].append(_timed(ast.find_optimized_route, s, inst["goal"])[0])
    summ = lambda v: ({"n": len(v), "median": statistics.median(v), "mean": statistics.fmean(v)} if v else None)  # noqa: E731
    return {"n_instances": len(T["n_nodes"]), "median_nodes": statistics.median(T["n_nodes"]) if T["n_nodes"] else None,
            **{f"{k}_s": summ(v) for k, v in T.items() if k not in ("astar_path_hops", "n_nodes")},
            "astar_path_hops": summ(T["astar_path_hops"])}


def main() -> None:
    from dsp import stack
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--profile", choices=["smoke"], default=None)
    a = ap.parse_args()
    stack.limit_threads(1)
    cfg = yaml.safe_load(open(ROOT / a.config))
    n_inst = int(cfg["n_instances"]) if a.profile is None else 2
    out = ROOT / "results" / (cfg["results_dir"] + (f"_{a.profile}" if a.profile else "")) / "cost_bench.json"
    if a.profile is None:
        from dsp.run import check_preregistered
        if stack.git_dirty():
            raise SystemExit("refusing to run from a dirty tree; commit first")
        check_preregistered((a.config.replace("\\", "/"),))
        if out.exists():
            raise SystemExit(f"{out} exists: the benchmark runs once")
    res = {}
    for name, cell in cfg["cells"].items():
        t = time.time()
        res[name] = bench_cell(cell, n_inst, int(cfg["n_starts"]), cfg["band"], allow_missing_agent=a.profile is not None)
        print(f"{name}: {res[name]['n_instances']} instances, {time.time() - t:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(json.dumps({"cells": res, "git_commit": stack.git_commit(), "git_dirty": stack.git_dirty(),
                                "stack": stack.stack_record(__import__("torch").device("cpu"), seeds=[]),
                                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1).encode())
    print(f"-> {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

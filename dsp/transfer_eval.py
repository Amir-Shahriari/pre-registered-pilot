"""Amendment 14, E5: zero-shot transfer of saved agents to instances no unit trained on (inference only).

Sources: units that saved final weights (save.final_weights). Each agent is rebuilt as FastGNNDQN
built it (n_layers, width, encoder kind), its encoder and Q head are loaded, and nothing is trained.
Targets: held-out instances of the same family and diameter, built here (`targets`):
- F3: the 60 new places (data/f3/places_paper1, accepted at d = 24 and 32), never trained on,
  stage B's acceptance rule at the target diameter, target index j -> seed_index first + j;
- F2: new F2 instances at seed indices that no unit trained on.
Evaluation per (agent, target): the target graph is rebuilt from its instance and stepped through its
own perturbation stream (update_graph(iteration = 1, 2, ...)); the first `n_states` states in which
the goal is active and `n_starts` band starts can reach it are used. In each state, `n_starts` held-out
starts are drawn (dsp.graphs.heldout_starts, rng [master_seed, seed_index, D, 3, k]) and every
start is rolled out greedily to the target's goal (dsp.evaluate.evaluate_queries). States and starts
depend only on the target, so every agent sees the same queries.

  python -m dsp.transfer_eval targets [--profile smoke]        (topology only; before registration)
  python -m dsp.transfer_eval run --workers 31 [--profile smoke]  (experiment: clean tree, registered)
Writes results/<results_dir>/targets_<FAM>.json and units/<FAM>/s<seed>_<arm>.json (one per agent).
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np
import yaml

from dsp import ROOT

CONFIG = "configs/paper1_e5_transfer.yaml"
STREAM_TAG = 3      # heldout_eval uses tag 2; this stream is separate


# ---------------------------------------------------------------- targets
def load_cfg(path: str = CONFIG, profile: str | None = None) -> dict:
    cfg = yaml.safe_load(open(ROOT / path))
    if profile:
        cfg = copy.deepcopy(cfg)
        for fam, over in cfg["profiles"][profile].items():
            cfg["families"][fam].update(over)
        cfg["results_dir"] = f"{cfg['results_dir']}_{profile}"
    return cfg


def family_cfg(spec: dict) -> dict:
    """The target family's config (graph, weights, instance rules), at the target diameter."""
    c = yaml.safe_load(open(ROOT / spec["target_config"]))
    c["diameters"] = [int(spec["diameter"])]
    if spec.get("master_seed") is not None:
        c["instances"]["master_seed"] = int(spec["master_seed"])
    return c


def build_targets(spec: dict) -> tuple[list[dict], list[dict]]:
    from dsp.instances import _f3_place, make_instance
    from dsp.reward import calibrate
    from dsp.instances import build_instance_graph
    c = family_cfg(spec)
    D = int(spec["diameter"])
    insts, log = [], []
    if spec["family"] == "F3":
        gids = json.loads((ROOT / spec["target_places"]).read_text())["accepted_geonameids"][: int(spec["n_targets"])]
        for j, gid in enumerate(gids):
            res, lg = _f3_place(c, gid)
            log.append({"target": j, "geonameid": gid, "accepted": res is not None,
                        "attempts": {str(k): v for k, v in lg.items()}})
            if res:
                insts.append({**res[D], "seed_index": int(spec["target_seed_first"]) + j})
    else:
        for j in range(int(spec["n_targets"])):
            i = int(spec["target_seed_first"]) + j
            insts.append(make_instance(c, i, D))
    R = c["reward"]
    for inst in insts:
        inst["calibration"] = calibrate(build_instance_graph(c, inst), R["beta"], R["calib_paths"], R["calib_rng_seed"])
    return insts, log


def target_states(c: dict, inst: dict, n_states: int, n_starts: int, band, max_tries: int) -> list[tuple]:
    """[(graph at state k, starts)] for the first n_states usable perturbation states."""
    from dsp.graphs import heldout_starts
    from dsp.instances import build_instance_graph
    g_base = build_instance_graph(c, inst)
    g = build_instance_graph(c, inst)
    out = []
    for k in range(1, max_tries + 1):
        g.update_graph(iteration=k)
        if not g.nodes[inst["goal"]]["active"]:
            continue
        rng = np.random.default_rng([inst["master_seed"], int(inst["seed_index"]), int(inst["target_diameter"]), STREAM_TAG, k])
        try:
            starts = heldout_starts(g_base, g, inst["goal"], set(), n_starts, tuple(band), rng)
        except ValueError:
            continue
        out.append((k, copy.deepcopy(g), starts))
        if len(out) == n_states:
            return out
    raise RuntimeError(f"target seed {inst['seed_index']}: {len(out)} usable states in {max_tries}")


def graph_fingerprint(inst: dict) -> str:
    """SHA-256 of an instance's base graph (node coordinates and edges, canonical JSON)."""
    import hashlib
    g = inst["graph"]
    return hashlib.sha256(json.dumps({"coords": g["coords"], "edges": g["edges"]}, sort_keys=True).encode()).hexdigest()


def overlap_check(targets: list[dict], files: list[str]) -> dict:
    """Amendment 14 condition: no target may be an instance any unit trained on. Compares every
    target's base-graph fingerprint (and, for F3, its geonameid) with every instance in `files`."""
    tfp = {graph_fingerprint(t): int(t["seed_index"]) for t in targets}
    tgid = {t["geonameid"] for t in targets if "geonameid" in t}
    hits, n = [], 0
    for f in files:
        for inst in json.loads((ROOT / f).read_text())["instances"]:
            n += 1
            if graph_fingerprint(inst) in tfp or inst.get("geonameid") in tgid:
                hits.append({"file": f, "seed_index": inst["seed_index"], "target": tfp.get(graph_fingerprint(inst)),
                             "geonameid": inst.get("geonameid")})
    return {"files": files, "instances_compared": n, "overlaps": hits}


# ---------------------------------------------------------------- agents
def load_agent(weights_path: pathlib.Path):
    import torch
    from dsp.fastdqn import FastGNNDQN
    w = torch.load(io.BytesIO(weights_path.read_bytes()), map_location="cpu", weights_only=True)
    if w.get("goal_marker"):
        raise ValueError("goal-marker agents are not transferable here (marker tied to the trained goal)")
    kind = w.get("encoder_kind", "sage")
    # sage_narrow / gin_matched set their own width from the base hidden_dim; the saved hidden_dim
    # is the built width, so rebuild from the config's base width (64) for those kinds.
    base = 64 if kind in ("sage_narrow", "gin_matched") else int(w["hidden_dim"])
    agent = FastGNNDQN(node_in_dim=int(w["eval_state"]["x"].shape[1]), hidden_dim=base, lr=1e-4, gamma=0.99,
                       target_update_interval=100, seed=0, device=torch.device("cpu"),
                       n_layers=int(w["n_layers"]), **({"encoder": kind} if kind != "sage" else {}))
    if int(agent.hidden_dim) != int(w["hidden_dim"]):
        raise ValueError(f"{weights_path}: rebuilt width {agent.hidden_dim}, saved {w['hidden_dim']}")
    agent._encoder_raw.load_state_dict(w["encoder"])
    agent._q_head_raw.load_state_dict(w["q_head"])
    return agent


def evaluate_agent(agent, states_by_target: dict, budgets: list[int], primary: int) -> list[dict]:
    from dsp.evaluate import evaluate_queries
    rows = []
    for tseed, (goal, states) in states_by_target.items():
        reach, ratios, n = 0, [], 0
        for k, g, starts in states:
            g2 = copy.deepcopy(g)                       # rollouts do not change the graph; copy for safety
            for r in evaluate_queries(agent, g2, [(s, goal) for s in starts], budgets):
                n += 1
                reach += bool(r[f"reach_{primary}"])
                if r[f"cost_ratio_{primary}"] is not None:
                    ratios.append(r[f"cost_ratio_{primary}"])
        rows.append({"target_seed": tseed, "n_queries": n, "reach": reach / n,
                     "median_cost_ratio": float(np.median(ratios)) if ratios else None})
    return rows


# ---------------------------------------------------------------- driver
_W: dict = {}


def _init(cfg: dict, fam_targets: dict) -> None:
    from dsp import stack
    stack.limit_threads(1)
    E = cfg["eval"]
    _W["states"] = {}
    for fam, (c, insts) in fam_targets.items():
        st = {}
        for inst in insts:
            states = target_states(c, inst, int(E["n_states"]), int(E["n_starts"]), E["band"], int(E["max_state_tries"]))
            st[int(inst["seed_index"])] = (inst["goal"], states)
        _W["states"][fam] = st


def _task(t: tuple) -> dict:
    from dsp import stack
    fam, src_unit, weights, out_path, budgets, primary, meta = t
    t0 = time.time()
    agent = load_agent(pathlib.Path(weights))
    rows = evaluate_agent(agent, _W["states"][fam], budgets, primary)
    u = json.loads(pathlib.Path(src_unit).read_text())
    rec = {"family": fam, "source_unit": pathlib.Path(src_unit).relative_to(ROOT).as_posix(),
           "arm": u["row"]["arm"], "seed": int(u["row"]["seed"]), "source_diameter": int(u["row"]["target_diameter"]),
           "targets": rows, "transfer_reach": float(np.mean([r["reach"] for r in rows])),
           "wall_s": time.time() - t0, **meta, "git_dirty": stack.git_dirty()}
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(json.dumps(rec, indent=1).encode())
    os.replace(tmp, p)
    return {"fam": fam, "arm": rec["arm"], "seed": rec["seed"], "reach_done": True, "s": rec["wall_s"]}


def source_units(spec: dict) -> list[tuple[pathlib.Path, pathlib.Path]]:
    out = []
    for src in spec["sources"]:
        folder = ROOT / src["results"] / "units" / f"d{int(spec['diameter'])}"
        for s in range(int(src["first"]), int(src["first"]) + int(src["n"])):
            for arm in src["arms"]:
                j = folder / f"s{s}_{arm}.json"
                out.append((j, j.with_suffix(".pt")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["targets", "run"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--profile", choices=["smoke"], default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    from dsp import stack
    cfg = load_cfg(a.config, a.profile)
    root = ROOT / "results" / cfg["results_dir"]
    if a.what == "targets":
        for fam, spec in cfg["families"].items():
            p = root / f"targets_{fam}.json"
            if p.exists():
                raise SystemExit(f"{p} exists; targets are built once")
            insts, log = build_targets(spec)
            ov = overlap_check(insts, list(spec.get("exclude_instances", [])))
            if ov["overlaps"]:
                raise SystemExit(f"{fam}: targets overlap trained instances: {ov['overlaps'][:3]}")
            print(f"{fam}: no overlap with {ov['instances_compared']} instances in {len(ov['files'])} files", flush=True)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(json.dumps({"instances": insts, "place_log": log, "overlap_check": ov,
                                      "git_commit": stack.git_commit(),
                                      "git_dirty": stack.git_dirty()}, indent=1).encode())
            print(f"{fam}: {len(insts)} targets -> {p.relative_to(ROOT).as_posix()}", flush=True)
        return
    prereg = None
    if a.profile is None:
        from dsp.run import check_preregistered
        if stack.git_dirty():
            raise SystemExit("refusing to run the experiment from a dirty tree; commit first")
        req = [a.config.replace("\\", "/")] + [f"results/{cfg['results_dir']}/targets_{f}.json" for f in cfg["families"]]
        prereg = check_preregistered(tuple(req))
    fam_targets, tasks = {}, []
    E = cfg["eval"]
    meta = {"mode": a.profile or "experiment", "prereg": prereg, "git_commit": stack.git_commit(),
            "config_sha256": stack.sha256_file(ROOT / a.config)}
    for fam, spec in cfg["families"].items():
        insts = json.loads((root / f"targets_{fam}.json").read_text())["instances"]
        fam_targets[fam] = (family_cfg(spec), insts)
        for j, w in source_units(spec):
            if not w.exists():
                raise SystemExit(f"{w} missing: the source unit saved no weights")
            o = root / "units" / fam / f"{j.stem}.json"
            if not o.exists():
                tasks.append((fam, str(j), str(w), str(o), list(E["budgets"]), int(E["primary_budget"]), meta))
    print(f"{len(tasks)} agents | {a.workers} workers | commit {(stack.git_commit() or 'none')[:7]}"
          f"{' DIRTY' if stack.git_dirty() else ''} | {meta['mode']}", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg, fam_targets)) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks), 1):
            # the dirty flag is recorded per agent, as dsp.run records it per unit
            print(f"[{time.time() - t0:7.0f}s] {i}/{len(tasks)} {r['fam']} s{r['seed']} {r['arm']} {r['s']:.0f}s", flush=True)
    print(f"finished {len(tasks)} agents in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

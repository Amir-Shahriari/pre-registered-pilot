"""Paper 1, F3: build D = 24 instances with separate instance and training-seed indices (development only).

Stage B uses one index, `seed_index`. It names the place (the i-th accepted place) and also
seeds training (dsp/arms.py reads inst["seed_index"]). Paper 1 keeps the two apart:

  instance_index    the i-th accepted place along the walk. It fixes the place, centre attempt,
                    ball, edge weights and query. These are keyed by the place's geonameid, as in
                    stage B, so they do not depend on either index.
  train_seed_index  the training (RL) seed. With --seeds-per-instance 2, one place carries two
                    training seeds (the fallback in decision D2). Each gets its own record with the
                    same instance_index and graph.
  seed_index        = train_seed_index, so the existing runner (dsp/arms.py, dsp/run.py) seeds
                    training from it unchanged.

Acceptance is stage B's rule per diameter (scripts/f3_extend_places.place_accept). A place is
used if it hosts an accepted ball at every diameter in --require (default 24 32, an open
decision). The record emitted is the one at --emit (default 24).

Development only: places come from the backward walk, the repo's dev convention
(configs/stage_b_f3.yaml `profiles`, place_direction: backward). Forward (experiment) places
are refused here.

  .venv/Scripts/python.exe scripts/f3_d24_instances.py --n-places 6 [--seeds-per-instance 1]
Writes results/dev_paper1/f3_d24/instances.json (LF).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import f3_extend_places as X  # noqa: E402

OUT = ROOT / "results" / "dev_paper1" / "f3_d24" / "instances.json"


def assign_indices(gids: list[str], seeds_per_instance: int, first_train_seed: int = 0) -> list[dict]:
    """[{instance_index, train_seed_index, geonameid}]: instance i is the i-th place; its training
    seeds are consecutive, first_train_seed + i * seeds_per_instance + j."""
    if seeds_per_instance < 1:
        raise ValueError("seeds_per_instance must be >= 1")
    return [{"instance_index": i, "train_seed_index": first_train_seed + i * seeds_per_instance + j, "geonameid": g}
            for i, g in enumerate(gids) for j in range(seeds_per_instance)]


def with_indices(inst: dict, idx: dict) -> dict:
    return {**inst, "instance_index": idx["instance_index"], "train_seed_index": idx["train_seed_index"],
            "seed_index": idx["train_seed_index"]}


def build(cfg: dict, gids: list[str], n_places: int, require: list[int], emit: int,
          seeds_per_instance: int, first_train_seed: int, calibrate_reward: bool = True) -> dict:
    from dsp.instances import build_instance_graph
    from dsp.reward import calibrate
    if emit not in require:
        raise ValueError("--emit must be one of --require")
    t0 = time.time()
    accepted: list[tuple[str, dict]] = []
    walk_log = []
    for g in gids:
        t1 = time.time()
        res, lg = X.place_accept(cfg, g, require)
        walk_log.append({"geonameid": g, "accepted_as_instance": len(accepted) if res else None,
                         "attempts": {str(D): v for D, v in lg.items()}, "seconds": round(time.time() - t1, 2)})
        if res:
            accepted.append((g, res[emit]))
            if len(accepted) >= n_places:
                break
    R = cfg["reward"]
    insts = []
    for idx in assign_indices([g for g, _ in accepted], seeds_per_instance, first_train_seed):
        base = dict(accepted)[idx["geonameid"]]
        inst = with_indices(base, idx)
        if calibrate_reward:
            inst["calibration"] = calibrate(build_instance_graph(cfg, inst), R["beta"], R["calib_paths"],
                                            R["calib_rng_seed"])
        insts.append(inst)
    sizes = [len(i["graph"]["coords"]) for _, i in accepted]
    stats = {"n_tried": len(walk_log), "n_accepted": len(accepted),
             "acceptance_rate": round(len(accepted) / len(walk_log), 4) if walk_log else None,
             "nodes_min": min(sizes) if sizes else None, "nodes_median": statistics.median(sizes) if sizes else None,
             "nodes_max": max(sizes) if sizes else None,
             "edges": [len(i["graph"]["edges"]) for _, i in accepted],
             "R": [i["R"] for _, i in accepted], "attempt": [i["attempt"] for _, i in accepted],
             "seconds": round(time.time() - t0, 1)}
    return {"instances": insts, "place_walk": walk_log, "stats": stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-places", type=int, default=6)
    ap.add_argument("--require", type=int, nargs="+", default=[24, 32])
    ap.add_argument("--emit", type=int, default=24)
    ap.add_argument("--seeds-per-instance", type=int, default=1)
    ap.add_argument("--first-train-seed", type=int, default=0)
    ap.add_argument("--direction", default="backward")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.direction != "backward":
        raise SystemExit("development only: dev places are the backward walk")
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists; pass --force to overwrite (dev output)")
    from dsp import stack
    cfg = X.load_cfg()
    gids = X.dev_places()
    gids = [g for g in gids if X.place_file(g) is not None]
    res = build(cfg, gids, a.n_places, a.require, a.emit, a.seeds_per_instance, a.first_train_seed)
    for i in res["instances"]:
        print(f"instance {i['instance_index']} train seed {i['train_seed_index']}: place {i['geonameid']} "
              f"attempt {i['attempt']} R {i['R']} diameter {i['diameter']}, {len(i['graph']['coords'])} nodes, "
              f"query {i['query_hops']} hops", flush=True)
    print(json.dumps(res["stats"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(json.dumps({**res, "purpose": "Paper 1 development, D = 24 (dev places, backward walk; not registered)",
                                "config": "configs/stage_b_f3.yaml", "require": sorted(a.require), "emit": a.emit,
                                "seeds_per_instance": a.seeds_per_instance,
                                "git_commit": stack.git_commit(), "git_dirty": stack.git_dirty(),
                                "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}, indent=1).encode())


if __name__ == "__main__":
    main()

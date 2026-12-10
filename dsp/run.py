"""Driver: instances, then (diameter, seed, arm) units in parallel worker processes.

  python -m dsp.run instances [--profile smoke|dev]
      topology only: builds every instance (exact diameter, diametral query, calibration) and
      writes results/<tag>/instances.json. No training.
  python -m dsp.run units --workers N [--device cpu|cuda] [--profile smoke|dev]
      trains and evaluates every unit; one JSON file per unit, written atomically, with the
      full stack record; existing unit files are skipped, so a killed run resumes.

Instances need no pre-registration (no training). Profiles (configs/stage_a.yaml `profiles`)
run on dev instances from a different master seed, never the experiment's: `smoke` is the M1
pipeline check, `dev` the M2 learning curves that set the budget. Without a profile the
experiment needs a clean tree, the committed pre-registration (prereg/SHA256SUMS lists
prereg/pilot.yaml, prereg/pilot.md, the config and instances.json, and every hash must match)
and no command-line overrides.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import pathlib
import time

import yaml

from dsp import ROOT

CONFIG = "configs/stage_a.yaml"


PROFILE_KEYS = {"master_seed": ("instances", "master_seed"),
                "n_iterations": ("train", "n_iterations"),
                "episodes_per_iteration": ("train", "episodes_per_iteration"),
                "checkpoint_every": ("eval", "checkpoint_every"),
                "place_direction": ("places", "direction")}


def load_config(path: str, profile: str | None) -> tuple[dict, dict]:
    cfg = yaml.safe_load(open(ROOT / path))
    overrides: dict = {}
    if profile:
        prof = cfg["profiles"][profile]
        cfg = copy.deepcopy(cfg)
        for k, v in prof.items():
            if k == "seed_indices":
                overrides["seeds"] = list(v)
                continue
            if k == "instances_file":               # depth profiles: F1 dev instances
                cfg["instances_file"] = v
                overrides["instances_file"] = v
                continue
            sec, key = PROFILE_KEYS[k]
            cfg[sec][key] = v
            overrides[f"{sec}.{key}"] = v
    return cfg, overrides


def seed_indices(cfg: dict, profile: str | None) -> list[int]:
    """A profile's seed indices; else the config's explicit `seeds.indices` (amendment 3, the F3
    thesis-rate sensitivity arm); else seeds first .. first + n - 1."""
    if profile:
        return list(cfg["profiles"][profile]["seed_indices"])
    S = cfg["seeds"]
    if "indices" in S:
        return [int(i) for i in S["indices"]]
    return list(range(S["first"], S["first"] + S["n"]))


def check_preregistered(required: tuple[str, ...] = ()) -> dict:
    """The experiment may run only after the pre-registration is committed and unchanged, and
    only with the files it registers (`required`: the config and instances actually used)."""
    from dsp import stack
    sums = ROOT / "prereg" / "SHA256SUMS"
    if not sums.exists():
        raise SystemExit("no pre-registration (prereg/SHA256SUMS): experiment runs are not authorised")
    rec = {}
    for line in sums.read_text().splitlines():
        h, name = line.split()
        if stack.sha256_file(ROOT / name) != h:
            raise SystemExit(f"{name} differs from its pre-registered hash")
        if stack._git("status", "--porcelain", "--", name):
            raise SystemExit(f"{name} is not committed")
        rec[name] = h
    missing = [r for r in required if r not in rec]
    if missing:
        raise SystemExit(f"not covered by the pre-registration: {missing}")
    return rec


def _describe(inst: dict) -> str:
    if inst.get("family") == "DIMACS":
        where = f"{inst['region']} centre {inst['centre_dimacs_id']} (walk {inst['walk_position']}), R {inst['R']}"
    elif inst.get("family") == "F3":
        where = f"place {inst['geonameid']} centre {inst['centre']} (attempt {inst['attempt']}), R {inst['R']}"
    elif inst.get("family") == "F2":
        where = f"point set {inst['attempt']}, R {inst['R']}"
    else:
        where = f"grid seed {inst['grid_seed']} (attempt {inst['attempt']}), {inst['n_chords']} chords"
    return (f"d={inst['target_diameter']:>2} seed {inst['seed_index']:>2}: {where}, diameter "
            f"{inst['diameter']}, {inst['n_nodes']} nodes, mean degree {inst['mean_degree']:.2f}, "
            f"query {inst['start']}->{inst['goal']} ({inst['query_hops']} hops)")


def build_instances(cfg: dict, idxs: list[int], out: pathlib.Path) -> list[dict]:
    from dsp import stack
    from dsp.instances import build_instance_graph, family, make_f3_instances, make_instance
    from dsp.reward import calibrate
    R = cfg["reward"]
    extra = {}
    if family(cfg) == "DIMACS":         # paper 1: one region per config; make_cell calibrates
        from dsp.dimacs import load_region, make_cell
        X = cfg["dimacs"]
        region = load_region(X["region"])
        insts, extra["ball_walk"] = [], {}
        for D in cfg["diameters"]:
            cell, extra["ball_walk"][str(D)] = make_cell(cfg, region, D, max(idxs) + 1, X["direction"])
            if len(cell) < max(idxs) + 1:
                raise SystemExit(f"DIMACS {X['region']} d{D}: {len(cell)} accepted balls, need {max(idxs) + 1}")
            for i in idxs:
                cell[i]["seed_index"] = i
                insts.append(cell[i])
        for inst in insts:
            print(_describe(inst), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(json.dumps({"instances": insts, **extra, "git_commit": stack.git_commit(),
                                    "git_dirty": stack.git_dirty()}, indent=1).encode())
        return insts
    if family(cfg) == "F3" and cfg["places"].get("from_instances"):     # amendment 13: registered places
        from dsp.instances import make_f3_instances_at_places
        insts, extra["place_log"] = make_f3_instances_at_places(cfg, idxs, cfg["places"]["from_instances"])
    elif family(cfg) == "F3":
        insts, extra["place_walk"] = make_f3_instances(cfg, idxs)
    else:
        insts = [make_instance(cfg, i, D) for D in cfg["diameters"] for i in idxs]
    for inst in insts:
        inst["calibration"] = calibrate(build_instance_graph(cfg, inst), R["beta"],
                                        R["calib_paths"], R["calib_rng_seed"])
        print(_describe(inst), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(json.dumps({"instances": insts, **extra, "git_commit": stack.git_commit(),
                                "git_dirty": stack.git_dirty()}, indent=1).encode())   # LF on every OS
    return insts


def results_tag(cfg: dict, profile: str | None) -> str:
    """results/<tag>: stage A keeps its folders (stage_a, dev, smoke, bench); a config with a
    results_dir uses it, and <results_dir>_<profile> for profiles."""
    base = cfg.get("results_dir")
    if base is None:
        return profile or "stage_a"
    return f"{base}_{profile}" if profile else base


def instances_path(cfg: dict, root: pathlib.Path, instances_from: str | None) -> pathlib.Path:
    if instances_from:
        return ROOT / "results" / instances_from / "instances.json"
    if cfg.get("instances_file"):                  # the depth axis reuses stage A's F1 instances
        return ROOT / cfg["instances_file"]
    return root / "instances.json"


_WORKER: dict = {}


def _init_worker(n_threads: int, device: str) -> None:
    from dsp import stack
    from dsp.device import require_device
    _WORKER["threads"] = stack.limit_threads(n_threads)
    _WORKER["device"] = require_device(device)


def _work(task: tuple) -> dict:
    from dsp import arms, stack
    cfg, overrides, cfg_sha, inst, arm, out_path, mode, prereg = task
    if stack.thread_record() != _WORKER["threads"]:
        raise RuntimeError("worker thread settings changed")
    dev = _WORKER["device"]
    t0 = time.time()
    row = arms.run_arm(arm, inst, cfg, dev)
    if row["device_used"].split(":")[0] != dev.type:
        raise RuntimeError(f"model ran on {row['device_used']}, asked for {dev}")
    weights = row.pop("_weights", None)         # amendment 10: save.final_weights
    out_path = pathlib.Path(out_path)
    weights_rec = {}
    if weights is not None:
        import hashlib
        import torch
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wp, wtmp = out_path.with_suffix(".pt"), out_path.with_suffix(".pt.tmp")
        torch.save(weights, wtmp)
        os.replace(wtmp, wp)
        weights_rec = {"weights_file": wp.name, "weights_sha256": hashlib.sha256(wp.read_bytes()).hexdigest()}
    unit = {"mode": mode, "row": row, "instance": inst, "config_sha256": cfg_sha,
            "config_overrides": overrides, "config": cfg, "prereg": prereg,
            "stack": {**stack.stack_record(dev, seeds=[inst["seed_index"]]), **_WORKER["threads"]},
            "wall_s": time.time() - t0,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **weights_rec}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(json.dumps(unit, indent=1).encode())
    os.replace(tmp, out_path)
    return {"d": inst["target_diameter"], "seed": inst["seed_index"], "arm": arm,
            "train_s": row["train_s"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["instances", "units"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--profile", choices=["smoke", "dev", "bench"], default=None)
    ap.add_argument("--smoke", action="store_true", help="same as --profile smoke")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default=None, help="overrides the config device (logged)")
    ap.add_argument("--diameters", default=None, help="comma list, subset of the config's")
    ap.add_argument("--tag", default=None, help="results subfolder (default: profile name or stage_a)")
    ap.add_argument("--instances-from", default=None,
                    help="profiles only: read instances.json from results/<this> (same master seed)")
    a = ap.parse_args()
    profile = "smoke" if a.smoke else a.profile

    from dsp import arms, stack
    cfg, overrides = load_config(a.config, profile)
    arms.check_config(cfg)
    if a.device:
        overrides["device"] = a.device
        cfg["device"] = a.device
    tag = a.tag or results_tag(cfg, profile)
    root = ROOT / "results" / tag
    idxs = seed_indices(cfg, profile)
    mode = profile or "experiment"
    prereg = None
    if mode == "experiment":
        if stack.git_dirty():
            raise SystemExit("refusing to run the experiment from a dirty tree; commit first")
        if overrides or a.diameters or a.tag or a.instances_from:
            raise SystemExit("the experiment runs the pre-registered config as committed: "
                             "no --device/--diameters/--tag/--instances-from overrides")

    inst_path = instances_path(cfg, root, a.instances_from)
    if a.what == "instances":                      # topology only: allowed before pre-registration
        if cfg.get("instances_file"):
            raise SystemExit(f"this config reuses {cfg['instances_file']}; nothing to build")
        if inst_path.exists():
            raise SystemExit(f"{inst_path} exists; instances are built once")
        build_instances(cfg, idxs, inst_path)
        return
    if mode == "experiment":
        prereg = check_preregistered((a.config.replace("\\", "/"),
                                      inst_path.relative_to(ROOT).as_posix()))
    if not inst_path.exists():
        raise SystemExit(f"{inst_path} missing: run `python -m dsp.run instances` first")
    insts = json.load(open(inst_path))["instances"]
    if any(i["master_seed"] != cfg["instances"]["master_seed"] for i in insts):
        raise SystemExit(f"{inst_path} was built from another master seed than this config/profile")
    if cfg.get("train_seed_offsets") is not None:     # amendment 13: several training seeds per instance
        from dsp.instances import with_train_seeds
        offs = [int(o) for o in cfg["train_seed_offsets"]]
        insts = with_train_seeds([i for i in insts if i["seed_index"] in idxs], offs)
        idxs = [i + o for o in offs for i in idxs]
    diam = [int(x) for x in a.diameters.split(",")] if a.diameters else cfg["diameters"]
    cfg_sha = stack.sha256_file(ROOT / a.config)
    n_threads = int(cfg["runtime"]["threads_per_run"])
    for k in stack.THREAD_ENV:
        os.environ[k] = str(n_threads)

    tasks = []
    for D in sorted(diam, reverse=True):           # longest horizons first
        for inst in insts:
            if inst["target_diameter"] != D or inst["seed_index"] not in idxs:
                continue
            for arm in cfg["arms"]:
                if not arms.arm_runs_at(cfg, arm, D):
                    continue
                p = root / "units" / f"d{D}" / f"s{inst['seed_index']}_{arm}.json"
                if not p.exists():
                    tasks.append((cfg, overrides, cfg_sha, inst, arm, str(p), mode, prereg))
    print(f"{len(tasks)} units | {a.workers} workers | device {cfg['device']} | "
          f"{n_threads} thread(s) per run | commit {(stack.git_commit() or 'none')[:7]}"
          f"{' DIRTY' if stack.git_dirty() else ''} | {mode}", flush=True)
    t0 = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(n_threads, cfg["device"]),
                  maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_work, tasks):
            done += 1
            print(f"[{time.time() - t0:7.0f}s] {done}/{len(tasks)} d{r['d']} s{r['seed']} "
                  f"{r['arm']:<17} train {r['train_s']:.0f}s", flush=True)
    print(f"finished {done} units in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

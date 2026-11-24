"""Stage B runtime estimate (amendment 2), from short timed units on dev instances only.

  .venv/Scripts/python.exe scripts/runtime_estimate_b.py [--workers 31]

1. Short units (12 iterations, evaluation after every one, as in the experiment) run under the
   same 31-worker load, all at once:
   - F1 reference: stage A's dev instances, master seed 99991122;
   - F2 and F3: their `bench` profiles (F2 dev master seed; F3 dev places, the frame walked
     backward);
   - depth: L = 4 and 8 on the F1 dev instances.
   Two dev seeds per cell; arms as in each design.
2. Each stage B cell (family or depth, D, arm) is estimated by stage A's measured mean unit time
   for (D, arm), at 100 iterations under the same 31-worker load, times the ratio of the cell's
   mean short-unit time to F1's at the same (D, arm).
3. Wall time = summed unit time / workers. On stage A this gives 595.6 h / 31 = 19.2 h, against
   19.6 h measured.
Writes results/bench_b/short_units.json and results/runtime_estimate_b.json. No experiment
instance is used.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp import stack  # noqa: E402
from dsp.run import load_config  # noqa: E402

N_ITER = 12
SEEDS = (0, 1)
P1_ARMS = ("A0_cold", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route", "A5_matched_count")
P2_ARMS = ("A0_cold", "A3_goal_adjacent", "A4_full_route")
OUT = ROOT / "results" / "bench_b"


def _short(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["train"]["n_iterations"] = N_ITER
    cfg["eval"]["checkpoint_every"] = 1
    return cfg


def _instances(path: pathlib.Path) -> dict:
    return {(i["target_diameter"], i["seed_index"]): i for i in json.load(open(path))["instances"]}


def tasks() -> list[tuple]:
    out = []
    f1 = _short(load_config("configs/stage_a.yaml", None)[0])
    f1_inst = _instances(ROOT / "results" / "dev" / "instances.json")
    for D in (16, 32, 48):
        for s in SEEDS:
            for arm in P1_ARMS:
                out.append((("F1", D, arm, s), f1, f1_inst[(D, s)], arm))
    for fam, cfg_name in (("F2", "configs/stage_b_f2.yaml"), ("F3", "configs/stage_b_f3.yaml")):
        cfg = _short(load_config(cfg_name, "bench")[0])
        p = ROOT / "results" / f"{cfg['results_dir']}_bench" / "instances.json"
        if not p.exists():
            subprocess.run([sys.executable, "-m", "dsp.run", "instances", "--config", cfg_name,
                            "--profile", "bench"], cwd=ROOT, check=True)
        inst = _instances(p)
        for D in (16, 32, 48):
            for s in SEEDS:
                for arm in P1_ARMS:
                    out.append(((fam, D, arm, s), cfg, inst[(D, s)], arm))
    for L in (4, 8):
        cfg = _short(load_config(f"configs/stage_b_depth_L{L}.yaml", None)[0])
        for D in (16, 48):
            for s in SEEDS:
                for arm in P2_ARMS:
                    out.append(((f"L{L}", D, arm, s), cfg, f1_inst[(D, s)], arm))
    return out


def _work(task):
    import torch
    from dsp import arms
    key, cfg, inst, arm = task
    t0 = time.time()
    row = arms.run_arm(arm, inst, cfg, torch.device("cpu"))
    return {"key": list(key), "wall_s": time.time() - t0, "train_s": row["train_s"],
            "n_nodes": inst["n_nodes"], "n_edges": inst["n_edges"]}


def _init(n):
    stack.limit_threads(n)


def estimate(short: list[dict]) -> dict:
    stage_a = {}
    for p in (ROOT / "results" / "stage_a" / "units").glob("d*/s*_*.json"):
        u = json.loads(p.read_text())
        stage_a.setdefault((u["row"]["target_diameter"], u["row"]["arm"]), []).append(u["wall_s"])
    A = {k: float(np.mean(v)) for k, v in stage_a.items()}
    m = {}
    for r in short:
        fam, D, arm, _ = r["key"]
        m.setdefault((fam, D, arm), []).append(r["wall_s"])
    m = {k: float(np.mean(v)) for k, v in m.items()}
    cells, totals = {}, {}
    design = {"F2": (P1_ARMS, (16, 32, 48)), "F3": (P1_ARMS, (16, 32, 48)),
              "L4": (P2_ARMS, (16, 48)), "L8": (P2_ARMS, (16, 48))}
    for fam, (arms_, Ds) in design.items():
        tot = 0.0
        for D in Ds:
            for arm in arms_:
                ratio = m[(fam, D, arm)] / m[("F1", D, arm)]
                unit_s = A[(D, arm)] * ratio
                cells[f"{fam}@{D}@{arm}"] = {"ratio_to_f1": ratio, "unit_s": unit_s,
                                             "stage_a_unit_s": A[(D, arm)]}
                tot += 60 * unit_s
        totals[fam] = tot
    return {"cells": cells, "summed_unit_hours": {k: v / 3600 for k, v in totals.items()},
            "check_stage_a": {"summed_unit_hours": sum(sum(v) for v in stage_a.values()) / 3600}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "short_units.json"
    if not a.estimate_only:
        for k in stack.THREAD_ENV:
            os.environ[k] = "1"
        ts = tasks()
        ts.sort(key=lambda t: -t[2]["n_nodes"])          # largest first
        print(f"{len(ts)} short units ({N_ITER} iterations) on {a.workers} workers", flush=True)
        res, t0 = [], time.time()
        with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(1,)) as pool:
            for r in pool.imap_unordered(_work, ts):
                res.append(r)
                print(f"[{time.time() - t0:6.0f}s] {len(res)}/{len(ts)} {r['key']} {r['wall_s']:.0f}s", flush=True)
        f.write_bytes(json.dumps({"n_iterations": N_ITER, "workers": a.workers, "units": res,
                                  "stack": {"git_commit": stack.git_commit()}}, indent=1).encode())
    short = json.load(open(f))["units"]
    est = estimate(short)
    w = a.workers
    est["wall_hours_at_workers"] = {k: v / w for k, v in est["summed_unit_hours"].items()}
    est["wall_hours_priority"] = {"P1 (F2 + F3)": (est["summed_unit_hours"]["F2"] + est["summed_unit_hours"]["F3"]) / w,
                                  "P2 (depth L = 4, 8)": (est["summed_unit_hours"]["L4"] + est["summed_unit_hours"]["L8"]) / w}
    est["workers"] = w
    est["method"] = __doc__.split("\n\n")[1].strip()
    (ROOT / "results" / "runtime_estimate_b.json").write_bytes(json.dumps(est, indent=1).encode())
    print(json.dumps({k: est[k] for k in ("summed_unit_hours", "wall_hours_at_workers", "wall_hours_priority")}, indent=1))


if __name__ == "__main__":
    main()

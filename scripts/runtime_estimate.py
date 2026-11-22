"""M2 runtime estimate for stage A.

Per-unit time at the full budget comes from the dev runs (60 iterations, evaluation after every
iteration, 24 CPU workers concurrently: train_s + checkpoint_eval_s + final evaluation, i.e. the
unit's wall_s). Each benchmark configuration's throughput relative to the 24-worker CPU
configuration scales it. Stage A has the same (arm, diameter) cells as dev.
For a budget beyond the dev runs' 60 iterations, each dev unit is extended linearly: its mean
training time per iteration over iterations 51-60 plus its mean checkpoint-evaluation time, per
extra iteration (per-iteration training time was flat from iteration 11 to 60 on dev).
Usage: .venv/Scripts/python.exe scripts/runtime_estimate.py [--seeds N --iterations K --out F]
  defaults: 30 seeds, 60 iterations, results/runtime_estimate.json (the M2 estimate);
  amendment 1: --seeds 60 --iterations 100 --out results/runtime_estimate_a1.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEV_WORKERS = 24
DEV_ITERATIONS = 60


def unit_seconds_at(u: dict, iterations: int) -> float:
    r = u["row"]
    if iterations <= DEV_ITERATIONS:
        if iterations != DEV_ITERATIONS:
            raise SystemExit("estimates below the dev budget are not supported")
        return float(u["wall_s"])
    it = np.asarray(r["iter_train_s"], float)
    if len(it) != DEV_ITERATIONS:
        raise SystemExit("dev unit without a full per-iteration timing record")
    per_iter = (it[-1] - it[-11]) / 10 + r["checkpoint_eval_s"] / (DEV_ITERATIONS - 1)
    return float(u["wall_s"]) + (iterations - DEV_ITERATIONS) * per_iter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=DEV_ITERATIONS)
    ap.add_argument("--out", default="results/runtime_estimate.json")
    a = ap.parse_args()
    N_SEEDS = a.seeds
    per_cell = defaultdict(list)
    for p in ROOT.glob("results/dev/units/d*/s*_*.json"):
        u = json.load(open(p))
        per_cell[(u["row"]["arm"], u["row"]["target_diameter"])].append(unit_seconds_at(u, a.iterations))
    cell_mean = {k: float(np.mean(v)) for k, v in per_cell.items()}
    unit_seconds = N_SEEDS * sum(cell_mean.values())          # summed unit wall time at 24 workers
    n_units = N_SEEDS * len(cell_mean)
    bench = json.load(open(ROOT / "results" / "benchmark.json"))["configs"]
    ref = bench.get(f"bench_cpu_w{DEV_WORKERS}")
    if ref is None:
        raise SystemExit("the benchmark has no 24-worker CPU configuration to scale from")
    base_wall_h = unit_seconds / DEV_WORKERS / 3600            # dev conditions: 24 CPU workers
    est = {}
    for name, b in bench.items():
        factor = ref["units_per_hour"] / b["units_per_hour"]
        est[name] = {"device": b["device_requested"], "workers": b["workers"],
                     "wall_h": base_wall_h * factor, "relative_throughput": 1 / factor}
    best = min(est, key=lambda k: est[k]["wall_h"])
    out = {"n_units": n_units, "summed_unit_hours_at_24_workers": unit_seconds / 3600,
           "longest_unit_s": max(max(v) for v in per_cell.values()),
           "cell_mean_unit_s": {f"{a}@{D}": v for (a, D), v in sorted(cell_mean.items())},
           "estimates": est, "fastest": best}
    if (N_SEEDS, a.iterations) != (30, DEV_ITERATIONS):          # the M2 file keeps its exact format
        out = {"n_seeds": N_SEEDS, "n_iterations": a.iterations,
               "per_iteration_extension": "dev wall_s + (iterations - 60) x (mean training s per iteration "
                                          "over 51-60 + checkpoint s per iteration)", **out}
    (ROOT / a.out).write_bytes(json.dumps(out, indent=1).encode())
    print(f"{n_units} units; summed unit time {unit_seconds / 3600:.1f} h at 24 CPU workers; "
          f"longest dev unit {out['longest_unit_s']:.0f} s")
    for k, v in sorted(est.items(), key=lambda kv: kv[1]["wall_h"]):
        print(f"  {k:<16} {v['device']:<5} {v['workers']:>3} workers: {v['wall_h']:.1f} h wall "
              f"(throughput x{v['relative_throughput']:.2f} vs 24 CPU workers)")
    print(f"fastest: {best}")


if __name__ == "__main__":
    main()

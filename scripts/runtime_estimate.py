"""M2 runtime estimate for stage A.

Per-unit time at the full budget comes from the dev runs (60 iterations, evaluation after every
iteration, 24 CPU workers concurrently: train_s + checkpoint_eval_s + final evaluation, i.e. the
unit's wall_s). Each benchmark configuration's throughput relative to the 24-worker CPU
configuration scales it. Stage A has 30 seeds and the same (arm, diameter) cells as dev.
Usage: .venv/Scripts/python.exe scripts/runtime_estimate.py   (writes results/runtime_estimate.json)
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
N_SEEDS = 30
DEV_WORKERS = 24


def main() -> None:
    per_cell = defaultdict(list)
    for p in ROOT.glob("results/dev/units/d*/s*_*.json"):
        u = json.load(open(p))
        per_cell[(u["row"]["arm"], u["row"]["target_diameter"])].append(u["wall_s"])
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
    (ROOT / "results" / "runtime_estimate.json").write_bytes(json.dumps(out, indent=1).encode())
    print(f"{n_units} units; summed unit time {unit_seconds / 3600:.1f} h at 24 CPU workers; "
          f"longest dev unit {out['longest_unit_s']:.0f} s")
    for k, v in sorted(est.items(), key=lambda kv: kv[1]["wall_h"]):
        print(f"  {k:<16} {v['device']:<5} {v['workers']:>3} workers: {v['wall_h']:.1f} h wall "
              f"(throughput x{v['relative_throughput']:.2f} vs 24 CPU workers)")
    print(f"fastest: {best}")


if __name__ == "__main__":
    main()

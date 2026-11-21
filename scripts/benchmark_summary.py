"""M2 device benchmark: the same short units (profile `bench`) run on CPU and on CUDA at several
worker counts. Throughput (units per hour of wall clock) decides the device.

Each configuration lives in results/bench_<device>_w<workers>/ with the driver log (run.log) and
nvidia-smi snapshots taken just before and after (gpu_before.csv, gpu_after.csv).
Usage: .venv/Scripts/python.exe scripts/benchmark_summary.py
Writes results/benchmark.json.
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]


def gpu_snapshot(path: pathlib.Path) -> dict | None:
    if not path.exists():
        return None
    line = [x for x in path.read_text().splitlines() if x.strip()][-1]
    util, used, total = [float(v.strip().split()[0]) for v in line.split(",")[1:4]]
    return {"util_pct": util, "mem_used_mib": used, "mem_total_mib": total, "raw": line}


def main() -> None:
    out = {}
    for d in sorted(ROOT.glob("results/bench_*")):
        units = [json.load(open(p)) for p in sorted(d.glob("units/d*/s*_*.json"))]
        log = (d / "run.log").read_text() if (d / "run.log").exists() else ""
        m = re.search(r"finished (\d+) units in (\d+)s", log)
        if not units or not m:
            continue
        n, wall = int(m.group(1)), float(m.group(2))
        dev = {u["row"]["device_used"] for u in units}
        st = units[0]["stack"]
        out[d.name] = {
            "device_requested": st["device"], "device_used": sorted(dev), "workers": int(re.search(r"(\d+) workers", log).group(1)),
            "n_units": n, "wall_s": wall, "units_per_hour": 3600 * n / wall,
            "train_s_median": statistics.median(u["row"]["train_s"] for u in units),
            "train_s_by_arm_d": {f"{u['row']['arm']}@{u['row']['target_diameter']}": None for u in units},
            "git_commit": st["git_commit"], "git_dirty": st["git_dirty"], "torch": st["torch"],
            "cuda_build": st.get("torch_cuda_build"), "device_name": st.get("device_name"),
            "gpu_before": gpu_snapshot(d / "gpu_before.csv"), "gpu_after": gpu_snapshot(d / "gpu_after.csv"),
        }
        acc: dict = {}
        for u in units:
            acc.setdefault(f"{u['row']['arm']}@{u['row']['target_diameter']}", []).append(u["row"]["train_s"])
        out[d.name]["train_s_by_arm_d"] = {k: statistics.median(v) for k, v in sorted(acc.items())}
    if not out:
        raise SystemExit("no benchmark folders")
    best = max(out, key=lambda k: out[k]["units_per_hour"])
    summary = {"configs": out, "fastest": best, "fastest_device": out[best]["device_requested"]}
    (ROOT / "results" / "benchmark.json").write_bytes(json.dumps(summary, indent=1).encode())
    print(f"{'config':<20}{'device used':<14}{'workers':>8}{'units':>7}{'wall s':>8}{'units/h':>9}{'median unit s':>15}  GPU before")
    for k, v in out.items():
        g = v["gpu_before"]
        print(f"{k:<20}{','.join(v['device_used']):<14}{v['workers']:>8}{v['n_units']:>7}{v['wall_s']:>8.0f}"
              f"{v['units_per_hour']:>9.0f}{v['train_s_median']:>15.1f}  "
              f"{(str(g['util_pct']) + '% ' + str(int(g['mem_used_mib'])) + ' MiB') if g else '-'}")
    print(f"fastest: {best} ({out[best]['device_requested']})")


if __name__ == "__main__":
    main()

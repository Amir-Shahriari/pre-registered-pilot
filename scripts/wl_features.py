"""Amendment 9 (base graph only: no training, no outcomes): WL redundancy and curvature of every instance
of stage A (F1), F1-S, F2, F3 and the F3 thesis-rate arm (dsp/wl.py).

Refuses a dirty tree and an existing output. Writes results/wl_features/features.json (LF)
with the stack record and the SHA-256 of every instance file it read.

  .venv/Scripts/python.exe scripts/wl_features.py [--workers 31]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time

import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402

OUT = ROOT / "results" / "wl_features" / "features.json"
SETS = (("F1", "configs/stage_a.yaml", "results/stage_a/instances.json"),
        ("F1S", "configs/followup_f1_sized.yaml", "results/followup_f1_sized/instances.json"),
        ("F2", "configs/stage_b_f2.yaml", "results/stage_b_f2/instances.json"),
        ("F3", "configs/stage_b_f3.yaml", "results/stage_b_f3/instances.json"),
        ("F3T", "configs/stage_b_f3_thesis.yaml", "results/stage_b_f3_thesis/instances.json"))


def _work(task):
    from dsp.wl import features
    name, cfg, inst = task
    t0 = time.time()
    f = features(cfg, inst)
    return {"set": name, "seed": int(inst["seed_index"]), **f, "seconds": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    a = ap.parse_args()
    if stack.git_dirty():
        raise SystemExit("refusing to run from a dirty tree; commit first")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    tasks, files = [], {}
    for name, cfg_path, inst_path in SETS:
        cfg = yaml.safe_load(open(ROOT / cfg_path))
        files[inst_path] = stack.sha256_file(ROOT / inst_path)
        for inst in json.loads((ROOT / inst_path).read_text())["instances"]:
            tasks.append((name, cfg, inst))
    tasks.sort(key=lambda t: -t[2]["n_nodes"])
    print(f"{len(tasks)} instances on {a.workers} workers", flush=True)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=stack.limit_threads, initargs=(1,)) as pool:
        for r in pool.imap_unordered(_work, tasks):
            rows.append(r)
            if len(rows) % 100 == 0 or len(rows) == len(tasks):
                print(f"[{time.time() - t0:5.0f}s] {len(rows)}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: ([s for s, _, _ in SETS].index(r["set"]), r["D"], r["seed"]))
    from dsp.wl import FEATURES, WL_ROUNDS
    doc = {"meta": {"features": list(FEATURES), "wl_rounds": list(WL_ROUNDS), "wl_initial_colour": "goal marker only",
                    "sets": [{"set": s, "config": c, "instances": i} for s, c, i in SETS],
                    "instance_files_sha256": files,
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "stack": stack.stack_record(__import__("torch").device("cpu"))},
           "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(json.dumps(doc, indent=1).encode())      # LF, as .gitattributes stores it
    print(f"wrote {OUT} ({len(rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

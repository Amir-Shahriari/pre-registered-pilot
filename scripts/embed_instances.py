"""Amendment 10 (topology only): the d = 32 instances for seeds 120-179 of the embedding follow-up.

For each family, with the registered generator of amendment 8's design (the same master seed,
20261126):
  F2   configs/followup_embed_f2_L4.yaml
  F1S  configs/followup_embed_f1s_L4.yaml
1. Builds seeds 120-179 at d = 32 (dsp.run.build_instances, as scripts/depth_instances.py).
   They are new instances: amendment 8 used seeds 0-119.
2. Requires the generator to be amendment 8's: rebuilding seeds 0-2 must equal
   results/followup_depth_<family>/instances.json field for field; otherwise nothing is written.
   Widening (amendment 10, 30 -> 60 seeds): seeds 120-149 must equal the committed 30-seed build.
3. F1-S only: amendment 5's held-out feasibility check on all 60, written to
   results/followup_embed_f1s/eval_check.json.

  .venv/Scripts/python.exe scripts/embed_instances.py f2|f1s
Writes results/followup_embed_<family>/instances.json (LF); refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402

FAMILIES = {"f2": ("configs/followup_embed_f2_L4.yaml", "results/followup_depth_f2/instances.json"),
            "f1s": ("configs/followup_embed_f1s_L4.yaml", "results/followup_depth_f1s/instances.json")}
SEEDS = list(range(120, 180))
PREVIOUS = range(120, 150)    # the 30-seed build at f4fd712: must be reproduced exactly
CHECK_SEEDS = [0, 1, 2]


def main() -> None:
    from dsp.run import build_instances
    from scripts.depth_instances import eval_check
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=sorted(FAMILIES))
    a = ap.parse_args()
    cfg_path, a8_path = FAMILIES[a.family]
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    out = ROOT / cfg["instances_file"]
    prev = None
    if out.exists():
        doc = json.loads(out.read_text())
        if sorted(int(i["seed_index"]) for i in doc["instances"]) != list(PREVIOUS):
            raise SystemExit(f"{out} exists; instances are built once")
        prev = {int(i["seed_index"]): i for i in doc["instances"]}   # widening 30 -> 60 (amendment 10)
    a8 = {int(i["seed_index"]): i for i in json.loads((ROOT / a8_path).read_text())["instances"]}
    with tempfile.TemporaryDirectory() as tmp:
        chk = build_instances(cfg, CHECK_SEEDS, pathlib.Path(tmp) / "check.json")
    bad = [i["seed_index"] for i in chk
           if json.dumps(i, sort_keys=True) != json.dumps(a8[int(i["seed_index"])], sort_keys=True)]
    if bad:
        raise SystemExit(f"generator differs from amendment 8's for seeds {bad}; nothing written")
    tmp = out.with_name("instances.building.json")
    insts = build_instances(cfg, SEEDS, tmp)
    if prev is not None:
        by = {int(i["seed_index"]): i for i in insts}
        diff = [k for k in prev if json.dumps(by[k], sort_keys=True) != json.dumps(prev[k], sort_keys=True)]
        if diff:
            tmp.unlink()
            raise SystemExit(f"seeds {diff} differ from the 30-seed build; nothing written")
    tmp.replace(out)
    print(f"wrote {out}: {len(insts)} instances (seeds {SEEDS[0]}-{SEEDS[-1]})")
    if a.family == "f1s":
        rep = eval_check(cfg, insts)
        p = out.parent / "eval_check.json"
        p.write_bytes(json.dumps(rep, indent=1).encode())
        print(f"eval check: all_ok {rep['all_ok']}, min share {rep['min_share_states_ok']}")
    print("git", stack.git_commit()[:7], "dirty" if stack.git_dirty() else "clean")


if __name__ == "__main__":
    main()

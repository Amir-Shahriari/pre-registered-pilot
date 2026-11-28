"""Amendment 8 (topology only): the d = 32 instances of the retargeted depth axis, seeds 0-119.

For each family, with the registered generator of the design it extends:
  F2   configs/followup_depth_f2_L4.yaml  (= configs/stage_b_f2.yaml's generator, master seed 20261126)
  F1S  configs/followup_depth_f1s_L4.yaml (= configs/followup_f1_sized.yaml's, master seed 20261126)
1. Builds seeds 0-119 at d = 32 (dsp.run.build_instances: exact diameter, diametral query,
   calibration; F2 also its registered held-out acceptance rule).
2. Requires seeds 0-59 to equal the registered instances used by the reused L = 2 units
   (results/stage_b_f2/instances.json, results/followup_f1_sized/instances.json) field for
   field; otherwise nothing is written.
3. F1-S only: the held-out feasibility check of amendment 5 (scripts/f1s_eval_check.py) on all
   120, written to results/followup_depth_f1s/eval_check.json.

  .venv/Scripts/python.exe scripts/depth_instances.py f2|f1s
Writes results/followup_depth_<family>/instances.json (LF); refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402

FAMILIES = {"f2": ("configs/followup_depth_f2_L4.yaml", "results/stage_b_f2/instances.json"),
            "f1s": ("configs/followup_depth_f1s_L4.yaml", "results/followup_f1_sized/instances.json")}
D = 32
N_SEEDS = 120
N_REUSED = 60
N_STATES = 20


def registered_d32(path: str) -> dict[int, dict]:
    return {int(i["seed_index"]): i for i in json.loads((ROOT / path).read_text())["instances"]
            if int(i["target_diameter"]) == D}


def mismatches(built: list[dict], registered: dict[int, dict]) -> list[int]:
    """Seed indices < N_REUSED whose built instance differs from the registered one."""
    by_seed = {int(i["seed_index"]): i for i in built}
    out = [s for s in range(N_REUSED)
           if json.dumps(by_seed.get(s), sort_keys=True) != json.dumps(registered.get(s), sort_keys=True)]
    return out


def eval_check(cfg: dict, insts: list[dict]) -> dict:
    from dsp.families import eval_feasibility
    from dsp.instances import _weight_seed, build_instance_graph
    E = cfg["eval"]
    k = int(E["n_heldout_starts"])
    rows = []
    for inst in insts:
        r = eval_feasibility(build_instance_graph(cfg, inst), inst["start"], inst["goal"], k,
                             tuple(E["heldout_band"]), N_STATES,
                             _weight_seed(inst["master_seed"], inst["seed_index"], inst["target_diameter"], 4))
        rows.append({"D": inst["target_diameter"], "seed": inst["seed_index"], "n_nodes": inst["n_nodes"],
                     "n_chords": inst["n_chords"], "band_candidates_base": r["band_candidates_base"],
                     "min_state_count": min(r["state_counts"]), "share_states_ok": r["share_states_ok"]})
    worst = min(rows, key=lambda r: r["share_states_ok"])
    return {"meta": {"n_states": N_STATES, "n_heldout_starts": k, "git_commit": stack.git_commit(),
                     "git_dirty": stack.git_dirty()},
            "all_ok": all(r["band_candidates_base"] >= k and r["share_states_ok"] > 0 for r in rows),
            "min_band_candidates": min(r["band_candidates_base"] for r in rows),
            "min_share_states_ok": worst["share_states_ok"], "worst": worst, "rows": rows}


def main() -> None:
    from dsp.run import build_instances
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=sorted(FAMILIES))
    a = ap.parse_args()
    cfg_path, reg_path = FAMILIES[a.family]
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    out = ROOT / cfg["instances_file"]
    if out.exists():
        raise SystemExit(f"{out} exists; instances are built once")
    tmp = out.with_name("instances.building.json")
    insts = build_instances(cfg, list(range(N_SEEDS)), tmp)
    bad = mismatches(insts, registered_d32(reg_path))
    if bad:
        tmp.unlink()
        raise SystemExit(f"seeds {bad[:10]} differ from {reg_path}: not written")
    tmp.replace(out)
    print(f"{out.relative_to(ROOT)}: {len(insts)} instances; seeds 0-{N_REUSED - 1} equal {reg_path}")
    if a.family == "f1s":
        doc = eval_check(cfg, insts)
        (out.parent / "eval_check.json").write_bytes(json.dumps(doc, indent=1).encode())
        print(f"held-out feasibility: all usable {doc['all_ok']}, band candidates >= "
              f"{doc['min_band_candidates']}, share of states usable >= {doc['min_share_states_ok']:.2f}")


if __name__ == "__main__":
    main()

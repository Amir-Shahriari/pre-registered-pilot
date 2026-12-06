"""Amendment 12 (topology only): the instances of the baselines pilot.

  f2  configs/baselines_pilot_f2.yaml: seeds 180-189 at d = 32 with amendment 8's F2 generator and
      master seed (20261126). New instances: seeds 0-179 are used by registered units (stage B,
      amendments 8, 10 and 11). Generator check: rebuilding seeds 0-2 must equal
      results/followup_depth_f2/instances.json field for field, or nothing is written.
  f3  configs/baselines_pilot_f3.yaml: the first 10 places, in the registered forward walk, that
      stage B tried but never accepted as seeds (results/stage_b_f3/instances.json `place_walk`:
      accepted_as_seed null) and that have an accepted instance at d = 16. Each is rebuilt at
      d = 16 with stage B's code and master seed (20261125); the accepted centre attempt and its
      feasibility share must equal the walk log's. Seed indices 200-209 (training seeds), in walk
      order. These places failed stage B at d = 32 or 48 only.

  .venv/Scripts/python.exe scripts/baselines_instances.py f2|f3
Writes results/baselines_pilot_<family>/instances.json (LF); refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402

F2_SEEDS = list(range(180, 190))
F3_SEEDS = list(range(200, 210))
CHECK_SEEDS = [0, 1, 2]


def _load(path: str) -> dict:
    import yaml
    return yaml.safe_load(open(ROOT / path, encoding="utf-8"))


def _write(out: pathlib.Path, payload: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(json.dumps(payload, indent=1).encode())


def f2() -> None:
    from dsp.instances import make_instance
    from dsp.run import build_instances
    cfg = _load("configs/baselines_pilot_f2.yaml")
    out = ROOT / "results/baselines_pilot_f2/instances.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    ref = {i["seed_index"]: i for i in json.load(open(ROOT / "results/followup_depth_f2/instances.json"))["instances"]}
    for s in CHECK_SEEDS:
        new = make_instance(cfg, s, 32)
        old = {k: v for k, v in ref[s].items() if k in new}
        if new != old:
            raise SystemExit(f"generator check failed at seed {s}: differs from amendment 8's instance")
    print(f"generator check: seeds {CHECK_SEEDS} equal amendment 8's instances")
    build_instances(cfg, F2_SEEDS, out)


def f3() -> None:
    from dsp.instances import _f3_place
    from dsp.reward import calibrate
    from dsp.instances import build_instance_graph
    from dsp.run import _describe
    cfg = _load("configs/baselines_pilot_f3.yaml")
    out = ROOT / "results/baselines_pilot_f3/instances.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    walk = json.load(open(ROOT / "results/stage_b_f3/instances.json"))["place_walk"]
    chosen = []
    for w in walk:
        if w["accepted_as_seed"] is None:
            ok = [a for a in w["attempts"].get("16", []) if a["ok"]]
            if ok:
                chosen.append((w["geonameid"], ok[0]))
        if len(chosen) == len(F3_SEEDS):
            break
    if len(chosen) < len(F3_SEEDS):
        raise SystemExit(f"only {len(chosen)} unused places pass at d = 16")
    insts, picks = [], []
    for seed, (gid, logged) in zip(F3_SEEDS, chosen):
        res, log = _f3_place(cfg, gid)
        if res is None or 16 not in res:
            raise SystemExit(f"place {gid}: no accepted instance at d = 16 on rebuild")
        inst = res[16]
        if inst["attempt"] != logged["attempt"] or abs(inst["eval_feasibility"]["share_states_ok"] - logged["share_states_ok"]) > 1e-12:
            raise SystemExit(f"place {gid}: rebuild differs from stage B's walk log ({inst['attempt']} vs {logged['attempt']})")
        inst = {**inst, "seed_index": seed}
        R = cfg["reward"]
        inst["calibration"] = calibrate(build_instance_graph(cfg, inst), R["beta"], R["calib_paths"], R["calib_rng_seed"])
        print(_describe(inst), flush=True)
        insts.append(inst)
        picks.append({"seed_index": seed, "geonameid": gid, "attempt": inst["attempt"],
                      "share_states_ok": inst["eval_feasibility"]["share_states_ok"]})
    _write(out, {"instances": insts, "pilot_places": picks,
                 "source": "results/stage_b_f3/instances.json place_walk, accepted_as_seed null, d = 16 ok",
                 "git_commit": stack.git_commit(), "git_dirty": stack.git_dirty()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["f2", "f3"])
    a = ap.parse_args()
    f2() if a.family == "f2" else f3()


if __name__ == "__main__":
    main()

"""Amendment 3: instances of the F3 thesis-rate sensitivity arm, selected from the main F3 instances.
Topology only; no training.

  .venv/Scripts/python.exe scripts/build_f3_thesis_rates.py   (from a clean tree)

The F3 instances (results/stage_b_f3/instances.json) are kept exactly: same place, centre, ball,
query, weight seed and calibration. The calibration uses only the unperturbed graph, so it does
not depend on the perturbation rates. Walking the seed indices in order, a seed is selected if
its d = 16 and d = 48 instances both pass the acceptance rule of amendment 2 (section 2.3) at the
thesis perturbation rates of configs/stage_b_f3_thesis.yaml. The feasibility states are drawn from
the same seeded stream as for the main design. Selection stops at `selection.max_seeds`.

Writes results/stage_b_f3_thesis/instances.json:
- the selected instances, whose `eval_feasibility` is the thesis-rate check and whose
  `eval_feasibility_half_rates` is the main design's;
- the selection log for every seed walked;
- the git commit.
Refuses an existing file or a dirty tree.
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp import stack  # noqa: E402
from dsp.instances import _eval_ok  # noqa: E402

CFG = "configs/stage_b_f3_thesis.yaml"


def select(cfg: dict, main: list[dict]) -> tuple[list[dict], list[dict], list[int]]:
    by = {(i["seed_index"], i["target_diameter"]): i for i in main}
    seeds = sorted({i["seed_index"] for i in main})
    out, log, chosen = [], [], []
    for s in seeds:
        res = {}
        for D in cfg["diameters"]:
            inst = by[(s, D)]
            ev = _eval_ok(cfg, inst, int(inst["geonameid"]))
            res[D] = ev
        ok = all(ev["ok"] for ev in res.values())
        log.append({"seed_index": s, "geonameid": by[(s, cfg["diameters"][0])]["geonameid"], "selected": ok,
                    **{f"d{D}": {k: ev[k] for k in ("band_candidates_base", "share_states_ok", "ok")}
                       for D, ev in res.items()}})
        if ok:
            chosen.append(s)
            for D in cfg["diameters"]:
                rec = copy.deepcopy(by[(s, D)])
                rec["eval_feasibility_half_rates"] = rec.pop("eval_feasibility")
                rec["eval_feasibility"] = res[D]
                out.append(rec)
            if len(chosen) >= int(cfg["selection"]["max_seeds"]):
                break
    return out, log, chosen


def main() -> None:
    out_path = ROOT / "results" / "stage_b_f3_thesis" / "instances.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; instances are built once")
    if stack.git_dirty():
        raise SystemExit("refusing to build instances from a dirty tree")
    cfg = yaml.safe_load(open(ROOT / CFG))
    main_file = ROOT / "results" / "stage_b_f3" / "instances.json"
    main = json.load(open(main_file))["instances"]
    insts, log, chosen = select(cfg, main)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(json.dumps({"instances": insts, "selected_seeds": chosen, "selection_log": log,
                                     "source": "results/stage_b_f3/instances.json",
                                     "source_sha256": stack.sha256_file(main_file),
                                     "git_commit": stack.git_commit(), "git_dirty": stack.git_dirty()},
                                    indent=1).encode())
    print(f"walked {len(log)} seeds; selected {len(chosen)}: {chosen}")


if __name__ == "__main__":
    main()

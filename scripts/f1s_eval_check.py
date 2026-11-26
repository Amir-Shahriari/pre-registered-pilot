"""Amendment 5 (topology only): can every F1-S instance supply its held-out evaluation?

For each instance in results/followup_f1_sized/instances.json (or a profile's), the rule of
dsp.families.eval_feasibility: band candidates on the base graph, and per perturbation state
(20 states, a separate seeded stream) the candidates that are active and reach the goal. The
experiment draws up to 21 states per evaluation and needs n_heldout_starts of them.

  .venv/Scripts/python.exe scripts/f1s_eval_check.py [--tag followup_f1_sized]
Writes results/<tag>/eval_check.json (LF); refuses to overwrite it.
"""
from __future__ import annotations

import argparse
import json
import sys

import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dsp import ROOT, stack  # noqa: E402
from dsp.families import eval_feasibility  # noqa: E402
from dsp.instances import _weight_seed, build_instance_graph  # noqa: E402

N_STATES = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="followup_f1_sized")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "followup_f1_sized.yaml"))
    folder = ROOT / "results" / a.tag
    out = folder / "eval_check.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    E = cfg["eval"]
    k = int(E["n_heldout_starts"])
    rows = []
    for inst in json.loads((folder / "instances.json").read_text())["instances"]:
        r = eval_feasibility(build_instance_graph(cfg, inst), inst["start"], inst["goal"], k,
                             tuple(E["heldout_band"]), N_STATES,
                             _weight_seed(inst["master_seed"], inst["seed_index"], inst["target_diameter"], 4))
        rows.append({"D": inst["target_diameter"], "seed": inst["seed_index"], "n_nodes": inst["n_nodes"],
                     "n_chords": inst["n_chords"], "band_candidates_base": r["band_candidates_base"],
                     "min_state_count": min(r["state_counts"]), "share_states_ok": r["share_states_ok"]})
    worst = min(rows, key=lambda r: r["share_states_ok"])
    doc = {"meta": {"n_states": N_STATES, "n_heldout_starts": k, "git_commit": stack.git_commit(),
                    "git_dirty": stack.git_dirty()},
           "all_ok": all(r["band_candidates_base"] >= k and r["share_states_ok"] > 0 for r in rows),
           "min_share_states_ok": worst["share_states_ok"], "worst": worst, "rows": rows}
    out.write_bytes(json.dumps(doc, indent=1).encode())
    for D in sorted({r["D"] for r in rows}):
        rs = [r for r in rows if r["D"] == D]
        print(f"d{D}: {len(rs)} instances, chords {min(r['n_chords'] for r in rs)}-{max(r['n_chords'] for r in rs)}, "
              f"band candidates >= {min(r['band_candidates_base'] for r in rs)}, "
              f"share of states usable >= {min(r['share_states_ok'] for r in rs):.2f}")
    print(f"all usable: {doc['all_ok']}")


if __name__ == "__main__":
    main()

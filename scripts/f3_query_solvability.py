"""Amendment 4 (topology only): how often the training query of each F3 thesis-rate instance is
solvable, at the thesis rates and at half the rates.

For each of the 40 instances in results/stage_b_f3_thesis/instances.json: build the instance
graph as run_arm does, then draw N_STATES perturbation states from its own random stream (the
stream the pre-seed library and training use) and record, per state, whether the training query
start -> goal has a path on the active graph. Reports the share of states and the first state
with a path; the first state equals the state the pre-seed fallback stops at.

No training, no unit file read. Refuses a dirty tree; writes
results/stage_b_f3_thesis/query_solvability.json and refuses to overwrite it.

  .venv/Scripts/python.exe scripts/f3_query_solvability.py
"""
import json
import sys
import time

import networkx as nx
import numpy as np
import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dsp import ROOT, sensitivity, stack  # noqa: E402
from dsp.instances import build_instance_graph  # noqa: E402
from qwarm.training.expert_seeding import _build_nx_graph  # noqa: E402

N_STATES = 200
OUT = ROOT / sensitivity.SOLVABILITY
RATES = {"thesis": "configs/stage_b_f3_thesis.yaml", "half": "configs/stage_b_f3.yaml"}


def solvable_states(cfg: dict, inst: dict, n: int) -> np.ndarray:
    g = build_instance_graph(cfg, inst)
    s, t = inst["start"], inst["goal"]
    ok = np.zeros(n, dtype=bool)
    for k in range(n):
        g.update_graph(iteration=k + 1)
        G = _build_nx_graph(g)
        ok[k] = G.has_node(s) and G.has_node(t) and nx.has_path(G, s, t)
    return ok


def main() -> None:
    if stack.git_dirty():
        raise SystemExit("refusing to run from a dirty tree; commit first")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    insts = json.loads((ROOT / "results/stage_b_f3_thesis/instances.json").read_text())["instances"]
    cfgs = {r: yaml.safe_load(open(ROOT / c)) for r, c in RATES.items()}
    per = []
    for inst in insts:
        row = {"seed": int(inst["seed_index"]), "D": int(inst["target_diameter"]), "n_nodes": int(inst["n_nodes"])}
        for rate, cfg in cfgs.items():
            ok = solvable_states(cfg, inst, N_STATES)
            row[rate] = {"share": float(ok.mean()),
                         "first_state": int(np.argmax(ok)) + 1 if ok.any() else None,
                         "states": "".join("1" if x else "0" for x in ok)}
        per.append(row)
        print(f"seed {row['seed']:>2} d{row['D']}: thesis {row['thesis']['share']:.3f} "
              f"(first {row['thesis']['first_state']}), half {row['half']['share']:.3f} "
              f"(first {row['half']['first_state']})", flush=True)
    doc = {"meta": {"n_states": N_STATES, "configs": RATES, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "stack": stack.stack_record(__import__("torch").device("cpu"))},
           "summary": sensitivity.solvability_summary(per), "per_instance": per}
    OUT.write_bytes(json.dumps(doc, indent=1).encode())      # LF, as .gitattributes stores it
    print(json.dumps(doc["summary"], indent=1))


if __name__ == "__main__":
    main()

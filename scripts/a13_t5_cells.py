"""T5 per-cell readings for amendment 13, computed after the registered analysis from its stored
statistics (a reported deviation: section 4 promises per-cell readings, but dsp.paper1_a13 stores
only each cell's paired difference). Reads results/paper1_a13/analysis.json, changes nothing in it,
and writes results/paper1_a13_posthoc/t5_cells.json. Descriptive: unadjusted p-values, outside the
Holm family, with the registered per-cell margins and the registered four-way reading."""
import json
import pathlib

from dsp.paper1_analysis import ALPHA, reading, tost_from_estimate

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results/paper1_a13/analysis.json"
OUT = ROOT / "results/paper1_a13_posthoc/t5_cells.json"


def main() -> None:
    a = json.loads(SRC.read_text())
    cells = {}
    for name, c in a["tests"]["T5"]["cells"].items():
        t = tost_from_estimate(c["mean"], c["se"], c["df"], c["margin"])
        r = reading(c["p"], t["p_tost"])
        cells[name] = {"n": c["n"], "mean": c["mean"], "se": c["se"], "df": c["df"], "margin": c["margin"],
                       "ci95": c["ci"], "ci90": t["ci"], "p_diff": c["p"], "p_tost": t["p_tost"],
                       "reading": r["key"], "floor": c["floor"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"label": "computed after the registered analysis from its stored statistics",
                               "source": "results/paper1_a13/analysis.json", "alpha": ALPHA,
                               "p_values": "unadjusted, descriptive, outside the Holm family",
                               "cells": cells}, indent=1) + "\n", newline="\n")
    for k, v in cells.items():
        print(f"{k}: {v['mean']:+.3f} 90% CI [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}] margin {v['margin']} "
              f"p_diff {v['p_diff']:.2g} p_tost {v['p_tost']:.3g} -> {v['reading']}")


if __name__ == "__main__":
    main()

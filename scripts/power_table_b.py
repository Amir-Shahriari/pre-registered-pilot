"""Stage B power (amendment 2), planning only. Writes results/power_b.json.

- Priority 1 (F2, F3): n = 60 per family, Holm-conservative levels as stage A (alpha/3 for H1-H3,
  alpha/12 for H4). The planning SDs are stage A's observed SDs on F1 (results/stage_a/
  analysis.json), an assumption: F2 and F3 may vary more or less.
- Priority 2 (H5, depth): with no runs at L = 4 or 8, the planning SD of a per-seed gap slope is
  taken from stage A's L = 2 per-seed gaps. It assumes the gaps at different L are independent
  with equal SD s, so the slope per doubling, (g(8) - g(2)) / 2, has SD s / sqrt(2). This is a
  proxy, so H5 stays exploratory.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp import analysis as A  # noqa: E402

N = 60


def main() -> None:
    doc = json.load(open(ROOT / "results" / "stage_a" / "analysis.json"))
    out = {"n": N, "basis": "stage A observed SDs (F1, n = 60)", "P1": {}, "H5_proxy": {}}
    for D in ("16", "32", "48"):
        sd1 = doc["H1"][D]["difference"]["sd"]
        sd3 = doc["H3"][D]["t_sd"]
        sd4 = max(r["t_sd"] for k, r in doc["H4"].items() if k.endswith(f"@{D}"))
        sd2 = doc["H2"][D]["log_ratio"]["sd"]
        out["P1"][D] = {
            "H1_sd": sd1,
            "H1_power_diff0_diff005": [A.power_tost(0.0, sd1, N, alpha=A.ALPHA / 3),
                                       A.power_tost(0.05, sd1, N, alpha=A.ALPHA / 3)],
            "H1_power_at_1.5sd": A.power_tost(0.0, 1.5 * sd1, N, alpha=A.ALPHA / 3),
            "H3_sd": sd3, "H3_mde": A.mde_paired_t(sd3, N, alpha=A.ALPHA / 3),
            "H4_sd_max": sd4, "H4_mde": A.mde_paired_t(sd4, N, alpha=A.ALPHA / 12),
            "H2_sd_log": sd2, "H2_mde_ratio": [math.exp(-A.mde_paired_t(sd2, N, alpha=A.ALPHA / 3)),
                                               math.exp(A.mde_paired_t(sd2, N, alpha=A.ALPHA / 3))]}
    units = ROOT / "results" / "stage_a" / "units"
    reach = {}
    for D in (16, 48):
        for arm in ("A0_cold", "A3_goal_adjacent", "A4_full_route"):
            v = []
            for s in range(60):
                u = json.loads((units / f"d{D}" / f"s{s}_{arm}.json").read_text())
                v.append(A.prepare(u["row"], int(u["config"]["train"]["n_iterations"]))["primary_reach"])
            reach[(D, arm)] = np.array(v)
    for D in (16, 48):
        for a, b in (("A4_full_route", "A0_cold"), ("A4_full_route", "A3_goal_adjacent")):
            sg = float(np.std(reach[(D, a)] - reach[(D, b)], ddof=1))
            ss = sg / math.sqrt(2)
            out["H5_proxy"][f"{a.split('_')[0]}-{b.split('_')[0]}@{D}"] = {
                "gap_sd_L2": sg, "slope_sd_proxy": ss,
                "slope_mde_alpha05": A.mde_paired_t(ss, N, alpha=A.ALPHA)}
    for c in ("A4-A0", "A4-A3"):
        s16, s48 = out["H5_proxy"][f"{c}@16"]["slope_sd_proxy"], out["H5_proxy"][f"{c}@48"]["slope_sd_proxy"]
        se = math.sqrt(s16 ** 2 / N + s48 ** 2 / N)
        out["H5_proxy"][f"{c} slope difference"] = {"se_proxy": se, "mde_alpha05_approx": 2.80 * se}
    (ROOT / "results" / "power_b.json").write_bytes(json.dumps(out, indent=1).encode())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

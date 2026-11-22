"""M2 power table for stage A (n = 30 paired seeds), from dsp.analysis power functions.

Conservative per-test level: the Holm step-down compares the smallest p-value with alpha / m, so
power is shown at alpha / 3 (H1, H3: 3 diameters) and alpha / 12 (H4), and at alpha for the best
case. The SD of the per-seed paired difference is taken over a grid and from the dev runs
(results/dev/dev_summary.json, 8 seeds, at the chosen budget B*).
Usage: .venv/Scripts/python.exe scripts/power_table.py [--n N --out F]   (prints Markdown)
  defaults: n = 30, results/dev/power.json (the M2 table); amendment 1: --n 60 --out results/dev/power_n60.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsp import analysis as A  # noqa: E402

N = 30
SD_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def grid() -> list[dict]:
    rows = []
    for sd in SD_GRID:
        rows.append({"sd": sd,
                     "tost_d0_a3": A.power_tost(0.0, sd, N, alpha=0.05 / 3),
                     "tost_d05_a3": A.power_tost(0.05, sd, N, alpha=0.05 / 3),
                     "tost_d0_a": A.power_tost(0.0, sd, N, alpha=0.05),
                     "mde_a3": A.mde_paired_t(sd, N, 0.05 / 3),
                     "mde_a12": A.mde_paired_t(sd, N, 0.05 / 12)})
    return rows


def sd_upper80(sd: float, n: int) -> float:
    """One-sided 80% upper confidence bound of an SD estimated from n values (chi-square)."""
    from scipy import stats
    return sd * math.sqrt((n - 1) / stats.chi2.ppf(0.20, n - 1))


def from_dev(summary: dict, key: str = "paired_sd_window_at_B") -> dict:
    sds = summary[key]
    out = {}
    for D in (16, 32, 48):
        r = {}
        s = sds.get(f"A3_goal_adjacent-A4_full_route@{D}")
        if s and s["sd"] is not None:
            r["H1_sd"] = s["sd"]
            r["H1_sd_upper80"] = sd_upper80(s["sd"], s["n"])
            r["H1_power_d0"] = A.power_tost(0.0, s["sd"], N, alpha=0.05 / 3)
            r["H1_power_d05"] = A.power_tost(0.05, s["sd"], N, alpha=0.05 / 3)
            r["H1_power_d0_upper"] = A.power_tost(0.0, r["H1_sd_upper80"], N, alpha=0.05 / 3)
        s = sds.get(f"A3_goal_adjacent-A5_matched_count@{D}")
        if s and s["sd"] is not None:
            r["H3_sd"], r["H3_mde"] = s["sd"], A.mde_paired_t(s["sd"], N, 0.05 / 3)
        h4 = [sds.get(f"{a}-{b}@{D}") for a, b in A.H4_CONTRASTS]
        h4 = [x["sd"] for x in h4 if x and x["sd"] is not None]
        if h4:
            r["H4_sd_max"], r["H4_mde_at_max_sd"] = max(h4), A.mde_paired_t(max(h4), N, 0.05 / 12)
        s = sds.get(f"logcost_A4/A3@{D}")
        if s and s["sd"] is not None:
            mde = A.mde_paired_t(s["sd"], N, 0.05 / 3)
            r["H2_sd_log"], r["H2_n_dev_seeds"] = s["sd"], s["n"]
            r["H2_mde_ratio"] = [math.exp(-mde), math.exp(mde)]
        out[D] = r
    return out


def main() -> None:
    global N
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="results/dev/power.json")
    a = ap.parse_args()
    N = a.n
    g = grid()
    summ = json.load(open(ROOT / "results" / "dev" / "dev_summary.json"))
    dev = from_dev(summ)
    single = from_dev(summ, "paired_sd_at_B")
    (ROOT / a.out).write_bytes(json.dumps(
        {"n": N, "grid": g, "dev_primary_window": dev, "dev_single_final_eval": single}, indent=1).encode())
    print("| SD of paired difference | TOST power, true diff 0 (alpha/3) | TOST power, true diff 0.05 (alpha/3) "
          "| TOST power, true diff 0 (alpha) | 80%-power detectable difference, alpha/3 (H3) | same, alpha/12 (H4) |")
    print("|---|---|---|---|---|---|")
    for r in g:
        print(f"| {r['sd']:.2f} | {r['tost_d0_a3']:.2f} | {r['tost_d05_a3']:.2f} | {r['tost_d0_a']:.2f} "
              f"| {r['mde_a3']:.3f} | {r['mde_a12']:.3f} |")
    print()
    print("Primary metric (window mean). H1 power at the SD's 80% upper bound:",
          {D: round(r.get("H1_power_d0_upper", float("nan")), 2) for D, r in dev.items()})
    print("Single final evaluation, H1 power (diff 0):", {D: round(r.get("H1_power_d0", float("nan")), 2) for D, r in single.items()})
    print()
    print("| D | dev SD A3-A4 | H1 power (diff 0 / 0.05) | dev SD A3-A5 | H3 detectable diff | max dev SD H4 | H4 detectable diff | dev SD log cost ratio (n seeds) | H2 detectable ratio |")
    print("|---|---|---|---|---|---|---|---|---|")
    for D, r in dev.items():
        f = lambda k, fmt="{:.3f}": fmt.format(r[k]) if k in r else "n/a"  # noqa: E731
        h2 = (f"{r['H2_sd_log']:.3f} ({r['H2_n_dev_seeds']})" if "H2_sd_log" in r else "n/a")
        h2r = (f"<{r['H2_mde_ratio'][0]:.3f} or >{r['H2_mde_ratio'][1]:.3f}" if "H2_mde_ratio" in r else "n/a")
        h1p = (f"{r['H1_power_d0']:.2f} / {r['H1_power_d05']:.2f}" if "H1_power_d0" in r else "n/a")
        print(f"| {D} | {f('H1_sd')} | {h1p} | {f('H3_sd')} | {f('H3_mde')} | {f('H4_sd_max')} | {f('H4_mde_at_max_sd')} | {h2} | {h2r} |")


if __name__ == "__main__":
    main()

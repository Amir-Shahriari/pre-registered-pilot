"""H5, the depth axis (amendment 2; exploratory): how the A4 - A0 and A4 - A3 gaps in held-out
reach change with the number of message-passing layers L, at d = 16 and d = 48.

Data: the primary metric (held-out reach averaged over iterations 91-100) of arms A0, A3 and A4
on stage A's F1 instances, seeds 0-59, at L = 2 (the stage A units), 4 and 8.
- Per seed and diameter, the gap g(L) for each contrast.
- Its least-squares slope on log2 L. With L = 2, 4, 8 that is (g(8) - g(2)) / 2: the change in
  the gap per doubling of depth.
- At each diameter: the mean slope over seeds, with a one-sample t test against 0. Seeds are
  paired across L, which uses the same instance and training seed.
- Relative to diameter: the difference of the mean slopes, d = 48 minus d = 16, by Welch t
  (different instances at the two diameters).
No multiplicity claim: p-values are unadjusted, with a descriptive Holm over the six tests.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from dsp.analysis import _mean_ci, holm, paired_t

LAYERS = (2, 4, 8)
DIAMETERS = (16, 48)
ARMS = ("A0_cold", "A3_goal_adjacent", "A4_full_route")
CONTRASTS = (("A4_full_route", "A0_cold"), ("A4_full_route", "A3_goal_adjacent"))


def depth_table(rows_by_L: dict[int, list[dict]]) -> dict:
    """{(L, D, arm): {seed: primary_reach}} from analysis.prepare rows."""
    t: dict = {}
    for L, rows in rows_by_L.items():
        for r in rows:
            key = (int(L), int(r["target_diameter"]), r["arm"])
            t.setdefault(key, {})
            if int(r["seed"]) in t[key]:
                raise ValueError(f"duplicate unit {key} seed {r['seed']}")
            t[key][int(r["seed"])] = float(r["primary_reach"])
    return t


def gaps(tab: dict, D: int, a: str, b: str) -> tuple[list[int], np.ndarray]:
    """Seeds and the [seeds x L] matrix of per-seed gaps a - b; every L must have the same seeds."""
    seeds = sorted(tab[(LAYERS[0], D, a)])
    for L in LAYERS:
        for arm in (a, b):
            if sorted(tab[(L, D, arm)]) != seeds:
                raise ValueError(f"seeds differ at L = {L}, d = {D}, {arm}")
    g = np.array([[tab[(L, D, a)][s] - tab[(L, D, b)][s] for L in LAYERS] for s in seeds])
    return seeds, g


def slope_per_doubling(g: np.ndarray) -> np.ndarray:
    x = np.log2(np.asarray(LAYERS, dtype=float))
    xc = x - x.mean()
    return (g * xc).sum(axis=1) / (xc ** 2).sum()


def welch(a: np.ndarray, b: np.ndarray) -> dict:
    r = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, df) * se
    diff = float(a.mean() - b.mean())
    return {"diff": diff, "se": se, "df": df, "ci95": [diff - h, diff + h], "p": float(r.pvalue)}


def h5(tab: dict) -> dict:
    out: dict = {"gap_means": {}, "slopes": {}, "slope_difference_48_minus_16": {}}
    pv = {}
    for a, b in CONTRASTS:
        name = f"{a.split('_')[0]}-{b.split('_')[0]}"
        sl = {}
        for D in DIAMETERS:
            seeds, g = gaps(tab, D, a, b)
            out["gap_means"][f"{name}@{D}"] = {str(L): _mean_ci(g[:, i]) for i, L in enumerate(LAYERS)}
            s = slope_per_doubling(g)
            sl[D] = s
            res = paired_t(s)
            out["slopes"][f"{name}@{D}"] = {"n": len(seeds), **res}
            pv[f"slope {name}@{D}"] = res["p"]
        w = welch(sl[48], sl[16])
        out["slope_difference_48_minus_16"][name] = w
        pv[f"slope difference {name}"] = w["p"]
    out["holm_descriptive"] = holm(pv)
    out["arm_means"] = {f"{arm}@{D}@L{L}": _mean_ci(list(tab[(L, D, arm)].values()))
                        for L in LAYERS for D in DIAMETERS for arm in ARMS}
    return out

"""Paper 1 analysis library: pure statistics for the confirmatory and secondary tests.

Not a registered analysis and not run on its own: every function takes arrays (or small dicts of
arrays) and returns a dict; the only I/O is in the loaders at the end, which read committed unit
files. The definitions reproduce the registered ones exactly where the repository already has
them (checked against the stored analysis.json numbers in tests/test_paper1_analysis.py):

  paired t, 95% CI ......................... dsp.analysis.paired_t
  TOST, p = max of two one-sided t, 90% CI . dsp.analysis.tost_paired (margin per test)
  Monte-Carlo sign-flip ..................... dsp.analysis.signflip_p (same RNG draw, same seed)
  Holm ...................................... dsp.analysis.holm
  floor: both arms' mean reach < FLOOR ...... dsp.followup.is_floor / dsp.depth_followup.is_floor
                                              (FLOOR = 0.10, dsp.sensitivity, amendment 4/5)
  slope per doubling, L = 2/4/8 fallback .... dsp.depth.slope_per_doubling, dsp.depth_followup
  Welch with 95% CI ......................... dsp.followup.welch (= dsp.depth.welch)
  registered H1 reading ..................... dsp.report.h1_reading, dsp.followup.h1_label

New for Paper 1 (proposal, "Decision rule", "Aggregates"):
  - the four-way reading of a difference test with a TOST (Lakens 2017): difference /
    equivalent / small difference within the margin / inconclusive;
  - Holm over a confirmatory family applied separately to the difference and the TOST p-values;
  - stratified pooling over cells (D3): equal-weight mean of per-cell estimates, SE
    sqrt(sum se_c^2) / k, Welch-Satterthwaite df; option "pooled_sample";
  - the floor rule for a pooled test (D9): a floor cell drops out and the test runs on the other
    cell with that cell's own margin (labelled), or the test is "uninformative";
  - exact sign-flip enumeration for n <= 20;
  - IQM with a seeded stratified bootstrap (Agarwal et al. 2021).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

ALPHA = 0.05
MARGIN = 0.10               # the stage A / B H1 margin (dsp.analysis.MARGIN); Paper 1 passes its own
FLOOR = 0.10                # dsp.sensitivity.FLOOR (amendment 4): both arms below -> uninformative
N_FLIPS = 100_000           # dsp.analysis.N_FLIPS
FLIP_SEED = 20261122        # dsp.analysis.FLIP_SEED
EXACT_MAX_N = 20            # sign-flip enumerates all 2^n sign vectors up to this n
BOOT, BOOT_SEED = 10_000, 20261127
LAYERS = (2, 4, 8)
_TOL = 1e-12

# The four-way reading (proposal, "Decision rule"). Keys are stable; labels are parameters.
READINGS = {"difference": "difference (different, not shown equivalent)",
            "equivalent": "equivalent (equivalent, not different)",
            "small_difference": "small difference within the margin (different and equivalent)",
            "inconclusive": "inconclusive (neither)"}
UNINFORMATIVE = "uninformative (floor)"                       # dsp.followup.FLOOR_GAP
FLOOR_H1 = "uninformative (both arms below 0.10)"             # dsp.followup.FLOOR_H1
REGISTERED_H1 = {"equivalent": "goal-reaching signal (equivalent)",   # dsp.report.h1_reading
                 "below": "route knowledge needed (A3 below A4)",
                 "inconclusive": "inconclusive"}


def _arr(x) -> np.ndarray:
    a = np.asarray(x, float)
    if a.ndim != 1:
        raise ValueError("expected a 1-d array of per-seed values")
    return a


# ---------------------------------------------------------------- sign-flip
def signflip_p(d, mu0: float = 0.0, alternative: str = "two-sided", n_flips: int = N_FLIPS,
               seed: int = FLIP_SEED, exact_max_n: int = EXACT_MAX_N) -> dict:
    """Sign-flip test of H0: d - mu0 symmetric about 0, statistic the mean.
    n <= exact_max_n: exact, p = #{sign vectors at least as extreme} / 2^n (identity included).
    Otherwise Monte Carlo with the draw of dsp.analysis.signflip_p (so identical p for the same
    seed): p = (1 + k) / (1 + n_flips). Returns {"p", "method", "n_draws"}."""
    x = _arr(d) - mu0
    n, obs = len(x), float(x.mean())

    def count(sim):
        if alternative == "two-sided":
            return int(np.sum(np.abs(sim) >= abs(obs) - _TOL))
        if alternative == "greater":
            return int(np.sum(sim >= obs - _TOL))
        if alternative == "less":
            return int(np.sum(sim <= obs + _TOL))
        raise ValueError(alternative)

    if n <= exact_max_n:
        total, k = 1 << n, 0
        bits = np.arange(n, dtype=np.int64)
        chunk = 1 << 16
        for start in range(0, total, chunk):
            idx = np.arange(start, min(start + chunk, total), dtype=np.int64)
            signs = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
            k += count((signs * x).mean(axis=1))
        return {"p": k / total, "method": "exact", "n_draws": total}
    rng = np.random.default_rng(seed)
    flips = rng.choice((-1.0, 1.0), size=(n_flips, n))
    k = count((flips * x).mean(axis=1))
    return {"p": (1 + k) / (1 + n_flips), "method": "monte_carlo", "n_draws": n_flips}


def signflip_tost(d, margin, **kw) -> float:
    """max of the two one-sided sign-flip p-values at -lo and +hi (dsp.analysis.signflip_tost)."""
    lo, hi = _margins(margin)
    return max(signflip_p(d, -lo, "greater", **kw)["p"], signflip_p(d, hi, "less", **kw)["p"])


# ---------------------------------------------------------------- paired difference and TOST
def paired_difference(d, alpha: float = ALPHA, signflip: bool = True, **flip_kw) -> dict:
    """Two-sided one-sample t on per-seed differences (H0: mean 0) with the (1 - alpha) CI, and
    a sign-flip check. sd 0: p = 1 if the mean is 0 else 0, degenerate CI (as dsp.analysis)."""
    d = _arr(d)
    n, m = len(d), float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    if se == 0:
        t, p, lo, hi = float("nan"), (1.0 if m == 0 else 0.0), m, m
    else:
        t = m / se
        p = float(2 * stats.t.sf(abs(t), n - 1))
        h = float(stats.t.ppf(1 - alpha / 2, n - 1) * se)
        lo, hi = m - h, m + h
    out = {"n": n, "mean": m, "sd": sd, "se": se, "df": n - 1, "t": t, "p": p, "ci": [lo, hi],
           "ci_level": 1 - alpha}
    if signflip:
        sf = signflip_p(d, **flip_kw)
        out.update(signflip_p=sf["p"], signflip_method=sf["method"])
    return out


def _margins(margin) -> tuple[float, float]:
    if np.isscalar(margin):
        if margin <= 0:
            raise ValueError("margin must be positive")
        return float(margin), float(margin)
    lo, hi = margin
    if lo <= 0 or hi <= 0:
        raise ValueError("margins are given as positive distances (lower, upper)")
    return float(lo), float(hi)


def tost_from_estimate(mean: float, se: float, df: float, margin, alpha: float = ALPHA) -> dict:
    """TOST from an estimate, its SE and df: p_lower tests H0 mean <= -lo, p_upper H0 mean >= +hi;
    p_tost = max; the (1 - 2 alpha) CI. se 0: p = 0 inside the margin, else 1 (as dsp.analysis)."""
    lo_m, hi_m = _margins(margin)
    if se == 0:
        p_lo = 0.0 if mean > -lo_m else 1.0
        p_hi = 0.0 if mean < hi_m else 1.0
        ci = [mean, mean]
    else:
        p_lo = float(stats.t.sf((mean + lo_m) / se, df))
        p_hi = float(stats.t.cdf((mean - hi_m) / se, df))
        h = float(stats.t.ppf(1 - alpha, df) * se)
        ci = [mean - h, mean + h]
    return {"mean": mean, "se": se, "df": df, "margin": [-lo_m, hi_m], "p_lower": p_lo, "p_upper": p_hi,
            "p_tost": max(p_lo, p_hi), "ci": ci, "ci_level": 1 - 2 * alpha}


def tost(d, margin, alpha: float = ALPHA, signflip: bool = False, **flip_kw) -> dict:
    """Paired TOST on per-seed differences at a per-test margin (scalar, or (lower, upper)
    distances). Equivalence at level alpha iff p_tost < alpha iff the 90% CI lies in the margin."""
    d = _arr(d)
    n = len(d)
    se = float(d.std(ddof=1)) / math.sqrt(n)
    out = {"n": n, "sd": float(d.std(ddof=1)), **tost_from_estimate(float(d.mean()), se, n - 1, margin, alpha)}
    if signflip:
        out["signflip_p_tost"] = signflip_tost(d, margin, **flip_kw)
    return out


# ---------------------------------------------------------------- readings
def reading(p_diff: float, p_tost: float, alpha: float = ALPHA, labels: Mapping[str, str] = READINGS) -> dict:
    """The four-way reading. p-values are those the decision uses (Holm-adjusted for a
    confirmatory family). different <=> p_diff < alpha (the two-sided (1 - alpha) CI excludes 0);
    equivalent <=> p_tost < alpha (the (1 - 2 alpha) CI lies inside the margin)."""
    diff, eq = p_diff < alpha, p_tost < alpha
    key = {(True, False): "difference", (False, True): "equivalent",
           (True, True): "small_difference", (False, False): "inconclusive"}[(diff, eq)]
    return {"key": key, "reading": labels[key], "different": diff, "equivalent": eq}


def registered_h1_reading(p_tost_holm: float, ci95_upper: float, alpha: float = ALPHA,
                          mean_a3: float | None = None, mean_a4: float | None = None,
                          floor: float | None = None, labels: Mapping[str, str] = REGISTERED_H1,
                          floor_label: str = FLOOR_H1) -> str:
    """The registered H1 reading (dsp.report.h1_reading): equivalent if the Holm TOST p < alpha;
    else 'A3 below A4' if the 95% CI of A3 - A4 lies below 0; else inconclusive. With floor (and
    both means) given, the amendment 5 floor guard first (dsp.followup.h1_label)."""
    if floor is not None and is_floor(mean_a3, mean_a4, floor):
        return floor_label
    if p_tost_holm < alpha:
        return labels["equivalent"]
    if ci95_upper < 0:
        return labels["below"]
    return labels["inconclusive"]


# ---------------------------------------------------------------- multiplicity
def holm(pvals: Mapping | Sequence) -> Mapping | list:
    """Holm step-down adjusted p-values, monotone, capped at 1 (dsp.analysis.holm). Ties keep
    input order. A dict maps to a dict, a sequence to a list."""
    keyed = dict(pvals) if isinstance(pvals, Mapping) else dict(enumerate(pvals))
    keys = sorted(keyed, key=lambda k: keyed[k])
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * keyed[k]))
        out[k] = running
    return out if isinstance(pvals, Mapping) else [out[i] for i in range(len(out))]


def holm_family(tests: Mapping[str, Mapping], alpha: float = ALPHA,
                labels: Mapping[str, str] = READINGS) -> dict:
    """Confirmatory family: {name: {"p_diff", "p_tost"}}. Holm runs SEPARATELY over the difference
    p-values and over the TOST p-values (a test without p_tost, e.g. a pure difference test,
    joins only the first). Returns {name: {p_diff_holm, p_tost_holm, reading...}}."""
    pd = holm({k: v["p_diff"] for k, v in tests.items()})
    pt = holm({k: v["p_tost"] for k, v in tests.items() if v.get("p_tost") is not None})
    out = {}
    for k in tests:
        r = {"p_diff_holm": pd[k], "p_tost_holm": pt.get(k)}
        if k in pt:
            r.update(reading(pd[k], pt[k], alpha, labels))
        else:
            r.update(different=pd[k] < alpha)
        out[k] = r
    return out


# ---------------------------------------------------------------- floor and pooling
def is_floor(mean_a: float, mean_b: float, floor: float = FLOOR) -> bool:
    """The amendment 4/5 floor: both arms' mean reach below floor."""
    return float(mean_a) < floor and float(mean_b) < floor


def _cell_stats(d) -> dict:
    d = _arr(d)
    n = len(d)
    return {"n": n, "mean": float(d.mean()), "se": float(d.std(ddof=1)) / math.sqrt(n)}


def pool_cells(cells: Mapping[str, Sequence[float]], margin=None, alpha: float = ALPHA,
               method: str = "stratified") -> dict:
    """Pool per-seed differences over cells (D3).
    stratified (default): estimate = equal-weight mean of the per-cell means; SE = sqrt(sum
      se_c^2) / k; df by Welch-Satterthwaite, (sum se_c^2)^2 / sum(se_c^4 / (n_c - 1)).
    pooled_sample: one paired t on the concatenated per-seed values.
    Returns the two-sided t test with the (1 - alpha) CI, and the TOST at margin if given."""
    if not cells:
        raise ValueError("no cells")
    per = {k: _cell_stats(v) for k, v in cells.items()}
    if method == "stratified":
        k = len(per)
        est = float(np.mean([c["mean"] for c in per.values()]))
        v2 = [c["se"] ** 2 for c in per.values()]
        se = math.sqrt(sum(v2)) / k
        denom = sum(c["se"] ** 4 / (c["n"] - 1) for c in per.values())
        df = sum(v2) ** 2 / denom if denom > 0 else float(sum(c["n"] for c in per.values()) - k)
    elif method == "pooled_sample":
        allv = np.concatenate([_arr(v) for v in cells.values()])
        est, se, df = float(allv.mean()), float(allv.std(ddof=1)) / math.sqrt(len(allv)), len(allv) - 1
    else:
        raise ValueError(method)
    if se == 0:
        t, p, ci = float("nan"), (1.0 if est == 0 else 0.0), [est, est]
    else:
        t = est / se
        p = float(2 * stats.t.sf(abs(t), df))
        h = float(stats.t.ppf(1 - alpha / 2, df) * se)
        ci = [est - h, est + h]
    out = {"method": method, "cells": per, "mean": est, "se": se, "df": float(df), "t": t, "p": p,
           "ci": ci, "ci_level": 1 - alpha}
    if margin is not None:
        out["tost"] = tost_from_estimate(est, se, df, margin, alpha)
    return out


def pooled_test_with_floor(cells: Mapping[str, tuple[Sequence[float], Sequence[float]]],
                           margins: Mapping[str, float], pooled_margin, alpha: float = ALPHA,
                           floor: float = FLOOR, on_floor: str = "fallback",
                           method: str = "stratified") -> dict:
    """D9. cells: {name: (arm_a values, arm_b values)} per seed, paired; the test is on a - b.
    No floor cell: the pooled test (pool_cells) at pooled_margin.
    Some floor cells, on_floor = "fallback": the test runs on the remaining cell(s); a single one
      at its own margin (margins[name]), labelled; several, pooled at pooled_margin.
    on_floor = "uninformative", or every cell on the floor: uninformative (no p-values).
    Returns {"label", "cells_used", "floor", "result" (None if uninformative), "p_diff", "p_tost"}."""
    if on_floor not in ("fallback", "uninformative"):
        raise ValueError(on_floor)
    fl = {k: is_floor(np.mean(a), np.mean(b), floor) for k, (a, b) in cells.items()}
    live = [k for k in cells if not fl[k]]
    out = {"floor": fl, "cells_used": live}
    if not live or (on_floor == "uninformative" and len(live) < len(cells)):
        return {**out, "label": UNINFORMATIVE, "result": None, "p_diff": None, "p_tost": None}
    diffs = {k: _arr(cells[k][0]) - _arr(cells[k][1]) for k in live}
    if len(live) == 1:
        k = live[0]
        res = {"difference": paired_difference(diffs[k], alpha, signflip=False),
               "tost": tost(diffs[k], margins[k], alpha)}
        label = (f"single cell {k}, margin {margins[k]:g} "
                 f"({', '.join(c for c in cells if fl[c])} below the floor)") if len(cells) > 1 else f"cell {k}"
        return {**out, "label": label, "result": res, "p_diff": res["difference"]["p"],
                "p_tost": res["tost"]["p_tost"]}
    res = pool_cells(diffs, pooled_margin, alpha, method)
    label = "pooled" if len(live) == len(cells) else \
        f"pooled over {', '.join(live)} ({', '.join(c for c in cells if fl[c])} below the floor)"
    return {**out, "label": label, "result": res, "p_diff": res["p"], "p_tost": res["tost"]["p_tost"]}


# ---------------------------------------------------------------- change in Delta, depth slope
def change_in_delta(delta_ref, delta_new, paired: bool = True, margin=None, alpha: float = ALPHA,
                    signflip: bool = False, **flip_kw) -> dict:
    """The change in a gap Delta between two conditions, new - ref. paired (same seeds and
    instances in both conditions): per-seed delta_new - delta_ref, paired t (+ TOST at margin);
    unpaired: Welch t, with the Welch TOST at margin."""
    a, b = _arr(delta_new), _arr(delta_ref)
    if paired:
        if len(a) != len(b):
            raise ValueError("paired change needs the same seeds in both conditions")
        out = {"paired": True, **paired_difference(a - b, alpha, signflip=signflip, **flip_kw)}
        if margin is not None:
            out["tost"] = tost(a - b, margin, alpha)
        return out
    w = welch(a, b, alpha)
    out = {"paired": False, **w}
    if margin is not None:
        out["tost"] = tost_from_estimate(w["diff"], w["se"], w["df"], margin, alpha)
    return out


def slope_per_doubling(g, layers: Sequence[float] = LAYERS) -> np.ndarray:
    """g: [seeds x len(layers)]. Per-seed least-squares slope of g on log2 L (dsp.depth); with
    L = 2, 4, 8 that is (g(8) - g(2)) / 2; with two depths, their difference over log2 ratio."""
    g = np.asarray(g, float)
    x = np.log2(np.asarray(layers, float))
    if g.ndim != 2 or g.shape[1] != len(x):
        raise ValueError("g must be [seeds x layers]")
    xc = x - x.mean()
    return (g * xc).sum(axis=1) / (xc ** 2).sum()


def depths_used(floor_by_L: Mapping[int, bool], layers: Sequence[int] = LAYERS) -> tuple[int, ...] | None:
    """Amendment 8's fallback (dsp.depth_followup.layers_used), generalised to a sorted depth
    list: drop floor depths from the deep end only; at least two shallow non-floor depths must
    remain, else None (uninformative). A floor depth below a non-floor one gives None."""
    layers = tuple(sorted(layers))
    used = list(layers)
    while used and floor_by_L[used[-1]]:
        used.pop()
    if len(used) < 2 or any(floor_by_L[L] for L in used):
        return None
    return tuple(used)


def depth_slope(a: np.ndarray, b: np.ndarray, layers: Sequence[int] = LAYERS, floor: float = FLOOR,
                partial_margin: float | None = None, alpha: float = ALPHA) -> dict:
    """a, b: [seeds x layers] per-seed reach of the two arms; the gap is b - a (amendment 8: A4 -
    A3). Floor per depth, the depths used, the per-seed gap slope per doubling over them (with
    two depths: g(L2) - g(L1) per doubling), its paired t, the arms' own slopes and the TOST at
    partial_margin. Returns {"layers_used": None, ...} when uninformative."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    layers = tuple(layers)
    fl = {L: is_floor(a[:, i].mean(), b[:, i].mean(), floor) for i, L in enumerate(layers)}
    used = depths_used(fl, layers)
    out = {"floor": fl, "layers_used": used}
    if used is None:
        out["label"] = UNINFORMATIVE
        return out
    idx = [layers.index(L) for L in used]
    sl = {k: slope_per_doubling(m[:, idx], used) for k, m in (("gap", b - a), ("a", a), ("b", b))}
    out.update(label="all depths" if used == layers else f"depths {list(used)} (deeper below the floor)",
               slopes=sl["gap"], gap_slope=paired_difference(sl["gap"], alpha, signflip=False),
               a_slope=paired_difference(sl["a"], alpha, signflip=False),
               b_slope=paired_difference(sl["b"], alpha, signflip=False))
    if partial_margin is not None:
        out["gap_slope_tost"] = tost(sl["gap"], partial_margin, alpha)
    return out


# ---------------------------------------------------------------- Welch
def welch(x, y, alpha: float = ALPHA) -> dict:
    """Welch t of mean(x) - mean(y) with the (1 - alpha) CI (dsp.followup.welch), for contrasts
    across families (different instances, so unpaired)."""
    x, y = _arr(x), _arr(y)
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1) / nx, y.var(ddof=1) / ny
    diff, se = float(x.mean() - y.mean()), math.sqrt(vx + vy)
    if se == 0:
        return {"diff": diff, "se": 0.0, "df": float(nx + ny - 2), "t": float("nan"),
                "p": 1.0 if diff == 0 else 0.0, "ci": [diff, diff], "n": [nx, ny]}
    df = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1))
    t = diff / se
    h = float(stats.t.ppf(1 - alpha / 2, df) * se)
    return {"diff": diff, "se": se, "df": float(df), "t": float(t), "p": float(2 * stats.t.sf(abs(t), df)),
            "ci": [diff - h, diff + h], "n": [nx, ny]}


# ---------------------------------------------------------------- IQM
def iqm(x) -> float:
    """Interquartile mean: the 25%-trimmed mean (rliable's IQM, scipy.stats.trim_mean)."""
    return float(stats.trim_mean(np.ravel(np.asarray(x, float)), 0.25))


def iqm_bootstrap(strata: Mapping[str, Sequence[float]], n_boot: int = BOOT, seed: int = BOOT_SEED,
                  alpha: float = ALPHA) -> dict:
    """IQM over all scores of all strata (cells, e.g. graph family x diameter) with a stratified
    percentile bootstrap: each replicate resamples the seeds of every stratum with replacement,
    within the stratum (Agarwal et al. 2021). Seeded: the same input gives the same interval."""
    arrs = [_arr(v) for v in strata.values()]
    if not arrs:
        raise ValueError("no strata")
    rng = np.random.default_rng(seed)
    point = iqm(np.concatenate(arrs))
    reps = np.empty(n_boot)
    for i in range(n_boot):
        reps[i] = iqm(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrs]))
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"iqm": point, "ci": [float(lo), float(hi)], "ci_level": 1 - alpha, "n_boot": n_boot,
            "seed": seed, "n": {k: len(a) for k, a in zip(strata, arrs)}}


# ---------------------------------------------------------------- loaders (read only)
def primary_reach(row: dict, n_iterations: int, window: int = 10) -> float:
    """The primary metric: held-out reach averaged over the evaluations after the final `window`
    iterations (dsp.analysis.prepare); every iteration of the window must be present."""
    cps = sorted((c for c in row["curve"] if n_iterations - window < c["iterations"] <= n_iterations),
                 key=lambda c: c["iterations"])
    if [c["iterations"] for c in cps] != list(range(n_iterations - window + 1, n_iterations + 1)):
        raise ValueError(f"{row['arm']} seed {row['seed']}: missing evaluations in the window")
    return float(np.mean([c["heldout_reach_rate"] for c in cps]))


def load_reach(folder: str | pathlib.Path, D: int, arm: str, seeds: Sequence[int] | None = None) -> dict[int, float]:
    """{seed: primary reach} from the committed unit files folder/units/d{D}/s{seed}_{arm}.json."""
    base = pathlib.Path(folder) / "units" / f"d{D}"
    paths = (sorted(base.glob(f"s*_{arm}.json")) if seeds is None
             else [base / f"s{s}_{arm}.json" for s in seeds])
    out = {}
    for p in paths:
        u = json.loads(p.read_text())
        if u["row"]["arm"] != arm or int(u["row"]["target_diameter"]) != D:
            raise ValueError(f"{p}: row does not match its file")
        out[int(u["row"]["seed"])] = primary_reach(u["row"], int(u["config"]["train"]["n_iterations"]),
                                                   int(u["config"]["eval"]["primary_window"]))
    return out


def paired_arrays(a: Mapping[int, float], b: Mapping[int, float]) -> tuple[list[int], np.ndarray, np.ndarray]:
    if set(a) != set(b):
        raise ValueError("the two arms cover different seeds")
    seeds = sorted(a)
    return seeds, np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds])

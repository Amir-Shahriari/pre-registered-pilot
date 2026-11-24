"""Pre-registered analysis of stage A (prereg/pilot.md, "Analysis", as amended by
prereg/amendments/2026-11-22_seeds60_budget100.md). Frozen with the pre-registration:
prereg/SHA256SUMS records this file's hash.

Unit of analysis: the seed. Seed index i at diameter D is one instance and one training seed,
shared by every arm, so every contrast is paired over the seeds (60 after amendment 1).

Primary metric: the held-out reach rate per seed, averaged over the evaluations after each of
the final PRIMARY_WINDOW = 10 training iterations (40 held-out starts per evaluation, reach
within 300 steps). The dev runs showed that the greedy policy of one seed flips between
reaching from nearly every start and from almost none between consecutive iterations
(within-seed SD about 0.4), so a single end-of-training evaluation is dominated by that
oscillation. The single final evaluation is reported as a secondary metric.

Primary diameters 16, 32, 48 (mean degree 3.8-4.1). d = 6 (mean degree 6.1-7.0, more
shortcuts) is reported descriptively, never tested.

  H1 reach      A3 - A4 held-out reach rate: TOST equivalence, margin +-0.10, paired t, Holm
                over the 3 diameters; the difference with its 95% CI is reported alongside.
  H2 route cost log(median cost ratio of A4 / of A3) on held-out queries both arms reached
                (pooled over the window's evaluations), per seed; two-sided paired t, Holm
                over the testable diameters.
  H3 goal end   A3 - A5 held-out reach rate: two-sided paired t, Holm over 3 diameters.
  H4 persistent {A3, A4} - {A0, A2} held-out reach rate: two-sided paired t, Holm over
                the 12 tests (4 contrasts x 3 diameters).
Robustness: every primary p-value is recomputed with a Monte-Carlo sign-flip test
(100,000 flips, fixed seed). The paired t verdict is primary.

Secondary, descriptive (amendment 1 adds the last four):
  the single final evaluation; arm means; trained-query reach; d = 6; A3_native; reach within
  1000 steps; A1 (HER) against every arm; the H1 diameter trend; learning curves (mean reach per
  iteration per arm, `curves`); area under the learning curve (`auc`, the mean held-out reach
  over the evaluations after iterations 1..n, so learning speed and final level are separated);
  policy oscillation (`oscillation`: within-window SD, mean absolute change between consecutive
  evaluations, share of consecutive changes >= SWING); and H1-H4 on the originally registered
  60-iteration window (iterations 51-60, `registered_60`), exact because the evaluation after
  iteration k equals the final evaluation of a k-iteration run.
"""
from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict

import numpy as np
from scipy import stats

PRIMARY_D = (16, 32, 48)
PRIMARY_ARMS = ("A0_cold", "A1_her", "A2_pretrain_once", "A3_goal_adjacent", "A4_full_route",
                "A5_matched_count")
ORIGINAL_N_ITERATIONS = 60  # the budget of the original registration; its window is secondary
SWING = 0.5                # a change in held-out reach between consecutive evaluations this large
PRIMARY_WINDOW = 10        # iterations: the primary metric averages the evaluations after these
DESCRIPTIVE_D = (6,)
ALPHA = 0.05
MARGIN = 0.10
H2_MIN_JOINT = 5           # jointly reached (evaluation, start) pairs a seed needs to enter H2
H2_MIN_SEEDS = 10          # seeds a diameter needs for H2 to be tested there
N_FLIPS = 100_000
FLIP_SEED = 20261122
H4_CONTRASTS = (("A3_goal_adjacent", "A0_cold"), ("A3_goal_adjacent", "A2_pretrain_once"),
                ("A4_full_route", "A0_cold"), ("A4_full_route", "A2_pretrain_once"))


# ---------------------------------------------------------------- tests on paired differences
def paired_t(d) -> dict:
    """One-sample t on paired differences d (two-sided H0: mean 0), with the 95% CI.
    All-equal differences (sd 0) give a degenerate CI at the mean."""
    d = np.asarray(d, float)
    n, m = len(d), float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    if se == 0:
        p, lo, hi = (1.0 if m == 0 else 0.0), m, m
    else:
        t = m / se
        p = float(2 * stats.t.sf(abs(t), n - 1))
        h = float(stats.t.ppf(0.975, n - 1) * se)
        lo, hi = m - h, m + h
    return {"n": n, "mean": m, "sd": sd, "se": se, "p": p, "ci95": [lo, hi]}


def tost_paired(d, margin: float = MARGIN) -> dict:
    """Two one-sided paired t tests of H0: mean <= -margin and H0: mean >= +margin.
    p_tost = max of the two; equivalence at level alpha iff the (1 - 2 alpha) CI lies in
    (-margin, +margin). sd 0: p = 0 if |mean| < margin, else 1."""
    d = np.asarray(d, float)
    n, m = len(d), float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    if se == 0:
        p_lo = p_hi = (0.0 if abs(m) < margin else 1.0)
        ci90 = [m, m]
    else:
        p_lo = float(stats.t.sf((m + margin) / se, n - 1))      # H0: mean <= -margin
        p_hi = float(stats.t.cdf((m - margin) / se, n - 1))     # H0: mean >= +margin
        h = float(stats.t.ppf(0.95, n - 1) * se)
        ci90 = [m - h, m + h]
    return {"n": n, "mean": m, "sd": sd, "p_lower": p_lo, "p_upper": p_hi,
            "p_tost": max(p_lo, p_hi), "ci90": ci90}


def signflip_p(d, mu0: float = 0.0, alternative: str = "two-sided", n_flips: int = N_FLIPS,
               seed: int = FLIP_SEED) -> float:
    """Monte-Carlo sign-flip test of H0: the differences d - mu0 are symmetric about 0.
    p = (1 + #{flipped statistic at least as extreme}) / (1 + n_flips)."""
    x = np.asarray(d, float) - mu0
    obs = x.mean()
    rng = np.random.default_rng(seed)
    flips = rng.choice((-1.0, 1.0), size=(n_flips, len(x)))
    sim = (flips * x).mean(axis=1)
    tol = 1e-12
    if alternative == "two-sided":
        k = np.sum(np.abs(sim) >= abs(obs) - tol)
    elif alternative == "greater":
        k = np.sum(sim >= obs - tol)
    elif alternative == "less":
        k = np.sum(sim <= obs + tol)
    else:
        raise ValueError(alternative)
    return float((1 + k) / (1 + n_flips))


def signflip_tost(d, margin: float = MARGIN) -> float:
    return max(signflip_p(d, -margin, "greater"), signflip_p(d, margin, "less"))


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# ---------------------------------------------------------------- unit files to per-seed tables
def window(row: dict, n_iterations: int, w: int = PRIMARY_WINDOW) -> list[dict]:
    """The checkpoint records after iterations n - w + 1 .. n (the last is the final evaluation)."""
    cps = [c for c in row["curve"] if n_iterations - w < c["iterations"] <= n_iterations]
    if [c["iterations"] for c in cps] != list(range(n_iterations - w + 1, n_iterations + 1)):
        raise ValueError(f"{row['arm']} d={row['target_diameter']} seed {row['seed']}: "
                         f"missing evaluations in the final {w} iterations")
    return cps


def _rate(bits: str) -> float:
    return bits.count("1") / len(bits)


def prepare(row: dict, n_iterations: int, w: int = PRIMARY_WINDOW) -> dict:
    """Adds to a row: the primary metric (window-mean held-out reach) and the window records;
    reach within 1000 steps over the window; the area under the learning curve; the oscillation
    measures; and, for runs of at least ORIGINAL_N_ITERATIONS, the originally registered window."""
    cps = window(row, n_iterations, w)
    curve = sorted(row["curve"], key=lambda c: c["iterations"])
    if [c["iterations"] for c in curve] != list(range(1, n_iterations + 1)):
        raise ValueError(f"{row['arm']} d={row['target_diameter']} seed {row['seed']}: "
                         f"incomplete learning curve")
    r = np.array([c["heldout_reach_rate"] for c in curve], float)
    jumps = np.abs(np.diff(r))
    out = {**row, "primary_reach": float(np.mean([c["heldout_reach_rate"] for c in cps])), "window": cps,
           "primary_reach_1000": float(np.mean([_rate(c["reach_1000"]) for c in cps])),
           "auc": float(r.mean()),
           "window_sd": float(np.std([c["heldout_reach_rate"] for c in cps], ddof=1)),
           "mean_abs_change": float(jumps.mean()) if len(jumps) else 0.0,
           "swing_rate": float(np.mean(jumps >= SWING - 1e-12)) if len(jumps) else 0.0}
    if n_iterations >= ORIGINAL_N_ITERATIONS:
        c60 = window(row, ORIGINAL_N_ITERATIONS, w)
        out.update(window60=c60, reach60=float(np.mean([c["heldout_reach_rate"] for c in c60])))
    return out


def load_rows(folder: str | pathlib.Path) -> list[dict]:
    rows = []
    for p in sorted(pathlib.Path(folder).glob("units/d*/s*_*.json")):
        u = json.load(open(p))
        ev = u["config"]["eval"]
        if ev.get("primary_window") != PRIMARY_WINDOW or ev["checkpoint_every"] != 1:
            raise ValueError(f"{p}: config does not evaluate every iteration of the primary window")
        rows.append(prepare(u["row"], int(u["config"]["train"]["n_iterations"])))
    return rows


def table(rows: list[dict]) -> dict:
    """{(D, arm): {seed: row}}"""
    t: dict = defaultdict(dict)
    for r in rows:
        key = (int(r["target_diameter"]), r["arm"])
        if r["seed"] in t[key]:
            raise ValueError(f"duplicate unit {key} seed {r['seed']}")
        t[key][int(r["seed"])] = r
    return dict(t)


def paired_values(tab: dict, D: int, a: str, b: str, metric: str = "primary_reach"):
    sa, sb = tab[(D, a)], tab[(D, b)]
    if set(sa) != set(sb):
        raise ValueError(f"d={D}: {a} and {b} cover different seeds")
    seeds = sorted(sa)
    return seeds, np.array([sa[s][metric] for s in seeds], float), np.array([sb[s][metric] for s in seeds], float)


def joint_log_cost_ratio(ra: dict, rb: dict, budget: int = 300,
                         window_key: str = "window") -> tuple[float | None, int]:
    """log(median cost ratio of a / median cost ratio of b) over the (evaluation, start) pairs of
    the window (primary, or "window60") that both arms reached within the budget. Both arms were
    evaluated on the same states from the same starts; None if fewer than H2_MIN_JOINT pairs."""
    joint = []
    for ca, cb in zip(ra[window_key], rb[window_key]):
        if (ca["iterations"] != cb["iterations"] or ca["heldout_starts"] != cb["heldout_starts"]
                or ca["eval_state_digest"] != cb["eval_state_digest"]):
            raise ValueError("arms were evaluated on different states or held-out starts")
        for i, (x, y) in enumerate(zip(ca[f"reach_{budget}"], cb[f"reach_{budget}"])):
            if x == y == "1":
                joint.append((ca["cost"][i] / ca["dijkstra_cost"][i], cb["cost"][i] / cb["dijkstra_cost"][i]))
    if len(joint) < H2_MIN_JOINT:
        return None, len(joint)
    return math.log(float(np.median([j[0] for j in joint])) / float(np.median([j[1] for j in joint]))), len(joint)


# ---------------------------------------------------------------- the hypotheses
def _contrast(tab, D, a, b, metric: str = "primary_reach") -> dict:
    seeds, va, vb = paired_values(tab, D, a, b, metric)
    d = va - vb
    return {"D": D, "a": a, "b": b, "seeds": seeds, "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
            "diff": d.tolist(), **{f"t_{k}": v for k, v in paired_t(d).items()},
            "signflip_p": signflip_p(d)}


def h1(tab, diameters=PRIMARY_D, metric: str = "primary_reach") -> dict:
    res = {}
    for D in diameters:
        seeds, a3, a4 = paired_values(tab, D, "A3_goal_adjacent", "A4_full_route", metric)
        d = a3 - a4
        res[D] = {"seeds": seeds, "mean_A3": float(a3.mean()), "mean_A4": float(a4.mean()),
                  "tost": tost_paired(d), "difference": paired_t(d),
                  "signflip_p_tost": signflip_tost(d)}
    adj = holm({D: r["tost"]["p_tost"] for D, r in res.items()})
    adj_sf = holm({D: r["signflip_p_tost"] for D, r in res.items()})
    for D, r in res.items():
        r["p_tost_holm"] = adj[D]
        r["equivalent"] = adj[D] < ALPHA
        r["signflip_p_tost_holm"] = adj_sf[D]
        r["signflip_equivalent"] = adj_sf[D] < ALPHA
    return res


def h2(tab, diameters=PRIMARY_D, budget: int = 300, window_key: str = "window") -> dict:
    res = {}
    for D in diameters:
        A3, A4 = tab[(D, "A3_goal_adjacent")], tab[(D, "A4_full_route")]
        if set(A3) != set(A4):
            raise ValueError(f"d={D}: A3_goal_adjacent and A4_full_route cover different seeds")
        per_seed = {s: joint_log_cost_ratio(A4[s], A3[s], budget, window_key) for s in sorted(A3)}
        used = {s: v for s, (v, n) in per_seed.items() if v is not None}
        r = {"n_joint_by_seed": {s: n for s, (v, n) in per_seed.items()}, "seeds_used": sorted(used)}
        if len(used) < H2_MIN_SEEDS:
            r["tested"] = False
        else:
            d = np.array(list(used.values()))
            t = paired_t(d)
            r.update(tested=True, log_ratio=t, ratio_geomean=math.exp(t["mean"]),
                     ratio_ci95=[math.exp(t["ci95"][0]), math.exp(t["ci95"][1])],
                     signflip_p=signflip_p(d))
        res[D] = r
    tested = {D: r["log_ratio"]["p"] for D, r in res.items() if r["tested"]}
    adj, adj_sf = holm(tested), holm({D: res[D]["signflip_p"] for D in tested})
    for D in tested:
        res[D]["p_holm"] = adj[D]
        res[D]["significant"] = adj[D] < ALPHA
        res[D]["direction"] = "A4 cheaper" if res[D]["ratio_geomean"] < 1 else "A3 cheaper"
        res[D]["signflip_p_holm"] = adj_sf[D]
    return res


def h3(tab, diameters=PRIMARY_D, metric: str = "primary_reach") -> dict:
    res = {D: _contrast(tab, D, "A3_goal_adjacent", "A5_matched_count", metric) for D in diameters}
    return _holm_into(res)


def h4(tab, diameters=PRIMARY_D, metric: str = "primary_reach") -> dict:
    res = {f"{a}-{b}@{D}": _contrast(tab, D, a, b, metric) for D in diameters for a, b in H4_CONTRASTS}
    return _holm_into(res)


def _holm_into(res: dict) -> dict:
    adj = holm({k: r["t_p"] for k, r in res.items()})
    adj_sf = holm({k: r["signflip_p"] for k, r in res.items()})
    for k, r in res.items():
        r["p_holm"], r["significant"] = adj[k], adj[k] < ALPHA
        r["signflip_p_holm"] = adj_sf[k]
    return res


# ---------------------------------------------------------------- secondary, descriptive
def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def arm_means(tab) -> dict:
    out = {}
    for (D, arm), by_seed in sorted(tab.items()):
        v = np.array([r["primary_reach"] for r in by_seed.values()])
        f = np.array([r["heldout_reach_rate"] for r in by_seed.values()])
        tq = [bool(r["trained_query_reach_final_state"]) for r in by_seed.values()]
        r1000 = np.array([r["primary_reach_1000"] for r in by_seed.values()])
        out[f"{arm}@{D}"] = {"n": len(v), "primary_reach_mean": float(v.mean()),
                             "primary_reach_ci95": paired_t(v)["ci95"] if len(v) > 1 else None,
                             "primary_reach_1000_mean": float(r1000.mean()),
                             "primary_reach_1000_ci95": paired_t(r1000)["ci95"] if len(v) > 1 else None,
                             "final_eval_reach_mean": float(f.mean()),
                             "trained_query_reach": sum(tq) / len(tq),
                             "trained_query_reach_wilson95": wilson(sum(tq), len(tq))}
    return out


def _mean_ci(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci95": paired_t(v)["ci95"] if len(v) > 1 else None}


def curves(tab) -> dict:
    """Mean held-out reach after every iteration, per (arm, D), with the 95% t CI over seeds."""
    out = {}
    for (D, arm), by_seed in sorted(tab.items()):
        mats = [[c["heldout_reach_rate"] for c in sorted(r["curve"], key=lambda c: c["iterations"])]
                for r in by_seed.values()]
        if len({len(m) for m in mats}) != 1:
            raise ValueError(f"{arm}@{D}: units with different numbers of evaluations")
        m = np.array(mats, float)
        cis = [_mean_ci(m[:, k]) for k in range(m.shape[1])]
        out[f"{arm}@{D}"] = {"n": m.shape[0], "iterations": list(range(1, m.shape[1] + 1)),
                             "mean": [c["mean"] for c in cis], "ci95": [c["ci95"] for c in cis]}
    return out


def oscillation(tab) -> dict:
    """Per (arm, D): means over seeds of the within-window SD of held-out reach, the mean absolute
    change between consecutive evaluations, and the share of those changes >= SWING."""
    out = {}
    for (D, arm), by_seed in sorted(tab.items()):
        rows = list(by_seed.values())
        out[f"{arm}@{D}"] = {"n": len(rows), **{k: _mean_ci([r[k] for r in rows])
                                                 for k in ("window_sd", "mean_abs_change", "swing_rate")}}
    return out


def secondary(tab, diameters=PRIMARY_D, original_window: bool = True) -> dict:
    out: dict = {"arm_means": arm_means(tab), "d6": {}, "a3_native": {}, "h1_trend": None}
    # The single final evaluation (the end-of-training metric of the thesis and M1): every test
    # repeated on it, descriptively.
    out["final_eval"] = {"H1": h1(tab, diameters, metric="heldout_reach_rate"),
                         "H3": h3(tab, diameters, metric="heldout_reach_rate"),
                         "H4": h4(tab, diameters, metric="heldout_reach_rate")}
    # Amendment 1: area under the learning curve (speed and level), the learning curves, the
    # oscillation, and the originally registered 60-iteration window.
    out["auc"] = {"arm_means": {f"{a}@{D}": {"n": len(b), **_mean_ci([r["auc"] for r in b.values()])}
                                for (D, a), b in sorted(tab.items())},
                  "H1": h1(tab, diameters, metric="auc"), "H3": h3(tab, diameters, metric="auc"),
                  "H4": h4(tab, diameters, metric="auc")}
    out["curves"] = curves(tab)
    out["oscillation"] = oscillation(tab)
    out["registered_60"] = None
    # Stage A only (original_window): stage B (amendment 2) never had a 60-iteration registration.
    if original_window and all("reach60" in r for b in tab.values() for r in b.values()):
        out["registered_60"] = {"H1": h1(tab, diameters, metric="reach60"),
                                "H2": h2(tab, diameters, window_key="window60"),
                                "H3": h3(tab, diameters, metric="reach60"),
                                "H4": h4(tab, diameters, metric="reach60")}
    # A1 (HER) against every other primary arm, at every diameter, on the primary metric.
    out["her_vs_all"] = {f"A1_her-{a}@{D}": _contrast(tab, D, "A1_her", a)
                         for D in sorted({D for D, _ in tab}) if (D, "A1_her") in tab
                         for a in PRIMARY_ARMS if a != "A1_her" and (D, a) in tab}
    if all((6, a) in tab for a in ("A3_goal_adjacent", "A4_full_route", "A5_matched_count")):
        out["d6"] = {"A3-A4": h1(tab, (6,))[6],
                     "A3-A5": _contrast(tab, 6, "A3_goal_adjacent", "A5_matched_count"),
                     **{f"{a}-{b}": _contrast(tab, 6, a, b) for a, b in H4_CONTRASTS}}
    for D in (32, 48):
        if (D, "A3_native") in tab:
            seeds, nat, a4 = paired_values(tab, D, "A3_native", "A4_full_route")
            _, nat2, a3 = paired_values(tab, D, "A3_native", "A3_goal_adjacent")
            out["a3_native"][D] = {"A3native-A4": {"tost": tost_paired(nat - a4), "difference": paired_t(nat - a4)},
                                   "A3native-A3": paired_t(nat2 - a3),
                                   "mean_A3native": float(nat.mean())}
    # Diameter trend of the H1 difference: least-squares slope of the per-seed A3 - A4
    # difference on D over the primary diameters (instances differ across D: independent).
    xs, ys = [], []
    for D in diameters:
        if (D, "A3_goal_adjacent") in tab and (D, "A4_full_route") in tab:
            _, a3, a4 = paired_values(tab, D, "A3_goal_adjacent", "A4_full_route")
            xs += [D] * len(a3)
            ys += list(a3 - a4)
    if len(set(xs)) > 1:
        lr = stats.linregress(xs, ys)
        h = stats.t.ppf(0.975, len(xs) - 2) * lr.stderr
        out["h1_trend"] = {"slope_per_hop": lr.slope, "ci95": [lr.slope - h, lr.slope + h], "p": lr.pvalue}
    return out


def analyse(folder: str | pathlib.Path, original_window: bool = True) -> dict:
    """Stage A (original_window = True) and each stage B family (amendment 2: the same tests,
    without the 51-60 window of the original registration)."""
    tab = table(load_rows(folder))
    return {"H1": h1(tab), "H2": h2(tab), "H3": h3(tab), "H4": h4(tab),
            "secondary": secondary(tab, original_window=original_window)}


# ---------------------------------------------------------------- power (planning only)
def power_paired_t(delta: float, sd: float, n: int = 30, alpha: float = ALPHA) -> float:
    """Exact power of the two-sided one-sample t test on n paired differences."""
    if sd <= 0:
        return 1.0 if delta != 0 else alpha
    df, nc = n - 1, delta / (sd / math.sqrt(n))
    tc = stats.t.ppf(1 - alpha / 2, df)
    pw = float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
    if math.isnan(pw):                  # scipy's nct fails far in the tail: power is ~1 there
        pw = float(stats.norm.sf(tc - abs(nc)))
    return pw


def power_tost(delta: float, sd: float, n: int = 30, margin: float = MARGIN, alpha: float = ALPHA) -> float:
    """Exact power of the paired TOST: integrate over the sample SD (chi-square) the normal
    probability that the mean lies within margin -/+ t_crit * s / sqrt(n)."""
    if sd <= 0:
        return 1.0 if abs(delta) < margin else 0.0
    from scipy import integrate
    df = n - 1
    tc = stats.t.ppf(1 - alpha, df)
    se_true = sd / math.sqrt(n)

    def integrand(q):                  # q ~ chi2(df); s = sd * sqrt(q / df)
        s = sd * math.sqrt(q / df)
        half = margin - tc * s / math.sqrt(n)
        if half <= 0:
            return 0.0
        pr = stats.norm.cdf((half - delta) / se_true) - stats.norm.cdf((-half - delta) / se_true)
        return pr * stats.chi2.pdf(q, df)

    q_max = df * (margin * math.sqrt(n) / (tc * sd)) ** 2
    val, _ = integrate.quad(integrand, 0, q_max, limit=200)
    return float(val)


def mde_paired_t(sd: float, n: int = 30, alpha: float = ALPHA, power: float = 0.80) -> float:
    """Smallest |mean difference| the two-sided paired t detects with the given power."""
    from scipy.optimize import brentq
    if sd <= 0:
        return 0.0
    return float(brentq(lambda x: power_paired_t(x, sd, n, alpha) - power, 1e-9, 2 * sd))

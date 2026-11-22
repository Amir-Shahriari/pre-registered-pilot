"""The pre-registered analysis: tests against scipy and simulation, Holm, H1-H4 on synthetic tables."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dsp import analysis as A


def test_paired_t_matches_scipy():
    d = np.random.default_rng(0).normal(0.04, 0.12, 30)
    r = A.paired_t(d)
    ref = stats.ttest_1samp(d, 0.0)
    assert r["p"] == pytest.approx(ref.pvalue, rel=1e-10)
    ci = ref.confidence_interval(0.95)
    assert r["ci95"] == pytest.approx([ci.low, ci.high], rel=1e-10)


def test_tost_agrees_with_its_ci_and_with_scipy_one_sided_tests():
    rng = np.random.default_rng(1)
    for shift in (0.0, 0.05, 0.09, 0.15, -0.12):
        d = rng.normal(shift, 0.15, 30)
        r = A.tost_paired(d)
        lo = stats.ttest_1samp(d, -0.10, alternative="greater").pvalue
        hi = stats.ttest_1samp(d, 0.10, alternative="less").pvalue
        assert r["p_tost"] == pytest.approx(max(lo, hi), rel=1e-10)
        inside = -0.10 < r["ci90"][0] and r["ci90"][1] < 0.10
        assert (r["p_tost"] < 0.05) == inside


def test_degenerate_differences():
    assert A.tost_paired(np.zeros(30))["p_tost"] == 0.0
    assert A.tost_paired(np.full(30, 0.2))["p_tost"] == 1.0
    assert A.paired_t(np.zeros(30))["p"] == 1.0
    assert A.signflip_tost(np.zeros(30)) < 1e-4


def test_holm():
    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert A.holm({"x": 0.6, "y": 0.5}) == pytest.approx({"y": 1.0, "x": 1.0})


def test_signflip_close_to_t_for_normal_differences():
    d = np.random.default_rng(2).normal(0.05, 0.1, 30)
    assert A.signflip_p(d, n_flips=50_000) == pytest.approx(A.paired_t(d)["p"], abs=0.02)


def _sim_power(delta, sd, n, test, reps=40_000, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(delta, sd, (reps, n))
    m, s = x.mean(1), x.std(1, ddof=1)
    se = s / math.sqrt(n)
    if test == "t":
        return np.mean(np.abs(m / se) > stats.t.ppf(0.975, n - 1))
    tc = stats.t.ppf(0.95, n - 1)
    return np.mean((m - tc * se > -0.10) & (m + tc * se < 0.10))


@pytest.mark.parametrize("delta,sd", [(0.0, 0.15), (0.05, 0.15), (0.0, 0.25), (0.03, 0.08)])
def test_power_formulas_match_simulation(delta, sd):
    assert A.power_tost(delta, sd) == pytest.approx(_sim_power(delta, sd, 30, "tost"), abs=0.01)
    assert A.power_paired_t(delta + 0.1, sd) == pytest.approx(_sim_power(delta + 0.1, sd, 30, "t"), abs=0.01)
    assert A.power_paired_t(A.mde_paired_t(sd), sd) == pytest.approx(0.80, abs=1e-6)


W = A.PRIMARY_WINDOW


def _raw_row(arm, D, seed, vectors, costs=None, vectors_1000=None):
    """An unprepared unit row whose evaluation after iteration k has per-start reach vector
    vectors[k-1] (shared states and starts across arms). costs: one list per evaluation."""
    n = len(vectors[0])
    curve = []
    for k, rv in enumerate(vectors, 1):
        c = costs[k - 1] if costs else [1.2] * n
        r1000 = vectors_1000[k - 1] if vectors_1000 else rv
        curve.append({"iterations": k, "heldout_reach_rate": float(np.mean(rv)),
                      "heldout_starts": [f"S{i}" for i in range(n)], "eval_state_digest": f"st{D}_{seed}_{k}",
                      "reach_300": "".join(str(int(r)) for r in rv),
                      "reach_1000": "".join(str(int(r)) for r in r1000),
                      "cost": [x if r else None for r, x in zip(rv, c)], "dijkstra_cost": [1.0] * n})
    return {"arm": arm, "target_diameter": D, "seed": seed, "curve": curve,
            "heldout_reach_rate": curve[-1]["heldout_reach_rate"], "trained_query_reach_final_state": True}


def _row(arm, D, seed, reach, costs=None, n_iter=W, early=None, reach_1000=None):
    """A prepared row: the same reach vector at each of the final W evaluations; `early` is the
    reach rate before the window (when n_iter > W)."""
    n = len(reach)
    n_early = round((early or 0.0) * n)
    before = [1] * n_early + [0] * (n - n_early)
    vectors = [before if k <= n_iter - W else reach for k in range(1, n_iter + 1)]
    v1000 = [before if k <= n_iter - W else reach_1000 for k in range(1, n_iter + 1)] if reach_1000 else None
    return A.prepare(_raw_row(arm, D, seed, vectors, [costs or [1.2] * n] * n_iter, v1000), n_iter)


def _rates_row(arm, D, seed, rates, n=40, costs=None):
    """A prepared row whose evaluation after iteration k reaches from round(rates[k-1] * n) starts."""
    vectors = [[1] * round(p * n) + [0] * (n - round(p * n)) for p in rates]
    return A.prepare(_raw_row(arm, D, seed, vectors, costs), len(rates))


def _table(effect_a4=0.0, seeds=30, D_list=(16, 32, 48), cost_a4=1.1):
    rng = np.random.default_rng(4)
    rows = []
    for D in D_list:
        for s in range(seeds):
            base = rng.uniform(0.4, 0.8)
            p = {"A0_cold": 0.05, "A1_her": 0.05, "A2_pretrain_once": 0.1, "A3_goal_adjacent": base,
                 "A4_full_route": min(1, base + effect_a4), "A5_matched_count": base - 0.2}
            for arm, pr in p.items():
                reach = (rng.random(40) < pr).astype(int).tolist()
                c = [cost_a4 if arm == "A4_full_route" else 1.3] * 40
                rows.append(_row(arm, D, s, reach, c))
    return A.table(rows)


def test_hypotheses_on_synthetic_tables():
    tab = _table(effect_a4=0.0)
    r1 = A.h1(tab)
    assert all(r1[D]["equivalent"] for D in A.PRIMARY_D)
    r2 = A.h2(tab)
    assert all(r2[D]["tested"] and r2[D]["significant"] and r2[D]["direction"] == "A4 cheaper" for D in A.PRIMARY_D)
    assert r2[16]["ratio_geomean"] == pytest.approx(1.1 / 1.3, rel=1e-9)
    r3 = A.h3(tab)
    assert all(r3[D]["significant"] and r3[D]["t_mean"] > 0 for D in A.PRIMARY_D)
    r4 = A.h4(tab)
    assert len(r4) == 12 and all(r["significant"] for r in r4.values())
    big = A.h1(_table(effect_a4=0.3))
    assert not any(big[D]["equivalent"] for D in A.PRIMARY_D)
    assert all(big[D]["difference"]["ci95"][1] < 0 for D in A.PRIMARY_D)


def test_h2_needs_enough_jointly_reached_queries():
    rows = []
    for s in range(30):
        rows.append(_row("A3_goal_adjacent", 16, s, [1, 1, 0, 0] + [0] * 36))
        rows.append(_row("A4_full_route", 16, s, [0, 0, 1, 1] + [0] * 36))
    r = A.h2(A.table(rows), (16,))
    assert r[16]["tested"] is False and set(r[16]["n_joint_by_seed"].values()) == {0}


def test_primary_metric_is_the_window_mean():
    r = _row("A3_goal_adjacent", 16, 0, [1] * 40, n_iter=25, early=0.0)
    assert r["primary_reach"] == 1.0 and [c["iterations"] for c in r["window"]] == list(range(16, 26))
    r = _row("A3_goal_adjacent", 16, 0, [1] * 20 + [0] * 20, n_iter=W)
    assert r["primary_reach"] == 0.5
    broken = dict(r)
    broken["curve"] = [c for c in r["curve"] if c["iterations"] != W - 3]
    with pytest.raises(ValueError, match="missing evaluations"):
        A.prepare(broken, W)


def test_h2_pools_the_window_and_refuses_mismatched_states():
    a3 = _row("A3_goal_adjacent", 16, 0, [1] * 3 + [0] * 37, costs=[1.3] * 40)
    a4 = _row("A4_full_route", 16, 0, [1] * 3 + [0] * 37, costs=[1.1] * 40)
    v, n = A.joint_log_cost_ratio(a4, a3)
    assert n == 3 * W and v == pytest.approx(math.log(1.1 / 1.3))
    bad = dict(a4)
    bad["window"] = [dict(c, eval_state_digest="other") for c in a4["window"]]
    with pytest.raises(ValueError, match="different states"):
        A.joint_log_cost_ratio(bad, a3)


def test_pairing_errors():
    rows = [_row("A3_goal_adjacent", 16, 0, [1] * 40), _row("A4_full_route", 16, 1, [1] * 40)]
    with pytest.raises(ValueError, match="different seeds"):
        A.h1(A.table(rows), (16,))
    with pytest.raises(ValueError, match="duplicate"):
        A.table(rows + rows[:1])


# ---------------------------------------------------------------- amendment 1: secondary measures
def test_auc_is_the_mean_reach_over_every_evaluation():
    r = _row("A3_goal_adjacent", 16, 0, [1] * 40, n_iter=20, early=0.5)
    assert r["auc"] == pytest.approx((10 * 0.5 + 10 * 1.0) / 20)
    broken = dict(r)
    broken["curve"] = [c for c in r["curve"] if c["iterations"] != 3]
    with pytest.raises(ValueError, match="incomplete learning curve"):
        A.prepare(broken, 20)


def test_oscillation_measures():
    rates = [0.0] * 90 + [1.0, 0.0] * 5
    r = _rates_row("A3_goal_adjacent", 16, 0, rates)
    assert r["window_sd"] == pytest.approx(float(np.std([1.0, 0.0] * 5, ddof=1)))
    assert r["mean_abs_change"] == pytest.approx(10 / 99)
    assert r["swing_rate"] == pytest.approx(10 / 99)
    calm = _rates_row("A3_goal_adjacent", 16, 0, [0.5] * 50 + [0.6] * 50)
    assert calm["window_sd"] == pytest.approx(0.0, abs=1e-12) and calm["swing_rate"] == 0.0
    assert calm["mean_abs_change"] == pytest.approx(0.1 / 99)


def test_registered_60_iteration_window_is_kept_as_secondary():
    r = _rates_row("A3_goal_adjacent", 16, 0, [0.2] * 50 + [0.6] * 10 + [0.9] * 40)
    assert r["reach60"] == pytest.approx(0.6)
    assert [c["iterations"] for c in r["window60"]] == list(range(51, 61))
    assert r["primary_reach"] == pytest.approx(0.9)
    assert "reach60" not in _rates_row("A3_goal_adjacent", 16, 0, [0.5] * 20)


def test_reach_within_1000_steps_over_the_window():
    r = _row("A3_goal_adjacent", 16, 0, [1] * 10 + [0] * 30, reach_1000=[1] * 30 + [0] * 10)
    assert r["primary_reach"] == 0.25 and r["primary_reach_1000"] == 0.75


def test_h2_on_the_60_iteration_window():
    c4 = [[1.3] * 40 if not 50 < k <= 60 else [1.1] * 40 for k in range(1, 101)]
    a4 = _rates_row("A4_full_route", 16, 0, [1.0] * 100, costs=c4)
    a3 = _rates_row("A3_goal_adjacent", 16, 0, [1.0] * 100, costs=[[1.3] * 40] * 100)
    v, n = A.joint_log_cost_ratio(a4, a3, window_key="window60")
    assert n == 400 and v == pytest.approx(math.log(1.1 / 1.3))
    assert A.joint_log_cost_ratio(a4, a3)[0] == pytest.approx(0.0)


def test_learning_curves_per_arm():
    rows = [_rates_row("A3_goal_adjacent", 16, s, [0.25] * 5 + [0.5 + 0.25 * (s % 2)] * 5) for s in range(4)]
    c = A.curves(A.table(rows))["A3_goal_adjacent@16"]
    assert c["iterations"] == list(range(1, 11)) and c["n"] == 4
    assert c["mean"][0] == pytest.approx(0.25) and c["ci95"][0] == pytest.approx([0.25, 0.25])
    assert c["mean"][-1] == pytest.approx(0.625) and c["ci95"][-1][0] < 0.625 < c["ci95"][-1][1]


def test_secondary_reports_auc_oscillation_curves_her_and_reach_1000():
    tab = _table(effect_a4=0.0, seeds=12)
    s = A.secondary(tab)
    assert s["registered_60"] is None                     # 10-iteration synthetic units
    assert set(s["auc"]) == {"arm_means", "H1", "H3", "H4"} and set(s["auc"]["H1"]) == set(A.PRIMARY_D)
    assert set(s["oscillation"]) == set(s["curves"]) == {f"{a}@{D}" for (D, a) in tab}
    others = [a for a in A.PRIMARY_ARMS if a != "A1_her"]
    assert set(s["her_vs_all"]) == {f"A1_her-{a}@{D}" for D in A.PRIMARY_D for a in others}
    assert "primary_reach_1000_mean" in s["arm_means"]["A3_goal_adjacent@16"]


def test_secondary_on_100_iteration_units_repeats_the_registered_60_window():
    rows = []
    for s in range(12):
        for arm in A.PRIMARY_ARMS:
            p = 0.6 if arm in ("A3_goal_adjacent", "A4_full_route") else 0.1
            rows.append(_rates_row(arm, 16, s, [p] * 100))
    tab = A.table(rows)
    r60 = A.secondary(tab, diameters=(16,))["registered_60"]
    assert set(r60) == {"H1", "H2", "H3", "H4"} and r60["H1"][16]["equivalent"]
    assert r60["H2"][16]["tested"] and r60["H2"][16]["ratio_geomean"] == pytest.approx(1.0)

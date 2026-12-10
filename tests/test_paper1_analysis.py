"""dsp.paper1_analysis: unit tests on synthetic data, then reproduction of registered numbers
(stage A, stage B F2/F3 and amendment 8) from the committed unit files, read only."""
import json
import math

import numpy as np
import pytest
from scipy import stats

from dsp import ROOT
from dsp import paper1_analysis as pa

A3, A4 = "A3_goal_adjacent", "A4_full_route"
RES = ROOT / "results"


# ================================================================ synthetic
def test_paired_difference_matches_scipy():
    rng = np.random.default_rng(0)
    d = rng.normal(0.05, 0.1, 40)
    r = pa.paired_difference(d)
    t = stats.ttest_1samp(d, 0.0)
    assert r["p"] == pytest.approx(t.pvalue, rel=1e-12)
    lo, hi = stats.t.interval(0.95, 39, loc=d.mean(), scale=stats.sem(d))
    assert r["ci"] == pytest.approx([lo, hi], rel=1e-12)
    assert r["signflip_method"] == "monte_carlo" and 0 < r["signflip_p"] <= 1


def test_paired_difference_degenerate():
    r = pa.paired_difference(np.zeros(5))
    assert r["p"] == 1.0 and r["ci"] == [0.0, 0.0]
    assert pa.paired_difference(np.full(5, 0.2))["p"] == 0.0


def test_signflip_exact_small_n():
    # n = 3, all positive: of the 8 sign vectors only +++ and --- reach |mean| = obs -> 2/8
    r = pa.signflip_p([1.0, 2.0, 3.0])
    assert r["method"] == "exact" and r["p"] == pytest.approx(2 / 8)
    assert pa.signflip_p([1.0, 2.0, 3.0], alternative="greater")["p"] == pytest.approx(1 / 8)
    # brute force at n = 10
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 1, 10)
    signs = np.array(np.meshgrid(*[[-1, 1]] * 10)).reshape(10, -1).T
    brute = np.mean(np.abs((signs * x).mean(axis=1)) >= abs(x.mean()) - 1e-12)
    assert pa.signflip_p(x)["p"] == pytest.approx(brute)


def test_signflip_monte_carlo_seeded():
    x = np.random.default_rng(2).normal(0.1, 1, 30)
    a, b = pa.signflip_p(x, n_flips=2000, seed=7), pa.signflip_p(x, n_flips=2000, seed=7)
    assert a == b and a["method"] == "monte_carlo"
    assert pa.signflip_p(x, exact_max_n=5)["method"] == "monte_carlo"


def test_tost_definition_and_margin():
    rng = np.random.default_rng(3)
    d = rng.normal(0.01, 0.05, 60)
    r = pa.tost(d, 0.05)
    se = d.std(ddof=1) / math.sqrt(60)
    assert r["p_lower"] == pytest.approx(stats.t.sf((d.mean() + 0.05) / se, 59))
    assert r["p_upper"] == pytest.approx(stats.t.cdf((d.mean() - 0.05) / se, 59))
    # equivalence at alpha <=> the 90% CI lies inside the margin
    for m in (0.005, 0.02, 0.05, 0.1):
        t = pa.tost(d, m)
        assert (t["p_tost"] < 0.05) == (-m < t["ci"][0] and t["ci"][1] < m)
    # asymmetric margins
    t = pa.tost(d, (0.05, 0.02))
    assert t["margin"] == [-0.05, 0.02]
    with pytest.raises(ValueError):
        pa.tost(d, 0.0)


def test_reading_four_way_and_labels():
    assert pa.reading(0.01, 0.20)["key"] == "difference"
    assert pa.reading(0.40, 0.01)["key"] == "equivalent"
    assert pa.reading(0.01, 0.01)["key"] == "small_difference"
    assert pa.reading(0.40, 0.40)["key"] == "inconclusive"
    assert pa.reading(0.03, 0.2, alpha=0.01)["key"] == "inconclusive"
    lab = {"difference": "D", "equivalent": "E", "small_difference": "S", "inconclusive": "I"}
    assert pa.reading(0.01, 0.01, labels=lab)["reading"] == "S"


def test_registered_h1_reading():
    assert pa.registered_h1_reading(0.01, 0.2) == "goal-reaching signal (equivalent)"
    assert pa.registered_h1_reading(0.2, -0.01) == "route knowledge needed (A3 below A4)"
    assert pa.registered_h1_reading(0.2, 0.01) == "inconclusive"
    assert pa.registered_h1_reading(0.01, 0.2, mean_a3=0.05, mean_a4=0.09, floor=0.10) == pa.FLOOR_H1


def test_holm_and_family_separate():
    adj = pa.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert pa.holm([0.2, 0.3]) == pytest.approx([0.4, 0.4])
    fam = pa.holm_family({"x": {"p_diff": 0.001, "p_tost": 0.30},
                          "y": {"p_diff": 0.30, "p_tost": 0.001},
                          "z": {"p_diff": 0.02, "p_tost": None}})
    assert fam["x"]["p_diff_holm"] == pytest.approx(0.003)      # 3 difference tests
    assert fam["y"]["p_tost_holm"] == pytest.approx(0.002)      # 2 TOSTs: separate family
    assert fam["x"]["key"] == "difference" and fam["y"]["key"] == "equivalent"
    assert fam["z"]["p_tost_holm"] is None and fam["z"]["different"] is True   # 0.02, rank 2 of 3: 0.04
    assert fam["z"]["p_diff_holm"] == pytest.approx(0.04)


def test_pool_cells_stratified_and_pooled_sample():
    rng = np.random.default_rng(4)
    c1, c2 = rng.normal(0.1, 0.1, 60), rng.normal(0.0, 0.2, 40)
    r = pa.pool_cells({"a": c1, "b": c2}, margin=0.1)
    se1, se2 = c1.std(ddof=1) / math.sqrt(60), c2.std(ddof=1) / math.sqrt(40)
    assert r["mean"] == pytest.approx((c1.mean() + c2.mean()) / 2)
    assert r["se"] == pytest.approx(math.sqrt(se1 ** 2 + se2 ** 2) / 2)
    assert r["df"] == pytest.approx((se1 ** 2 + se2 ** 2) ** 2 / (se1 ** 4 / 59 + se2 ** 4 / 39))
    assert r["tost"]["p_tost"] == max(r["tost"]["p_lower"], r["tost"]["p_upper"])
    s = pa.pool_cells({"a": c1, "b": c2}, method="pooled_sample")
    assert s["mean"] == pytest.approx(np.concatenate([c1, c2]).mean())
    assert s["p"] == pytest.approx(stats.ttest_1samp(np.concatenate([c1, c2]), 0).pvalue)
    # one cell: stratified equals the paired t
    one = pa.pool_cells({"a": c1})
    assert one["p"] == pytest.approx(pa.paired_difference(c1, signflip=False)["p"])


def test_floor_rule_fallback_and_uninformative():
    rng = np.random.default_rng(5)
    hi_a, hi_b = rng.uniform(0.4, 0.6, 60), rng.uniform(0.4, 0.7, 60)
    lo_a, lo_b = rng.uniform(0, 0.1, 60), rng.uniform(0, 0.15, 60)
    cells = {"F2": (hi_b, hi_a), "F3": (lo_b, lo_a)}
    margins = {"F2": 0.08, "F3": 0.05}
    r = pa.pooled_test_with_floor(cells, margins, pooled_margin=0.065)
    assert r["floor"] == {"F2": False, "F3": True} and r["cells_used"] == ["F2"]
    assert r["label"].startswith("single cell F2, margin 0.08") and "F3 below the floor" in r["label"]
    assert r["p_tost"] == pa.tost(hi_b - hi_a, 0.08)["p_tost"]
    u = pa.pooled_test_with_floor(cells, margins, 0.065, on_floor="uninformative")
    assert u["label"] == pa.UNINFORMATIVE and u["p_diff"] is None
    both = pa.pooled_test_with_floor({"F2": (hi_b, hi_a), "F3": (hi_a, hi_b)}, margins, 0.065)
    assert both["label"] == "pooled" and both["result"]["tost"]["margin"] == [-0.065, 0.065]
    none = pa.pooled_test_with_floor({"F3": (lo_b, lo_a)}, margins, 0.065)
    assert none["label"] == pa.UNINFORMATIVE
    assert pa.is_floor(0.099, 0.05) and not pa.is_floor(0.10, 0.05)


def test_slope_per_doubling_and_depths_used():
    g = np.array([[0.1, 0.2, 0.3], [0.0, 0.5, 0.2]])
    assert pa.slope_per_doubling(g) == pytest.approx((g[:, 2] - g[:, 0]) / 2)
    assert pa.slope_per_doubling(g[:, :2], (2, 4)) == pytest.approx(g[:, 1] - g[:, 0])
    f = lambda a, b, c: {2: a, 4: b, 8: c}
    assert pa.depths_used(f(False, False, False)) == (2, 4, 8)
    assert pa.depths_used(f(False, False, True)) == (2, 4)
    assert pa.depths_used(f(False, True, True)) is None
    assert pa.depths_used(f(False, True, False)) is None
    assert pa.depths_used(f(True, False, False)) is None


def test_depth_slope_fallback():
    rng = np.random.default_rng(6)
    a = np.column_stack([rng.uniform(0.3, 0.5, 50), rng.uniform(0.2, 0.4, 50), rng.uniform(0, 0.05, 50)])
    b = np.column_stack([rng.uniform(0.4, 0.6, 50), rng.uniform(0.3, 0.5, 50), rng.uniform(0, 0.05, 50)])
    r = pa.depth_slope(a, b, partial_margin=0.03)
    assert r["layers_used"] == (2, 4) and "deeper below the floor" in r["label"]
    assert r["slopes"] == pytest.approx((b[:, 1] - a[:, 1]) - (b[:, 0] - a[:, 0]))
    a[:, 1] = b[:, 1] = 0.01
    assert pa.depth_slope(a, b)["label"] == pa.UNINFORMATIVE


def test_change_in_delta():
    rng = np.random.default_rng(7)
    ref, new = rng.normal(0.1, 0.1, 60), rng.normal(0.02, 0.1, 60)
    p = pa.change_in_delta(ref, new, margin=0.05)
    assert p["mean"] == pytest.approx((new - ref).mean()) and p["paired"]
    assert p["tost"]["p_tost"] == pa.tost(new - ref, 0.05)["p_tost"]
    u = pa.change_in_delta(ref, new[:50], paired=False, margin=0.05)
    assert u["diff"] == pytest.approx(new[:50].mean() - ref.mean())
    assert u["p"] == pytest.approx(stats.ttest_ind(new[:50], ref, equal_var=False).pvalue)
    assert u["tost"]["df"] == pytest.approx(u["df"])
    with pytest.raises(ValueError):
        pa.change_in_delta(ref, new[:50])


def test_welch_matches_scipy():
    rng = np.random.default_rng(8)
    x, y = rng.normal(0, 1, 30), rng.normal(0.5, 2, 45)
    w = pa.welch(x, y)
    r = stats.ttest_ind(x, y, equal_var=False)
    assert w["p"] == pytest.approx(r.pvalue, rel=1e-10) and w["t"] == pytest.approx(r.statistic)
    assert pa.welch([1.0, 1.0], [1.0, 1.0])["p"] == 1.0


def test_iqm_and_stratified_bootstrap():
    assert pa.iqm([1, 2, 3, 4, 5, 6, 7, 100]) == pytest.approx(4.5)
    rng = np.random.default_rng(9)
    strata = {"F2@32": rng.uniform(0, 1, 60), "F3@16": rng.uniform(0, 0.5, 40)}
    a = pa.iqm_bootstrap(strata, n_boot=500, seed=3)
    b = pa.iqm_bootstrap(strata, n_boot=500, seed=3)
    assert a == b and a["ci"][0] <= a["iqm"] <= a["ci"][1]
    assert a["n"] == {"F2@32": 60, "F3@16": 40}
    assert pa.iqm_bootstrap(strata, n_boot=500, seed=4)["ci"] != a["ci"]


# ================================================================ reproduction of registered numbers
STAGES = ("stage_a", "stage_b_f2", "stage_b_f3")
NDP = 12          # analysis.json stores full float precision; compare to 12 decimals


def _close(a, b):
    return round(a, NDP) == round(b, NDP)


@pytest.fixture(scope="module")
def h1_diffs():
    """{stage: {D: per-seed A3 - A4 primary reach}} from the committed unit files."""
    out = {}
    for st in STAGES:
        out[st] = {}
        for D in (16, 32, 48):
            _, a3, a4 = pa.paired_arrays(pa.load_reach(RES / st, D, A3), pa.load_reach(RES / st, D, A4))
            out[st][D] = a3 - a4
    return out


@pytest.mark.parametrize("stage", STAGES)
def test_reproduce_h1_cells(stage, h1_diffs):
    doc = json.loads((RES / stage / "analysis.json").read_text())
    pt = {}
    for D in (16, 32, 48):
        reg, d = doc["H1"][str(D)], h1_diffs[stage][D]
        t, df = pa.tost(d, 0.10, signflip=True), pa.paired_difference(d)
        pt[D] = t["p_tost"]
        assert _close(t["mean"], reg["tost"]["mean"])
        assert _close(t["ci"][0], reg["tost"]["ci90"][0]) and _close(t["ci"][1], reg["tost"]["ci90"][1])
        assert _close(t["p_tost"], reg["tost"]["p_tost"])
        assert _close(df["p"], reg["difference"]["p"])
        assert _close(df["ci"][0], reg["difference"]["ci95"][0]) and _close(df["ci"][1], reg["difference"]["ci95"][1])
        assert t["signflip_p_tost"] == reg["signflip_p_tost"]       # same Monte-Carlo draw
    adj = pa.holm(pt)
    for D in (16, 32, 48):
        assert _close(adj[D], doc["H1"][str(D)]["p_tost_holm"])
        assert (adj[D] < 0.05) == doc["H1"][str(D)]["equivalent"]


def test_reproduce_stage_a_lattice_d32_rounded(h1_diffs):
    t = pa.tost(h1_diffs["stage_a"][32], 0.10)
    assert round(t["mean"], 3) == -0.016                         # A3 - A4 (registered sign)
    assert [round(x, 3) for x in t["ci"]] == [-0.048, 0.015]


@pytest.mark.parametrize("stage", STAGES)
def test_reproduce_holm_h3_h4(stage):
    doc = json.loads((RES / stage / "analysis.json").read_text())
    for hyp in ("H3", "H4"):
        res = doc[hyp]
        ps = {k: pa.paired_difference(v["diff"], signflip=False)["p"] for k, v in res.items()}
        adj = pa.holm(ps)
        for k, v in res.items():
            assert _close(ps[k], v["t_p"]) and _close(adj[k], v["p_holm"]), (hyp, k)
    # Monte-Carlo sign-flip p of one H3 cell, same draw
    v = doc["H3"]["32"]
    assert pa.signflip_p(v["diff"])["p"] == v["signflip_p"]


def test_reproduce_registered_h1_readings_with_floor_guard():
    post = json.loads((RES / "followup_f1_sized" / "analysis.json").read_text())["priority1_floor_post_hoc"]
    for key, r in post.items():
        fam, D = key.split("@")
        reg = json.loads((RES / f"stage_b_{fam.lower()}" / "analysis.json").read_text())["H1"][D]
        args = (reg["p_tost_holm"], reg["difference"]["ci95"][1])
        assert pa.registered_h1_reading(*args) == r["registered_reading"]
        assert pa.registered_h1_reading(*args, mean_a3=r["mean_A3"], mean_a4=r["mean_A4"],
                                        floor=pa.FLOOR) == r["with_floor_guard"]


A8_SRC = {("F2", 2): [("stage_b_f2", range(60)), ("followup_depth_f2_L2", range(60, 120))],
          ("F1S", 2): [("followup_f1_sized", range(60)), ("followup_depth_f1s_L2", range(60, 120))],
          **{(f, L): [(f"followup_depth_{f.lower()}_L{L}", range(120))] for f in ("F2", "F1S") for L in (4, 8)}}


@pytest.fixture(scope="module")
def a8():
    def mat(fam, arm):
        cols = []
        for L in (2, 4, 8):
            v = {}
            for folder, seeds in A8_SRC[(fam, L)]:
                v.update(pa.load_reach(RES / folder, 32, arm, list(seeds)))
            assert sorted(v) == list(range(120))
            cols.append([v[s] for s in range(120)])
        return np.array(cols).T
    return {fam: pa.depth_slope(mat(fam, A3), mat(fam, A4), partial_margin=0.03) for fam in ("F2", "F1S")}


def test_reproduce_amendment8_p1_p2(a8):
    doc = json.loads((RES / "followup_depth" / "analysis.json").read_text())["primary"]
    for fam in ("F2", "F1S"):
        reg, got = doc["families"][fam], a8[fam]
        assert list(got["layers_used"]) == reg["layers_used"]
        for k, gk in (("gap_slope", "gap_slope"), ("a3_slope", "a_slope"), ("a4_slope", "b_slope")):
            assert _close(got[gk]["mean"], reg[k]["mean"]) and _close(got[gk]["p"], reg[k]["p"])
            assert all(_close(x, y) for x, y in zip(got[gk]["ci"], reg[k]["ci95"]))
        assert _close(got["gap_slope_tost"]["p_tost"], reg["gap_slope_tost"]["p_tost"])
    f2 = a8["F2"]["gap_slope"]
    assert round(f2["mean"], 3) == 0.027 and [round(x, 3) for x in f2["ci"]] == [0.011, 0.044]
    w = pa.welch(a8["F2"]["slopes"], a8["F1S"]["slopes"])
    for k, gk in (("diff", "diff"), ("se", "se"), ("df", "df"), ("p", "p")):
        assert round(w[gk], 9) == round(doc["P2"][k], 9)
    assert all(round(x, 9) == round(y, 9) for x, y in zip(w["ci"], doc["P2"]["ci95"]))
    adj = pa.holm({"P1": f2["p"], "P2": w["p"]})
    assert _close(adj["P1"], doc["P1"]["p_holm"]) and _close(adj["P2"], doc["P2"]["p_holm"])

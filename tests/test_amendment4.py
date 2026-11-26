"""Amendment 4: the pre-seed fallback cap from the config; units run under an earlier, declared
registration; the floor guard and reading of the F3 thesis-rate sensitivity arm."""
import json

import numpy as np
import pytest
import yaml

from dsp import ROOT, arms, report, sensitivity


# ------------------------------------------------------------ pre-seed fallback cap
def test_preseed_cap_is_an_argument_with_the_stage_a_default(monkeypatch):
    def fake_library(g, oracles, queries, n, k, gamma, env):
        return [{"transitions": []}] if n >= 25 else []      # first route only in state 25
    monkeypatch.setattr(arms, "preseed_library", fake_library)
    T = {"pre_seed_n_states": 3, "gamma": 0.95}
    with pytest.raises(RuntimeError, match="20 perturbation states"):
        arms.preseed_routes(None, [], [], T, 3, {})
    lib, n = arms.preseed_routes(None, [], [], T, 3, {}, max_states=200)
    assert lib and n == 25


def test_preseed_cap_from_the_train_block():
    assert arms.preseed_cap({"pre_seed_n_states": 3}) == arms.MAX_PRESEED_STATES == 20
    assert arms.preseed_cap({"pre_seed_n_states": 3, "max_preseed_states": 200}) == 200
    with pytest.raises(ValueError):
        arms.preseed_cap({"pre_seed_n_states": 3, "max_preseed_states": 2})


def test_only_the_sensitivity_arm_raises_the_cap():
    for name in ("stage_a", "stage_b_f2", "stage_b_f3", "stage_b_depth_L4", "stage_b_depth_L8"):
        c = yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml"))
        assert "max_preseed_states" not in c["train"], name
    c = yaml.safe_load(open(ROOT / "configs" / "stage_b_f3_thesis.yaml"))
    assert c["train"]["max_preseed_states"] == 200 == c["eval"]["max_eval_redraws"]


# ------------------------------------------------------------ earlier registrations
CFG = {"seeds": {"indices": [0]}, "diameters": [16], "arms": ["A3_goal_adjacent"], "device": "cpu"}
OLD = {"configs/f3.yaml": "c1", "dsp/arms.py": "a1", "prereg/pilot.md": "p1"}
NEW = {"configs/f3.yaml": "c1", "dsp/arms.py": "a2", "prereg/pilot.md": "p1", "prereg/amendments/4.md": "m4"}


def _write_unit(folder, prereg, cfg_hash="c1"):
    u = {"mode": "experiment", "prereg": prereg, "config_sha256": cfg_hash,
         "stack": {"git_dirty": False, "git_commit": "abc1234"},
         "row": {"arm": "A3_goal_adjacent", "target_diameter": 16, "seed": 0, "device_used": "cpu"},
         "wall_s": 1.0}
    p = report.unit_path(folder, 16, 0, "A3_goal_adjacent")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(u))


def _prior(changed, configs=("configs/f3.yaml",), record=OLD):
    return [{"commit": "abc1234", "configs": list(configs), "record": dict(record), "changed": list(changed)}]


def test_units_under_the_registration_in_force_pass_as_before(tmp_path):
    _write_unit(tmp_path, NEW)
    assert report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml", accepted=[])["n_units"] == 1


def test_a_declared_earlier_registration_is_accepted(tmp_path):
    _write_unit(tmp_path, OLD)
    r = report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml",
                           accepted=_prior(["dsp/arms.py", "prereg/amendments/4.md"]))
    assert r["registrations"] == {"in_force": 0, "earlier:abc1234": 1}


def test_an_undeclared_earlier_registration_is_refused(tmp_path):
    _write_unit(tmp_path, OLD)
    with pytest.raises(SystemExit, match="different registration"):
        report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml", accepted=[])


def test_every_changed_file_must_be_declared(tmp_path):
    _write_unit(tmp_path, OLD)
    with pytest.raises(SystemExit, match="different registration"):
        report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml", accepted=_prior(["dsp/arms.py"]))


def test_the_earlier_registration_must_cover_this_config(tmp_path):
    _write_unit(tmp_path, OLD)
    with pytest.raises(SystemExit, match="different registration"):
        report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml",
                           accepted=_prior(["dsp/arms.py", "prereg/amendments/4.md"], configs=["configs/f2.yaml"]))


def test_the_unit_record_must_equal_the_earlier_registration_exactly(tmp_path):
    _write_unit(tmp_path, {**OLD, "dsp/run.py": "r0"})
    with pytest.raises(SystemExit, match="different registration"):
        report.check_units(tmp_path, CFG, NEW, "configs/f3.yaml",
                           accepted=_prior(["dsp/arms.py", "prereg/amendments/4.md", "dsp/run.py"]))


def test_a_changed_config_is_never_accepted(tmp_path):
    new = {**NEW, "configs/f3.yaml": "c2"}
    _write_unit(tmp_path, OLD)
    with pytest.raises(SystemExit):
        report.check_units(tmp_path, CFG, new, "configs/f3.yaml",
                           accepted=_prior(["dsp/arms.py", "prereg/amendments/4.md", "configs/f3.yaml"]))


def test_accepted_priors_need_a_registered_file():
    assert report.accepted_priors({}) == []


ACCEPTED = ROOT / "prereg" / "accepted_prior.yaml"


@pytest.mark.skipif(not ACCEPTED.exists(), reason="amendment 4 not committed yet")
def test_the_registered_list_matches_git_history():
    from dsp import stack
    reg = {line.split()[1]: line.split()[0] for line in (ROOT / "prereg" / "SHA256SUMS").read_text().splitlines()}
    pri = report.accepted_priors(reg)
    assert [p["commit"] for p in pri] == ["c82d53b"]
    p = pri[0]
    assert set(p["configs"]) == {"configs/stage_b_f2.yaml", "configs/stage_b_f3.yaml"}
    diff = {f for f in set(p["record"]) | set(reg) if p["record"].get(f) != reg.get(f)}
    assert diff == set(p["changed"])
    assert not diff & {"configs/stage_b_f2.yaml", "configs/stage_b_f3.yaml",
                       "results/stage_b_f2/instances.json", "results/stage_b_f3/instances.json"}
    assert stack.sha256_file(ROOT / "prereg" / "SHA256SUMS") != p["sha256sums_sha256"]


# ------------------------------------------------------------ floor guard and reading
def _tables(th_level, hf_level, th_gap=0.0, seeds=range(20)):
    rng = np.random.default_rng(1)
    half = {(D, a): {s: hf_level + rng.normal(0, 0.01) for s in seeds} for D in (16, 48) for a in sensitivity.ARMS}
    thesis = {(D, a): {s: th_level - (th_gap if a == "A4_full_route" else 0.0) + rng.normal(0, 0.01)
                       for s in seeds} for D in (16, 48) for a in sensitivity.ARMS}
    return thesis, half


def test_floor_makes_the_reading_uninformative():
    thesis, half = _tables(0.03, 0.50)
    r = sensitivity.compare(thesis, half, (16, 48), list(range(20)))[48]
    assert r["thesis"]["equivalent_unadjusted"]          # equivalence holds, but only at the floor
    assert r["reading"]["floor"] is True
    assert r["reading"]["halving_supported"] is False
    assert r["reading"]["label"] == "uninformative (both arms below 0.10)"


def test_equivalent_off_the_floor_with_no_change_supports_halving():
    thesis, half = _tables(0.40, 0.50)
    r = sensitivity.compare(thesis, half, (16, 48), list(range(20)))[16]
    assert r["reading"] == {"equivalent": True, "change_ci_includes_0": True, "floor": False,
                            "halving_supported": True, "label": "halving supported"}


def test_a_rate_dependent_gap_is_reported_as_such():
    thesis, half = _tables(0.40, 0.50, th_gap=-0.25)       # A3 - A4 = +0.25 at the thesis rates only
    r = sensitivity.compare(thesis, half, (16, 48), list(range(20)))[48]
    assert r["reading"]["halving_supported"] is False
    assert r["reading"]["label"] == "dependent on the perturbation rate"


def test_floor_threshold_is_the_margin():
    assert sensitivity.FLOOR == sensitivity.MARGIN == 0.10


def test_summary_shows_the_reading_and_the_query_solvability():
    thesis, half = _tables(0.03, 0.50)
    comp = sensitivity.compare(thesis, half, (16, 48), list(range(20)))
    solv = {"16": {"thesis": {"median": 0.34, "min": 0.12, "max": 0.64, "n_below_0.10": 0},
                   "half": {"median": 0.71, "min": 0.34, "max": 0.95, "n_below_0.10": 0}},
            "48": {"thesis": {"median": 0.10, "min": 0.01, "max": 0.64, "n_below_0.10": 10},
                   "half": {"median": 0.53, "min": 0.20, "max": 0.92, "n_below_0.10": 0}}}
    doc = json.loads(json.dumps({"meta": {"analysed_utc": "t", "git_commit": "abc", "n_seeds": 20},
                                 "comparison": comp, "query_solvability": {"n_states": 200, "summary": solv}}))
    md = sensitivity.summary_markdown(doc)
    assert "uninformative (both arms below 0.10)" in md
    assert "| 48 | 0.10 [0.01-0.64], 10 below 0.10 | 0.53 [0.20-0.92], 0 below 0.10 |" in md


def test_solvability_summary_from_per_instance_shares():
    per = [{"seed": s, "D": D, "thesis": {"share": t, "first_state": 1}, "half": {"share": h, "first_state": 1}}
           for s, (t, h) in enumerate([(0.05, 0.5), (0.20, 0.6), (0.30, 0.7)]) for D in (48,)]
    s = sensitivity.solvability_summary(per)
    assert s["48"]["thesis"] == {"median": 0.20, "min": 0.05, "max": 0.30, "n_below_0.10": 1}

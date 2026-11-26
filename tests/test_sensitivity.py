"""Amendment 3: the F3 thesis-rate sensitivity arm (config, seed list, selection, analysis)."""
import json

import numpy as np
import pytest
import yaml

from dsp import ROOT, arms, report, sensitivity
from dsp.run import instances_path, seed_indices


def _cfg(name):
    return yaml.safe_load(open(ROOT / name))


def test_sensitivity_config_differs_from_f3_only_where_declared():
    c, f3, a = _cfg("configs/stage_b_f3_thesis.yaml"), _cfg("configs/stage_b_f3.yaml"), _cfg("configs/stage_a.yaml")
    arms.check_config(c)
    assert c["weights"] == {k: a["grid"][k] for k in c["weights"]}      # the thesis rates
    assert c["arms"] == ["A3_goal_adjacent", "A4_full_route"] and c["diameters"] == [16, 48]
    for k in ("family", "places", "model", "reward", "device", "runtime"):
        assert c[k] == f3[k], k
    # this arm only: a lower feasibility share with a higher redraw cap (amendment 3), and the
    # pre-seed fallback cap raised to the same 200 (amendment 4)
    drop = lambda d, key: {k: v for k, v in d.items() if k != key}  # noqa: E731
    assert drop(c["train"], "max_preseed_states") == f3["train"] and c["train"]["max_preseed_states"] == 200
    assert drop(c["instances"], "eval_min_share") == drop(f3["instances"], "eval_min_share")
    assert c["instances"]["eval_min_share"] == 0.25
    assert drop(c["eval"], "max_eval_redraws") == drop(f3["eval"], "max_eval_redraws")
    assert c["eval"]["max_eval_redraws"] == 200
    assert (1 - c["instances"]["eval_min_share"]) ** (c["eval"]["max_eval_redraws"] + 1) < 1e-20
    assert instances_path(c, ROOT / "results" / "x", None) == ROOT / "results" / "stage_b_f3_thesis" / "instances.json"


def test_explicit_seed_indices_drive_the_units():
    cfg = {"seeds": {"indices": [3, 0, 7]}, "diameters": [16, 48], "arms": ["A3_goal_adjacent", "A4_full_route"]}
    assert seed_indices(cfg, None) == [3, 0, 7]
    assert len(report.expected_units(cfg)) == 2 * 3 * 2
    assert seed_indices({"seeds": {"first": 2, "n": 3}}, None) == [2, 3, 4]


def test_compare_pairs_seeds_across_the_two_rates():
    seeds = list(range(20))
    rng = np.random.default_rng(0)
    half = {(D, a): {s: 0.5 + rng.normal(0, 0.01) for s in seeds} for D in (16, 48) for a in sensitivity.ARMS}
    thesis = {k: {s: v - (0.10 if k[1] == "A4_full_route" else 0.0) for s, v in d.items()} for k, d in half.items()}
    r = sensitivity.compare(thesis, half, (16, 48), seeds)
    assert r[48]["change_in_A3_minus_A4"]["mean"] == pytest.approx(0.10, abs=1e-9)
    assert r[48]["arm_change_thesis_minus_half"]["A4_full_route"]["mean"] == pytest.approx(-0.10, abs=1e-9)
    assert r[16]["thesis"]["A3_minus_A4"]["mean"] == pytest.approx(r[16]["half"]["A3_minus_A4"]["mean"] + 0.10)
    assert r[16]["n"] == 20


SENS = ROOT / "results" / "stage_b_f3_thesis" / "instances.json"


@pytest.mark.skipif(not SENS.exists(), reason="sensitivity instances not built yet")
def test_sensitivity_instances_are_the_main_f3_instances_of_the_selected_seeds():
    c = _cfg("configs/stage_b_f3_thesis.yaml")
    d = json.load(open(SENS))
    main = {(i["seed_index"], i["target_diameter"]): i
            for i in json.load(open(ROOT / "results" / "stage_b_f3" / "instances.json"))["instances"]}
    assert d["selected_seeds"] == c["seeds"]["indices"] and len(d["selected_seeds"]) <= c["selection"]["max_seeds"]
    assert d["git_dirty"] is False
    for i in d["instances"]:
        m = main[(i["seed_index"], i["target_diameter"])]
        assert {k: v for k, v in i.items() if not k.startswith("eval_feasibility")} == \
               {k: v for k, v in m.items() if k != "eval_feasibility"}
        assert i["eval_feasibility_half_rates"] == m["eval_feasibility"] and i["eval_feasibility"]["ok"]
    walked = [e["seed_index"] for e in d["selection_log"]]
    assert walked == list(range(len(walked)))
    assert [e["seed_index"] for e in d["selection_log"] if e["selected"]] == d["selected_seeds"]

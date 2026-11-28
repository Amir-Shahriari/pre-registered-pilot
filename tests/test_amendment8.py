"""Amendment 8: the depth axis retargeted to F2 and F1-S at d = 32."""
import copy
import json
import re

import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT, arms
from dsp import depth_followup as dfu
from dsp.run import seed_indices

SOURCES = {"f2": "configs/stage_b_f2.yaml", "f1s": "configs/followup_f1_sized.yaml"}
SAME = {"f2": ("family", "rgg", "weights", "instances", "train", "reward", "eval", "device", "runtime"),
        "f1s": ("grid", "instances", "train", "reward", "eval", "device", "runtime")}


def _cfg(path):
    return yaml.safe_load(open(ROOT / path))


# ------------------------------------------------------------ configs
@pytest.mark.parametrize("fam", ["f2", "f1s"])
@pytest.mark.parametrize("L", [2, 4, 8])
def test_config_changes_only_depth_seeds_arms_and_folders(fam, L):
    cfg, src = _cfg(f"configs/followup_depth_{fam}_L{L}.yaml"), _cfg(SOURCES[fam])
    for k in SAME[fam]:
        assert cfg.get(k) == src.get(k), k
    assert cfg["model"] == {"n_layers": L}
    assert cfg["diameters"] == [32]
    assert cfg["arms"] == ["A3_goal_adjacent", "A4_full_route"]
    assert cfg["design"] == "depth_followup"
    assert cfg["results_dir"] == f"followup_depth_{fam}_L{L}"
    assert cfg["instances_file"] == f"results/followup_depth_{fam}/instances.json"
    assert seed_indices(cfg, None) == (list(range(60, 120)) if L == 2 else list(range(120)))
    arms.check_config(cfg)
    smoke = cfg["profiles"]["smoke"]
    assert smoke["master_seed"] == 99991126 != cfg["instances"]["master_seed"]


def test_configs_registered_in_the_analysis_match_the_files():
    assert set(dfu.CONFIGS.values()) == {f"configs/followup_depth_{f}_L{L}.yaml" for f in ("f2", "f1s")
                                          for L in (2, 4, 8)}


# ------------------------------------------------------------ L = 2 through the new configs = the reused units' path
def _drop_timing(o):
    if isinstance(o, dict):
        return {k: _drop_timing(v) for k, v in o.items() if not re.search(r"_s$", k)}
    if isinstance(o, list):
        return [_drop_timing(v) for v in o]
    return o


def _tiny(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(n_iterations=2, episodes_per_iteration=4)
    cfg["eval"]["checkpoint_every"] = 1
    return cfg


@pytest.mark.parametrize("fam,dev_instances", [("f2", "results/stage_b_f2_bench/instances.json"),
                                               ("f1s", "results/followup_f1_sized_smoke/instances.json")])
def test_l2_unit_through_new_config_equals_the_original_config(fam, dev_instances):
    """A dev unit (dev master seed, never a test condition) trained through the amendment 8 L = 2
    config and through the config of the reused units gives the same row, timing aside."""
    inst = next(i for i in json.loads((ROOT / dev_instances).read_text())["instances"]
                if i["target_diameter"] == 32 and i["seed_index"] == 0)
    new, old = _tiny(_cfg(f"configs/followup_depth_{fam}_L2.yaml")), _tiny(_cfg(SOURCES[fam]))
    for arm in ("A3_goal_adjacent", "A4_full_route"):
        a = arms.run_arm(arm, inst, new, torch.device("cpu"))
        b = arms.run_arm(arm, inst, old, torch.device("cpu"))
        assert a["n_layers"] == b["n_layers"] == 2
        assert _drop_timing(a) == _drop_timing(b)


# ------------------------------------------------------------ the analysis on synthetic data
def _tab(gap, a3_base=0.3, a3_slope=0.0, a4_slope=None, n=120, noise=0.05, seed=0):
    """F2 cells with A3 = a3_base + a3_slope*log2(L/2) + noise and A4 = A3 + gap(L);
    F1-S cells with no gap."""
    rng = np.random.default_rng(seed)
    tab = {}
    for fam in ("F2", "F1S"):
        for i, L in enumerate((2, 4, 8)):
            a3 = a3_base + a3_slope * i + rng.normal(0, noise, n)
            g = gap[i] if (fam == "F2" and gap is not None) else 0.0
            a4 = a3 + g + rng.normal(0, noise, n) if a4_slope is None else a3_base + a4_slope * i + rng.normal(0, noise, n)
            tab[(fam, L)] = {(32, "A3_goal_adjacent"): {s: {"primary_reach": float(a3[s])} for s in range(n)},
                             (32, "A4_full_route"): {s: {"primary_reach": float(a4[s])} for s in range(n)}}
    return tab


def test_reading_substitution_needs_a3_to_rise():
    p = dfu.primary(_tab([0.13, 0.07, 0.01], a3_slope=0.06))
    assert p["P1"]["reading_key"] == "substitution"
    assert p["P2"]["reading_key"] == "shrinks"


def test_reading_gap_shrinking_because_a4_falls_is_not_substitution():
    p = dfu.primary(_tab(None, a3_base=0.3, a4_slope=-0.06))   # A4 0.30 -> 0.18, A3 flat
    assert p["families"]["F2"]["gap_slope"]["mean"] < 0
    assert p["P1"]["reading_key"] == "shrinks_without_a3"


def test_reading_widens_and_partial():
    assert dfu.primary(_tab([0.13, 0.20, 0.27]))["P1"]["reading_key"] == "widens"
    assert dfu.primary(_tab([0.13, 0.13, 0.13], noise=0.02))["P1"]["reading_key"] == "partial"


def test_reading_inconclusive_when_noisy():
    assert dfu.primary(_tab([0.13, 0.12, 0.11], noise=0.4, seed=3))["P1"]["reading_key"] == "inconclusive"


def test_floor_fallback_and_uninformative():
    assert dfu.layers_used({2: False, 4: False, 8: False}) == (2, 4, 8)
    assert dfu.layers_used({2: False, 4: False, 8: True}) == (2, 4)
    assert dfu.layers_used({2: False, 4: True, 8: False}) is None
    assert dfu.layers_used({2: True, 4: False, 8: False}) is None
    m = np.array([[0.1, 0.3, 0.9]])
    assert dfu.slope(m, (2, 4)).tolist() == pytest.approx([0.2])
    assert dfu.slope(m, (2, 4, 8)).tolist() == pytest.approx([0.4])
    low = _tab([0.01, 0.01, 0.01], a3_base=0.02, noise=0.001)
    p = dfu.primary(low)
    assert p["P1"]["reading_key"] == p["P2"]["reading_key"] == "uninformative"
    assert p["P1"]["p_holm"] is None


def test_holm_over_p1_and_p2():
    p = dfu.primary(_tab([0.13, 0.07, 0.01], a3_slope=0.06))
    raw = sorted([p["families"]["F2"]["gap_slope"]["p"], p["P2"]["p"]])
    assert min(p["P1"]["p_holm"], p["P2"]["p_holm"]) == pytest.approx(min(1.0, 2 * raw[0]))


# ------------------------------------------------------------ data the analysis reads
@pytest.mark.parametrize("fam", ["F2", "F1S"])
def test_reused_l2_units_are_the_registered_d32_a3_a4_units(fam):
    u = dfu.manifest_units(dfu.MANIFESTS[fam])
    assert sorted(u) == sorted((s, a) for s in range(60) for a in dfu.ARMS)
    assert all(v["row"]["target_diameter"] == 32 for v in u.values())


@pytest.mark.parametrize("fam,reg", [("F2", "results/stage_b_f2/instances.json"),
                                     ("F1S", "results/followup_f1_sized/instances.json")])
def test_new_instances_extend_the_registered_ones(fam, reg):
    p = ROOT / dfu.INSTANCES[fam]
    if not p.exists():
        pytest.skip("instances not built yet")
    from scripts.depth_instances import mismatches, registered_d32
    built = json.loads(p.read_text())["instances"]
    assert sorted(i["seed_index"] for i in built) == list(range(120))
    assert {i["target_diameter"] for i in built} == {32}
    assert mismatches(built, registered_d32(reg)) == []

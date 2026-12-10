"""Paper 1, workstream W4: the continued F3 forward walk and the D = 24 instance builder (development only)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import f3_extend_places as X  # noqa: E402
import f3_d24_instances as B  # noqa: E402

DEV_PLACE = "7303640"          # backward-walk (dev) place with a registered network; smallest D = 24 ball


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(ROOT / "configs" / "stage_b_f3.yaml", encoding="utf-8"))


@pytest.fixture(scope="module")
def walk(cfg):
    return X.forward_walk(cfg)


def _gids(path):
    return {i["geonameid"] for i in json.load(open(ROOT / path, encoding="utf-8"))["instances"]}


def test_walk_reproduces_registered_prefix(walk):
    man = json.load(open(ROOT / "data/f3/manifest.json", encoding="utf-8"))["walks"]["forward"]
    assert [e["geonameid"] for e in walk[: len(man)]] == [e["geonameid"] for e in man]
    assert [e["geonameid"] for e in walk if e["status"] == "kept"][:100] == X.registered_built()


def test_walk_is_deterministic(cfg, walk):
    again = X.forward_walk(cfg)
    assert [(e["geonameid"], e["status"]) for e in again] == [(e["geonameid"], e["status"]) for e in walk]


def test_extension_excludes_registered_pilot_and_dev(walk):
    reg = _gids("results/stage_b_f3/instances.json")
    pilot = _gids("results/baselines_pilot_f3/instances.json")
    assert len(reg) == 60 and len(pilot) == 10
    for incl in (False, True):
        cand = {e["geonameid"] for e in X.candidates(walk, incl)}
        assert not cand & reg and not cand & pilot and not cand & set(X.dev_places())
    default = X.candidates(walk)
    tried = set(X.stage_b_tried())
    assert not {e["geonameid"] for e in default} & tried
    assert min(e["pos"] for e in default) > max(e["pos"] for e in walk if e["geonameid"] in tried)


def test_separation_against_every_earlier_kept_place(walk):
    """Every kept place, new or registered, is >= min_separation_km from every earlier kept place."""
    kept = [e["place"] for e in walk if e["status"] == "kept"]
    lat = np.radians([float(p["latitude"]) for p in kept])
    lon = np.radians([float(p["longitude"]) for p in kept])
    for i in range(1, len(kept)):
        h = (np.sin((lat[:i] - lat[i]) / 2) ** 2
             + np.cos(lat[i]) * np.cos(lat[:i]) * np.sin((lon[:i] - lon[i]) / 2) ** 2)
        assert (2 * 6371.0088 * np.arcsin(np.sqrt(h))).min() >= 20.0


def test_acceptance_file_if_present():
    f = X.OUT / "acceptance_d24_32.json"
    if not f.exists():
        pytest.skip("acceptance not run")
    d = json.loads(f.read_text(encoding="utf-8"))
    acc = set(d["accepted_geonameids"])
    assert len(acc) == len(d["accepted_geonameids"])
    assert not acc & _gids("results/stage_b_f3/instances.json")
    assert not acc & _gids("results/baselines_pilot_f3/instances.json")


def test_place_instance_matches_stage_b(cfg):
    """The re-implemented rule equals dsp.instances._f3_place on a registered (dev) place."""
    from dsp.instances import _f3_place
    ref, ref_log = _f3_place({**cfg, "diameters": [24]}, DEV_PLACE)
    inst, log = X.place_instance(cfg, DEV_PLACE, 24)
    assert ref is not None and inst == ref[24] and log == ref_log[24]
    again, _ = X.place_instance(cfg, DEV_PLACE, 24)
    assert again == inst


def test_d24_ball_exact_diameter(cfg):
    from dsp.families import adjacency, hop_diameter_csr
    from dsp.instances import build_instance_graph
    inst, _ = X.place_instance(cfg, DEV_PLACE, 24)
    g = inst["graph"]
    assert hop_diameter_csr(adjacency(len(g["coords"]), g["edges"])) == 24
    assert inst["diameter"] == 24 and inst["query_hops"] == 24
    place = X.load_place_any(DEV_PLACE)
    hop = __import__("dsp.families", fromlist=["hops_from"]).hops_from(
        adjacency(len(place["xy"]), place["edges"]), inst["centre"])
    assert sorted(inst["base_node_index"]) == [int(i) for i in np.flatnonzero(hop <= inst["R"])]
    assert build_instance_graph(cfg, inst).num_nodes == len(g["coords"])


def test_instance_and_seed_index_separation(cfg):
    idx = B.assign_indices(["a", "b", "c"], 2, first_train_seed=10)
    assert [i["instance_index"] for i in idx] == [0, 0, 1, 1, 2, 2]
    assert [i["train_seed_index"] for i in idx] == [10, 11, 12, 13, 14, 15]
    assert [i["geonameid"] for i in idx] == ["a", "a", "b", "b", "c", "c"]
    with pytest.raises(ValueError):
        B.assign_indices(["a"], 0)
    res = B.build(cfg, [DEV_PLACE], 1, [24], 24, 2, 0, calibrate_reward=False)
    a, b = res["instances"]
    assert a["instance_index"] == b["instance_index"] == 0
    assert (a["train_seed_index"], b["train_seed_index"]) == (0, 1)
    assert a["seed_index"] == a["train_seed_index"] and b["seed_index"] == b["train_seed_index"]
    strip = lambda d: {k: v for k, v in d.items() if k not in ("train_seed_index", "seed_index")}
    assert strip(a) == strip(b)                   # same place, ball, weights and query

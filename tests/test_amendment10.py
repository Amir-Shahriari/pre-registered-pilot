"""Amendment 10: final weights saved per unit, and embedding measures."""
import copy
import json
import re

import networkx as nx
import numpy as np
import pytest
import torch
import yaml

from dsp import ROOT, arms
from dsp import embed as em
from dsp import embed_analysis as ea
from dsp.run import seed_indices

DEV = {"f2": "results/stage_b_f2_bench/instances.json", "f1s": "results/followup_f1_sized_smoke/instances.json"}


def _cfg(path):
    return yaml.safe_load(open(ROOT / path))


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


def _dev_inst(fam):
    return next(i for i in json.loads((ROOT / DEV[fam]).read_text())["instances"]
                if i["target_diameter"] == 32 and i["seed_index"] == 0)


# ------------------------------------------------------------ configs
@pytest.mark.parametrize("fam", ["f2", "f1s"])
@pytest.mark.parametrize("L", [2, 4, 8])
def test_config_differs_from_amendment8_only_where_registered(fam, L):
    new, old = _cfg(f"configs/followup_embed_{fam}_L{L}.yaml"), _cfg(f"configs/followup_depth_{fam}_L{L}.yaml")
    differ = {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
    assert differ == {"name", "design", "results_dir", "instances_file", "seeds", "save"}
    assert new["save"] == {"final_weights": True}
    assert seed_indices(new, None) == list(range(120, 150))
    assert new["design"] == "embed_followup" and new["model"]["n_layers"] == L
    arms.check_config(new)


def test_analysis_configs_match_files():
    assert set(ea.CONFIGS.values()) == {f"configs/followup_embed_{f}_L{L}.yaml" for f in ("f2", "f1s") for L in (2, 4, 8)}


# ------------------------------------------------------------ saving weights changes nothing else
@pytest.mark.parametrize("fam,L", [("f2", 2), ("f1s", 4)])
def test_saving_weights_leaves_the_row_unchanged_and_reproduces_embeddings(fam, L):
    inst = _dev_inst(fam)
    on = _tiny(_cfg(f"configs/followup_embed_{fam}_L{L}.yaml"))
    off = copy.deepcopy(on)
    off["save"] = {"final_weights": False}
    for arm in ("A3_goal_adjacent", "A4_full_route"):
        a = arms.run_arm(arm, inst, on, torch.device("cpu"))
        b = arms.run_arm(arm, inst, off, torch.device("cpu"))
        w = a.pop("_weights")
        assert "_weights" not in b
        assert _drop_timing(a) == _drop_timing(b)
        assert w["n_layers"] == L and w["eval_state_digest"] == a["eval_state_digest"]
        assert w["goal"] == inst["goal"] and w["heldout_starts"] == [r["start"] for r in a["heldout"]]
        # round trip through bytes, as the driver writes it
        import io
        buf = io.BytesIO()
        torch.save(w, buf)
        w2 = torch.load(io.BytesIO(buf.getvalue()), weights_only=True)
        H = em.embeddings(w2)
        assert H.shape == (len(w["eval_state"]["node_ids"]), w["hidden_dim"])
        assert np.isfinite(H).all()
        H_again = em.embeddings(w2)
        assert np.array_equal(H, H_again)            # eval mode: deterministic


def test_driver_writes_weights_next_to_the_unit(tmp_path):
    from dsp import run as driver
    inst = _dev_inst("f2")
    cfg = _tiny(_cfg("configs/followup_embed_f2_L2.yaml"))
    driver._WORKER.update({"threads": __import__("dsp").stack.thread_record(), "device": torch.device("cpu")})
    out = tmp_path / "units" / "d32" / "s0_A3_goal_adjacent.json"
    driver._work((cfg, {}, "x", inst, "A3_goal_adjacent", str(out), "smoke", None))
    u = json.loads(out.read_text())
    wp = out.with_suffix(".pt")
    assert u["weights_file"] == wp.name and wp.exists()
    assert "_weights" not in u["row"]
    w = em.load_weights(wp, u["weights_sha256"])
    assert w["eval_state_digest"] == u["row"]["eval_state_digest"]
    with pytest.raises(SystemExit):
        em.load_weights(wp, "0" * 64)


# ------------------------------------------------------------ measures, known values
def test_linear_cka_invariances():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 8))
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    assert em.linear_cka(X, X) == pytest.approx(1.0)
    assert em.linear_cka(X, 3.0 * X @ Q + 2.0) == pytest.approx(1.0)
    assert em.linear_cka(X, rng.standard_normal((50, 8))) < 0.5


def test_kappa_and_sigma_on_hand_built_embeddings():
    H = np.array([[3.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    nodes = [0, 1, 2, 3, 4]
    mu = H.mean(axis=0)
    expect = np.linalg.norm(H[0] - mu) / np.linalg.norm(H - mu, axis=1).mean()
    assert em.kappa(H, nodes, 0) == pytest.approx(expect)
    dist = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2}
    assert em.sigma(H, dist) == pytest.approx(1.0)          # identical vectors within each shell
    H2 = H.copy()
    H2[2] = [-1.0, 0.0]                                       # shell 1 now opposite: cos -1
    assert em.sigma(H2, dist) == pytest.approx(0.0)           # mean of (-1, +1)
    assert np.isnan(em.sigma(H, {0: 0, 1: 1, 3: 2}))          # no shell with >= 2 nodes


def test_goal_component_ignores_other_components():
    ei = np.array([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]])
    assert em.goal_component(ei, 5, 0) == {0: 0, 1: 1, 2: 2}


# ------------------------------------------------------------ statistics and readings
def _m(sig_gap=0.3, cka_gap=0.2, kappa_slope=-0.1, n=30, seed=0):
    rng = np.random.default_rng(seed)
    m = {}
    for fam in ("F2", "F1S"):
        for i, L in enumerate((2, 4, 8)):
            hi = fam == "F1S"
            m[(fam, L)] = {"sigma": 0.5 + (sig_gap if hi else 0) + rng.normal(0, 0.05, n),
                           "cka": 0.5 + (cka_gap if hi else 0) + rng.normal(0, 0.05, n),
                           "kappa": 2.0 + kappa_slope * i + rng.normal(0, 0.05, n)}
    return m


def test_readings_confirmed_mixed_not_confirmed():
    r = ea.readings(ea.tests(_m()))
    assert r == {"P1": "confirmed", "P2": "confirmed", "P3": "confirmed"}
    r = ea.readings(ea.tests(_m(sig_gap=0.0, cka_gap=-0.3, kappa_slope=0.1)))
    assert r == {"P1": "not confirmed", "P2": "not confirmed", "P3": "not confirmed"}
    m = _m()
    m[("F1S", 8)]["sigma"] = m[("F2", 8)]["sigma"].copy()     # one of three P1 tests fails
    assert ea.readings(ea.tests(m))["P1"] == "mixed"


def test_holm_over_eight_tests():
    t = ea.tests(_m())
    assert len(t) == 8 and all(v["p_holm"] >= v["p"] for v in t.values())


def test_hedges_g_sign():
    assert ea.hedges_g([1.0, 1.2, 1.1], [0.0, 0.1, 0.2]) > 0


def test_rebuilt_encoder_equals_the_trained_one(monkeypatch):
    """Embeddings from the saved weights equal the live trained encoder's on the evaluation state."""
    live = {}
    orig = arms.final_weights

    def spy(agent, g, src, dst, ev):
        w = orig(agent, g, src, dst, ev)
        enc = agent._encoder_raw
        was = enc.training
        enc.eval()
        with torch.no_grad():
            live["H"] = enc(w["eval_state"]["x"], w["eval_state"]["edge_index"]).numpy().astype(np.float64)
        enc.train(was)
        return w

    monkeypatch.setattr(arms, "final_weights", spy)
    for fam, L in (("f2", 2), ("f1s", 8)):
        row = arms.run_arm("A4_full_route", _dev_inst(fam), _tiny(_cfg(f"configs/followup_embed_{fam}_L{L}.yaml")),
                           torch.device("cpu"))
        assert np.allclose(em.embeddings(row["_weights"]), live["H"], atol=1e-6)

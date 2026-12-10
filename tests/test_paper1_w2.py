"""Paper 1, W2: alternative encoders (dsp/encoders.py) behind FastGNNDQN(encoder=...), off by default."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import dsp  # noqa: F401
from dsp.encoders import (ENCODERS, GINEncoder, SharedSAGEEncoder, agent_param_count,
                          narrow_width, param_counts, width_table)
from dsp.fastdqn import DeepSAGEEncoder, FastGNNDQN
from qwarm.agents.gnn_dqn import GraphSAGEEncoder

from test_fastdqn import _setup, _transitions


def _graph(n=30, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d, generator=g)
    src = torch.randint(0, n, (120,), generator=g)
    dst = torch.randint(0, n, (120,), generator=g)
    return x, torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])


def _agent(L, seed=3, in_dim=4, **kw):
    return FastGNNDQN(node_in_dim=in_dim, hidden_dim=64, gamma=0.99, seed=seed, device="cpu",
                      target_update_interval=5, n_layers=L, **kw)


def _same_state(a, b):
    for m1, m2 in ((a._encoder_raw, b._encoder_raw), (a._q_head_raw, b._q_head_raw),
                   (a.target_encoder, b.target_encoder), (a.target_q_head, b.target_q_head)):
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert list(s1) == list(s2)
        assert all(torch.equal(s1[k], s2[k]) for k in s1)


def _q(agent, x, ei):
    agent._encoder_raw.eval()
    with torch.no_grad():
        emb = agent._encoder_raw(x, ei)
        return agent._q_head_raw(emb[0], emb[1:8], emb[9])


# ---------------------------------------------------------------- defaults unchanged
@pytest.mark.parametrize("L,kind", [(2, "sage"), (4, "sage"), (8, "sage"), (2, "sage_narrow")])
def test_default_and_explicit_sage_match_the_current_agent(L, kind):
    """encoder="sage" (and "sage_narrow" at L = 2) builds the same agent as no kwarg."""
    ref = _agent(L)
    rng_ref = torch.get_rng_state()
    new = _agent(L, encoder=kind)
    assert torch.equal(rng_ref, torch.get_rng_state())   # same RNG consumption at construction
    assert new.encoder_kind == kind and new.hidden_dim == ref.hidden_dim == 64
    assert type(new._encoder_raw) is type(ref._encoder_raw)
    assert type(ref._encoder_raw) is (GraphSAGEEncoder if L == 2 else DeepSAGEEncoder)
    _same_state(ref, new)
    x, ei = _graph()
    assert torch.equal(_q(ref, x, ei), _q(new, x, ei))


def test_default_agent_does_not_record_alt_encoder_fields():
    a = _agent(2)
    assert a.encoder_kind == "sage" and a.base_hidden_dim == a.hidden_dim == 64


def test_unknown_encoder_rejected():
    with pytest.raises(ValueError):
        _agent(2, encoder="gat")


# ---------------------------------------------------------------- narrow width rule
@pytest.mark.parametrize("in_dim", [4, 5])
def test_narrow_width_rule_and_counts(in_dim):
    assert narrow_width(in_dim, 64, 2) == 64
    assert narrow_width(in_dim, 64, 4) == 48
    assert narrow_width(in_dim, 64, 8) == 35
    target = agent_param_count("sage", in_dim, 64, 2)["total"]
    for L in (1, 3, 4, 6, 8):
        w = narrow_width(in_dim, 64, L)
        gap = abs(agent_param_count("sage", in_dim, w, L)["total"] - target)
        for v in (w - 1, w + 1):     # count is increasing in w: neighbours bracket the optimum
            assert abs(agent_param_count("sage", in_dim, v, L)["total"] - target) >= gap
    if in_dim == 4:
        assert target == 21505
        assert agent_param_count("sage", 4, 48, 4)["total"] == 21793
        assert agent_param_count("sage", 4, 35, 8)["total"] == 22016


@pytest.mark.parametrize("L", [2, 4, 8])
@pytest.mark.parametrize("kind", ENCODERS)
def test_closed_form_counts_match_built_agents(kind, L):
    a = _agent(L, encoder=kind)
    pc = param_counts(a)
    from dsp.encoders import matched_width
    w = narrow_width(4, 64, L) if kind == "sage_narrow" else matched_width("gin", 4, 64, L) if kind == "gin_matched" else 64
    assert a.hidden_dim == w
    assert pc == agent_param_count(kind, 4, w, L)
    row = next(r for r in width_table() if r["kind"] == kind and r["n_layers"] == L)
    assert row["total"] == pc["total"] and row["width"] == w
    # optimiser holds exactly the online networks; targets are frozen copies
    enc_ids = {id(p) for p in a._encoder_raw.parameters()} | {id(p) for p in a._q_head_raw.parameters()}
    opt_ids = {id(p) for grp in a.optimizer.param_groups for p in grp["params"]}
    assert enc_ids == opt_ids
    assert not any(p.requires_grad for p in a.target_encoder.parameters())


def test_narrow_agent_is_deep_encoder_at_narrow_width():
    a = _agent(4, encoder="sage_narrow")
    assert type(a._encoder_raw) is DeepSAGEEncoder and a.base_hidden_dim == 64 and a.hidden_dim == 48
    assert a._q_head_raw.fc1.in_features == 3 * 48
    # same networks as the default path at hidden_dim = 48
    ref = FastGNNDQN(node_in_dim=4, hidden_dim=48, gamma=0.99, seed=3, device="cpu",
                     target_update_interval=5, n_layers=4)
    _same_state(ref, a)


# ---------------------------------------------------------------- shared and GIN
@pytest.mark.parametrize("L", [1, 2, 4])
def test_shared_encoder_shares_parameters(L):
    a = _agent(L, encoder="sage_shared")
    enc = a._encoder_raw
    assert type(enc) is SharedSAGEEncoder and enc.n_layers == L
    assert len(list(enc.parameters())) == 2 + 3 + 2   # proj (w, b), conv (lin_l w, b, lin_r w), norm
    assert param_counts(a)["encoder"] == 4 * 64 + 64 + 2 * 64 * 64 + 64 + 2 * 64
    x, ei = _graph()
    enc.eval()
    out = enc(x, ei)
    assert out.shape == (30, 64)
    # the forward equals applying the one layer L times by hand
    h = enc.proj(x)
    for _ in range(L):
        h = enc.norm(torch.relu(enc.conv(h, ei)))
    assert torch.equal(out, h)
    # one gradient through the shared conv accumulates contributions from every application
    enc.train()
    enc.zero_grad()
    enc(x, ei).sum().backward()
    assert enc.conv.lin_l.weight.grad is not None


@pytest.mark.parametrize("L", [1, 2, 4])
def test_gin_forward(L):
    a = _agent(L, encoder="gin")
    assert type(a._encoder_raw) is GINEncoder and len(a._encoder_raw.convs) == L
    x, ei = _graph()
    q = _q(a, x, ei)
    assert q.shape == (7,) and torch.isfinite(q).all()


def test_gin_with_goal_marker_input():
    a = _agent(4, in_dim=5, encoder="gin", goal_marker="zero", marker_goal="Node_0")
    x, ei = _graph(d=5)
    assert _q(a, x, ei).shape == (7,)


def test_alt_encoder_construction_is_seeded():
    for kind in ("sage_narrow", "sage_shared", "gin"):
        _same_state(_agent(4, seed=11, encoder=kind), _agent(4, seed=11, encoder=kind))
        a, b = _agent(4, seed=11, encoder=kind), _agent(4, seed=12, encoder=kind)
        assert not torch.equal(next(a._encoder_raw.parameters()), next(b._encoder_raw.parameters()))


# ---------------------------------------------------------------- one update step
@pytest.mark.parametrize("kind", ENCODERS)
@pytest.mark.parametrize("L", [2, 4])
def test_learn_from_batch_runs(kind, L):
    g, data = _setup("cpu")
    goal = "Node_625" if g.nodes["Node_625"]["active"] else "Node_600"
    rng = np.random.default_rng(0)
    pool = _transitions(g, rng, goal)
    a = _agent(L, encoder=kind)
    a.encode(data)
    before = [p.detach().clone() for p in a._encoder_raw.parameters()]
    idx = rng.choice(len(pool), size=64, replace=len(pool) < 64)
    loss = a.learn_from_batch([pool[i] for i in idx], data)
    assert np.isfinite(loss) and loss > 0 and a._step_count == 1
    after = list(a._encoder_raw.parameters())
    assert any(not torch.equal(b, p) for b, p in zip(before, after))
    assert a._cached_embeddings.shape == (data.x.shape[0], a.hidden_dim)
    acts = [n for n in list(data.node_id_to_idx)[:4]]
    assert a.q_values(acts[0], acts[1:], goal, data).shape == (3,)


# ---------------------------------------------------------------- arms.py wiring (coordinator)
def test_encoder_config_is_gated_to_paper1():
    import copy, yaml
    from dsp import arms
    base = yaml.safe_load(open("configs/stage_b_f2.yaml"))
    cfg = copy.deepcopy(base)
    cfg.setdefault("model", {})["encoder"] = "sage_narrow"
    with pytest.raises(ValueError):
        arms.check_config(cfg)
    cfg["model"]["encoder"] = "nonsense"
    with pytest.raises(ValueError):
        arms.check_config(cfg)
    cfg["model"]["encoder"] = "sage"
    arms.check_config(cfg)

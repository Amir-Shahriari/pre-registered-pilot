"""Depth axis (amendment 2): the L-layer encoder equals the thesis encoder at L = 2."""
import copy

import pytest
import torch

from dsp.fastdqn import DeepSAGEEncoder, FastGNNDQN
from qwarm.agents.gnn_dqn import GraphSAGEEncoder
from qwarm.utils.seeding import set_global_seed


def _graph(n=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 4, generator=g)
    src = torch.randint(0, n, (120,), generator=g)
    dst = torch.randint(0, n, (120,), generator=g)
    return x, torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])


def test_two_layer_deep_encoder_equals_the_thesis_encoder():
    set_global_seed(3)
    thesis = GraphSAGEEncoder(4, 64)
    set_global_seed(3)
    deep = DeepSAGEEncoder(4, 64, n_layers=2)
    pt, pd = list(thesis.parameters()), list(deep.parameters())
    assert [p.shape for p in pt] == [p.shape for p in pd]
    assert all(torch.equal(a, b) for a, b in zip(pt, pd))
    x, ei = _graph()
    thesis.eval(), deep.eval()
    assert torch.equal(thesis(x, ei), deep(x, ei))
    torch.manual_seed(5)
    thesis.train()
    ht = thesis(x, ei)
    torch.manual_seed(5)
    deep.train()
    assert torch.equal(ht, deep(x, ei))              # same dropout draw


@pytest.mark.parametrize("L", [1, 4, 8])
def test_deep_encoder_has_L_convolutions_and_hidden_output(L):
    enc = DeepSAGEEncoder(4, 16, n_layers=L)
    assert len(enc.convs) == L and len(enc.norms) == L
    x, ei = _graph()
    assert enc(x, ei).shape == (30, 16)


def test_agent_keeps_the_thesis_encoder_at_two_layers_and_rebuilds_otherwise():
    a2 = FastGNNDQN(node_in_dim=4, hidden_dim=16, seed=1, device="cpu")
    assert type(a2._encoder_raw) is GraphSAGEEncoder and a2.n_layers == 2
    a4 = FastGNNDQN(node_in_dim=4, hidden_dim=16, seed=1, device="cpu", n_layers=4)
    assert type(a4._encoder_raw) is DeepSAGEEncoder and len(a4._encoder_raw.convs) == 4
    enc_ids = {id(p) for p in a4._encoder_raw.parameters()} | {id(p) for p in a4._q_head_raw.parameters()}
    opt_ids = {id(p) for grp in a4.optimizer.param_groups for p in grp["params"]}
    assert enc_ids == opt_ids                          # the optimiser holds the new networks
    assert all(torch.equal(a, b) for a, b in zip(a4._encoder_raw.parameters(),
                                                  a4.target_encoder.parameters()))
    assert not any(p.requires_grad for p in a4.target_encoder.parameters())


def test_rebuilt_agent_at_two_layers_would_match_the_thesis_agent():
    """The rebuild path, forced at L = 2, gives the thesis agent's parameters exactly."""
    a = FastGNNDQN(node_in_dim=4, hidden_dim=16, seed=7, device="cpu")
    b = FastGNNDQN(node_in_dim=4, hidden_dim=16, seed=7, device="cpu")
    b.n_layers = 2
    b._rebuild_networks(4, 1e-4, 7)
    for m_a, m_b in ((a._encoder_raw, b._encoder_raw), (a._q_head_raw, b._q_head_raw)):
        assert all(torch.equal(p, q) for p, q in zip(m_a.parameters(), m_b.parameters()))
    assert copy.deepcopy(b) is not None

"""Alternative encoders for the depth axis (paper 1, exploratory; off by default).

FastGNNDQN(encoder=...) selects one of:

- "sage" (default): the thesis GraphSAGEEncoder at n_layers = 2, DeepSAGEEncoder otherwise.
  Every earlier unit; untouched.
- "sage_narrow": DeepSAGEEncoder of n_layers layers at the width `narrow_width` picks, so the
  agent's trainable parameter count (encoder + Q head, as built) matches the n_layers = 2
  agent at the configured hidden_dim. At n_layers = 2 the width is hidden_dim itself and the
  agent is the default agent (no rebuild).
- "sage_shared": SharedSAGEEncoder, one SAGEConv + LayerNorm applied n_layers times.
- "gin": GINEncoder, GINConv layers in the SAGE encoder's LayerNorm/ReLU/dropout pattern.
- "gin_matched" (amendment 14): GINEncoder at the width `matched_width("gin", ...)` picks, so the
  agent's parameter count is closest to the default 2-layer SAGE agent's at hidden_dim (the same
  rule as "sage_narrow").

Width rule for "sage_narrow": over integer widths w >= 1, the w minimising
|count(w, L) - count(hidden_dim, 2)|, ties to the smaller w (count is strictly increasing in w,
so the minimiser is unique up to such a tie). Counts come from `agent_param_count`, a closed
form checked against the built modules in tests/test_paper1_w2.py. At node_in_dim = 4,
hidden_dim = 64, goal_relative = False the target is 21,505 parameters:

    L   width   encoder   head    total   gap to 21,505
    2     64     9,088   12,417  21,505        0   (the default agent)
    4     48    14,784    7,009  21,793     +288   (w = 47: 20,916, -589)
    8     35    18,270    3,746  22,016     +511   (w = 34: 20,809, -696)

(`python -c "import dsp; from dsp.encoders import width_table; print(width_table())"`).
At node_in_dim = 5 (goal marker) the widths are the same (48 and 35).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODERS = ("sage", "sage_narrow", "sage_shared", "gin", "gin_matched")


# ---------------------------------------------------------------- parameter counts (closed form)
def _sage_conv(i: int, o: int) -> int:
    """PyG SAGEConv(i, o): lin_l (weight + bias) and lin_r (weight, no bias)."""
    return 2 * i * o + o


def _head(w: int, goal_relative: bool) -> int:
    n_blocks = 5 if goal_relative else 3
    return (n_blocks * w * w + w) + (w + 1)


def encoder_param_count(kind: str, node_in_dim: int, w: int, n_layers: int) -> int:
    L = n_layers
    if kind in ("sage", "sage_narrow"):
        return _sage_conv(node_in_dim, w) + (L - 1) * _sage_conv(w, w) + L * 2 * w
    if kind == "sage_shared":
        return (node_in_dim * w + w) + _sage_conv(w, w) + 2 * w
    if kind in ("gin", "gin_matched"):     # MLP Linear(i, w) -> ReLU -> Linear(w, w), plus LayerNorm, per layer
        return ((node_in_dim * w + w) + (w * w + w) + 2 * w) + (L - 1) * ((w * w + w) + (w * w + w) + 2 * w)
    raise ValueError(kind)


def agent_param_count(kind: str, node_in_dim: int, w: int, n_layers: int,
                      goal_relative: bool = False) -> dict:
    enc = encoder_param_count(kind, node_in_dim, w, n_layers)
    head = _head(w, goal_relative)
    return {"encoder": enc, "head": head, "total": enc + head}


def narrow_width(node_in_dim: int, hidden_dim: int, n_layers: int, goal_relative: bool = False) -> int:
    """The width at which the n_layers-layer SAGE agent's parameter count is closest to the
    2-layer agent's at hidden_dim (ties to the smaller width). Equals hidden_dim at n_layers = 2."""
    target = agent_param_count("sage", node_in_dim, hidden_dim, 2, goal_relative)["total"]
    best, best_gap = 1, None
    for w in range(1, 4 * max(hidden_dim, 1) + 9):
        gap = abs(agent_param_count("sage", node_in_dim, w, n_layers, goal_relative)["total"] - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = w, gap
    return best


def matched_width(kind: str, node_in_dim: int, hidden_dim: int, n_layers: int,
                  goal_relative: bool = False) -> int:
    """The width at which a `kind` agent of n_layers layers is closest in parameter count to the
    default 2-layer SAGE agent at hidden_dim (ties to the smaller width)."""
    target = agent_param_count("sage", node_in_dim, hidden_dim, 2, goal_relative)["total"]
    best, best_gap = 1, None
    for w in range(1, 4 * max(hidden_dim, 1) + 9):
        gap = abs(agent_param_count(kind, node_in_dim, w, n_layers, goal_relative)["total"] - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = w, gap
    return best


def width_table(node_in_dim: int = 4, hidden_dim: int = 64, layers=(2, 4, 8),
                goal_relative: bool = False) -> list[dict]:
    """Width and parameter counts per encoder kind and depth (closed form, no modules built)."""
    rows = []
    for L in layers:
        for kind in ENCODERS:
            w = (narrow_width(node_in_dim, hidden_dim, L, goal_relative) if kind == "sage_narrow" else
                 matched_width("gin", node_in_dim, hidden_dim, L, goal_relative) if kind == "gin_matched" else hidden_dim)
            rows.append({"kind": kind, "n_layers": L, "width": w,
                         **agent_param_count(kind, node_in_dim, w, L, goal_relative)})
    return rows


def param_counts(agent) -> dict:
    """Trainable parameters of the agent's online networks as built (shared tensors counted once)."""
    enc = sum(p.numel() for p in agent._encoder_raw.parameters() if p.requires_grad)
    head = sum(p.numel() for p in agent._q_head_raw.parameters() if p.requires_grad)
    return {"encoder": int(enc), "head": int(head), "total": int(enc + head)}


# ---------------------------------------------------------------- encoders
class SharedSAGEEncoder(nn.Module):
    """One SAGEConv(w, w) + LayerNorm(w) applied n_layers times.

    The input (node_in_dim columns) is first mapped to width w by a linear projection (with
    bias, no nonlinearity), so the one shared layer sees the same input width at every
    application. Then, as in DeepSAGEEncoder: h = LayerNorm(ReLU(SAGEConv(h))) per application,
    the thesis dropout between consecutive applications. Construction order: projection, conv,
    norm.
    """

    def __init__(self, node_in_dim: int = 4, hidden_dim: int = 64, n_layers: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        from torch_geometric.nn import SAGEConv
        if n_layers < 1:
            raise ValueError("n_layers >= 1")
        self.n_layers = int(n_layers)
        self.proj = nn.Linear(node_in_dim, hidden_dim)
        self.conv = SAGEConv(hidden_dim, hidden_dim, aggr="sum")
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        for l in range(self.n_layers):
            if l > 0:
                h = self.dropout(h)
            h = self.norm(F.relu(self.conv(h, edge_index)))
        return h


class GINEncoder(nn.Module):
    """n_layers GINConv layers (sum aggregation, eps = 0 fixed), each with the MLP
    Linear(in, w) -> ReLU -> Linear(w, w); layer l: h = LayerNorm_l(ReLU(GINConv_l(h))), the
    thesis dropout between consecutive layers. Convolutions built first, then norms (the
    DeepSAGEEncoder order)."""

    def __init__(self, node_in_dim: int = 4, hidden_dim: int = 64, n_layers: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        from torch_geometric.nn import GINConv
        if n_layers < 1:
            raise ValueError("n_layers >= 1")
        self.convs = nn.ModuleList([
            GINConv(nn.Sequential(nn.Linear(node_in_dim if l == 0 else hidden_dim, hidden_dim),
                                  nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)), aggr="add")
            for l in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for l, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if l > 0:
                h = self.dropout(h)
            h = norm(F.relu(conv(h, edge_index)))
        return h

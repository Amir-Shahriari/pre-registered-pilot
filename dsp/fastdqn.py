"""Batched GNN-DQN update and action selection, numerically equivalent to the thesis agent.

`qwarm.agents.gnn_dqn.GNNDQN.learn_from_batch` loops over the transitions of a batch in
Python and syncs with the device twice per transition (`.item()`); `q_values` stacks one
embedding row per candidate action. FastGNNDQN computes the same quantities with one
forward pass per term:

- the online encoder runs once in train mode (same dropout draw as the thesis code), the
  target encoder once in eval mode;
- Q(s, a, g) for the whole batch in one head pass;
- the bootstrap max over each transition's recorded valid next actions as one padded,
  masked head pass on the target networks;
- the DQfD margin term over every expert transition's active neighbours (taken from
  edge_index, as in the thesis code) as one padded, masked head pass.

The skip rules, the target rule (`done or no valid next actions` -> reward only), the
margin rule (needs >= 2 neighbours and the expert action among them), the loss weighting,
gradient clipping, target-network schedule and the post-update re-encode are the thesis
rules. tests/test_fastdqn.py checks loss, gradients and parameters against the thesis
implementation. With a trace file open it falls back to the thesis method, which writes
the trace.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import dsp  # noqa: F401  (sys.path set-up)
from qwarm.agents.gnn_dqn import GNNDQN, QHead
from dsp.encoders import ENCODERS, GINEncoder, SharedSAGEEncoder, narrow_width
from qwarm.utils.device import assert_on


def _head(head: QHead, h_cur: torch.Tensor, h_act: torch.Tensor, h_goal: torch.Tensor) -> torch.Tensor:
    """QHead on already-broadcast inputs of shape [..., D]; returns [...]."""
    x = QHead.build_features(h_cur, h_act, h_goal, head.goal_relative)
    return head.fc2(F.relu(head.fc1(x))).squeeze(-1)


def _padded(rows: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    k = max(len(r) for r in rows)
    idx = torch.zeros((len(rows), k), dtype=torch.long)
    mask = torch.zeros((len(rows), k), dtype=torch.bool)
    for i, r in enumerate(rows):
        if r:
            idx[i, :len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, :len(r)] = True
    return idx.to(device), mask.to(device)


class DeepSAGEEncoder(nn.Module):
    """The thesis GraphSAGEEncoder with n_layers message-passing layers (amendment 2, depth axis).

    Layer l: h = LayerNorm_l(ReLU(SAGEConv_l(h))), sum aggregation, with the thesis dropout
    between consecutive layers. The convolutions are built first, in order, then the norms:
    the thesis construction order. So at n_layers = 2 the parameters, their order and the
    forward pass equal GraphSAGEEncoder's for the same seed (tests/test_depth.py).
    """

    def __init__(self, node_in_dim: int = 4, hidden_dim: int = 128, n_layers: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        from torch_geometric.nn import SAGEConv
        if n_layers < 1:
            raise ValueError("n_layers >= 1")
        self.convs = nn.ModuleList([SAGEConv(node_in_dim if l == 0 else hidden_dim, hidden_dim,
                                             aggr="sum") for l in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for l, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if l > 0:
                h = self.dropout(h)
            h = norm(F.relu(conv(h, edge_index)))
        return h


GOAL_MARKERS = (None, "on", "zero")


class FastGNNDQN(GNNDQN):
    def __init__(self, *args, n_layers: int = 2, goal_marker: str | None = None,
                 marker_goal: str | None = None, encoder: str = "sage", **kwargs) -> None:
        # Amendment 11: an optional fifth node-feature column. "on": 1 at marker_goal, 0 elsewhere;
        # "zero": 0 everywhere (the control, same input shape, so the same initial weights for a
        # seed). None (every earlier design): the 4 thesis features, unchanged.
        if goal_marker not in GOAL_MARKERS:
            raise ValueError(f"goal_marker {goal_marker!r}: one of {GOAL_MARKERS}")
        in_dim = kwargs.get("node_in_dim", args[0] if args else 4)
        if goal_marker is not None and (in_dim != 5 or marker_goal is None):
            raise ValueError("goal_marker needs node_in_dim = 5 and marker_goal")
        if goal_marker is None and marker_goal is not None:
            raise ValueError("marker_goal without goal_marker")
        # Paper 1 (dsp/encoders.py): encoder kind. "sage" (default) is every earlier unit's path.
        if encoder not in ENCODERS:
            raise ValueError(f"encoder {encoder!r}: one of {ENCODERS}")
        self.encoder_kind = encoder
        self.goal_marker, self.marker_goal = goal_marker, marker_goal
        super().__init__(*args, **kwargs)
        # Keyed on the Data object itself (a held reference), not id(): ids are reused after GC.
        self._nbr_cache_data = None
        self._nbr_lists: list[list[int]] | None = None
        self.n_layers = int(n_layers)
        self.base_hidden_dim = self.hidden_dim
        if self.encoder_kind == "sage":
            if self.n_layers != 2:          # the thesis encoder (2 layers) is kept untouched
                self._rebuild_networks(kwargs.get("node_in_dim", args[0] if args else 4),
                                       kwargs.get("lr", 1e-4), kwargs.get("seed", 0))
        else:
            self._build_alt_encoder(kwargs.get("node_in_dim", args[0] if args else 4),
                                    kwargs.get("lr", 1e-4), kwargs.get("seed", 0))

    def _build_alt_encoder(self, node_in_dim: int, lr: float, seed: int) -> None:
        """A non-default encoder kind (dsp/encoders.py). "sage_narrow" sets the width and goes
        through _rebuild_networks (at n_layers = 2 the width is hidden_dim and nothing is
        rebuilt: the default agent); "sage_shared" and "gin" rebuild at hidden_dim."""
        kind = self.encoder_kind
        if kind == "sage_narrow":
            self.hidden_dim = narrow_width(node_in_dim, self.base_hidden_dim, self.n_layers,
                                           self.goal_relative)
            if self.n_layers != 2 or self.hidden_dim != self.base_hidden_dim:
                self._rebuild_networks(node_in_dim, lr, seed)
            return
        if kind == "gin_matched":       # amendment 14: GIN at the parameter-matched width
            from dsp.encoders import matched_width
            self.hidden_dim = matched_width("gin", node_in_dim, self.base_hidden_dim, self.n_layers,
                                            self.goal_relative)
        cls = {"sage_shared": SharedSAGEEncoder, "gin": GINEncoder, "gin_matched": GINEncoder}[kind]
        self._rebuild_networks(node_in_dim, lr, seed,
                               make_encoder=lambda: cls(node_in_dim, self.hidden_dim, self.n_layers))

    def _rebuild_networks(self, node_in_dim: int, lr: float, seed: int, make_encoder=None) -> None:
        """Networks, optimiser and targets as GNNDQN.__init__ builds them, re-seeded the same
        way, with a DeepSAGEEncoder of self.n_layers layers in place of the thesis encoder
        (or make_encoder(), built at the same point, for a non-default encoder kind)."""
        import copy
        from qwarm.utils.compile import maybe_compile
        from qwarm.utils.seeding import set_global_seed
        set_global_seed(seed)
        if make_encoder is None:
            self._encoder_raw = DeepSAGEEncoder(node_in_dim, self.hidden_dim, self.n_layers).to(self.device)
        else:
            self._encoder_raw = make_encoder().to(self.device)
        self._q_head_raw = QHead(self.hidden_dim, goal_relative=self.goal_relative).to(self.device)
        self.optimizer = torch.optim.AdamW(
            list(self._encoder_raw.parameters()) + list(self._q_head_raw.parameters()),
            lr=lr, weight_decay=1e-5)
        self.target_encoder = copy.deepcopy(self._encoder_raw).to(self.device)
        self.target_q_head = copy.deepcopy(self._q_head_raw).to(self.device)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        for p in self.target_q_head.parameters():
            p.requires_grad_(False)
        self.encoder = maybe_compile(self._encoder_raw)
        self.q_head = maybe_compile(self._q_head_raw)
        self._cached_embeddings = None
        self._cached_data_id = None

    # ------------------------------------------------------------------ node features
    def node_features(self, data) -> torch.Tensor:
        """The encoder's input: data.x itself without a marker; with one, data.x plus the marker
        column (amendment 11)."""
        if self.goal_marker is None:
            return data.x
        col = torch.zeros((data.x.shape[0], 1), dtype=data.x.dtype, device=data.x.device)
        if self.goal_marker == "on":
            col[data.node_id_to_idx[self.marker_goal], 0] = 1.0
        return torch.cat([data.x, col], dim=1)

    def encode(self, data):
        if self.goal_marker is None:
            return super().encode(data)
        self.encoder.eval()                 # the thesis encode, on the marked input
        with torch.no_grad():
            emb = self.encoder(self.node_features(data).to(self.device), data.edge_index.to(self.device))
        self._cached_embeddings = emb
        self._cached_data_id = id(data)
        return emb

    # ------------------------------------------------------------------ action selection
    def q_values(self, state, valid_actions, goal, data):
        emb = self._get_emb(data)
        m = data.node_id_to_idx
        idx = torch.tensor([m[a] for a in valid_actions], dtype=torch.long, device=emb.device)
        self.q_head.eval()
        with torch.no_grad():
            return self.q_head(emb[m[state]], emb[idx], emb[m[goal]])

    # ------------------------------------------------------------------ update
    def _neighbours(self, data) -> list[list[int]]:
        """Active out-neighbours of every node, from edge_index (the thesis margin's candidate set)."""
        if self._nbr_cache_data is not data or self._nbr_lists is None:
            src, dst = data.edge_index.detach().cpu().tolist()
            lists: list[list[int]] = [[] for _ in range(data.x.shape[0])]
            for s, d in zip(src, dst):
                lists[s].append(d)
            self._nbr_lists, self._nbr_cache_data = lists, data
        return self._nbr_lists

    def learn_from_batch(self, batch, data, gamma=None, goal_node=None, trace_iteration=-1,
                         trace_expert_buf_size=-1, trace_online_buf_size=-1) -> float:
        if self._trace_writer is not None:
            if self.goal_marker is not None:
                raise RuntimeError("the thesis trace path has no goal marker")
            return super().learn_from_batch(batch, data, gamma, goal_node, trace_iteration,
                                            trace_expert_buf_size, trace_online_buf_size)
        if not batch:
            return 0.0
        if gamma is None:
            gamma = self.gamma
        m = data.node_id_to_idx

        # Same skip rules as the thesis loop, applied before any tensor work.
        rows = []
        for t in batch:
            if t.state_node not in m or t.action_node not in m:
                continue
            goal = goal_node
            if goal is None and hasattr(t, "goal_node"):
                goal = t.goal_node
            if goal is None or goal not in m:
                continue
            rows.append((t, m[t.state_node], m[t.action_node], m[goal]))
        if not rows:
            return 0.0   # thesis: no forward pass, no step, no counter change

        self._encoder_raw.train()
        self._q_head_raw.train()
        x = self.node_features(data).to(self.device)
        ei = data.edge_index.to(self.device)
        emb = self._encoder_raw(x, ei)
        with torch.no_grad():
            self.target_encoder.eval()
            t_emb = self.target_encoder(x, ei)
        if os.environ.get("QWARM_DEBUG") == "1":
            assert_on(self.device, self._encoder_raw, self._q_head_raw)

        dev = self.device
        s_idx = torch.tensor([r[1] for r in rows], dtype=torch.long, device=dev)
        a_idx = torch.tensor([r[2] for r in rows], dtype=torch.long, device=dev)
        g_idx = torch.tensor([r[3] for r in rows], dtype=torch.long, device=dev)
        q_pred = _head(self._q_head_raw, emb[s_idx], emb[a_idx], emb[g_idx])            # [B]

        reward = torch.tensor([float(r[0].reward) for r in rows], dtype=torch.float, device=dev)
        target = reward.clone()
        boot_rows, boot_next, boot_acts = [], [], []
        for i, (t, _s, _a, _g) in enumerate(rows):
            if t.done or not t.valid_next_actions:
                continue
            valid_next = [m[a] for a in t.valid_next_actions if a in m]
            if not valid_next or t.next_state_node not in m:
                continue
            boot_rows.append(i)
            boot_next.append(m[t.next_state_node])
            boot_acts.append(valid_next)
        if boot_rows:
            with torch.no_grad():
                bi = torch.tensor(boot_rows, dtype=torch.long, device=dev)
                acts, amask = _padded(boot_acts, dev)                                   # [Bb, K]
                k = acts.shape[1]
                h_ns = t_emb[torch.tensor(boot_next, dtype=torch.long, device=dev)]
                h_g = t_emb[g_idx[bi]]
                q_next = _head(self.target_q_head, h_ns.unsqueeze(1).expand(-1, k, -1),
                               t_emb[acts], h_g.unsqueeze(1).expand(-1, k, -1))
                q_next = q_next.masked_fill(~amask, float("-inf")).max(dim=1).values
                target[bi] = reward[bi] + gamma * q_next
        td_loss = F.mse_loss(q_pred, target.detach())

        imitation = None
        if self.imitation_lambda > 0.0:
            nbrs = self._neighbours(data)
            ex_rows, ex_nbrs, ex_pos = [], [], []
            for i, (t, s, a, _g) in enumerate(rows):
                if not t.is_expert:
                    continue
                cand = nbrs[s]
                if len(cand) > 1 and a in cand:
                    ex_rows.append(i)
                    ex_nbrs.append(cand)
                    ex_pos.append(cand.index(a))
            if ex_rows:
                ri = torch.tensor(ex_rows, dtype=torch.long, device=dev)
                cand_idx, cmask = _padded(ex_nbrs, dev)                                 # [E, K]
                k = cand_idx.shape[1]
                q_all = _head(self._q_head_raw, emb[s_idx[ri]].unsqueeze(1).expand(-1, k, -1),
                              emb[cand_idx], emb[g_idx[ri]].unsqueeze(1).expand(-1, k, -1))
                pos = torch.tensor(ex_pos, dtype=torch.long, device=dev)
                q_exp = q_all.gather(1, pos.unsqueeze(1)).squeeze(1)
                other = cmask.clone()
                other[torch.arange(len(ex_rows), device=dev), pos] = False
                q_oth = q_all.masked_fill(~other, float("-inf")).max(dim=1).values
                imitation = torch.relu(q_oth + self.imitation_margin - q_exp).mean()

        loss = td_loss + self.imitation_lambda * imitation if imitation is not None else td_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self._encoder_raw.parameters()) + list(self._q_head_raw.parameters()),
            self.grad_clip_norm)
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_update_interval == 0:
            self.update_target()
        self.encode(data)
        return float(loss.item())

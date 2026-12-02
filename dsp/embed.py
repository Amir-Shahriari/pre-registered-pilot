"""Amendment 10: embedding measures from a unit's saved final weights (dsp.arms.final_weights).

Embeddings: the trained encoder's final-layer node embeddings h_v on the unit's evaluation state
(the state its held-out queries were evaluated on), in eval mode (dropout off). The goal is not a
node feature, so h does not depend on the query; held-out queries enter only through that state.

Node set V: the active nodes in the goal's connected component of the evaluation state (edges as
in edge_index, taken undirected). Distances are hops to the goal within that component.

  sigma   mean, over distance-to-goal shells k >= 1 with at least 2 nodes, of the mean pairwise
          cosine similarity of the shell's embeddings (unweighted mean over shells)
  kappa   ||h_g - mean_V h|| / mean_{v in V} ||h_v - mean_V h||
  cka     linear CKA between two units' embeddings on the nodes common to both node sets
          (aligned by node id): ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F), columns centred
"""
from __future__ import annotations

import hashlib
import pathlib
from collections import deque

import numpy as np
import torch

import dsp  # noqa: F401  (sys.path set-up)


def load_weights(path: pathlib.Path, sha256: str | None = None) -> dict:
    b = pathlib.Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(b).hexdigest() != sha256:
        raise SystemExit(f"{path}: weights hash differs from the unit's record")
    import io
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


def encoder_from(w: dict):
    """Rebuild the unit's encoder exactly as FastGNNDQN builds it, then load the saved weights."""
    from dsp.fastdqn import FastGNNDQN
    agent = FastGNNDQN(node_in_dim=4, hidden_dim=w["hidden_dim"], lr=1e-4, gamma=0.99,
                       target_update_interval=100, seed=0, device=torch.device("cpu"),
                       n_layers=w["n_layers"])
    enc = agent._encoder_raw
    enc.load_state_dict(w["encoder"])
    enc.eval()
    return enc


def embeddings(w: dict) -> np.ndarray:
    enc = encoder_from(w)
    with torch.no_grad():
        h = enc(w["eval_state"]["x"].float(), w["eval_state"]["edge_index"].long())
    return h.numpy().astype(np.float64)


def goal_component(edge_index: np.ndarray, n: int, goal: int) -> dict[int, int]:
    """Hop distance to the goal for every node of its component (edges undirected)."""
    nbr: list[set[int]] = [set() for _ in range(n)]
    for a, b in np.asarray(edge_index).T:
        nbr[int(a)].add(int(b))
        nbr[int(b)].add(int(a))
    dist, q = {goal: 0}, deque([goal])
    while q:
        u = q.popleft()
        for v in nbr[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def sigma(H: np.ndarray, dist: dict[int, int]) -> float:
    shells: dict[int, list[int]] = {}
    for v, k in dist.items():
        if k >= 1:
            shells.setdefault(k, []).append(v)
    vals = []
    for k in sorted(shells):
        idx = shells[k]
        if len(idx) < 2:
            continue
        X = H[idx]
        nrm = np.linalg.norm(X, axis=1)
        X = X / np.where(nrm > 0, nrm, 1.0)[:, None]
        S = X @ X.T
        m = len(idx)
        vals.append(float((S.sum() - np.trace(S)) / (m * (m - 1))))
    return float(np.mean(vals)) if vals else float("nan")


def kappa(H: np.ndarray, nodes: list[int], goal: int) -> float:
    X = H[nodes]
    mu = X.mean(axis=0)
    den = float(np.linalg.norm(X - mu, axis=1).mean())
    return float(np.linalg.norm(H[goal] - mu) / den) if den > 0 else float("nan")


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    num = np.linalg.norm(Y.T @ X) ** 2
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(num / den) if den > 0 else float("nan")


def unit_view(w: dict) -> dict:
    """Embeddings and the goal component of one unit's evaluation state."""
    ids = w["eval_state"]["node_ids"]
    H = embeddings(w)
    g = ids.index(w["goal"])
    dist = goal_component(w["eval_state"]["edge_index"].numpy(), len(ids), g)
    return {"ids": ids, "H": H, "goal": g, "dist": dist, "nodes": sorted(dist)}


def unit_measures(view: dict) -> dict:
    return {"sigma": sigma(view["H"], view["dist"]), "kappa": kappa(view["H"], view["nodes"], view["goal"]),
            "n_component": len(view["nodes"])}


def pair_cka(a: dict, b: dict) -> dict:
    ia = {a["ids"][v]: v for v in a["nodes"]}
    ib = {b["ids"][v]: v for v in b["nodes"]}
    common = sorted(set(ia) & set(ib))
    return {"cka": linear_cka(a["H"][[ia[c] for c in common]], b["H"][[ib[c] for c in common]]),
            "n_common": len(common)}

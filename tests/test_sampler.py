"""Expert sampling: thesis sampler by default; expert_fill keeps the target expert share."""
from __future__ import annotations

import numpy as np

import dsp  # noqa: F401
from dsp.demos import DemoBuffer
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer, Transition


def _t(i: int, expert: bool) -> Transition:
    return Transition(f"S{i}", f"A{i}", 0.0, f"A{i}", True, [], expert, 0, "G")


def _fill(buf, n_exp: int, n_on: int) -> None:
    buf.expert_pool.extend(_t(i, True) for i in range(n_exp))
    buf.online_pool.extend(_t(1000 + i, False) for i in range(n_on))


def _pair(fill: bool, n_exp: int, n_on: int):
    a = ExpertReplayBuffer(expert_ratio=0.3, rng=np.random.default_rng(4))
    b = DemoBuffer("goal_entering", select_seed=0, expert_fill=fill, expert_ratio=0.3,
                   rng=np.random.default_rng(4))
    _fill(a, n_exp, n_on)
    _fill(b, n_exp, n_on)
    return a, b


def test_default_is_the_thesis_sampler():
    for n_exp, n_on in ((5, 300), (50, 300), (5, 10), (0, 300)):
        a, b = _pair(False, n_exp, n_on)
        for _ in range(20):
            assert a.sample(64) == b.sample(64)


def test_thesis_sampler_caps_a_small_pool():
    _, b = _pair(False, 5, 300)
    assert all(sum(t.is_expert for t in b.sample(64)) == 5 for _ in range(20))


def test_fill_keeps_the_target_share_with_a_small_pool():
    _, b = _pair(True, 5, 300)
    for _ in range(20):
        batch = b.sample(64)
        assert len(batch) == 64 and sum(t.is_expert for t in batch) == 19
    assert b.counts["expert_sampled"] == 20 * 19


def test_fill_backfills_a_short_online_pool_like_the_thesis():
    _, b = _pair(True, 5, 10)
    batch = b.sample(64)
    assert len(batch) == 64 and sum(t.is_expert for t in batch) == 54


def test_fill_leaves_large_pools_to_the_thesis_sampler():
    a, b = _pair(True, 50, 300)
    for _ in range(20):
        assert a.sample(64) == b.sample(64)

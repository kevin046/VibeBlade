"""Tests for the persistent prefix KV cache (vibeblade.prefix_cache)."""

import numpy as np
import pytest

import vibeblade
from vibeblade import PrefixCache
from vibeblade.prefix_cache import (
    capture_prefill_kv_state,
    restore_prefill_kv_state,
)

TOKENS = list(range(1000, 1040))          # 40 tokens


def make_state(n_tokens=40, layers=2, heads=4, head_dim=8, seed=0):
    rng = np.random.default_rng(seed)
    k = [rng.standard_normal((heads, n_tokens, head_dim)).astype(np.float32) for _ in range(layers)]
    v = [rng.standard_normal((heads, n_tokens, head_dim)).astype(np.float32) for _ in range(layers)]
    return capture_prefill_kv_state(k, v, n_tokens)


def test_exports():
    assert vibeblade.PrefixCache is PrefixCache
    assert "PrefixCache" in vibeblade.__all__


def test_miss_then_hit():
    cache = PrefixCache()
    state = make_state()
    assert cache.get(TOKENS) is None
    assert cache.put(TOKENS, state) is True
    assert cache.get(TOKENS) is state
    stats = cache.stats()
    assert (stats["hits"], stats["misses"], stats["entries"]) == (1, 1, 1)
    assert stats["hit_rate"] == pytest.approx(0.5)
    assert state.hit_count == 1


def test_short_prefixes_are_not_cached():
    cache = PrefixCache(min_tokens=32)
    assert cache.put(list(range(10)), make_state(10)) is False
    assert cache.get(list(range(10))) is None
    assert cache.stats()["entries"] == 0


def test_list_and_numpy_tokens_share_a_key():
    cache = PrefixCache()
    cache.put(TOKENS, make_state())
    assert cache.get(np.array(TOKENS, dtype=np.int64)) is not None
    assert cache.get(TOKENS[:-1] + [9999]) is None     # exact match only


def test_lru_eviction_respects_recency():
    cache = PrefixCache(max_entries=2)
    a, b, c = TOKENS, TOKENS[:-1] + [7], TOKENS[:-1] + [8]
    cache.put(a, make_state()); cache.put(b, make_state(seed=1))
    cache.get(a)                                   # refresh a
    cache.put(c, make_state(seed=2))               # evicts b (least recently used)
    assert cache.get(a) is not None
    assert cache.get(b) is None
    assert cache.get(c) is not None
    assert cache.stats()["entries"] == 2


def test_memory_budget_evicts_oldest():
    state = make_state()
    entry_bytes = 2 * 2 * 40 * 4 * 8 * 4           # k+v, 2 layers, (4, 40, 8) float32
    cache = PrefixCache(max_entries=16, max_memory_bytes=int(entry_bytes * 2.5))
    cache.put(TOKENS, make_state()); cache.put(TOKENS[:-1] + [1], make_state(seed=1))
    cache.put(TOKENS[:-1] + [2], make_state(seed=2))
    assert cache.stats()["entries"] == 2
    assert cache.stats()["memory_bytes"] == 2 * entry_bytes
    assert cache.get(TOKENS) is None               # oldest went first


def test_entry_larger_than_budget_is_rejected():
    entry_bytes = 2 * 2 * 40 * 4 * 8 * 4           # one make_state() entry
    cache = PrefixCache(max_memory_bytes=entry_bytes * 2)
    cache.put(TOKENS, make_state())
    before = cache.stats()["memory_bytes"]
    assert before == entry_bytes
    assert cache.put(TOKENS[:-1] + [5], make_state(n_tokens=400)) is False
    assert cache.stats()["memory_bytes"] == before
    assert cache.get(TOKENS) is not None           # existing entries untouched


def test_zero_capacity_stores_nothing():
    cache = PrefixCache(max_entries=0)
    assert cache.put(TOKENS, make_state()) is False
    assert cache.stats()["entries"] == 0


def test_ttl_expiry(monkeypatch):
    import vibeblade.prefix_cache as pc

    now = [1_000_000.0]
    monkeypatch.setattr(pc.time, "time", lambda: now[0])
    cache = PrefixCache(ttl_seconds=60.0)
    cache.put(TOKENS, make_state())
    now[0] += 30
    assert cache.get(TOKENS) is not None
    now[0] += 61
    assert cache.get(TOKENS) is None               # expired and dropped
    assert cache.stats()["entries"] == 0


def test_invalidate_and_clear():
    cache = PrefixCache()
    other = TOKENS[:-1] + [3]
    cache.put(TOKENS, make_state()); cache.put(other, make_state(seed=1))
    assert cache.invalidate(TOKENS) is True
    assert cache.invalidate(TOKENS) is False
    assert cache.stats()["entries"] == 1
    cache.clear()
    assert cache.stats()["entries"] == 0
    assert cache.stats()["memory_bytes"] == 0


def test_stats_track_accesses():
    cache = PrefixCache()
    cache.put(TOKENS, make_state())
    cache.get(TOKENS); cache.get(TOKENS)
    stats = cache.stats()
    assert stats["total_accesses"] == 2
    assert stats["max_entries"] == cache.max_entries
    assert stats["max_memory_bytes"] == cache.max_memory_bytes


def test_putting_same_prefix_again_does_not_duplicate():
    cache = PrefixCache()
    cache.put(TOKENS, make_state())
    cache.put(TOKENS, make_state(seed=9))
    assert cache.stats()["entries"] == 1


def test_captured_state_is_independent_of_source_arrays():
    rng = np.random.default_rng(0)
    k = [rng.standard_normal((4, 40, 8)).astype(np.float32)]
    v = [rng.standard_normal((4, 40, 8)).astype(np.float32)]
    state = capture_prefill_kv_state(k, v, 40)
    snapshot = state.k_tensors[0].copy()
    k[0][:] = 0.0
    assert state.seq_len == 40
    assert np.array_equal(state.k_tensors[0], snapshot)


def test_restore_copies_into_live_cache():
    state = make_state()
    live_k = [np.zeros((4, 64, 8), dtype=np.float32) for _ in range(2)]
    live_v = [np.zeros((4, 64, 8), dtype=np.float32) for _ in range(2)]
    assert restore_prefill_kv_state(state, live_k, live_v) is True
    for layer in range(2):
        np.testing.assert_array_equal(live_k[layer][:, :40], state.k_tensors[layer])
        np.testing.assert_array_equal(live_v[layer][:, :40], state.v_tensors[layer])
        assert not live_k[layer][:, 40:].any()


def test_restore_rejects_mismatched_shapes():
    state = make_state()
    one_layer = [np.zeros((4, 64, 8), dtype=np.float32)]
    assert restore_prefill_kv_state(state, one_layer, one_layer) is False
    short = [np.zeros((4, 16, 8), dtype=np.float32) for _ in range(2)]
    assert restore_prefill_kv_state(state, short, short) is False

"""VibeBlade Persistent Prefix KV Cache — Multi-turn conversation optimization.

Based on: vLLM prefix caching + FlashAttention prefix sharing insights.

When the same system prompt or user prefix appears across multiple requests,
VibeBlade currently re-computes the full prefill from scratch. Persistent
prefix caching avoids this by:

1. Hashing the token prefix (system prompt, long user instructions)
2. Storing the resulting KV cache state keyed by that hash
3. On subsequent requests with the same prefix, restoring KV cache state
   instead of re-running prefill — often 10-100× faster for long prompts.

This is especially impactful for:
- Chatbots with long system prompts (500-2000 tokens)
- RAG systems where retrieved context is repeated across queries
- Multi-turn conversations where the conversation history prefix repeats

The KV state is stored AFTER prefill completes, so subsequent requests
can skip the prefill phase entirely and start decoding immediately.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class PrefixKVState:
    """Frozen KV cache state from a completed prefill.

    Stores per-layer K and V tensors at the final prefill position.
    """
    # List of (num_heads, seq_len, head_dim) K tensors, one per layer
    k_tensors: list[np.ndarray] = field(default_factory=list)
    # List of (num_heads, seq_len, head_dim) V tensors, one per layer
    v_tensors: list[np.ndarray] = field(default_factory=list)
    # Number of tokens in the prefix
    seq_len: int = 0
    # When this entry was created
    created_at: float = field(default_factory=time.time)
    # Number of times this prefix was reused
    hit_count: int = 0


@dataclass
class CacheEntry:
    """A cached prefix KV state with LRU metadata."""
    key_hash: bytes          # SHA256 prefix hash
    token_count: int         # Number of tokens in the prefix
    kv_state: PrefixKVState  # The cached KV tensors
    last_access: float       # Unix timestamp of last access
    access_count: int        # Number of times this prefix was reused


class PrefixCache:
    """Persistent LRU prefix KV cache for multi-turn conversations.

    Uses SHA256 of token IDs as the cache key. Supports exact-match only
    (no fuzzy prefix matching — the full token sequence must match).

    Memory budget is controlled by max_entries and max_memory_bytes.
    When both limits are exceeded, LRU entries are evicted.

    Parameters
    ----------
    max_entries : int
        Maximum number of cached prefix KV states (default 256).
        A typical system prompt is ~1MB of KV state, so 256 entries ≈ 256MB.
    max_memory_bytes : int
        Maximum total memory for cached KV states (default ~1GB).
        Set to 0 to disable memory-based eviction.
    ttl_seconds : float
        Entries older than this are not served (but are kept until LRU
        eviction is needed). Default 3600 (1 hour).
    min_tokens : int
        Minimum prefix length to cache (default 32). Short prefixes
        are not worth caching due to overhead.
    """

    def __init__(
        self,
        max_entries: int = 256,
        max_memory_bytes: int = 1 << 30,  # 1 GB
        ttl_seconds: float = 3600.0,
        min_tokens: int = 32,
    ):
        self.max_entries = max_entries
        self.max_memory_bytes = max_memory_bytes
        self.ttl_seconds = ttl_seconds
        self.min_tokens = min_tokens

        self._cache: OrderedDict[bytes, CacheEntry] = OrderedDict()
        self._current_memory = 0

        # Stats
        self._hits = 0
        self._misses = 0

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    def get(self, token_ids: list[int] | np.ndarray) -> Optional[PrefixKVState]:
        """Look up prefix KV state by token sequence.

        Returns the cached KV state if found and not expired, else None.

        This also moves the entry to the end of the LRU order (most recently used).
        """
        h = self._hash_tokens(token_ids)

        if h not in self._cache:
            self._misses += 1
            return None

        entry = self._cache[h]

        # Check TTL
        if time.time() - entry.last_access > self.ttl_seconds:
            self._evict(h)
            self._misses += 1
            return None

        # Move to end (most recently used)
        self._cache.move_to_end(h)
        entry.last_access = time.time()
        entry.access_count += 1
        entry.kv_state.hit_count += 1
        self._hits += 1

        return entry.kv_state

    def put(self, token_ids: list[int] | np.ndarray, kv_state: PrefixKVState) -> bool:
        """Cache the KV state for a token prefix.

        Returns True if the entry was added, False if skipped (too short, etc.).

        If at capacity, evicts the least-recently-used entry first.
        """
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()

        if len(token_ids) < self.min_tokens:
            return False

        h = self._hash_tokens(token_ids)

        # If already cached, update hit metadata and LRU order
        if h in self._cache:
            self._cache.move_to_end(h)
            entry = self._cache[h]
            entry.last_access = time.time()
            entry.kv_state.hit_count += 1
            return True

        # Estimate memory cost of this entry
        mem_cost = self._estimate_memory(kv_state)

        # An entry larger than the whole budget can never fit — do not store it
        if self.max_entries <= 0:
            return False
        if self.max_memory_bytes > 0 and mem_cost > self.max_memory_bytes:
            return False

        # Evict until we have room
        while (
            len(self._cache) >= self.max_entries
            or (self.max_memory_bytes > 0 and self._current_memory + mem_cost > self.max_memory_bytes)
        ):
            if not self._cache:
                break
            self._evict_oldest()

        # Add new entry
        entry = CacheEntry(
            key_hash=h,
            token_count=len(token_ids),
            kv_state=kv_state,
            last_access=time.time(),
            access_count=0,
        )
        self._cache[h] = entry
        self._current_memory += mem_cost

        return True

    def invalidate(self, token_ids: list[int] | np.ndarray) -> bool:
        """Remove a specific prefix from the cache.

        Returns True if the entry was found and removed.
        """
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()

        h = self._hash_tokens(token_ids)
        if h in self._cache:
            self._evict(h)
            return True
        return False

    def clear(self) -> None:
        """Evict all cached prefix KV states."""
        self._cache.clear()
        self._current_memory = 0

    def stats(self) -> dict:
        """Return cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        total_accesses = sum(e.access_count for e in self._cache.values())

        return {
            "entries": len(self._cache),
            "max_entries": self.max_entries,
            "memory_bytes": self._current_memory,
            "max_memory_bytes": self.max_memory_bytes,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "total_accesses": total_accesses,
        }

    # ─────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _hash_tokens(token_ids: list[int]) -> bytes:
        """SHA256 hash of token sequence (stable across processes)."""
        data = ",".join(str(t) for t in token_ids).encode("utf-8")
        return hashlib.sha256(data).digest()

    def _estimate_memory(self, kv_state: PrefixKVState) -> int:
        """Estimate bytes used by a PrefixKVState."""
        total = 0
        for k, v in zip(kv_state.k_tensors, kv_state.v_tensors):
            total += k.nbytes + v.nbytes
        return total

    def _evict(self, h: bytes) -> None:
        """Evict a specific entry."""
        if h in self._cache:
            entry = self._cache[h]
            self._current_memory -= self._estimate_memory(entry.kv_state)
            del self._cache[h]

    def _evict_oldest(self) -> None:
        """Evict the least-recently-used entry (first in OrderedDict)."""
        if self._cache:
            h, entry = self._cache.popitem(last=False)
            self._current_memory -= self._estimate_memory(entry.kv_state)


# ─────────────────────────────────────────────────────────────────
# Integration helper — store/restore KV state for llama_backend
# ─────────────────────────────────────────────────────────────────

def capture_prefill_kv_state(
    kv_caches_k: list[np.ndarray],
    kv_caches_v: list[np.ndarray],
    seq_len: int,
) -> PrefixKVState:
    """Capture KV tensors from the end of a prefill as a PrefixKVState.

    This is called immediately after a forward_prefill() completes.
    The captured K and V tensors at the full prefill sequence length
    represent the complete prefix KV state — subsequent decode steps
    append to these tensors.

    Args:
        kv_caches_k: List of K tensors from forward_prefill, shape (num_heads, seq_len, head_dim)
        kv_caches_v: List of V tensors from forward_prefill, shape (num_heads, seq_len, head_dim)
        seq_len: Number of prefix tokens (prefill length)

    Returns:
        PrefixKVState ready for storage in PrefixCache
    """
    # Deep-copy so the cache entry is independent of the live KV cache
    k_snapshot = [k.copy() for k in kv_caches_k]
    v_snapshot = [v.copy() for v in kv_caches_v]

    return PrefixKVState(
        k_tensors=k_snapshot,
        v_tensors=v_snapshot,
        seq_len=seq_len,
        created_at=time.time(),
        hit_count=0,
    )


def restore_prefill_kv_state(
    kv_state: PrefixKVState,
    kv_caches_k: list[np.ndarray],
    kv_caches_v: list[np.ndarray],
) -> bool:
    """Restore cached KV tensors into the live KV cache for decode.

    This copies the cached prefix K/V tensors into the live KV cache
    arrays, restoring the position to seq_len so decode can proceed
    from the correct position.

    Args:
        kv_state: Cached prefix KV state from PrefixCache
        kv_caches_k: Live K cache arrays (will be modified in-place)
        kv_caches_v: Live V cache arrays (will be modified in-place)

    Returns:
        True if restore succeeded, False if dimensions mismatch
    """
    if len(kv_state.k_tensors) != len(kv_caches_k):
        return False

    try:
        for i, (cached_k, cached_v, live_k, live_v) in enumerate(
            zip(kv_state.k_tensors, kv_state.v_tensors, kv_caches_k, kv_caches_v)
        ):
            # Ensure live cache has room at position seq_len
            if live_k.shape[1] < kv_state.seq_len or live_v.shape[1] < kv_state.seq_len:
                return False
            # Copy cached K/V into the live cache at position 0..seq_len-1
            live_k[:, :kv_state.seq_len, :] = cached_k[:, :kv_state.seq_len, :]
            live_v[:, :kv_state.seq_len, :] = cached_v[:, :kv_state.seq_len, :]
        return True
    except Exception:
        return False

"""VibeBlade KV Cache — Memory-efficient key-value cache for transformer inference.

Supports four storage modes:
  - float16 (default): fast, 2 bytes per value
  - float32: full precision, 4 bytes per value
  - int8: per-block INT8 quantization (1.25 bytes per value, ~1.6x smaller)
  - Q4_0 quantized: ~0.56 bytes per value (3.5x smaller), slight quality loss
"""

from __future__ import annotations

import numpy as np

from .kv_int8 import (
    quantize_int8_block,
    dequantize_int8_block,
    int8_block_bytes,
)


def _quant_q4_0(arr: np.ndarray) -> np.ndarray:
    """Quantize float32/f16 array to Q4_0 packed format.

    For every block of 32 values:
      - 2 bytes: f16 scale (= max_abs / 7)
      - 16 bytes: packed 4-bit values (nibble = round(x / scale + 8), clamped [0, 15])

    Output shape: (*batch_dims, ceil(kv_dim / 32) * 18)
    """
    block_size = 32
    orig_shape = arr.shape
    kv_dim = arr.shape[-1]
    n_blocks = (kv_dim + block_size - 1) // block_size
    pad = n_blocks * block_size - kv_dim

    if pad > 0:
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)])

    # Reshape last dim into (n_blocks, block_size)
    blocks = arr.reshape(*orig_shape[:-1], n_blocks, block_size)

    # Scale per block
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = np.where(amax > 1e-7, amax / 7.0, 1.0).astype(np.float16)

    # Quantize
    qi = np.clip(
        np.round(blocks / scale.astype(np.float32) + 8.0), 0, 15
    ).astype(np.uint8)

    # Pack nibbles: even index → low nibble, odd index → high nibble
    packed = qi[..., 0::2] | (qi[..., 1::2] << 4)

    # Output: per block, 2 bytes f16 scale + 16 bytes packed nibbles
    out = np.empty(orig_shape[:-1] + (n_blocks * 18,), dtype=np.uint8)
    out_blocks = out.reshape(*orig_shape[:-1], n_blocks, 18)
    scale_bytes = np.ascontiguousarray(scale).view(np.uint8)  # (..., n_blocks, 2)
    out_blocks[..., :2] = scale_bytes
    out_blocks[..., 2:] = packed  # (..., n_blocks, 16)
    return out


def _dequant_q4_0(packed: np.ndarray, kv_dim: int) -> np.ndarray:
    """Dequantize Q4_0 packed data back to float32.

    Args:
        packed: shape (*batch_dims, n_blocks * 18) uint8
        kv_dim: original dimension (may be < n_blocks * 32)

    Returns:
        float32 array with shape (*batch_dims, kv_dim)
    """
    block_size = 32
    n_blocks = (kv_dim + block_size - 1) // block_size

    # Reshape to separate scale and data
    out_shape = packed.shape[:-1]
    flat = packed.reshape(*out_shape, n_blocks, 18)

    # Extract scale (first 2 bytes per block)
    scale = flat[..., :2].copy().view(np.float16).astype(np.float32)

    # Extract packed nibbles (bytes 2-17 per block)
    nibbles = flat[..., 2:]  # (..., n_blocks, 16)

    # Unpack: low nibble (even), high nibble (odd)
    lo = (nibbles & 0x0F).astype(np.float32)
    hi = ((nibbles >> 4) & 0x0F).astype(np.float32)

    # Interleave: lo[0], hi[0], lo[1], hi[1], ...
    values = np.empty(out_shape + (n_blocks, block_size), dtype=np.float32)
    values[..., 0::2] = lo
    values[..., 1::2] = hi

    # Dequantize
    out = (values - 8.0) * scale
    return out.reshape(*out_shape, n_blocks * block_size)[..., :kv_dim]


class KVCache:
    """Ring-buffer KV cache for transformer layers.

    Supports optional quantization for memory reduction:
      - 'int8': Per-block INT8 symmetric quantization (~1.6x smaller than float16)
      - 'q4_0': Q4_0 quantization (~3.5x smaller than float16)
      - 'float16': Default uncompressed storage (2 bytes per value)
      - 'float32': Full precision storage (4 bytes per value)

    Quantization is lossy but the KV cache is less sensitive to precision
    than weights (paper: "K-V Cache Quantization" — GPTQ-style).

    Args:
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads.
        head_dim: Dimension per head.
        max_seq_len: Maximum sequence length.
        storage_dtype: Storage type ('float16', 'float32', or 'int8').
                      When 'int8', KV values are stored in quantized format.
        quantize: Legacy alias for storage_dtype='int8' behavior.
                  Kept for backwards compatibility.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int,
        dtype=None,
        quantize: bool = False,
        storage_dtype: str = 'float16',
    ) -> None:
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype or np.float16

        # Legacy alias: quantize=True selects the default quantized format
        # (Q4_0) unless storage_dtype names a quantized format explicitly.
        if quantize and storage_dtype == 'float16':
            storage_dtype = 'q4_0'
        if storage_dtype not in ('float16', 'float32', 'int8', 'q4_0'):
            raise ValueError(
                f"storage_dtype must be 'float16', 'float32', 'int8' or 'q4_0', "
                f"got {storage_dtype!r}"
            )
        self.quantize = quantize
        self._storage_dtype = storage_dtype

        kv_dim = num_heads * head_dim
        self._kv_dim = kv_dim

        # Determine storage mode
        if storage_dtype == 'int8':
            # INT8 storage: 1.25 bytes per value (8 vals + 2 byte scale per block)
            bytes_per_dim = int8_block_bytes(kv_dim)
            self.k_cache = np.zeros(
                (num_layers, max_seq_len, bytes_per_dim), dtype=np.uint8
            )
            self.v_cache = np.zeros(
                (num_layers, max_seq_len, bytes_per_dim), dtype=np.uint8
            )
            self._storage_mode = 'int8'
        elif storage_dtype == 'q4_0':
            # Q4_0 storage: ~0.56 bytes per value vs 2 bytes for float16
            n_blocks = (kv_dim + 31) // 32
            bytes_per_dim = n_blocks * 18
            self.k_cache = np.zeros(
                (num_layers, max_seq_len, bytes_per_dim), dtype=np.uint8
            )
            self.v_cache = np.zeros(
                (num_layers, max_seq_len, bytes_per_dim), dtype=np.uint8
            )
            self._storage_mode = 'q4_0'
        elif storage_dtype == 'float32':
            self.k_cache = np.zeros(
                (num_layers, 2, num_heads, max_seq_len, head_dim), dtype=np.float32
            )
            self.v_cache = None
            self._storage_mode = 'float32'
        else:  # float16 (default)
            self.k_cache = np.zeros(
                (num_layers, 2, num_heads, max_seq_len, head_dim), dtype=np.float16
            )
            self.v_cache = None
            self._storage_mode = 'float16'

        self._lengths = np.zeros(num_layers, dtype=np.int64)

    def update(
        self, layer_idx: int, key: np.ndarray, value: np.ndarray,
        position: int,
    ) -> None:
        """Insert K/V pair at position for a layer.

        key shape: (num_heads, 1, head_dim) or (num_heads, head_dim)
        value shape: same as key
        """
        if position >= self.max_seq_len:
            raise IndexError(
                f"Position {position} exceeds max_seq_len {self.max_seq_len}"
            )
        if key.ndim == 2:
            key = key[:, np.newaxis, :]
            value = value[:, np.newaxis, :]

        if self._storage_mode == 'int8':
            # INT8: per-block quantization
            k_flat = key.transpose(1, 0, 2).reshape(1, self._kv_dim)
            v_flat = value.transpose(1, 0, 2).reshape(1, self._kv_dim)
            self.k_cache[layer_idx, position] = quantize_int8_block(k_flat)
            self.v_cache[layer_idx, position] = quantize_int8_block(v_flat)
        elif self._storage_mode == 'q4_0':
            # Q4_0: 4-bit quantization
            k_flat = key.transpose(1, 0, 2).reshape(1, self._kv_dim)
            v_flat = value.transpose(1, 0, 2).reshape(1, self._kv_dim)
            self.k_cache[layer_idx, position] = _quant_q4_0(k_flat)
            self.v_cache[layer_idx, position] = _quant_q4_0(v_flat)
        else:
            # Float storage: float16 or float32
            self.k_cache[layer_idx, 0, :, position:position + 1, :] = key
            self.k_cache[layer_idx, 1, :, position:position + 1, :] = value

        self._lengths[layer_idx] = max(self._lengths[layer_idx], position + 1)

    def get(
        self, layer_idx: int, start: int = 0, end: int = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve cached K/V for a layer.

        Returns (key, value) each with shape (num_heads, seq_len, head_dim).
        """
        if end is None:
            end = int(self._lengths[layer_idx])

        seq_len = max(0, end - start)

        if self._storage_mode == 'int8':
            k_packed = self.k_cache[layer_idx, start:end]
            v_packed = self.v_cache[layer_idx, start:end]
            k_flat = dequantize_int8_block(k_packed, self._kv_dim)
            v_flat = dequantize_int8_block(v_packed, self._kv_dim)
            seq_len = k_flat.shape[0]
            k = k_flat.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            v = v_flat.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            return k, v
        elif self._storage_mode == 'q4_0':
            k_packed = self.k_cache[layer_idx, start:end]
            v_packed = self.v_cache[layer_idx, start:end]
            k_flat = _dequant_q4_0(k_packed, self._kv_dim)
            v_flat = _dequant_q4_0(v_packed, self._kv_dim)
            seq_len = k_flat.shape[0]
            k = k_flat.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            v = v_flat.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            return k, v
        else:
            k = self.k_cache[layer_idx, 0, :, start:end, :]
            v = self.k_cache[layer_idx, 1, :, start:end, :]
            return k, v

    @property
    def storage_mode(self) -> str:
        """Active storage format: 'float16', 'float32', 'int8' or 'q4_0'."""
        return self._storage_mode

    @property
    def length(self) -> int:
        """Current cache length (tokens stored)."""
        return int(self._lengths[0])

    def clear(self) -> None:
        """Reset cache to empty."""
        self.k_cache.fill(0)
        if self.v_cache is not None:
            self.v_cache.fill(0)
        self._lengths.fill(0)

    def memory_usage_bytes(self) -> int:
        """Return memory usage in bytes."""
        total = self.k_cache.nbytes
        if self.v_cache is not None:
            total += self.v_cache.nbytes
        elif self.k_cache.ndim == 5:
            # Unified buffer: k_cache already holds both K and V
            pass
        return total

    def memory_saved_pct(self) -> float:
        """Percent memory saved vs float16 baseline."""
        f16_size = (
            2 * self.num_layers * self.max_seq_len
            * self.num_heads * self.head_dim * 2  # 2 for K+V, 2 for float16
        )
        if f16_size == 0:
            return 0.0
        return (1.0 - self.memory_usage_bytes() / f16_size) * 100.0

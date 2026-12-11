"""VibeBlade INT8 KV Cache — Per-block INT8 quantization for KV tensors.

Based on: SmoothQuant insights applied to KV cache compression.

INT8 KV cache achieves ~1.6x memory reduction vs float16 (10 bytes per 8 values
vs 16 bytes), with very low quality loss (~1% vs fp16). This is an intermediate
option between INT2 (aggressive, 4x reduction, higher quality loss) and Q4_0
(3.5x).

Per-block quantization: 8 values per block for good accuracy/compression balance.

Two storage layouts are provided:

1. Split arrays (``quantize_kv_int8`` / ``dequantize_kv_int8``):
   ``packed``  — uint8, shape ``(..., ceil(kv_dim / 8) * 8)``, value + 128
   ``scales``  — float16, shape ``(..., ceil(kv_dim / 8))``, per-block max_abs / 127

2. Inline block format (``quantize_int8_block`` / ``dequantize_int8_block``):
   10 bytes per block of 8 values, scales interleaved so one array holds
   everything (this is what ``KVCache`` uses):
   ``[scale_lo, scale_hi, v0, v1, ..., v7]`` repeated.

Both layouts accept any shape whose last dimension is the KV dimension and
return arrays of the same leading shape.
"""

from __future__ import annotations

import numpy as np

INT8_BLOCK_SIZE = 8    # values per block
INT8_BLOCK_BYTES = 10  # 2 bytes (f16 scale) + 8 uint8 values


def _as_float32(arr: np.ndarray) -> np.ndarray:
    """Coerce to float32 and replace NaN/inf (one bad value poisons a block)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.size and not np.isfinite(a).all():
        a = np.nan_to_num(a, nan=0.0, posinf=65504.0, neginf=-65504.0)
    return a


def _n_blocks(kv_dim: int) -> int:
    return (kv_dim + INT8_BLOCK_SIZE - 1) // INT8_BLOCK_SIZE


def quantize_kv_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32/float16 KV array to INT8 packed format.

    Per-block quantization: 8 consecutive values per block.
    Each block: 8 uint8 values + f16 scale.

    Args:
        arr: float32 or float16 array, any shape with last dim = kv_dim

    Returns:
        (packed, scales) where:
          packed: uint8 array, shape (..., ceil(kv_dim / 8) * 8)
          scales: float16 array, shape (..., ceil(kv_dim / 8)), per-block max/127
    """
    orig_shape = arr.shape
    kv_dim = orig_shape[-1]
    n_blocks = _n_blocks(kv_dim)
    pad = n_blocks * INT8_BLOCK_SIZE - kv_dim

    a = _as_float32(arr)
    # Pad last dim to block boundary
    if pad > 0:
        a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad)])

    # Reshape: (..., n_blocks, block_size)
    blocks = a.reshape(*orig_shape[:-1], n_blocks, INT8_BLOCK_SIZE)

    # Per-block scale: max_abs / 127
    block_max = np.max(np.abs(blocks), axis=-1, keepdims=True)  # (..., n_blocks, 1)
    scales = np.where(block_max > 1e-7, block_max / 127.0, 1.0).astype(np.float16)

    # Quantize: round(clamp(val / scale, -127, 127)) + 128 -> [0, 255]
    quant = np.clip(
        np.round(blocks / scales.astype(np.float32) + 128.0), 0, 255
    ).astype(np.uint8)

    # Pack: output shape (..., n_blocks * 8) uint8
    packed = quant.reshape(*orig_shape[:-1], n_blocks * INT8_BLOCK_SIZE)

    # Also reshape scales to (..., n_blocks)
    scales_out = scales.squeeze(-1).reshape(*orig_shape[:-1], n_blocks)

    return packed, scales_out


def dequantize_kv_int8(packed: np.ndarray, scales: np.ndarray, kv_dim: int) -> np.ndarray:
    """Dequantize INT8-packed data back to float32.

    Args:
        packed: uint8 array, shape (..., n_blocks * 8)
        scales: float16 array, shape (..., n_blocks)
        kv_dim: original kv dimension (before padding)

    Returns:
        float32 array, shape (..., kv_dim)
    """
    out_shape = packed.shape[:-1]
    n_blocks = scales.shape[-1]

    # Reshape for block dequantization
    quant = packed.reshape(*out_shape, n_blocks, INT8_BLOCK_SIZE)
    scales_bc = scales[..., np.newaxis].astype(np.float32)  # (..., n_blocks, 1)

    # Dequantize: (qval - 128) * scale
    dequant = (quant.astype(np.float32) - 128.0) * scales_bc

    result = dequant.reshape(*out_shape, n_blocks * INT8_BLOCK_SIZE)[..., :kv_dim]
    return result.astype(np.float32, copy=False)


def pack_int8_blocks(values: np.ndarray) -> np.ndarray:
    """Pack INT8 values into contiguous uint8 array (no-op, already uint8).

    This exists for API parity with the INT2/KIVI pack functions.
    """
    return values.astype(np.uint8)


# ── Inline block format used by cache.py ─────────────────────────────────────
# KVCache.update/get call quantize_int8_block / dequantize_int8_block.
# One uint8 array per row: 10 bytes per block (2-byte f16 scale + 8 values).


def quantize_int8_block(arr: np.ndarray) -> np.ndarray:
    """Quantize to INT8 packed format, return packed uint8 array.

    Stores the scale inline at the start of each block (block_size=8).
    Format: [scale_lo, scale_hi, v0..v7, scale_lo, scale_hi, v0..v7, ...]
    Output shape: (..., ceil(kv_dim / 8) * 10), dtype uint8.
    Compatible with dequantize_int8_block().
    """
    packed, scales = quantize_kv_int8(arr)
    lead = packed.shape[:-1]
    n_blocks = scales.shape[-1]

    out = np.empty(lead + (n_blocks * INT8_BLOCK_BYTES,), dtype=np.uint8)
    blocks = out.reshape(lead + (n_blocks, INT8_BLOCK_BYTES))

    # Values: bytes 2..9 of each block
    blocks[..., 2:] = packed.reshape(lead + (n_blocks, INT8_BLOCK_SIZE))

    # Scale: first 2 bytes of each block (native float16 little-endian layout)
    scale_bytes = np.ascontiguousarray(scales).view(np.uint8)
    scale_bytes = scale_bytes.reshape(lead + (n_blocks, 2))
    blocks[..., 0] = scale_bytes[..., 0]
    blocks[..., 1] = scale_bytes[..., 1]
    return out


def dequantize_int8_block(packed: np.ndarray, kv_dim: int) -> np.ndarray:
    """Dequantize INT8 packed data back to float32.

    Args:
        packed: uint8 array with inline scales (10 bytes per 8-value block)
        kv_dim: original KV dimension

    Returns:
        float32 array of shape (...rest, kv_dim)
    """
    n_blocks = _n_blocks(kv_dim)
    expected = n_blocks * INT8_BLOCK_BYTES
    if packed.shape[-1] != expected:
        raise ValueError(
            f"INT8 block payload is {packed.shape[-1]} bytes per row, expected "
            f"{expected} ({n_blocks} blocks x {INT8_BLOCK_BYTES} bytes for kv_dim={kv_dim})"
        )

    lead = packed.shape[:-1]
    blocks = packed.reshape(lead + (n_blocks, INT8_BLOCK_BYTES))

    scale = (
        np.ascontiguousarray(blocks[..., :2]).view(np.float16).astype(np.float32)
    )  # (..., n_blocks, 1)
    scale = np.where(np.isfinite(scale), scale, 0.0)

    vals = blocks[..., 2:].astype(np.float32)
    dequant = (vals - 128.0) * scale

    return dequant.reshape(lead + (n_blocks * INT8_BLOCK_SIZE,))[..., :kv_dim]


def int8_block_bytes(kv_dim: int) -> int:
    """Bytes per row of the inline block format for a given kv_dim."""
    return _n_blocks(kv_dim) * INT8_BLOCK_BYTES


def verify_int8_kv() -> bool:
    """Verify INT8 KV cache numerically.

    Tests that quantize -> dequantize preserves values within the expected
    error (half a quantization step per block) for both storage layouts.
    """
    rng = np.random.default_rng(42)

    for shape in [(128,), (4, 128), (2, 8, 128), (13,), (3, 100)]:
        arr = rng.standard_normal(shape).astype(np.float32) * 8.0
        kv_dim = shape[-1]

        # Split-array layout
        packed, scales = quantize_kv_int8(arr)
        recovered = dequantize_kv_int8(packed, scales, kv_dim)
        assert recovered.shape == arr.shape, (recovered.shape, arr.shape)

        # Inline block layout
        blob = quantize_int8_block(arr)
        assert blob.shape == shape[:-1] + (int8_block_bytes(kv_dim),), blob.shape
        recovered_b = dequantize_int8_block(blob, kv_dim)
        assert recovered_b.shape == arr.shape, (recovered_b.shape, arr.shape)

        # Error bound: half a step (scale) per block, plus f16 scale rounding
        pad = _n_blocks(kv_dim) * INT8_BLOCK_SIZE - kv_dim
        padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)]) if pad else arr
        block_max = (
            np.abs(padded)
            .reshape(*shape[:-1], _n_blocks(kv_dim), INT8_BLOCK_SIZE)
            .max(-1)
        )
        step = np.maximum(block_max, 1e-7) / 127.0
        bound = (step / 2.0) * 1.01 + 1e-6
        for name, rec in (("split", recovered), ("block", recovered_b)):
            err = np.abs(rec - arr)
            if pad:
                err = np.pad(err, [(0, 0)] * (err.ndim - 1) + [(0, pad)])
            worst = err.reshape(*shape[:-1], _n_blocks(kv_dim), INT8_BLOCK_SIZE)
            bad = worst > bound[..., np.newaxis]
            if bad.any():
                print(
                    f"INT8 KV FAIL: shape={shape}, layout={name}, "
                    f"max_err={np.abs(rec - arr).max():.4f}"
                )
                return False

        print(f"INT8 KV OK: shape={shape}, max_err={np.abs(recovered_b - arr).max():.4f}")

    return True


if __name__ == "__main__":
    import sys
    ok = verify_int8_kv()
    sys.exit(0 if ok else 1)

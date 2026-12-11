"""Tests for INT8 KV quantization and the KVCache storage modes.

Covers ``vibeblade.kv_int8`` (split and inline-block layouts), the Q4_0
helpers in ``vibeblade.cache`` and ``KVCache`` in every storage mode. None of
these paths had tests before, which is how an int8/9-byte layout mismatch and
a broken Q4_0 packer shipped unnoticed.
"""

import numpy as np
import pytest

import vibeblade
from vibeblade.cache import KVCache, _dequant_q4_0, _quant_q4_0
from vibeblade.kv_int8 import (
    INT8_BLOCK_BYTES,
    INT8_BLOCK_SIZE,
    dequantize_int8_block,
    dequantize_kv_int8,
    int8_block_bytes,
    quantize_int8_block,
    quantize_kv_int8,
    verify_int8_kv,
)

# kv_dim multiples and non-multiples of 8, 1-D to 3-D
INT8_SHAPES = [(128,), (4, 128), (2, 8, 128), (13,), (3, 100), (8, 128, 96)]
Q4_SHAPES = [(32,), (128,), (1024,), (3, 1024), (2, 5, 100), (13,)]


def _per_block_max(values: np.ndarray, kv_dim: int, block: int) -> np.ndarray:
    """Max of the last axis inside each block of `block` values (zero padded)."""
    n_blocks = (kv_dim + block - 1) // block
    pad = n_blocks * block - kv_dim
    if pad:
        values = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, pad)])
    return values.reshape(*values.shape[:-1], n_blocks, block).max(-1)


def _assert_within_half_step(arr: np.ndarray, recovered: np.ndarray, levels: int) -> None:
    """Every value must round-trip within half a quantization step of its block."""
    kv_dim = arr.shape[-1]
    block = INT8_BLOCK_SIZE if levels == 127 else 32
    block_max = _per_block_max(np.abs(arr), kv_dim, block)
    step = np.maximum(block_max, 1e-7) / levels          # scale chosen per block
    bound = (step / 2.0) * 1.01 + 1e-6                    # + f16 rounding of the scale
    err = _per_block_max(np.abs(recovered - arr), kv_dim, block)
    assert (err <= bound).all(), (float(err.max()), float(bound.min()))


# ── kv_int8: split layout (values + separate scales) ─────────────────────────


@pytest.mark.parametrize("shape", INT8_SHAPES)
def test_split_layout_roundtrip(shape):
    rng = np.random.default_rng(len(shape))
    arr = rng.standard_normal(shape).astype(np.float32) * 8.0
    kv_dim = shape[-1]
    n_blocks = (kv_dim + INT8_BLOCK_SIZE - 1) // INT8_BLOCK_SIZE

    packed, scales = quantize_kv_int8(arr)

    assert packed.dtype == np.uint8
    assert packed.shape == shape[:-1] + (n_blocks * INT8_BLOCK_SIZE,)
    assert scales.dtype == np.float16
    assert scales.shape == shape[:-1] + (n_blocks,)

    recovered = dequantize_kv_int8(packed, scales, kv_dim)
    assert recovered.shape == arr.shape
    assert recovered.dtype == np.float32
    _assert_within_half_step(arr, recovered, levels=127)


def test_split_layout_scales_are_block_max_over_127():
    arr = np.array([[1.0, -2.0, 4.0, -8.0, 16.0, 0.5, 0.25, -1.0, 3.0] + [0.0] * 7])
    _, scales = quantize_kv_int8(arr)
    assert scales.shape == (1, 2)
    assert float(scales[0, 0]) == pytest.approx(16.0 / 127.0, rel=1e-3)
    assert float(scales[0, 1]) == pytest.approx(3.0 / 127.0, rel=1e-3)


def test_zero_block_roundtrips_exactly():
    arr = np.zeros((4, 64), dtype=np.float32)
    packed, scales = quantize_kv_int8(arr)
    assert np.array_equal(dequantize_kv_int8(packed, scales, 64), arr)
    assert np.array_equal(dequantize_int8_block(quantize_int8_block(arr), 64), arr)


def test_nan_and_inf_do_not_poison_the_block():
    arr = np.array([[np.nan, 1.0, np.inf, -np.inf, 2.0, 3.0, 4.0, 5.0]])
    packed, scales = quantize_kv_int8(arr)
    recovered = dequantize_kv_int8(packed, scales, 8)
    assert np.isfinite(recovered).all()
    assert np.isfinite(scales.astype(np.float32)).all()


def test_float16_input_is_accepted():
    arr = (np.random.default_rng(3).standard_normal((2, 32)) * 4).astype(np.float16)
    packed, scales = quantize_kv_int8(arr)
    recovered = dequantize_kv_int8(packed, scales, 32)
    _assert_within_half_step(arr.astype(np.float32), recovered, levels=127)


# ── kv_int8: inline block layout (what KVCache uses) ─────────────────────────


@pytest.mark.parametrize("shape", INT8_SHAPES)
def test_block_layout_roundtrip_and_matches_split(shape):
    rng = np.random.default_rng(len(shape) * 7)
    arr = rng.standard_normal(shape).astype(np.float32) * 8.0
    kv_dim = shape[-1]

    blob = quantize_int8_block(arr)
    assert blob.dtype == np.uint8
    assert blob.shape == shape[:-1] + (int8_block_bytes(kv_dim),)
    assert int8_block_bytes(kv_dim) == ((kv_dim + 7) // 8) * INT8_BLOCK_BYTES

    recovered = dequantize_int8_block(blob, kv_dim)
    assert recovered.shape == arr.shape
    assert recovered.dtype == np.float32
    _assert_within_half_step(arr, recovered, levels=127)

    # Both layouts must decode to the same values
    packed, scales = quantize_kv_int8(arr)
    assert np.array_equal(recovered, dequantize_kv_int8(packed, scales, kv_dim))


def test_block_layout_is_10_bytes_per_8_values():
    assert INT8_BLOCK_SIZE == 8 and INT8_BLOCK_BYTES == 10
    assert int8_block_bytes(8) == 10
    assert int8_block_bytes(9) == 20          # partial block still costs a full block
    assert int8_block_bytes(128) == 160       # 1.25 bytes/value vs 2 for float16
    assert int8_block_bytes(1024) == 1280
    assert int8_block_bytes(1024) < 1024 * 2  # smaller than the float16 it replaces


def test_block_layout_scale_bytes_are_little_endian_f16():
    arr = np.zeros(8, dtype=np.float32)
    blob = quantize_int8_block(arr)
    assert blob.shape == (10,)
    assert blob[0:2].tobytes() == np.float16(1.0).tobytes()   # zero block -> scale 1.0
    assert blob[2:].tolist() == [128] * 8                     # value 0 -> code 128


def test_block_layout_rejects_wrong_payload_size():
    blob = quantize_int8_block(np.zeros((1, 64), dtype=np.float32))
    assert blob.shape == (1, 80)
    with pytest.raises(ValueError, match="expected 80"):
        dequantize_int8_block(blob[:, :72], 64)   # the old 9-bytes-per-block allocation
    with pytest.raises(ValueError, match="kv_dim=64"):
        dequantize_int8_block(blob[:, :70], 64)


def test_verify_int8_kv_passes(capsys):
    assert verify_int8_kv() is True
    assert "FAIL" not in capsys.readouterr().out


def test_helpers_are_exported_from_package_root():
    assert vibeblade.quantize_int8_block is quantize_int8_block
    assert vibeblade.dequantize_int8_block is dequantize_int8_block
    assert "quantize_int8_block" in vibeblade.__all__


# ── Q4_0 helpers ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", Q4_SHAPES)
def test_q4_0_roundtrip(shape):
    rng = np.random.default_rng(len(shape) * 11)
    arr = rng.standard_normal(shape).astype(np.float32) * 4.0
    kv_dim = shape[-1]
    n_blocks = (kv_dim + 31) // 32

    packed = _quant_q4_0(arr)
    assert packed.dtype == np.uint8
    assert packed.shape == shape[:-1] + (n_blocks * 18,)     # 18 bytes per 32 values

    recovered = _dequant_q4_0(packed, kv_dim)
    assert recovered.shape == arr.shape
    _assert_within_half_step(arr, recovered, levels=7)


def test_q4_0_multi_block_rows_keep_per_block_scales():
    """Regression: scales used to be written split from the nibbles, which only
    decoded correctly when a row had a single 32-value block."""
    arr = np.concatenate([
        np.full(32, 8.0, dtype=np.float32),     # block 0: large values
        np.full(32, 0.5, dtype=np.float32),     # block 1: small values
        np.linspace(-2.0, 2.0, 32, dtype=np.float32),
    ])
    recovered = _dequant_q4_0(_quant_q4_0(arr), 96)
    _assert_within_half_step(arr, recovered, levels=7)
    assert np.allclose(recovered[:32], 8.0, atol=0.6)
    assert np.allclose(recovered[32:64], 0.5, atol=0.04)


def test_q4_0_zero_block_roundtrips_exactly():
    arr = np.zeros((2, 64), dtype=np.float32)
    assert np.array_equal(_dequant_q4_0(_quant_q4_0(arr), 64), arr)


# ── KVCache storage modes ────────────────────────────────────────────────────

NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ = 4, 8, 16, 64
KV_DIM = NUM_HEADS * HEAD_DIM


def _fill(cache: KVCache, n: int = 3, layer: int = 0, seed: int = 1):
    rng = np.random.default_rng(seed)
    keys, values = [], []
    for pos in range(n):
        k = rng.standard_normal((NUM_HEADS, 1, HEAD_DIM)).astype(np.float32)
        v = rng.standard_normal((NUM_HEADS, 1, HEAD_DIM)).astype(np.float32)
        cache.update(layer, k, v, position=pos)
        keys.append(k)
        values.append(v)
    return keys, values


def _flat(pairs):
    # [(heads, 1, head_dim), ...] -> (n, heads * head_dim), matching KVCache.get() layout
    return np.stack([p[:, 0, :].reshape(-1) for p in pairs], axis=0)


@pytest.mark.parametrize("mode,levels", [("int8", 127), ("q4_0", 7)])
class TestKVCacheQuantizedModes:
    def test_roundtrip_within_quantization_error(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        assert cache.storage_mode == mode
        keys, values = _fill(cache, n=4)
        k, v = cache.get(0)
        assert k.shape == (NUM_HEADS, 4, HEAD_DIM)
        assert v.shape == (NUM_HEADS, 4, HEAD_DIM)
        assert k.dtype == np.float32 and v.dtype == np.float32
        _assert_within_half_step(_flat(keys), k.transpose(1, 0, 2).reshape(4, KV_DIM), levels)
        _assert_within_half_step(_flat(values), v.transpose(1, 0, 2).reshape(4, KV_DIM), levels)
        assert cache.length == 4

    def test_get_range_returns_the_requested_slice(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        _fill(cache, n=4)
        k_all, v_all = cache.get(0)
        k_part, v_part = cache.get(0, 1, 3)
        assert k_part.shape == (NUM_HEADS, 2, HEAD_DIM)
        assert np.array_equal(k_part, k_all[:, 1:3])
        assert np.array_equal(v_part, v_all[:, 1:3])
        k_none, v_none = cache.get(0, 0, 0)
        assert k_none.shape == (NUM_HEADS, 0, HEAD_DIM)

    def test_clear_removes_everything(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        _fill(cache, n=3)
        cache.clear()
        assert cache.length == 0
        k, v = cache.get(0, 0, 3)
        assert not k.any() and not v.any()

    def test_2d_key_input_is_accepted(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        key = np.full((NUM_HEADS, HEAD_DIM), 0.5, dtype=np.float32)
        cache.update(1, key, key, position=0)
        k, v = cache.get(1)
        assert k.shape == (NUM_HEADS, 1, HEAD_DIM)
        assert np.allclose(k[:, 0, :], 0.5, atol=0.05)

    def test_position_beyond_max_seq_raises(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        k = np.zeros((NUM_HEADS, 1, HEAD_DIM), dtype=np.float32)
        with pytest.raises(IndexError, match="exceeds max_seq_len"):
            cache.update(0, k, k, position=MAX_SEQ)

    def test_quantized_payload_row_width(self, mode, levels):
        cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype=mode)
        expected = int8_block_bytes(KV_DIM) if mode == "int8" else ((KV_DIM + 31) // 32) * 18
        assert cache.k_cache.shape == (NUM_LAYERS, MAX_SEQ, expected)
        assert cache.v_cache.shape == (NUM_LAYERS, MAX_SEQ, expected)
        assert cache.k_cache.dtype == np.uint8
        assert cache.memory_usage_bytes() == 2 * NUM_LAYERS * MAX_SEQ * expected


def test_legacy_quantize_flag_selects_q4_0():
    """``quantize=True`` was the public Q4_0 switch since April; keep it meaning that."""
    cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, quantize=True)
    assert cache.storage_mode == "q4_0"
    assert cache.quantize is True
    keys, values = _fill(cache, n=2)
    k, _ = cache.get(0)
    _assert_within_half_step(_flat(keys), k.transpose(1, 0, 2).reshape(2, KV_DIM), 7)


def test_explicit_storage_dtype_wins_over_legacy_flag():
    cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, quantize=True, storage_dtype="int8")
    assert cache.storage_mode == "int8"


def test_default_is_float16():
    cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ)
    assert cache.storage_mode == "float16"
    assert cache.k_cache.shape == (NUM_LAYERS, 2, NUM_HEADS, MAX_SEQ, HEAD_DIM)
    assert cache.dtype == np.float16


def test_float32_mode_is_lossless():
    cache = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype="float32")
    assert cache.storage_mode == "float32"
    keys, values = _fill(cache, n=2)
    k, v = cache.get(0)
    for i in range(2):
        assert np.array_equal(k[:, i, :], keys[i][:, 0, :])
        assert np.array_equal(v[:, i, :], values[i][:, 0, :])


def test_invalid_storage_dtype_is_rejected():
    with pytest.raises(ValueError, match="storage_dtype"):
        KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype="int_8")


def test_memory_footprint_ordering():
    f16 = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ)
    i8 = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype="int8")
    q4 = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype="q4_0")
    f32 = KVCache(NUM_LAYERS, NUM_HEADS, HEAD_DIM, MAX_SEQ, storage_dtype="float32")
    assert f16.memory_usage_bytes() == NUM_LAYERS * MAX_SEQ * KV_DIM * 2 * 2
    assert q4.memory_usage_bytes() < i8.memory_usage_bytes() < f16.memory_usage_bytes() < f32.memory_usage_bytes()
    assert f16.memory_saved_pct() == pytest.approx(0.0)
    assert i8.memory_saved_pct() == pytest.approx(37.5)          # 1.25 of 2 bytes
    assert q4.memory_saved_pct() == pytest.approx(100 * (1 - 18 * 4 / (KV_DIM * 2)))
    assert f32.memory_saved_pct() == pytest.approx(-100.0)

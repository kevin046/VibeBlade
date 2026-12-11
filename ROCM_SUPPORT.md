# VibeBlade ROCm/AMD GPU Support

## Overview

VibeBlade now supports **AMD GPUs** via ROCm 6.0+ (HIP kernels + rocBLAS).

## What's Implemented

### ✅ Core Kernels (Functional)
- **RMSNorm** — Normalization with wavefront-level reduction
- **SiLU / SwiGLU** — Activation functions
- **RoPE** — Rotary position embeddings (NeoX-style interleaved)
- **Fused SDPA** — Online softmax attention (flash-style, O(M*N) memory)
- **Softmax** — Row-wise softmax
- **Residual add** — Element-wise addition

### ✅ Backend Infrastructure
- **DeviceBuffer** — RAII GPU memory management
- **HipStream** — Asynchronous stream wrapper
- **Weight upload** — CPU→GPU transfer
- **KV cache** — Per-layer key/value storage
- **RoPE cache** — Precomputed cos/sin tables

### ✅ Dequantization Kernels (Complete)
- **Q4_0, Q4_1** — 4-bit quantized with f16 scale/min
- **Q5_0, Q5_1** — 5-bit quantized with f16 scale/min
- **Q8_0** — 8-bit quantized with f16 scale
- **F16** — FP16 → FP32 conversion
- **GPU-side dequant + GEMV fusion** — Dequantize to scratch buffer, then rocBLAS GEMV

### ⚠️ K-Quant Formats (CPU Fallback)
- Q4_K, Q5_K, Q6_K — Complex super-block format
- Falls back to CPU dequantization (throws error if GPU-only path used)
- Can be ported later if needed

### ✅ GEMM/GEMV (via rocBLAS)
- `gemm_f32` — Matrix multiply (M×K @ K×N)
- `gemv_f32` — Matrix-vector multiply (M×K @ K)

## Key Differences from CUDA

| Aspect | CUDA | HIP/ROCm |
|--------|------|----------|
| Wavefront size | 32 threads | 64 threads |
| Shuffle mask | `0xFFFFFFFF` (32-bit) | `0xFFFFFFFFFFFFFFFF` (64-bit) |
| GEMM library | cuBLAS | rocBLAS |
| Compilation | `nvcc` | `hipcc` (via CMake) |

## Building

### Prerequisites
```bash
# Install ROCm 6.0+ (Ubuntu/Debian)
wget https://repo.radeon.com/rocm/apt/rocm-latest-latest-stable/rocm-unsigned.gpg
sudo apt-key add rocm-unsigned.gpg
sudo add-apt-repository "deb [arch=amd64] https://repo.radeon.com/rocm/apt/rocm-latest-latest-stable/ ubuntu main"
sudo apt update
sudo apt install rocm-dev rocblas-dev
```

### Build
```bash
cd /path/to/vibeblade
VIBEBLADE_ROCM=ON python cpp/build_cpp.py
```

Or manually:
```bash
cd cpp
mkdir build && cd build
cmake .. -DVIBEBLADE_ROCM=ON -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Custom ROCm Path
```bash
VIBEBLADE_ROCM=ON python cpp/build_cpp.py --rocm-path /opt/rocm-6.1
```

## Testing

```python
import torch
from vibeblade import vibeblade_generate

# Load a model (requires GGUF weights)
result = vibeblade_generate(
    gguf_path="model-q4_k_m.gguf",
    prompt="Hello, my name is",
    max_tokens=100,
    use_gpu=True  # Will use HIP if available
)
print(result.text)
```

## Performance Notes

- **Wavefront alignment**: Kernel block sizes are rounded to 64 (AMD wavefront)
- **Online softmax**: SDPA uses O(M*N) memory instead of O(M*N*d)
- **rocBLAS**: Optimized for each AMD GPU architecture (CDNA, RDNA)

## Future Work

1. **K-quant GPU dequant** — Port Q4_K, Q5_K, Q6_K from CUDA (complex super-block format)
2. **MoE top-k GPU kernel** — For large n_experts (>128) where PCIe overhead is negligible
3. **Benchmarking** — Compare vs CUDA on equivalent hardware
4. **Flash Attention v2** — More memory-efficient attention for long sequences

## Architecture Support

- **CDNA** (MI100, MI200, MI300) — Data center GPUs
- **RDNA** (RX 6000, RX 7000) — Consumer GPUs
- **gfx1030+** — Recommended for best performance

## References

- ROCm Documentation: https://rocmdocs.amd.com/
- HIP Programming Guide: https://github.com/ROCm/HIP
- rocBLAS Documentation: https://rocm.docs.amd.com/projects/rocBLAS/

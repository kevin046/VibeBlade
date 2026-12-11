// VibeBlade HIP Kernels — GPU-accelerated inference primitives for AMD GPUs.
// Targets AMD GPUs with ROCm 6.0+ (CDNA, RDNA architectures).
//
// Key design decisions:
// - rocBLAS for GEMM/GEMV (optimized by AMD for each arch)
// - Custom kernels for element-wise ops (RMSNorm, SiLU, RoPE, softmax)
// - Online softmax for SDPA (flash-style, O(M*N) memory)
// - Weight dequant on GPU to avoid CPU→GPU transfer bottleneck
//
// HIP code is largely compatible with CUDA; differences are noted inline.

#include "hip_kernels.h"

#ifdef VIBEBLADE_USE_ROCM

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <utility>
#include <stdexcept>

// ── Error checking macros ──
#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", \
            __FILE__, __LINE__, hipGetErrorString(err)); \
        throw std::runtime_error(hipGetErrorString(err)); \
    } \
} while(0)

#define ROCBLAS_CHECK(call) do { \
    rocblas_status status = (call); \
    if (status != rocblas_status_success) { \
        fprintf(stderr, "[rocBLAS ERROR] %s:%d: status=%d\n", \
            __FILE__, __LINE__, (int)status); \
        throw std::runtime_error("rocBLAS error"); \
    } \
} while(0)

namespace vibeblade {
namespace hip {

// ════════════════════════════════════════════════════════════════
// Device Management
// ════════════════════════════════════════════════════════════════

bool is_available() {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    return (err == hipSuccess && count > 0);
}

int device_count() {
    int count = 0;
    hipGetDeviceCount(&count);
    return count;
}

int compute_capability(int device) {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
        return 0;
    }
    // AMD GPUs use (major, minor) in props.gcnArch
    // Return as single int for compatibility with CUDA's compute_capability
    return props.gcnArch;
}

std::string device_name(int device) {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
        return "Unknown";
    }
    return std::string(props.gcnArchName);
}

size_t device_memory(int device) {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, device) != hipSuccess) {
        return 0;
    }
    return props.totalGlobalMem;
}

// ════════════════════════════════════════════════════════════════
// HIP Stream (RAII wrapper)
// ════════════════════════════════════════════════════════════════

HipStream::HipStream() : stream(nullptr) {
    HIP_CHECK(hipStreamCreate(&stream));
}

HipStream::~HipStream() {
    if (stream) {
        hipStreamDestroy(stream);
    }
}

void HipStream::synchronize() {
    if (stream) {
        HIP_CHECK(hipStreamSynchronize(stream));
    }
}

// ════════════════════════════════════════════════════════════════
// Device Memory Buffers
// ════════════════════════════════════════════════════════════════

DeviceBuffer::DeviceBuffer() : ptr(nullptr), size(0) {}

DeviceBuffer::DeviceBuffer(size_t bytes) : ptr(nullptr), size(0) {
    alloc(bytes);
}

DeviceBuffer::~DeviceBuffer() { free(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr(other.ptr), size(other.size) {
    other.ptr = nullptr;
    other.size = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        free();
        ptr = other.ptr;
        size = other.size;
        other.ptr = nullptr;
        other.size = 0;
    }
    return *this;
}

void DeviceBuffer::alloc(size_t bytes) {
    free();
    if (bytes > 0) {
        HIP_CHECK(hipMalloc(&ptr, bytes));
        size = bytes;
    }
}

void DeviceBuffer::free() {
    if (ptr) {
        hipFree(ptr);
        ptr = nullptr;
        size = 0;
    }
}

void DeviceBuffer::upload(const void* host_data, size_t bytes, void* stream_ptr) {
    if (!ptr || bytes > size) throw std::runtime_error("DeviceBuffer too small for upload");
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    HIP_CHECK(hipMemcpyAsync(ptr, host_data, bytes, hipMemcpyHostToDevice, s));
}

void DeviceBuffer::download(void* host_data, size_t bytes, void* stream_ptr) const {
    if (!ptr) throw std::runtime_error("DeviceBuffer not allocated");
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    HIP_CHECK(hipMemcpyAsync(host_data, ptr, bytes, hipMemcpyDeviceToHost, s));
}

DeviceBuffer upload_weights(const void* host_data, size_t bytes) {
    DeviceBuffer buf(bytes);
    buf.upload(host_data, bytes);
    return buf;
}

// ════════════════════════════════════════════════════════════════
// rocBLAS handle (thread-local for safety)
// ════════════════════════════════════════════════════════════════

static rocblas_handle get_rocblas_handle() {
    static thread_local rocblas_handle handle = nullptr;
    if (!handle) {
        ROCBLAS_CHECK(rocblas_create_handle(&handle));
    }
    return handle;
}

// ════════════════════════════════════════════════════════════════
// GEMM via rocBLAS
// C = alpha * A @ B + beta * C
// A: (M, K) row-major, B: (K, N) row-major, C: (M, N) row-major
//
// rocBLAS uses column-major, so we compute:
// C_row = A_row @ B_row  =>  C_col^T = B_col^T @ A_col^T
// i.e., rocblasgemm with B^T @ A^T
// ════════════════════════════════════════════════════════════════

void gemm_f32(
    const float* d_A, const float* d_B, float* d_C,
    int M, int K, int N,
    float alpha, float beta,
    void* stream_ptr
) {
    rocblas_handle handle = get_rocblas_handle();
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    ROCBLAS_CHECK(rocblas_set_stream(handle, s));

    // Row-major A@B = Column-major: C = B^T @ A^T
    float a = alpha, b = beta;
    ROCBLAS_CHECK(rocblas_sgemm(handle,
        rocblas_operation_transpose,  // op(A) = A^T
        rocblas_operation_transpose,  // op(B) = B^T
        N, M, K,                       // m, n, k for col-major result
        &a,
        d_B, N,                        // op(B) source: B in row-major, leading dim N
        d_A, K,                        // op(A) source: A in row-major, leading dim K
        &b,
        d_C, N                         // C in col-major, leading dim N (= row-major M×N)
    ));
}

void gemv_f32(
    const float* d_A, const float* d_x, float* d_y,
    int M, int K,
    float alpha, float beta,
    void* stream_ptr
) {
    rocblas_handle handle = get_rocblas_handle();
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    ROCBLAS_CHECK(rocblas_set_stream(handle, s));

    // GEMV: y = alpha * A @ x + beta * y
    // In rocBLAS col-major: A is (M, K) row-major = (K, M) col-major
    float a = alpha, b = beta;
    ROCBLAS_CHECK(rocblas_sgemv(handle,
        rocblas_operation_transpose,
        K, M,            // rows, cols of A in col-major
        &a,
        d_A, K,          // A (col-major), leading dim K
        d_x, 1,          // x, stride
        &b,
        d_y, 1           // y, stride
    ));
}

// ════════════════════════════════════════════════════════════════
// HIP Kernel Launchers
// ════════════════════════════════════════════════════════════════

// ── RMSNorm kernel ──
// Note: AMD wavefront size is 64, not 32 like CUDA warps
__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* x_row = x + row * D;
    float* out_row = out + row * D;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum_sq += x_row[i] * x_row[i];
    }

    // Wavefront-level reduce (AMD wavefront = 64 threads)
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down(0xFFFFFFFFFFFFFFFF, sum_sq, offset);
    }

    // Broadcast inverse RMS from lane 0
    float inv_rms = 0.0f;
    if (threadIdx.x == 0) {
        inv_rms = 1.0f / sqrtf(sum_sq / D + eps);
    }
    inv_rms = __shfl(0xFFFFFFFFFFFFFFFF, inv_rms, 0);

    // Apply norm
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

void rms_norm(
    const float* d_x, const float* d_weight, float* d_out,
    int rows, int D, float eps,
    void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = (D < 1024) ? D : 1024;
    // Ensure block is multiple of 64 (AMD wavefront size)
    block = ((block + 63) / 64) * 64;
    rms_norm_kernel<<<rows, block, 0, s>>>(d_x, d_weight, d_out, rows, D, eps);
}

// ── SiLU kernel ──
__global__ void silu_kernel(const float* x, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

void silu(const float* d_x, float* d_out, int N, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (N + block - 1) / block;
    silu_kernel<<<grid, block, 0, s>>>(d_x, d_out, N);
}

// ── SiLU + multiply (SwiGLU) kernel ──
__global__ void silu_mul_kernel(
    const float* a, const float* b, float* out, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float va = a[i];
        out[i] = (va / (1.0f + expf(-va))) * b[i];
    }
}

void silu_mul(
    const float* d_a, const float* d_b, float* d_out,
    int N, void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (N + block - 1) / block;
    silu_mul_kernel<<<grid, block, 0, s>>>(d_a, d_b, d_out, N);
}

// ── Residual add kernel ──
__global__ void residual_add_kernel(float* out, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

void residual_add(float* d_out, const float* d_a, const float* d_b, int N, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (N + block - 1) / block;
    residual_add_kernel<<<grid, block, 0, s>>>(d_out, d_a, d_b, N);
}

// ── Softmax kernel ──
__global__ void softmax_kernel(float* x, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    float* row_ptr = x + row * cols;

    // Find max
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        if (row_ptr[i] > max_val) max_val = row_ptr[i];
    }
    for (int offset = 32; offset > 0; offset >>= 1) {
        float other = __shfl_down(0xFFFFFFFFFFFFFFFF, max_val, offset);
        if (other > max_val) max_val = other;
    }
    max_val = __shfl(0xFFFFFFFFFFFFFFFF, max_val, 0);

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_ptr[i] = expf(row_ptr[i] - max_val);
        sum += row_ptr[i];
    }
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum += __shfl_down(0xFFFFFFFFFFFFFFFF, sum, offset);
    }
    sum = __shfl(0xFFFFFFFFFFFFFFFF, sum, 0);

    float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row_ptr[i] *= inv_sum;
    }
}

void softmax_f32(float* d_x, int rows, int cols, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = (cols < 1024) ? cols : 1024;
    block = ((block + 63) / 64) * 64;
    softmax_kernel<<<rows, block, 0, s>>>(d_x, rows, cols);
}

// ── RoPE kernel (NeoX-style interleaved) ──
__global__ void rope_neox_kernel(
    float* x,
    const float* cos_vals, const float* sin_vals,
    int seq_len, int num_heads, int head_dim
) {
    // One thread per (seq_pos, head, dim_pair)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * (head_dim / 2);
    if (idx >= total) return;

    int s = idx / (num_heads * (head_dim / 2));
    int h = (idx / (head_dim / 2)) % num_heads;
    int i = idx % (head_dim / 2);

    float* q = x + s * num_heads * head_dim + h * head_dim;
    float ci = cos_vals[s * (head_dim / 2) + i];
    float si = sin_vals[s * (head_dim / 2) + i];

    // NeoX-style interleaved: pairs (2i, 2i+1)
    int i0 = 2 * i;
    int i1 = 2 * i + 1;
    float x0 = q[i0], x1 = q[i1];
    q[i0] = x0 * ci - x1 * si;
    q[i1] = x0 * si + x1 * ci;
}

void apply_rope(
    float* d_x,
    const float* d_cos, const float* d_sin,
    int seq_len, int num_heads, int head_dim,
    bool neox_style,
    void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int total = seq_len * num_heads * (head_dim / 2);
    int block = 256;
    int grid = (total + block - 1) / block;
    rope_neox_kernel<<<grid, block, 0, s>>>(
        d_x, d_cos, d_sin, seq_len, num_heads, head_dim
    );
}

// ── Fused SDPA kernel (online softmax, flash-style) ──
// O = softmax(Q @ K^T / scale) @ V
// Q: (M, d), K: (N, d), V: (N, d), O: (M, d)
// One block per query row, processes in chunks for memory efficiency

template<int CHUNK = 32>
__global__ void sdpa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int M, int N, int d, float scale
) {
    int m = blockIdx.x;
    if (m >= M) return;

    const float* q = Q + m * d;
    float* o = O + m * d;

    // Online softmax accumulators
    float max_score = -INFINITY;
    float sum_weights = 0.0f;
    float accumulator[64];  // Assume head_dim <= 64 for now

    // Process K/V in chunks
    for (int chunk_start = 0; chunk_start < N; chunk_start += CHUNK) {
        int chunk_size = min(CHUNK, N - chunk_start);

        // Compute scores for this chunk
        for (int i = threadIdx.x; i < chunk_size; i += blockDim.x) {
            int n = chunk_start + i;
            float score = 0.0f;
            for (int k = 0; k < d; k++) {
                score += q[k] * K[n * d + k];
            }
            score *= scale;

            // Update online softmax
            float new_max = max_score;
            if (score > new_max) {
                float correction = expf(max_score - score);
                sum_weights *= correction;
                for (int k = 0; k < d; k++) {
                    accumulator[k] *= correction;
                }
                new_max = score;
            }

            float weight = expf(score - new_max);
            sum_weights += weight;
            for (int k = 0; k < d; k++) {
                accumulator[k] += weight * V[n * d + k];
            }

            max_score = new_max;
        }
    }

    // Normalize and write output
    float inv_sum = 1.0f / sum_weights;
    for (int k = threadIdx.x; k < d; k += blockDim.x) {
        o[k] = accumulator[k] * inv_sum;
    }
}

void fused_sdpa(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_O, int M, int N, int d, float scale,
    void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = min(d, 1024);
    block = ((block + 63) / 64) * 64;
    sdpa_kernel<32><<<M, block, 0, s>>>(d_Q, d_K, d_V, d_O, M, N, d, scale);
}

// ── Dequantization kernels ──
// Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, F16
// Ported from CUDA with HIP compatibility

// Q4_0: 32 values per block, 4-bit packed + f16 scale
__global__ void dequant_q4_0_kernel(
    const void* __restrict__ blocks_ptr,
    float* __restrict__ out,
    int64_t n
) {
    struct block_q4_0 { uint16_t d; uint8_t qs[16]; };
    const block_q4_0* blocks = (const block_q4_0*)blocks_ptr;

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int64_t block_idx = idx / 32;
    int64_t within = idx % 32;

    const block_q4_0& b = blocks[block_idx];
    float d = __half2float(__ushort_as_half(b.d));
    int q = (b.qs[within >> 1] >> (4 * (within & 1))) & 0xF;
    out[idx] = (q - 8) * d;
}

void dequantize_row_q4_0(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_q4_0_kernel<<<grid, block, 0, s>>>(d_blocks, d_out, n);
}

// Q4_1: 32 values per block, 4-bit packed + f16 scale + f16 min
__global__ void dequant_q4_1_kernel(
    const void* __restrict__ blocks_ptr,
    float* __restrict__ out,
    int64_t n
) {
    struct block_q4_1 { uint16_t d; uint16_t m; uint8_t qs[16]; };
    const block_q4_1* blocks = (const block_q4_1*)blocks_ptr;

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int64_t block_idx = idx / 32;
    int64_t within = idx % 32;

    const block_q4_1& b = blocks[block_idx];
    float d = __half2float(__ushort_as_half(b.d));
    float m = __half2float(__ushort_as_half(b.m));
    int q = (b.qs[within >> 1] >> (4 * (within & 1))) & 0xF;
    out[idx] = d * q + m;
}

void dequantize_row_q4_1(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_q4_1_kernel<<<grid, block, 0, s>>>(d_blocks, d_out, n);
}

// Q8_0: 32 values per block, 8-bit + f16 scale
__global__ void dequant_q8_0_kernel(
    const void* __restrict__ blocks_ptr,
    float* __restrict__ out,
    int64_t n
) {
    struct block_q8_0 { uint16_t d; int8_t qs[32]; };
    const block_q8_0* blocks = (const block_q8_0*)blocks_ptr;

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int64_t block_idx = idx / 32;
    int64_t within = idx % 32;

    const block_q8_0& b = blocks[block_idx];
    float d = __half2float(__ushort_as_half(b.d));
    out[idx] = b.qs[within] * d;
}

void dequantize_row_q8_0(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_q8_0_kernel<<<grid, block, 0, s>>>(d_blocks, d_out, n);
}

// Q5_0: 32 values per block, 4 low bits + 1 high bit
__global__ void dequant_q5_0_kernel(
    const void* __restrict__ blocks_ptr,
    float* __restrict__ out,
    int64_t n
) {
    struct block_q5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
    const block_q5_0* blocks = (const block_q5_0*)blocks_ptr;

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int64_t block_idx = idx / 32;
    int64_t within = idx % 32;

    const block_q5_0& b = blocks[block_idx];
    float d = __half2float(__ushort_as_half(b.d));
    int ql = (b.qs[within >> 1] >> (4 * (within & 1))) & 0xF;
    int qh_bit = (b.qh[within >> 3] >> (within & 7)) & 1;
    int q = ql | (qh_bit << 4);
    out[idx] = (q - 16) * d;
}

void dequantize_row_q5_0(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_q5_0_kernel<<<grid, block, 0, s>>>(d_blocks, d_out, n);
}

// Q5_1: Q5_0 + f16 min
__global__ void dequant_q5_1_kernel(
    const void* __restrict__ blocks_ptr,
    float* __restrict__ out,
    int64_t n
) {
    struct block_q5_1 { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
    const block_q5_1* blocks = (const block_q5_1*)blocks_ptr;

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int64_t block_idx = idx / 32;
    int64_t within = idx % 32;

    const block_q5_1& b = blocks[block_idx];
    float d = __half2float(__ushort_as_half(b.d));
    float m = __half2float(__ushort_as_half(b.m));
    int ql = (b.qs[within >> 1] >> (4 * (within & 1))) & 0xF;
    int qh_bit = (b.qh[within >> 3] >> (within & 7)) & 1;
    int q = ql | (qh_bit << 4);
    out[idx] = d * q + m;
}

void dequantize_row_q5_1(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_q5_1_kernel<<<grid, block, 0, s>>>(d_blocks, d_out, n);
}

// FP16 to FP32 dequant
__global__ void dequant_f16_kernel(const void* __restrict__ f16_ptr, float* __restrict__ out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint16_t* f16 = (const uint16_t*)f16_ptr;
    out[idx] = __half2float(__ushort_as_half(f16[idx]));
}

void dequantize_row_f16(const void* d_f16, float* d_out, int64_t n, void* stream_ptr) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int block = 256;
    int grid = (n + block - 1) / block;
    dequant_f16_kernel<<<grid, block, 0, s>>>(d_f16, d_out, n);
}

// K-quant formats: Complex super-block format
// For now, these fall back to CPU (same as CUDA implementation)
void dequantize_row_q4_k(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    // K-quant dequant on GPU: TODO — uses complex super-block format
    throw std::runtime_error("Q4_K GPU dequant not yet implemented — use CPU fallback");
}

void dequantize_row_q5_k(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    throw std::runtime_error("Q5_K GPU dequant not yet implemented — use CPU fallback");
}

void dequantize_row_q6_k(const void* d_blocks, float* d_out, int64_t n, void* stream_ptr) {
    throw std::runtime_error("Q6_K GPU dequant not yet implemented — use CPU fallback");
}

// ── Generic GEMV with inline dequant on GPU ──
// For quantized types we support on GPU (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32):
// 1. Dequantize the weight matrix to fp32 on GPU
// 2. Use rocBLAS gemv
// For K-quants (Q4_K, Q5_K, Q6_K): fall back to CPU
void gemv_dequant(
    const float* d_x, const void* d_weights,
    float* d_y, int K, int M,
    int ggml_type,
    float* d_scratch,
    void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;

    // Dequantize weight row(s) to fp32 scratch buffer
    int64_t n_elements = (int64_t)M * K;
    switch (ggml_type) {
        case 0: // GGML_TYPE_F32
            // Already fp32, no dequant needed
            gemv_f32(static_cast<const float*>(d_weights), d_x, d_y, M, K, 1.0f, 0.0f, s);
            return;
        case 1: // GGML_TYPE_F16
            dequantize_row_f16(d_weights, d_scratch, n_elements, s);
            break;
        case 2: // GGML_TYPE_Q4_0
            dequantize_row_q4_0(d_weights, d_scratch, n_elements, s);
            break;
        case 3: // GGML_TYPE_Q4_1
            dequantize_row_q4_1(d_weights, d_scratch, n_elements, s);
            break;
        case 6: // GGML_TYPE_Q5_0
            dequantize_row_q5_0(d_weights, d_scratch, n_elements, s);
            break;
        case 7: // GGML_TYPE_Q5_1
            dequantize_row_q5_1(d_weights, d_scratch, n_elements, s);
            break;
        case 8: // GGML_TYPE_Q8_0
            dequantize_row_q8_0(d_weights, d_scratch, n_elements, s);
            break;
        default:
            // K-quants not yet supported on GPU
            throw std::runtime_error("GPU gemv_dequant: unsupported quant type " + std::to_string(ggml_type));
    }

    // Now compute GEMV with dequantized fp32 weights
    gemv_f32(d_scratch, d_x, d_y, M, K, 1.0f, 0.0f, s);
}

// ── Token embedding lookup ──
__global__ void embedding_lookup_kernel(
    const void* embeddings,
    const int* token_ids,
    float* out,
    int seq_len, int hidden_dim, int vocab_size,
    int ggml_type
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * hidden_dim;
    if (idx >= total) return;

    int s = idx / hidden_dim;
    int d = idx % hidden_dim;

    int tok = token_ids[s];
    if (tok < 0 || tok >= vocab_size) {
        out[idx] = 0.0f;
        return;
    }

    // This kernel only handles F32 and F16 embeddings
    if (ggml_type == 0) { // F32
        const float* emb = (const float*)embeddings;
        out[idx] = emb[tok * hidden_dim + d];
    } else if (ggml_type == 1) { // F16
        const uint16_t* emb = (const uint16_t*)embeddings;
        out[idx] = __half2float(__ushort_as_half(emb[tok * hidden_dim + d]));
    }
}

void embedding_lookup(
    const void* d_embeddings,
    const int* d_token_ids,
    float* d_out,
    int seq_len, int hidden_dim, int vocab_size,
    int ggml_type,
    void* stream_ptr
) {
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    int total = seq_len * hidden_dim;
    int block = 256;
    int grid = (total + block - 1) / block;
    embedding_lookup_kernel<<<grid, block, 0, s>>>(
        d_embeddings, d_token_ids, d_out,
        seq_len, hidden_dim, vocab_size, ggml_type
    );
}

// ── MoE top-k (simple version — runs on CPU for now, GPU future) ──
__host__
void moe_top_k(
    const float* d_router_logits,
    int* d_top_indices, float* d_top_weights,
    int n_experts, int k,
    void* stream_ptr
) {
    // For small n_experts (typically 64-128), CPU is faster
    // due to PCIe transfer overhead. Download, compute, upload.
    std::vector<float> logits(n_experts);
    hipStream_t s = stream_ptr ? (hipStream_t)stream_ptr : 0;
    HIP_CHECK(hipMemcpyAsync(logits.data(), d_router_logits,
        n_experts * sizeof(float), hipMemcpyDeviceToHost, s));
    if (s) HIP_CHECK(hipStreamSynchronize(s));

    // Top-k selection
    std::vector<std::pair<float, int>> indexed(n_experts);
    for (int i = 0; i < n_experts; i++) indexed[i] = {logits[i], i};
    std::partial_sort(indexed.begin(), indexed.begin() + k, indexed.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    float sum = 0.0f;
    std::vector<int> top_idx(k);
    std::vector<float> top_w(k);
    for (int i = 0; i < k; i++) {
        top_idx[i] = indexed[i].second;
        top_w[i] = indexed[i].first;
        sum += top_w[i];
    }
    if (sum > 1e-12f) {
        for (int i = 0; i < k; i++) top_w[i] /= sum;
    }

    HIP_CHECK(hipMemcpyAsync(d_top_indices, top_idx.data(),
        k * sizeof(int), hipMemcpyHostToDevice, s));
    HIP_CHECK(hipMemcpyAsync(d_top_weights, top_w.data(),
        k * sizeof(float), hipMemcpyHostToDevice, s));
}

} // namespace hip
} // namespace vibeblade

#endif // VIBEBLADE_USE_ROCM
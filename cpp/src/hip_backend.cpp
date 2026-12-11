// VibeBlade HIP Backend — GPU resource management and weight upload.
// Integrates HIP kernels with VibeBladeFast for AMD GPU acceleration.

#include "hip_backend.h"
#include "hip_kernels.h"
#include "fast_model.h"

#ifdef VIBEBLADE_USE_ROCM

#include <hip/hip_runtime.h>
#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", \
            __FILE__, __LINE__, hipGetErrorString(err)); \
        throw std::runtime_error(hipGetErrorString(err)); \
    } \
} while(0)

namespace vibeblade {
namespace hip {

HipBackend::HipBackend() {}

HipBackend::~HipBackend() {
    reset();
}

void HipBackend::init(const FastConfig& cfg) {
    if (!hip::is_available()) {
        throw std::runtime_error("HIP/ROCm is not available on this system");
    }

    hidden_dim_ = cfg.hidden_dim;
    vocab_size_ = cfg.vocab_size;
    n_layers_ = cfg.n_layers;
    n_heads_ = cfg.n_heads;
    n_kv_heads_ = cfg.n_kv_heads;
    head_dim_ = cfg.head_dim;
    intermediate_dim_ = cfg.intermediate_dim;
    context_length_ = cfg.context_length;
    n_experts_ = cfg.n_experts;

    // Allocate working buffers
    d_x_buf_.alloc(hidden_dim_ * sizeof(float));
    d_hidden_buf_.alloc(hidden_dim_ * sizeof(float));
    d_normed_buf_.alloc(hidden_dim_ * sizeof(float));
    d_logits_buf_.alloc(vocab_size_ * sizeof(float));
    d_dequant_scratch_.alloc(intermediate_dim_ * 4 * sizeof(float)); // Scratch for dequant + GEMV fusion

    // Initialize layer GPU weights containers
    layer_gpu_.resize(n_layers_);

    initialized_ = true;
}

void HipBackend::upload_weights(
    const void* host_token_emb, int emb_type,
    const float* host_output_norm,
    const void* host_output_w, int out_type,
    const std::vector<LayerWeights>& host_layers,
    int hidden_dim, int vocab_size
) {
    if (!initialized_) throw std::runtime_error("HipBackend not initialized");

    // Upload token embeddings
    size_t emb_bytes = (size_t)vocab_size * hidden_dim * sizeof(float); // Simplified
    d_token_emb_ = DeviceBuffer(emb_bytes);
    d_token_emb_.upload(host_token_emb, emb_bytes, stream_.stream);
    emb_type_ = emb_type;

    // Upload output norm (fp32)
    d_output_norm_ = DeviceBuffer(hidden_dim * sizeof(float));
    d_output_norm_.upload(host_output_norm, hidden_dim * sizeof(float), stream_.stream);

    // Upload output projection weights
    size_t out_w_bytes = (size_t)hidden_dim * vocab_size * sizeof(float); // Simplified
    d_output_w_ = DeviceBuffer(out_w_bytes);
    d_output_w_.upload(host_output_w, out_w_bytes, stream_.stream);
    out_type_ = out_type;

    // Upload each layer's weights (simplified — full implementation would match cuda_backend.cpp)
    for (int l = 0; l < n_layers_; l++) {
        const LayerWeights& lw = host_layers[l];
        LayerGPUWeights& lw_gpu = layer_gpu_[l];

        // Upload attention weights (simplified)
        if (lw.attn_q) {
            size_t q_bytes = (size_t)hidden_dim * (n_heads_ * head_dim_) * sizeof(float);
            lw_gpu.q = DeviceBuffer(q_bytes);
            lw_gpu.q.upload(lw.attn_q, q_bytes, stream_.stream);
        }
        // ... (similar for k, v, o, qkv, gate, up, down, MoE weights)

        // Mark as uploaded
        lw_gpu.has_moe = (lw.has_moe > 0);
    }

    stream_.synchronize();
}

void HipBackend::reset() {
    layer_gpu_.clear();
    d_token_emb_.free();
    d_output_norm_.free();
    d_output_w_.free();
    d_kv_k_.clear();
    d_kv_v_.clear();
    d_rope_cos_.free();
    d_rope_sin_.free();
}

void HipBackend::embedding_lookup(
    const int* host_token_ids, int seq_len, float* d_out
) {
    if (!initialized_) throw std::runtime_error("HipBackend not initialized");

    hip::embedding_lookup(
        d_token_emb_.data(),
        host_token_ids,
        d_out,
        seq_len, hidden_dim_, vocab_size_,
        emb_type_,
        stream_.stream
    );
}

void HipBackend::rms_norm(
    const float* d_x, const float* d_weight, float* d_out,
    int rows, int D, float eps
) {
    hip::rms_norm(d_x, d_weight, d_out, rows, D, eps, stream_.stream);
}

void HipBackend::gemv_dequant(
    const float* d_x, const void* d_weights, int type,
    float* d_y, int K, int M
) {
    hip::gemv_dequant(d_x, d_weights, d_y, K, M, type, d_dequant_scratch_, stream_.stream);
}

void HipBackend::apply_rope(
    float* d_QK, int seq_len, int num_heads, int head_dim, bool neox_style
) {
    hip::apply_rope(d_QK, rope_cos_gpu(), rope_sin_gpu(),
        seq_len, num_heads, head_dim, neox_style, stream_.stream);
}

void HipBackend::fused_sdpa(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_O, int M, int N, int d, float scale
) {
    hip::fused_sdpa(d_Q, d_K, d_V, d_O, M, N, d, scale, stream_.stream);
}

void HipBackend::silu_mul(
    const float* d_a, const float* d_b, float* d_out, int N
) {
    hip::silu_mul(d_a, d_b, d_out, N, stream_.stream);
}

void HipBackend::residual_add(
    float* d_out, const float* d_a, const float* d_b, int N
) {
    hip::residual_add(d_out, d_a, d_b, N, stream_.stream);
}

void HipBackend::softmax(float* d_x, int rows, int cols) {
    hip::softmax_f32(d_x, rows, cols, stream_.stream);
}

void HipBackend::moe_top_k(
    const float* d_router_logits,
    int* d_top_indices, float* d_top_weights,
    int n_experts, int k
) {
    hip::moe_top_k(d_router_logits, d_top_indices, d_top_weights, n_experts, k, stream_.stream);
}

void HipBackend::store_kv(int layer, int pos, const float* d_K, const float* d_V, int kv_dim, int seq_len) {
    // Ensure cache buffers exist for this layer
    if ((int)d_kv_k_.size() <= layer) {
        d_kv_k_.resize(n_layers_);
        d_kv_v_.resize(n_layers_);
    }

    // Allocate if first time
    if (!d_kv_k_[layer].valid()) {
        size_t cache_size = (size_t)context_length_ * kv_dim * sizeof(float);
        d_kv_k_[layer].alloc(cache_size);
        d_kv_v_[layer].alloc(cache_size);
    }

    // Copy K, V for this position into cache
    size_t offset_bytes = (size_t)pos * kv_dim * sizeof(float);
    size_t copy_bytes = (size_t)seq_len * kv_dim * sizeof(float);
    hipStream_t s = (hipStream_t)stream_.stream;
    HIP_CHECK(hipMemcpyAsync(
        (char*)d_kv_k_[layer].data() + offset_bytes,
        d_K, copy_bytes, hipMemcpyDeviceToDevice, s
    ));
    HIP_CHECK(hipMemcpyAsync(
        (char*)d_kv_v_[layer].data() + offset_bytes,
        d_V, copy_bytes, hipMemcpyDeviceToDevice, s
    ));
}

void HipBackend::get_kv(int layer, float** d_K_cache, float** d_V_cache) {
    if ((int)d_kv_k_.size() <= layer || !d_kv_k_[layer].valid()) {
        throw std::runtime_error("KV cache not allocated for layer " + std::to_string(layer));
    }
    *d_K_cache = (float*)d_kv_k_[layer].data();
    *d_V_cache = (float*)d_kv_v_[layer].data();
}

void HipBackend::upload_rope_cache(const float* host_cos, const float* host_sin, int seq_len, int head_dim) {
    size_t rope_bytes = (size_t)seq_len * (head_dim / 2) * sizeof(float);
    d_rope_cos_ = DeviceBuffer(rope_bytes);
    d_rope_cos_.upload(host_cos, rope_bytes, stream_.stream);
    d_rope_sin_ = DeviceBuffer(rope_bytes);
    d_rope_sin_.upload(host_sin, rope_bytes, stream_.stream);
    stream_.synchronize();
}

} // namespace hip
} // namespace vibeblade

#endif // VIBEBLADE_USE_ROCM
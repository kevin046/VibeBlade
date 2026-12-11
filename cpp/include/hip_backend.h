#pragma once
// VibeBlade HIP Backend — GPU resource management for AMD GPUs.
// Mirrors cuda_backend.h but uses HIP/rocBLAS instead of CUDA/cuBLAS.

#ifdef VIBEBLADE_USE_ROCM

#include <cstdint>
#include <vector>
#include <string>
#include "hip_kernels.h"

namespace vibeblade {
namespace hip {

// ── Layer GPU Weights ──
struct LayerGPUWeights {
    DeviceBuffer q, k, v, o;
    DeviceBuffer qkv;  // fused QKV (optional)
    DeviceBuffer gate, up, down;
    DeviceBuffer gate_inp;  // MoE router
    DeviceBuffer gate_exps, up_exps, down_exps;  // MoE experts
    DeviceBuffer gate_shexp, up_shexp, down_shexp;  // shared expert
    bool has_fused_qkv = false;
    bool has_moe = false;
    bool has_shared_expert = false;
};

// ── HIP Backend ──
class HipBackend {
public:
    HipBackend();
    ~HipBackend();

    // Initialize backend with model config
    void init(const FastConfig& cfg);

    // Upload all model weights to GPU
    void upload_weights(
        const void* host_token_emb, int emb_type,
        const float* host_output_norm,
        const void* host_output_w, int out_type,
        const std::vector<LayerWeights>& host_layers,
        int hidden_dim, int vocab_size
    );

    // Reset backend (free all GPU memory)
    void reset();

    // ── Kernel wrappers ──
    void embedding_lookup(const int* host_token_ids, int seq_len, float* d_out);
    void rms_norm(const float* d_x, const float* d_weight, float* d_out, int rows, int D, float eps = 1e-5f);
    void gemv_dequant(const float* d_x, const void* d_weights, int type, float* d_y, int K, int M);
    void apply_rope(float* d_QK, int seq_len, int num_heads, int head_dim, bool neox_style = true);
    void fused_sdpa(const float* d_Q, const float* d_K, const float* d_V, float* d_O, int M, int N, int d, float scale);
    void silu_mul(const float* d_a, const float* d_b, float* d_out, int N);
    void residual_add(float* d_out, const float* d_a, const float* d_b, int N);
    void softmax(float* d_x, int rows, int cols);
    void moe_top_k(const float* d_router_logits, int* d_top_indices, float* d_top_weights, int n_experts, int k);

    // ── KV cache ──
    void store_kv(int layer, int pos, const float* d_K, const float* d_V, int kv_dim, int seq_len);
    void get_kv(int layer, float** d_K_cache, float** d_V_cache);

    // ── RoPE cache ──
    void upload_rope_cache(const float* host_cos, const float* host_sin, int seq_len, int head_dim);
    const float* rope_cos_gpu() const { return (const float*)d_rope_cos_.data(); }
    const float* rope_sin_gpu() const { return (const float*)d_rope_sin_.data(); }

    // ── Query ──
    bool initialized() const { return initialized_; }
    int n_layers() const { return n_layers_; }
    int hidden_dim() const { return hidden_dim_; }
    int vocab_size() const { return vocab_size_; }

private:
    HipStream stream_;
    bool initialized_ = false;

    // Model dimensions
    int hidden_dim_ = 0;
    int vocab_size_ = 0;
    int n_layers_ = 0;
    int n_heads_ = 0;
    int n_kv_heads_ = 0;
    int head_dim_ = 0;
    int intermediate_dim_ = 0;
    int context_length_ = 0;
    int n_experts_ = 0;

    // Weight types (ggml_type enums)
    int emb_type_ = 0;
    int out_type_ = 0;

    // GPU buffers
    DeviceBuffer d_token_emb_;
    DeviceBuffer d_output_norm_;
    DeviceBuffer d_output_w_;
    DeviceBuffer d_rope_cos_;
    DeviceBuffer d_rope_sin_;

    // Working buffers
    DeviceBuffer d_x_buf_;
    DeviceBuffer d_hidden_buf_;
    DeviceBuffer d_normed_buf_;
    DeviceBuffer d_logits_buf_;

    // Dequant scratch
    float* d_dequant_scratch_ = nullptr;
    size_t dequant_scratch_bytes_ = 0;

    // Per-layer GPU weights
    std::vector<LayerGPUWeights> layer_gpu_;

    // KV cache (per-layer)
    std::vector<DeviceBuffer> d_kv_k_;
    std::vector<DeviceBuffer> d_kv_v_;
};

} // namespace hip
} // namespace vibeblade

#endif // VIBEBLADE_USE_ROCM
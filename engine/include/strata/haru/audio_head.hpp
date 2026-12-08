// include/strata/haru/audio_head.hpp - Pure C++/CUDA AudioProjector, MeanFlowHead, LmHead, and CPU EmbedTokens.
#pragma once

#include "strata/haru/config.hpp"
#include "strata/haru/safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::haru {

/// AudioProjector: Linear(latent_dim -> H) + bias -> FP32 RMSNorm(1e-6) * w -> Linear(H -> H) + bias.
class AudioProjector {
public:
    AudioProjector() = default;
    ~AudioProjector();
    AudioProjector(const AudioProjector&) = delete;
    AudioProjector& operator=(const AudioProjector&) = delete;

    bool load(const SafeTensorsFile& st, const std::string& prefix, int latent_dim, int hidden, std::string& err);
    void release();

    /// Project raw normalized latents `d_in_f16 [B, D]` -> `d_out_f16 [B, H]` (accumulates into d_out if `add_to_out`).
    bool forward(cublasHandle_t cublas, cudaStream_t stream, const __half* d_in, __half* d_out, int B, bool add_to_out,
                 std::string& err);

    size_t vram_bytes() const { return vram_bytes_; }

private:
    int D_ = 0;
    int H_ = 0;
    __half* d_fc1_w_ = nullptr;    // [H, D]
    __half* d_fc1_b_ = nullptr;    // [H]
    float* d_norm_w_ = nullptr;    // [H] (kept in FP32 for exact RMSNorm)
    __half* d_fc2_w_ = nullptr;    // [H, H]
    __half* d_fc2_b_ = nullptr;    // [H]
    __half* d_scratch_ = nullptr;  // [max_B, H]
    int scratch_cap_ = 0;
    size_t vram_bytes_ = 0;
};

/// 1-step (or N-step) MeanFlowHead MLP in pure CUDA + cuBLAS FP16 (FP32 accumulate), CUDA-graph ready for B=1.
class MeanFlowHead {
public:
    MeanFlowHead() = default;
    ~MeanFlowHead();
    MeanFlowHead(const MeanFlowHead&) = delete;
    MeanFlowHead& operator=(const MeanFlowHead&) = delete;

    /// Load MeanFlowHead weights. `quantize_int8`: -1 = env STRATA_HARU_NON_LM_INT8 (default ON), 0 = FP16, 1 = per-row INT8 FFN.
    bool load(const SafeTensorsFile& st, const HeadConfig& cfg, std::string& err, int quantize_int8 = -1);
    void release();

    /// Run MeanFlow sampling: `d_hidden [B, H]` (FP16) + `d_noise [B, D]` (FP16) -> `d_out [B, D]` (FP32).
    bool sample(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden, const __half* d_noise, float* d_out,
                int B, float guidance_scale, int steps, std::string& err);

    /// Fast B=1 graphed path (captures on first call for a given guidance_scale/steps).
    bool sample_t1(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden, const __half* d_noise,
                   float* d_out, float guidance_scale, int steps, std::string& err);

    bool int8_ffn_enabled() const { return int8_ffn_; }
    size_t vram_bytes() const { return vram_bytes_; }

private:
    struct ScalarEmbedHost {
        std::vector<float> fc1_w;  // [H, 256]
        std::vector<float> fc2_w;  // [H, H]
    };
    struct LayerWeights {
        __half* norm_w = nullptr;      // [H]
        __half* ada_w = nullptr;       // [3H, H] (always FP16)
        __half* gate_w = nullptr;      // [FFN, H] (FP16 mode)
        __half* up_w = nullptr;        // [FFN, H] (FP16 mode)
        __half* down_w = nullptr;      // [H, FFN] (FP16 mode)
        int8_t* gate_i8 = nullptr;     // [FFN, H] (per-row INT8 mode)
        __half* gate_scale = nullptr;  // [FFN] FP16 row scale
        int8_t* up_i8 = nullptr;       // [FFN, H] (per-row INT8 mode)
        __half* up_scale = nullptr;    // [FFN] FP16 row scale
        int8_t* down_i8 = nullptr;     // [H, FFN] (per-row INT8 mode)
        __half* down_scale = nullptr;  // [H] FP16 row scale
    };

    bool ensure_scalar_cache(float t, float h, float guidance_scale, cudaStream_t stream, std::string& err);
    bool ensure_workspace(int B, std::string& err);
    bool run_step_body(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden, const __half* d_noise,
                       float* d_out, int B, float h_step, std::string& err);

    HeadConfig cfg_;
    int H_ = 0;
    int D_ = 0;
    int FFN_ = 0;
    bool int8_ffn_ = false;

    __half* d_latent_proj_w_ = nullptr;  // [H, D]
    __half* d_cond_proj_w_ = nullptr;    // [H, H]
    std::vector<LayerWeights> layers_;
    __half* d_final_ada_w_ = nullptr;    // [2H, H]
    __half* d_final_proj_w_ = nullptr;   // [D, H]

    ScalarEmbedHost t_embed_, dt_embed_, h_embed_, omega_embed_;
    __half* d_scalar_sum_ = nullptr;     // [H]
    float cached_t_ = -1.0f;
    float cached_h_ = -1.0f;
    float cached_guidance_ = -1.0f;

    // Reusable workspace buffers
    int ws_cap_ = 0;
    __half* d_cond_ = nullptr;      // [B, H]
    __half* d_c_ = nullptr;         // [B, H]
    float* d_x_ = nullptr;          // [B, H] FP32 residual stream (prevents FP16 >65504 overflow in Layer 3)
    __half* d_ada_ = nullptr;       // [B, 3H]
    __half* d_h_ = nullptr;         // [B, H]
    __half* d_gate_ = nullptr;      // [B, FFN]
    __half* d_up_ = nullptr;        // [B, FFN]
    __half* d_ffn_out_ = nullptr;   // [B, H]
    __half* d_vel_ = nullptr;       // [B, D]
    __half* d_z_cur_ = nullptr;     // [B, D] multi-step Euler state

    // B=1 CUDA Graph state
    __half* d_g_hidden_ = nullptr;  // [H]
    __half* d_g_noise_ = nullptr;   // [D]
    float* d_g_out_ = nullptr;      // [D]
    cudaGraphExec_t graph_exec_ = nullptr;
    float graph_guidance_ = -1.0f;
    int graph_steps_ = -1;

    size_t vram_bytes_ = 0;
};

/// CPU-resident token embedding table (`token_embd.weight` from GGUF, FP16) + GPU `lm_head` (`output.weight`, FP16 or INT8).
class TextIOHead {
public:
    TextIOHead() = default;
    ~TextIOHead();
    TextIOHead(const TextIOHead&) = delete;
    TextIOHead& operator=(const TextIOHead&) = delete;

    /// Load `token_embd.weight` (to CPU FP16) and `output.weight` (to GPU FP16 or per-row INT8) from GGUF.
    bool load_from_gguf(const std::string& gguf_path, int vocab_size, int hidden_size,
                        const std::vector<int>& fp32_row_ids, bool quantize_int8, std::string& err);
    void release();

    /// Look up `token_id` on CPU and copy `[H]` FP16 to `d_out_f16` asynchronously via pinned buffer.
    bool embed_token(int token_id, __half* d_out_f16, cudaStream_t stream, std::string& err);

    /// Gather `count` token embeddings `[count, H]` FP16 on CPU and upload in one race-free H2D transfer.
    bool embed_tokens(const int* token_ids, int count, __half* d_out_f16, cudaStream_t stream, std::string& err);

    /// Compute full text logits `d_logits_f32 [vocab_size]` from `d_hidden_f16 [H]`.
    bool compute_logits(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden_f16, float* d_logits_f32,
                        std::string& err);

    /// Exact FP32 dot product for preserved stream-control tokens (e.g. PAD, EOP, EOS).
    bool compute_fp32_stream_logits(cudaStream_t stream, const __half* d_hidden_f16, float* d_out_f32,
                                    std::string& err);

    int vocab_size() const { return V_; }
    int hidden_size() const { return H_; }
    int num_fp32_rows() const { return static_cast<int>(fp32_ids_.size()); }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return embed_f16_.size() * sizeof(uint16_t); }

private:
    int V_ = 0;
    int H_ = 0;
    bool int8_mode_ = false;
    std::vector<uint16_t> embed_f16_;  // [V, H] on host RAM
    __half* h_embed_pin_ = nullptr;    // [embed_pin_cap_ * H] pinned host staging
    int embed_pin_cap_ = 0;            // capacity in tokens (slot 0 reserved for async T=1 embed_token)

    // GPU lm_head (FP16 mode)
    __half* d_lm_head_f16_ = nullptr;  // [V, H]

    // GPU lm_head (INT8 per-row fused GEMV mode — zero temp dequant buffer)
    int8_t* d_lm_head_i8_ = nullptr;   // [V, H]
    float* d_lm_head_scale_ = nullptr; // [V]

    // Preserved FP32 rows for PAD/EOP/EOS
    std::vector<int> fp32_ids_;
    float* d_fp32_rows_ = nullptr;     // [num_fp32, H]

    // Scratch FP16 logits for FP16->FP32 conversion
    __half* d_logits_f16_ = nullptr;   // [V]
    size_t vram_bytes_ = 0;
};

}  // namespace strata::haru

// include/strata/haru/vibevoice_codec.hpp - Pure C++/CUDA VibeVoice causal acoustic codec (24 kHz <-> 64-dim @ 7.5 Hz).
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

/// Pure C++/CUDA VibeVoice acoustic codec (zero PyTorch, zero cuDNN; TensorCore FP16 cuBLAS + custom CUDA kernels).
class VibeVoiceCodec {
public:
    VibeVoiceCodec() = default;
    ~VibeVoiceCodec();
    VibeVoiceCodec(const VibeVoiceCodec&) = delete;
    VibeVoiceCodec& operator=(const VibeVoiceCodec&) = delete;

    /// Load VibeVoiceCodec weights. `quantize_int8`: -1 = env STRATA_HARU_NON_LM_INT8 (default ON), 0 = FP16, 1 = per-row INT8 Stage 5-6 FFN.
    bool load(const SafeTensorsFile& st, const CodecConfig& cfg, std::string& err, int quantize_int8 = -1);
    void release();

    /// Zero all encoder and decoder causal states (call when starting a new conversation/clip).
    bool reset_states(cudaStream_t stream, std::string& err);
    bool reset_encoder_state(cudaStream_t stream, std::string& err);
    bool reset_decoder_state(cudaStream_t stream, std::string& err);

    /// Encode arbitrary-length 24 kHz host audio `audio[n_samples]` in 8s (60-frame) chunks -> `latents[n_frames * D]`.
    /// Resets encoder state before encoding.
    bool encode_clip_host(cublasHandle_t cublas, cudaStream_t stream, const float* audio, int n_samples,
                          std::vector<float>& out_latents, int chunk_frames, std::string& err);

    /// Streaming 1-frame encode (3200 samples FP32 on GPU -> 64-dim raw latent FP32 on GPU). Uses CUDA Graph!
    bool encode_frame_t1(cublasHandle_t cublas, cudaStream_t stream, const float* d_audio_3200, float* d_latent_out,
                         std::string& err);

    /// Streaming 1-frame decode (64-dim raw latent FP32 on GPU -> 3200 samples FP32 on GPU). Uses CUDA Graph!
    bool decode_frame_t1(cublasHandle_t cublas, cudaStream_t stream, const float* d_latent_in, float* d_audio_3200,
                         std::string& err);

    /// Multi-frame decode (`n_frames` latents FP32 on GPU -> `n_frames * 3200` samples FP32 on GPU).
    bool decode_frames(cublasHandle_t cublas, cudaStream_t stream, const float* d_latents, int n_frames,
                       float* d_audio_out, std::string& err);

    float latent_scale() const { return latent_scale_; }
    float latent_bias() const { return latent_bias_; }
    int latent_dim() const { return cfg_.latent_dim; }
    int frame_samples() const { return frame_samples_; }
    bool int8_ffn_enabled() const { return int8_ffn_; }
    size_t vram_bytes() const { return vram_bytes_; }

private:
    struct Conv1dLayer {
        int c_in = 0;
        int c_out = 0;
        int kernel = 0;
        int stride = 0;
        int context = 0;  // kernel - stride
        __half* w_mat = nullptr;  // [c_out, kernel * c_in]
        __half* bias = nullptr;   // [c_out]
        __half* state = nullptr;  // [context, c_in]
    };

    struct ConvT1dLayer {
        int c_in = 0;
        int c_out = 0;
        int stride = 0;
        __half* w_mat = nullptr;  // [2 * stride * c_out, c_in]
        __half* bias = nullptr;   // [c_out]
        __half* state = nullptr;  // [stride, c_out]
    };

    struct BlockLayer {
        int dim = 0;
        bool ffn_int8 = false;
        float* norm_w = nullptr;      // [dim] FP32
        __half* dw_w = nullptr;       // [7, dim] transposed from [dim, 1, 7] for coalesced access
        __half* dw_b = nullptr;       // [dim]
        __half* gamma = nullptr;      // [dim]
        float* ffn_norm_w = nullptr;  // [dim] FP32
        __half* fc1_w = nullptr;      // [4*dim, dim] (FP16 mode)
        int8_t* fc1_i8 = nullptr;     // [4*dim, dim] (per-row INT8 mode, Stage 5-6)
        __half* fc1_scale = nullptr;  // [4*dim] FP16 row scale
        __half* fc1_b = nullptr;      // [4*dim]
        __half* fc2_w = nullptr;      // [dim, 4*dim] (FP16 mode)
        int8_t* fc2_i8 = nullptr;     // [dim, 4*dim] (per-row INT8 mode, Stage 5-6)
        __half* fc2_scale = nullptr;  // [dim] FP16 row scale
        __half* fc2_b = nullptr;      // [dim]
        __half* ffn_gamma = nullptr;  // [dim]
        __half* state = nullptr;      // [6, dim]
    };

    bool ensure_workspace(int max_frames, std::string& err);
    bool run_encoder_body(cublasHandle_t cublas, cudaStream_t stream, const float* d_audio, int n_frames,
                          float* d_latent_out, std::string& err);
    bool run_decoder_body(cublasHandle_t cublas, cudaStream_t stream, const float* d_latents, int n_frames,
                          float* d_audio_out, std::string& err);

    bool run_conv1d(cublasHandle_t cublas, cudaStream_t stream, Conv1dLayer& L, const __half* d_in, int T_in,
                    __half* d_out, int& T_out, std::string& err);
    bool run_convt1d(cublasHandle_t cublas, cudaStream_t stream, ConvT1dLayer& L, const __half* d_in, int T_in,
                     __half* d_out, int& T_out, std::string& err);
    bool run_block(cublasHandle_t cublas, cudaStream_t stream, BlockLayer& B, __half* d_x, int T, std::string& err);

    CodecConfig cfg_;
    int frame_samples_ = 3200;
    float latent_scale_ = 1.0f;
    float latent_bias_ = 0.0f;
    bool int8_ffn_ = false;

    // Encoder layers
    Conv1dLayer enc_stem_;
    std::vector<Conv1dLayer> enc_down_;
    std::vector<std::vector<BlockLayer>> enc_stages_;
    Conv1dLayer enc_head_;

    // Decoder layers
    Conv1dLayer dec_stem_;
    std::vector<ConvT1dLayer> dec_up_;
    std::vector<std::vector<BlockLayer>> dec_stages_;
    Conv1dLayer dec_head_;

    // Ping-pong & scratch workspace (channels-last [T, C])
    int ws_max_frames_ = 0;
    __half* d_buf_a_ = nullptr;
    __half* d_buf_b_ = nullptr;
    __half* d_norm_ = nullptr;
    __half* d_im2col_ = nullptr;
    __half* d_ffn_ = nullptr;
    __half* d_state_tmp_ = nullptr;
    size_t ws_buf_elems_ = 0;

    // B=1 (T=1 frame) CUDA Graphs
    float* d_g_enc_in_ = nullptr;   // [3200]
    float* d_g_enc_out_ = nullptr;  // [64]
    float* d_g_dec_in_ = nullptr;   // [64]
    float* d_g_dec_out_ = nullptr;  // [3200]
    cudaGraphExec_t enc_graph_ = nullptr;
    cudaGraphExec_t dec_graph_ = nullptr;

    size_t vram_bytes_ = 0;
};

}  // namespace strata::haru

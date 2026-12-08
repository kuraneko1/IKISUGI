// include/strata/haru/haru_engine.hpp - Full standalone PyTorch-zero Haru full-duplex C++/CUDA engine.
#pragma once

#include "strata/haru/audio_head.hpp"
#include "strata/haru/config.hpp"
#include "strata/haru/device_policy.hpp"
#include "strata/haru/sampler.hpp"
#include "strata/haru/vibevoice_codec.hpp"
#include "strata/qwen35/engine.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::haru {

struct EngineOptions {
    std::string model_dir;          // Directory containing config.json, codec.safetensors, <quant>/*.gguf
    std::string quant = "NVFP4";    // "NVFP4" or "IQ2_S-IQ4_XS"
    int device = -1;                // -1 = auto (most free VRAM)
    int peer_device = -2;           // -2 = auto P2P peer, -1 = force single GPU, >=0 = explicit peer
    int threads = 0;                // 0 = engine auto
    int context = 32768;
    int batch = 512;
    bool lm_head_int8 = false;
    int host_topk = 0;              // 0 = config/STRATA_HOST_TOPK (default 8 = disabled), 1..8 = explicit override
    double reserve_gib = 0.5;
};

struct FrameResult {
    std::vector<float> audio;  // 3200 samples @ 24 kHz
    int token = 0;
    int index = 0;
    double total_ms = 0.0;
    double enc_ms = 0.0;
    double lm_ms = 0.0;
    double post_ms = 0.0;
    double dec_ms = 0.0;
};

/// Complete zero-PyTorch Haru full-duplex engine (Codec + AudioProjectors + MeanFlowHead + TextIOHead + Strata LM).
class HaruEngine {
public:
    HaruEngine() = default;
    ~HaruEngine();
    HaruEngine(const HaruEngine&) = delete;
    HaruEngine& operator=(const HaruEngine&) = delete;

    bool init(const EngineOptions& opts, std::string& err);
    void close();

    /// Start a new conversation with pre-tokenized system prompt IDs and optional 24 kHz mono reference clip.
    bool start(const std::vector<int>& prompt_token_ids, const float* ref_audio, int ref_samples, bool speak_first,
               uint64_t seed, float guidance_scale, const SampleConfig& sample_cfg, FrameResult& out_frame0,
               std::string& err, bool has_seed = true);

    /// Step one 133 ms frame (3200 float32 samples @ 24 kHz in -> 3200 float32 samples + text token out).
    bool step(const float* user_audio_3200, FrameResult& out_frame, std::string& err);

    const HaruConfig& config() const { return cfg_; }
    const TopologyPlan& topology() const { return topo_; }
    bool session_active() const { return session_active_; }
    bool context_exhausted() const { return pos_ >= opts_.context; }

private:
    bool emit_from_hidden(const __half* d_hidden_f16, FrameResult& out, double enc_ms, double lm_ms,
                          std::string& err);
    void sample_latent_cpu(const float* mean, float* out_sampled);

    EngineOptions opts_;
    HaruConfig cfg_;
    TopologyPlan topo_;

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;

    // Non-LM modules (loaded first so LM auto-placement sees exact remaining free VRAM)
    VibeVoiceCodec codec_;
    AudioProjector user_proj_;
    AudioProjector model_proj_;
    MeanFlowHead mf_head_;
    TextIOHead text_io_;

    // LM backbone (Strata qwen35 CUDA engine)
    strata::qwen35::HaruBridgeSession* lm_ = nullptr;

    // Session state
    bool session_active_ = false;
    std::vector<int> stream_ids_;
    SampleConfig sample_cfg_;
    float guidance_scale_ = 1.5f;
    std::mt19937_64 rng_;
    std::unique_ptr<DryState> dry_;
    int pos_ = 0;
    int frame_index_ = 0;
    int last_token_ = 0;
    int force_text_ = 0;
    std::vector<float> last_model_latent_;  // [D] unscaled

    // Persistent GPU scratch for T=1 streaming
    float* d_user_aud_ = nullptr;        // [3200]
    float* d_model_aud_ = nullptr;       // [3200]
    float* d_user_lat_f32_ = nullptr;    // [D]
    float* d_model_lat_f32_ = nullptr;   // [D]
    __half* d_user_lat_f16_ = nullptr;   // [D]
    __half* d_model_lat_f16_ = nullptr;  // [D]
    __half* d_emb_f16_ = nullptr;        // [H]
    __half* d_hidden_f16_ = nullptr;     // [H]
    __half* d_noise_f16_ = nullptr;      // [D]
    float* d_mf_out_f32_ = nullptr;      // [D]
    float* d_logits_f32_ = nullptr;      // [V]
    float* d_stream_logits_ = nullptr;   // [stream_ids_.size()]

    // Persistent pinned host staging buffers (zero pageable async DMA, true aux_stream_ || stream_ overlap)
    float* h_logits_pin_ = nullptr;         // [V]
    float* h_stream_logits_pin_ = nullptr;  // [4]
    float* h_user_aud_pin_ = nullptr;       // [F]
    float* h_user_lat_pin_ = nullptr;       // [D]
    __half* h_step_lat_pin_ = nullptr;      // [2 * D] (model_lat, user_lat)
    __half* h_noise_pin_ = nullptr;         // [D]
    float* h_norm_lat_pin_ = nullptr;       // [D]
    float* h_model_lat_pin_ = nullptr;      // [D]
    float* h_model_aud_pin_ = nullptr;      // [F]
    __half* h_prefill_lat_pin_ = nullptr;   // [opts_.batch * D]

    struct PromptHiddenCacheEntry {
        std::string key;
        int pos = 0;
        std::vector<uint16_t> hidden_f16;
    };
    std::deque<PromptHiddenCacheEntry> prompt_hidden_cache_;
};

}  // namespace strata::haru

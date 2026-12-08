// src/haru/haru_engine.cpp - Full standalone PyTorch-zero Haru full-duplex C++/CUDA engine.
#include "strata/haru/haru_engine.hpp"

#include "strata/haru/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace strata::haru {

namespace {

#define HARU_ENGINE_CK(expr, err_str)                                                        \
    do {                                                                                     \
        cudaError_t _e = (expr);                                                             \
        if (_e != cudaSuccess) {                                                             \
            (err_str) = std::string(#expr) + " failed: " + cudaGetErrorString(_e);           \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

void set_env_str(const char* k, const std::string& v) {
#if defined(_WIN32)
    _putenv_s(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}

bool find_single_file(const fs::path& dir, const std::string& suffix, std::string& out, std::string& err) {
    std::vector<std::string> found;
    if (fs::is_directory(dir)) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                found.push_back(entry.path().string());
            }
        }
    }
    std::sort(found.begin(), found.end());
    if (found.empty()) {
        err = "no file ending with '" + suffix + "' in " + dir.string();
        return false;
    }
    out = found.front();
    return true;
}

constexpr double kMaxReferenceSeconds = 180.0;
constexpr size_t kMaxPromptSnapshots = 4;

std::string make_prompt_cache_key(const std::vector<int>& prompt_token_ids, const float* ref_audio, int ref_samples,
                                  bool speak_first) {
    auto mix64 = [](uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x243f6a8885a308d3ULL;
    auto feed_bytes = [&](const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h1 ^= p[i];
            h1 *= 1099511628211ULL;
            h2 = mix64(h2 ^ (static_cast<uint64_t>(p[i]) + (i * 0x9e3779b97f4a7c15ULL)));
        }
    };
    const uint64_t n_tok = static_cast<uint64_t>(prompt_token_ids.size());
    const uint64_t n_ref = static_cast<uint64_t>(std::max(0, ref_samples));
    const uint8_t sf = speak_first ? 1 : 0;
    feed_bytes(&n_tok, sizeof(n_tok));
    if (!prompt_token_ids.empty()) feed_bytes(prompt_token_ids.data(), prompt_token_ids.size() * sizeof(int));
    feed_bytes(&n_ref, sizeof(n_ref));
    if (ref_audio && ref_samples > 0) feed_bytes(ref_audio, static_cast<size_t>(ref_samples) * sizeof(float));
    feed_bytes(&sf, sizeof(sf));
    char buf[96];
    std::snprintf(buf, sizeof(buf), "p%llu_r%llu_s%u_%016llx%016llx",
                  static_cast<unsigned long long>(n_tok), static_cast<unsigned long long>(n_ref),
                  static_cast<unsigned int>(sf), static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

}  // namespace

HaruEngine::~HaruEngine() { close(); }

void HaruEngine::close() {
    session_active_ = false;
    prompt_hidden_cache_.clear();
    if (lm_ || stream_ || aux_stream_ || cublas_) {
        cudaSetDevice(topo_.main_device);
    }
    if (aux_stream_) cudaStreamSynchronize(aux_stream_);
    if (stream_) cudaStreamSynchronize(stream_);

    if (lm_) {
        strata::qwen35::haru_session_close(lm_);
        lm_ = nullptr;
    }
    codec_.release();
    user_proj_.release();
    model_proj_.release();
    mf_head_.release();
    text_io_.release();

    auto free_f = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_h = [](__half*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_pin_f = [](float*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    auto free_pin_h = [](__half*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };

    free_f(d_user_aud_);
    free_f(d_model_aud_);
    free_f(d_user_lat_f32_);
    free_f(d_model_lat_f32_);
    free_h(d_user_lat_f16_);
    free_h(d_model_lat_f16_);
    free_h(d_emb_f16_);
    free_h(d_hidden_f16_);
    free_h(d_noise_f16_);
    free_f(d_mf_out_f32_);
    free_f(d_logits_f32_);
    free_f(d_stream_logits_);

    free_pin_f(h_logits_pin_);
    free_pin_f(h_stream_logits_pin_);
    free_pin_f(h_user_aud_pin_);
    free_pin_f(h_user_lat_pin_);
    free_pin_h(h_step_lat_pin_);
    free_pin_h(h_noise_pin_);
    free_pin_f(h_norm_lat_pin_);
    free_pin_f(h_model_lat_pin_);
    free_pin_f(h_model_aud_pin_);
    free_pin_h(h_prefill_lat_pin_);

    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (aux_stream_) { cudaStreamDestroy(aux_stream_); aux_stream_ = nullptr; }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    stream_ids_.clear();
}

bool HaruEngine::init(const EngineOptions& opts, std::string& err) {
    close();
    struct InitRollback {
        HaruEngine* self;
        bool ok = false;
        ~InitRollback() {
            if (!ok) self->close();
        }
    } rollback{this, false};

    opts_ = opts;
    opts_.context = std::max(64, opts.context > 0 ? opts.context : 32768);
    opts_.batch = std::max(8, std::min(opts.batch > 0 ? opts.batch : 512, 4096));

    if (!probe_topology(opts.device, opts.peer_device, topo_, err)) return false;
    HARU_ENGINE_CK(cudaSetDevice(topo_.main_device), err);

    const fs::path root(opts.model_dir);
    if (!load_haru_config((root / "config.json").string(), cfg_, err)) return false;
    if (opts.host_topk >= 1 && opts.host_topk <= 8) cfg_.host_topk = opts.host_topk;

    const fs::path quant_dir = fs::is_directory(root / opts.quant) ? (root / opts.quant) : root;
    std::string audio_st_path, gguf_path;
    if (!find_single_file(quant_dir, "-audio.safetensors", audio_st_path, err)) return false;
    if (!find_single_file(quant_dir, ".gguf", gguf_path, err)) return false;
    const std::string codec_st_path = (root / "codec.safetensors").string();

    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed";
        return false;
    }
    if (cudaStreamCreate(&stream_) != cudaSuccess ||
        cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cudaStreamCreate/cudaEventCreate failed";
        return false;
    }

    // 1. Load non-LM modules onto main_device FIRST (scoped so SafeTensors mmaps unmap before 44 GiB LM host load).
    {
        SafeTensorsFile codec_st, audio_st;
        if (!codec_st.open(codec_st_path, err)) return false;
        if (!audio_st.open(audio_st_path, err)) return false;

        if (!codec_.load(codec_st, cfg_.codec, err)) return false;
        if (!user_proj_.load(audio_st, "user_audio_proj", cfg_.latent_dim, cfg_.hidden_size(), err)) return false;
        if (!model_proj_.load(audio_st, "model_audio_proj", cfg_.latent_dim, cfg_.hidden_size(), err)) return false;
        if (!mf_head_.load(audio_st, cfg_.head, err)) return false;
    }

    const int H = cfg_.hidden_size();
    const int D = cfg_.latent_dim;
    const int F = cfg_.frame_samples;
    const int V = cfg_.lm.vocab_size;

    // Match official DuplexSession._stream_ids = [pad_id, eop_id], validated against [0, V).
    stream_ids_.clear();
    for (int sid : {cfg_.pad_token_id, cfg_.eop_token_id}) {
        if (sid >= 0 && sid < V &&
            std::find(stream_ids_.begin(), stream_ids_.end(), sid) == stream_ids_.end()) {
            stream_ids_.push_back(sid);
        }
    }
    if (!text_io_.load_from_gguf(gguf_path, V, H, stream_ids_, opts.lm_head_int8, err)) return false;

    const size_t n_stream = std::max<size_t>(1, stream_ids_.size());
    if (cudaMalloc(&d_user_aud_, (size_t)F * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_model_aud_, (size_t)F * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_user_lat_f32_, (size_t)D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_model_lat_f32_, (size_t)D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_user_lat_f16_, (size_t)D * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_model_lat_f16_, (size_t)D * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_emb_f16_, (size_t)H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_hidden_f16_, (size_t)H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_noise_f16_, (size_t)D * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_mf_out_f32_, (size_t)D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_logits_f32_, (size_t)V * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_stream_logits_, n_stream * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc(&h_logits_pin_, (size_t)V * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_stream_logits_pin_, std::max<size_t>(4, n_stream) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_user_aud_pin_, (size_t)F * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_user_lat_pin_, (size_t)D * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_step_lat_pin_, (size_t)2 * D * sizeof(__half), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_noise_pin_, (size_t)D * sizeof(__half), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_norm_lat_pin_, (size_t)D * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_model_lat_pin_, (size_t)D * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_model_aud_pin_, (size_t)F * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_prefill_lat_pin_, (size_t)opts_.batch * (size_t)D * sizeof(__half), cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaMalloc/cudaHostAlloc failed for HaruEngine streaming buffers";
        return false;
    }
    last_model_latent_.assign(static_cast<size_t>(D), 0.0f);

    int main_idx = 0;
    for (size_t gi = 0; gi < topo_.gpus.size(); ++gi) {
        if (topo_.gpus[gi].device_id == topo_.main_device) {
            main_idx = static_cast<int>(gi);
            break;
        }
    }
    const size_t non_lm_vram = codec_.vram_bytes() + user_proj_.vram_bytes() + model_proj_.vram_bytes() +
                               mf_head_.vram_bytes() + text_io_.vram_bytes();
    std::fprintf(stderr,
                 "[strata-haru] Non-LM modules loaded on GPU %d (%s, sm_%d, policy=%s): %.2f GiB VRAM "
                 "(Codec %.2f + MeanFlow %.2f + Proj %.2f + TextIO %.2f), CPU embed %.2f GiB\n",
                 topo_.main_device, topo_.gpus[(size_t)main_idx].name.c_str(),
                 topo_.gpus[(size_t)main_idx].sm_version(), format_arch_policy(topo_.policy).c_str(),
                 (double)non_lm_vram / (1 << 30),
                 (double)codec_.vram_bytes() / (1 << 30), (double)mf_head_.vram_bytes() / (1 << 30),
                 (double)(user_proj_.vram_bytes() + model_proj_.vram_bytes()) / (1 << 30),
                 (double)text_io_.vram_bytes() / (1 << 30), (double)text_io_.host_bytes() / (1 << 30));

    // 2. Open Strata LM backbone in standalone (zero-PyTorch-reserve) mode.
    set_env_str("STRATA_HARU_STANDALONE", "1");
    set_env_str("STRATA_HARU_DEVICE", std::to_string(topo_.main_device));
    set_env_str("STRATA_HARU_PEER_DEVICE", std::to_string(topo_.peer_device));
    set_env_str("STRATA_HARU_RESERVE_GIB", std::to_string(opts_.reserve_gib));
    if (topo_.peer_device >= 0) {
        set_env_str("STRATA_HARU_PEER_RESERVE_GIB", std::to_string(opts_.reserve_gib));
    }
    if (topo_.policy.recommended_gpu_layers > 0 && std::getenv("STRATA_HARU_GPU_LAYERS") == nullptr) {
        set_env_str("STRATA_HARU_GPU_LAYERS", std::to_string(topo_.policy.recommended_gpu_layers));
    }
    if (topo_.use_uma_zero_copy) {
        set_env_str("STRATA_HARU_UMA_ZERO_COPY", "1");
    }
    if (opts_.threads > 0) set_env_str("STRATA_HARU_THREADS", std::to_string(opts_.threads));
    set_env_str("STRATA_HOST_TOPK", std::to_string(cfg_.host_topk));
    if (cfg_.host_topk < 8) {
        std::fprintf(stderr, "[strata-haru] Adaptive Host Top-K enabled: K=%d (prefill & last 4 layers forced K=8)\n",
                     cfg_.host_topk);
    }

    lm_ = strata::qwen35::haru_session_open(gguf_path.c_str(), opts_.threads, opts_.context, opts_.batch, 0, err);
    if (!lm_) return false;
    rollback.ok = true;
    return true;
}

void HaruEngine::sample_latent_cpu(const float* mean, float* out_sampled) {
    const int D = cfg_.latent_dim;
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    const float scale = norm01(rng_) * (cfg_.codec.latent_std / 0.8f);
    for (int i = 0; i < D; ++i) out_sampled[i] = mean[i] + scale * norm01(rng_);
}

bool HaruEngine::start(const std::vector<int>& prompt_token_ids, const float* ref_audio, int ref_samples,
                       bool speak_first, uint64_t seed, float guidance_scale, const SampleConfig& sample_cfg,
                       FrameResult& out_frame0, std::string& err, bool has_seed) {
    if (!lm_) {
        err = "HaruEngine is not initialized";
        return false;
    }
    session_active_ = false;
    pos_ = 0;
    frame_index_ = 0;
    const auto t_start = std::chrono::steady_clock::now();
    HARU_ENGINE_CK(cudaSetDevice(topo_.main_device), err);

    sample_cfg_ = sample_cfg;
    guidance_scale_ = (guidance_scale > 0.0f) ? guidance_scale : cfg_.head.guidance_scale;
    if (has_seed) {
        rng_.seed(seed);
    } else {
        std::random_device rd;
        const uint64_t rseed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        rng_.seed(rseed);
    }
    force_text_ = speak_first ? 1 : 0;

    std::unordered_set<int> exempt;
    for (int id : {cfg_.pad_token_id, cfg_.eop_token_id, cfg_.lm.eos_token_id}) {
        if (id >= 0 && id < cfg_.lm.vocab_size) exempt.insert(id);
    }
    dry_ = std::make_unique<DryState>(sample_cfg_.dry, exempt);

    strata::qwen35::haru_session_reset(lm_);
    if (!codec_.reset_states(stream_, err)) return false;

    // Trim reference audio to trailing 180.0 s (reference[-limit:]), matching official DuplexSession.
    if (ref_audio && ref_samples > 0) {
        const int max_ref_samples = static_cast<int>(kMaxReferenceSeconds * static_cast<double>(cfg_.sample_rate));
        if (max_ref_samples > 0 && ref_samples > max_ref_samples) {
            ref_audio += (ref_samples - max_ref_samples);
            ref_samples = max_ref_samples;
        }
    }

    const int D = cfg_.latent_dim;
    const int H = cfg_.hidden_size();
    const int F = cfg_.frame_samples;
    const std::string cache_key = make_prompt_cache_key(prompt_token_ids, ref_audio, ref_samples, speak_first);

    for (auto it = prompt_hidden_cache_.begin(); it != prompt_hidden_cache_.end(); ++it) {
        if (it->key == cache_key && it->hidden_f16.size() == static_cast<size_t>(H)) {
            std::string snap_err;
            const int rc = strata::qwen35::haru_session_snapshot_restore(lm_, cache_key.c_str(), snap_err);
            if (rc == 0) {
                if (it != prompt_hidden_cache_.begin()) {
                    PromptHiddenCacheEntry tmp = std::move(*it);
                    prompt_hidden_cache_.erase(it);
                    prompt_hidden_cache_.push_front(std::move(tmp));
                }
                const PromptHiddenCacheEntry& hit = prompt_hidden_cache_.front();
                HARU_ENGINE_CK(cudaMemcpyAsync(d_hidden_f16_, hit.hidden_f16.data(), (size_t)H * sizeof(__half),
                                               cudaMemcpyHostToDevice, stream_),
                               err);
                HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
                pos_ = hit.pos;
                frame_index_ = 0;
                const double restore_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                std::fprintf(stderr, "[strata-haru] prompt snapshot HIT (pos=%d, %.1f ms)\n", pos_, restore_ms);
                if (!emit_from_hidden(d_hidden_f16_, out_frame0, 0.0, restore_ms, err)) return false;
                session_active_ = true;
                return true;
            }
            if (rc < 0 && !snap_err.empty()) {
                std::fprintf(stderr, "[strata-haru] prompt snapshot restore warning: %s\n", snap_err.c_str());
            }
            prompt_hidden_cache_.erase(it);
            break;
        }
    }

    // Encode voice reference (if provided) in 8s chunks
    std::vector<float> ref_means;
    if (ref_audio && ref_samples > 0) {
        if (!codec_.encode_clip_host(cublas_, stream_, ref_audio, ref_samples, ref_means, 60, err)) return false;
        if (!codec_.reset_encoder_state(stream_, err)) return false;
    }
    const int n_ref = static_cast<int>(ref_means.size()) / D;

    // Official VibeVoiceCodec.sample(): one clip-level scale * (latent_std / 0.8) * noise
    std::vector<float> ref_latents(ref_means.size());
    if (n_ref > 0) {
        std::normal_distribution<float> norm01(0.0f, 1.0f);
        const float scale = norm01(rng_) * (cfg_.codec.latent_std / 0.8f);
        for (size_t i = 0; i < ref_means.size(); ++i) {
            ref_latents[i] = ref_means[i] + scale * norm01(rng_);
        }
    }

    // Assemble prompt token sequence: [system_prompt_ids] + [PAD*(n_ref-1), EOP] + ([PAD, EOP] if speak_first)
    std::vector<int> tokens = prompt_token_ids;
    const int n_card = static_cast<int>(tokens.size());
    if (n_ref > 0) {
        for (int i = 0; i < n_ref - 1; ++i) tokens.push_back(cfg_.pad_token_id);
        tokens.push_back(cfg_.eop_token_id);
    }
    int n_grid = 0;
    if (speak_first) {
        tokens.push_back(cfg_.pad_token_id);
        tokens.push_back(cfg_.eop_token_id);
        n_grid = 2;
    } else if (tokens.empty()) {
        tokens.push_back(cfg_.pad_token_id);
        n_grid = 1;
    }

    const int n_total = static_cast<int>(tokens.size());
    if (n_total <= 0 || n_total >= opts_.context) {
        err = "prompt + reference tokens (" + std::to_string(n_total) + ") exceed context (" +
              std::to_string(opts_.context) + ")";
        return false;
    }

    // Match official haru/prompt.py: grid positions carry room_tone on model stream & silence_latent on user stream.
    std::vector<float> silence_lat, room_tone_lat;
    if (n_grid > 0) {
        std::vector<float> zeros((size_t)16 * F, 0.0f);
        std::vector<float> sil_means;
        if (!codec_.encode_clip_host(cublas_, stream_, zeros.data(), static_cast<int>(zeros.size()), sil_means, 16, err))
            return false;
        if (!codec_.reset_encoder_state(stream_, err)) return false;
        silence_lat.assign(sil_means.end() - D, sil_means.end());

        const int whole = (ref_audio && ref_samples >= F) ? (ref_samples / F) : 0;
        if (n_ref > 0 && whole > 0) {
            int best_f = 0;
            double best_e = std::numeric_limits<double>::infinity();
            for (int f = 0; f < std::min(whole, n_ref); ++f) {
                double e = 0.0;
                const float* p = ref_audio + (size_t)f * F;
                for (int i = 0; i < F; ++i) e += (double)p[i] * p[i];
                if (e < best_e) {
                    best_e = e;
                    best_f = f;
                }
            }
            room_tone_lat.assign(ref_latents.begin() + (size_t)best_f * D,
                                 ref_latents.begin() + (size_t)(best_f + 1) * D);
        } else {
            room_tone_lat = silence_lat;
        }
    }

    const float l_scale = codec_.latent_scale();
    const float l_bias = codec_.latent_bias();

    // Prefill in chunks of opts_.batch
    const int max_chunk = std::min(opts_.batch, n_total);
    __half* d_chunk_emb = nullptr;
    __half* d_chunk_out = nullptr;
    __half* d_chunk_lat = nullptr;
    if (cudaMalloc(&d_chunk_emb, (size_t)max_chunk * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_chunk_out, (size_t)max_chunk * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_chunk_lat, (size_t)max_chunk * D * sizeof(__half)) != cudaSuccess) {
        if (d_chunk_emb) cudaFree(d_chunk_emb);
        if (d_chunk_out) cudaFree(d_chunk_out);
        if (d_chunk_lat) cudaFree(d_chunk_lat);
        err = "cudaMalloc failed for prefill chunk buffers";
        return false;
    }

    bool ok = true;
    const int grid_start = n_total - n_grid;
    auto* pin_lat_u16 = reinterpret_cast<uint16_t*>(h_prefill_lat_pin_);
    for (int s = 0; s < n_total; s += max_chunk) {
        const int cnt = std::min(max_chunk, n_total - s);
        if (!text_io_.embed_tokens(tokens.data() + s, cnt, d_chunk_emb, stream_, err)) {
            ok = false;
            break;
        }

        // Add model audio projection for reference positions [n_card, n_card + n_ref) via pinned staging
        const int ref_lo = std::max(s, n_card);
        const int ref_hi = std::min(s + cnt, n_card + n_ref);
        if (ref_hi > ref_lo) {
            const int rc = ref_hi - ref_lo;
            for (int r = 0; r < rc; ++r) {
                const float* src = ref_latents.data() + (size_t)(ref_lo - n_card + r) * D;
                for (int d = 0; d < D; ++d) {
                    pin_lat_u16[(size_t)r * D + d] = f32_to_f16((src[d] + l_bias) * l_scale);
                }
            }
            if (cudaMemcpyAsync(d_chunk_lat, h_prefill_lat_pin_, (size_t)rc * D * sizeof(__half),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess ||
                !model_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(ref_lo - s) * H, rc,
                                     /*add_to_out=*/true, err)) {
                if (err.empty()) err = "prefill reference audio projection failed";
                ok = false;
                break;
            }
        }

        // Add room_tone (model) + silence_latent (user) on grid positions [grid_start, n_total) via pinned staging
        if (n_grid > 0) {
            const int g_lo = std::max(s, grid_start);
            const int g_hi = std::min(s + cnt, n_total);
            if (g_hi > g_lo) {
                const int gc = g_hi - g_lo;
                for (int r = 0; r < gc; ++r) {
                    for (int d = 0; d < D; ++d) {
                        pin_lat_u16[(size_t)r * D + d] = f32_to_f16((room_tone_lat[d] + l_bias) * l_scale);
                    }
                }
                if (cudaMemcpyAsync(d_chunk_lat, h_prefill_lat_pin_, (size_t)gc * D * sizeof(__half),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                    cudaStreamSynchronize(stream_) != cudaSuccess ||
                    !model_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(g_lo - s) * H, gc,
                                         /*add_to_out=*/true, err)) {
                    if (err.empty()) err = "prefill grid model projection failed";
                    ok = false;
                    break;
                }
                for (int r = 0; r < gc; ++r) {
                    for (int d = 0; d < D; ++d) {
                        pin_lat_u16[(size_t)r * D + d] = f32_to_f16((silence_lat[d] + l_bias) * l_scale);
                    }
                }
                if (cudaMemcpyAsync(d_chunk_lat, h_prefill_lat_pin_, (size_t)gc * D * sizeof(__half),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                    cudaStreamSynchronize(stream_) != cudaSuccess ||
                    !user_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(g_lo - s) * H, gc,
                                        /*add_to_out=*/true, err)) {
                    if (err.empty()) err = "prefill grid user projection failed";
                    ok = false;
                    break;
                }
            }
        }

        if (!strata::qwen35::haru_session_forward_cuda(lm_, d_chunk_emb, topo_.main_device, /*fp16=*/1, cnt, s,
                                                       d_chunk_out, topo_.main_device, stream_, err)) {
            ok = false;
            break;
        }
        if (s + cnt == n_total) {
            if (cudaMemcpyAsync(d_hidden_f16_, d_chunk_out + (size_t)(cnt - 1) * H, (size_t)H * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                err = "cudaMemcpyAsync d_hidden_f16_ failed";
                ok = false;
                break;
            }
        }
    }
    cudaError_t sync_e = cudaStreamSynchronize(stream_);
    cudaFree(d_chunk_emb);
    cudaFree(d_chunk_out);
    cudaFree(d_chunk_lat);
    if (!ok) return false;
    if (sync_e != cudaSuccess) {
        err = std::string("prefill cudaStreamSynchronize failed: ") + cudaGetErrorString(sync_e);
        return false;
    }

    pos_ = n_total;
    frame_index_ = 0;

    // Cache prompt KV/GDN snapshot + final hidden state so guidance_scale/sampling tweaks skip re-prefill.
    {
        PromptHiddenCacheEntry entry;
        entry.key = cache_key;
        entry.pos = n_total;
        entry.hidden_f16.resize(static_cast<size_t>(H));
        if (cudaMemcpyAsync(entry.hidden_f16.data(), d_hidden_f16_, (size_t)H * sizeof(__half),
                            cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
            cudaStreamSynchronize(stream_) == cudaSuccess) {
            std::string snap_err;
            if (strata::qwen35::haru_session_snapshot_save(lm_, cache_key.c_str(), n_total, snap_err)) {
                for (auto it = prompt_hidden_cache_.begin(); it != prompt_hidden_cache_.end(); ++it) {
                    if (it->key == cache_key) {
                        prompt_hidden_cache_.erase(it);
                        break;
                    }
                }
                while (prompt_hidden_cache_.size() >= kMaxPromptSnapshots) prompt_hidden_cache_.pop_back();
                prompt_hidden_cache_.push_front(std::move(entry));
            } else if (!snap_err.empty()) {
                std::fprintf(stderr, "[strata-haru] prompt snapshot save warning: %s\n", snap_err.c_str());
            }
        }
    }

    const double prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    if (!emit_from_hidden(d_hidden_f16_, out_frame0, 0.0, prefill_ms, err)) return false;
    session_active_ = true;
    return true;
}

bool HaruEngine::step(const float* user_audio_3200, FrameResult& out_frame, std::string& err) {
    if (!lm_ || !session_active_) {
        err = "session not started: call start() before step()";
        return false;
    }
    if (!user_audio_3200) {
        err = "null user_audio_3200";
        return false;
    }
    if (pos_ >= opts_.context) {
        err = "context window (" + std::to_string(opts_.context) + ") exhausted";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    HARU_ENGINE_CK(cudaSetDevice(topo_.main_device), err);

    const int D = cfg_.latent_dim;
    const int F = cfg_.frame_samples;
    const float l_scale = codec_.latent_scale();
    const float l_bias = codec_.latent_bias();

    // 1. Encode 1 user audio frame (3200 samples) -> 64-dim latent mean via pinned H2D/D2H + CUDA Graph
    std::memcpy(h_user_aud_pin_, user_audio_3200, (size_t)F * sizeof(float));
    HARU_ENGINE_CK(cudaMemcpyAsync(d_user_aud_, h_user_aud_pin_, (size_t)F * sizeof(float), cudaMemcpyHostToDevice, stream_),
                   err);
    if (!codec_.encode_frame_t1(cublas_, stream_, d_user_aud_, d_user_lat_f32_, err)) return false;

    HARU_ENGINE_CK(
        cudaMemcpyAsync(h_user_lat_pin_, d_user_lat_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, stream_),
        err);
    HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
    float user_lat[256];
    std::vector<float> user_lat_heap;
    float* user_lat_ptr = (D <= 256) ? user_lat : (user_lat_heap.resize((size_t)D), user_lat_heap.data());
    sample_latent_cpu(h_user_lat_pin_, user_lat_ptr);

    const auto t1 = std::chrono::steady_clock::now();

    // 2. Sum the 3 streams: embed(last_token) + model_audio_proj(last_model_latent) + user_audio_proj(user_lat)
    auto* pin_step_u16 = reinterpret_cast<uint16_t*>(h_step_lat_pin_);
    for (int d = 0; d < D; ++d) {
        pin_step_u16[d] = f32_to_f16((last_model_latent_[d] + l_bias) * l_scale);
        pin_step_u16[D + d] = f32_to_f16((user_lat_ptr[d] + l_bias) * l_scale);
    }
    if (!text_io_.embed_token(last_token_, d_emb_f16_, stream_, err)) return false;
    HARU_ENGINE_CK(
        cudaMemcpyAsync(d_model_lat_f16_, h_step_lat_pin_, (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_),
        err);
    HARU_ENGINE_CK(cudaMemcpyAsync(d_user_lat_f16_, h_step_lat_pin_ + D, (size_t)D * sizeof(__half),
                                   cudaMemcpyHostToDevice, stream_),
                   err);
    if (!model_proj_.forward(cublas_, stream_, d_model_lat_f16_, d_emb_f16_, 1, /*add_to_out=*/true, err)) return false;
    if (!user_proj_.forward(cublas_, stream_, d_user_lat_f16_, d_emb_f16_, 1, /*add_to_out=*/true, err)) return false;

    // 3. LM 48-layer forward (zero-copy CUDA tensor handoff into Strata qwen35 engine)
    if (!strata::qwen35::haru_session_forward_cuda(lm_, d_emb_f16_, topo_.main_device, /*fp16=*/1, 1, pos_,
                                                   d_hidden_f16_, topo_.main_device, stream_, err))
        return false;
    HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
    ++pos_;

    const auto t2 = std::chrono::steady_clock::now();
    const double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double lm_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return emit_from_hidden(d_hidden_f16_, out_frame, enc_ms, lm_ms, err);
}

bool HaruEngine::emit_from_hidden(const __half* d_hidden_f16, FrameResult& out, double enc_ms, double lm_ms,
                                  std::string& err) {
    const auto tp0 = std::chrono::steady_clock::now();
    const int D = cfg_.latent_dim;
    const int V = cfg_.lm.vocab_size;
    const int F = cfg_.frame_samples;

    // 1. Sample Gaussian noise [D] into pinned buffer for MeanFlowHead
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    auto* pin_noise_u16 = reinterpret_cast<uint16_t*>(h_noise_pin_);
    for (int i = 0; i < D; ++i) pin_noise_u16[i] = f32_to_f16(norm01(rng_));

    // 2. Run MeanFlowHead (graphed on stream_) + lm_head/stream_logits (truly overlapped on aux_stream_ via pinned D2H)
    auto sync_both_on_err = [&]() {
        if (aux_stream_) cudaStreamSynchronize(aux_stream_);
        if (stream_) cudaStreamSynchronize(stream_);
    };

    if (opts_.lm_head_int8) {
        // Fork before d_noise_f16_ H2D so aux_stream_ starts lm_head immediately on d_hidden_f16.
        HARU_ENGINE_CK(cudaEventRecord(ev_fork_, stream_), err);
        HARU_ENGINE_CK(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0), err);

        if (!text_io_.compute_logits(cublas_, aux_stream_, d_hidden_f16, d_logits_f32_, err) ||
            !text_io_.compute_fp32_stream_logits(aux_stream_, d_hidden_f16, d_stream_logits_, err)) {
            sync_both_on_err();
            return false;
        }
        if (cudaMemcpyAsync(h_logits_pin_, d_logits_f32_, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost,
                            aux_stream_) != cudaSuccess ||
            (!stream_ids_.empty() &&
             cudaMemcpyAsync(h_stream_logits_pin_, d_stream_logits_, stream_ids_.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, aux_stream_) != cudaSuccess) ||
            cudaEventRecord(ev_join_, aux_stream_) != cudaSuccess) {
            sync_both_on_err();
            err = "aux_stream_ async D2H/event failed";
            return false;
        }

        if (cudaMemcpyAsync(d_noise_f16_, h_noise_pin_, (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess ||
            !mf_head_.sample_t1(cublas_, stream_, d_hidden_f16, d_noise_f16_, d_mf_out_f32_, guidance_scale_,
                                cfg_.head.num_steps, err) ||
            cudaMemcpyAsync(h_norm_lat_pin_, d_mf_out_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost,
                            stream_) != cudaSuccess ||
            cudaStreamWaitEvent(stream_, ev_join_, 0) != cudaSuccess) {
            sync_both_on_err();
            if (err.empty()) err = "stream_ MeanFlowHead/join failed";
            return false;
        }
        HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
    } else {
        HARU_ENGINE_CK(
            cudaMemcpyAsync(d_noise_f16_, h_noise_pin_, (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_),
            err);
        if (!mf_head_.sample_t1(cublas_, stream_, d_hidden_f16, d_noise_f16_, d_mf_out_f32_, guidance_scale_,
                                cfg_.head.num_steps, err))
            return false;
        if (!text_io_.compute_logits(cublas_, stream_, d_hidden_f16, d_logits_f32_, err)) return false;
        if (!text_io_.compute_fp32_stream_logits(stream_, d_hidden_f16, d_stream_logits_, err)) return false;
        HARU_ENGINE_CK(
            cudaMemcpyAsync(h_norm_lat_pin_, d_mf_out_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, stream_),
            err);
        HARU_ENGINE_CK(
            cudaMemcpyAsync(h_logits_pin_, d_logits_f32_, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, stream_),
            err);
        if (!stream_ids_.empty()) {
            HARU_ENGINE_CK(cudaMemcpyAsync(h_stream_logits_pin_, d_stream_logits_, stream_ids_.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_),
                           err);
        }
        HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
    }

    // Apply DRY BEFORE patching exact FP32 stream logits (PAD/EOP), matching official DuplexSession._emit() order
    if (sample_cfg_.use_dry && dry_) dry_->apply(h_logits_pin_, V);
    for (size_t i = 0; i < stream_ids_.size(); ++i) {
        const int sid = stream_ids_[i];
        if (sid >= 0 && sid < V) h_logits_pin_[sid] = h_stream_logits_pin_[i];
    }
    if (sample_cfg_.eop_bias != 0.0f && cfg_.eop_token_id >= 0 && cfg_.eop_token_id < V) {
        h_logits_pin_[cfg_.eop_token_id] += sample_cfg_.eop_bias;
    }
    if (force_text_ > 0) {
        for (int bid : {cfg_.pad_token_id, cfg_.eop_token_id, cfg_.lm.eos_token_id}) {
            if (bid >= 0 && bid < V) h_logits_pin_[bid] = -std::numeric_limits<float>::infinity();
        }
        --force_text_;
    }

    const int token = sample_text_token(h_logits_pin_, V, sample_cfg_, rng_);
    if (sample_cfg_.use_dry && dry_) dry_->update(token);
    last_token_ = token;

    // Unscale latent: raw = norm / latent_scale - latent_bias
    const float inv_scale = 1.0f / codec_.latent_scale();
    const float l_bias = codec_.latent_bias();
    for (int i = 0; i < D; ++i) {
        const float raw = h_norm_lat_pin_[i] * inv_scale - l_bias;
        last_model_latent_[i] = raw;
        h_model_lat_pin_[i] = raw;
    }

    const auto td0 = std::chrono::steady_clock::now();

    // 3. Decode 1 audio frame (3200 samples @ 24 kHz, CUDA Graph + pinned H2D/D2H)
    HARU_ENGINE_CK(
        cudaMemcpyAsync(d_model_lat_f32_, h_model_lat_pin_, (size_t)D * sizeof(float), cudaMemcpyHostToDevice, stream_),
        err);
    if (!codec_.decode_frame_t1(cublas_, stream_, d_model_lat_f32_, d_model_aud_, err)) return false;
    HARU_ENGINE_CK(
        cudaMemcpyAsync(h_model_aud_pin_, d_model_aud_, (size_t)F * sizeof(float), cudaMemcpyDeviceToHost, stream_),
        err);
    HARU_ENGINE_CK(cudaStreamSynchronize(stream_), err);
    out.audio.resize(static_cast<size_t>(F));
    for (int i = 0; i < F; ++i) {
        out.audio[(size_t)i] = std::max(-1.0f, std::min(1.0f, h_model_aud_pin_[i]));
    }

    const auto td1 = std::chrono::steady_clock::now();
    out.token = token;
    out.index = frame_index_++;
    out.enc_ms = enc_ms;
    out.lm_ms = lm_ms;
    out.post_ms = std::chrono::duration<double, std::milli>(td0 - tp0).count();
    out.dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    out.total_ms = out.enc_ms + out.lm_ms + out.post_ms + out.dec_ms;
    return true;
}

}  // namespace strata::haru

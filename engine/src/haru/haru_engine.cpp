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

}  // namespace

HaruEngine::~HaruEngine() { close(); }

void HaruEngine::close() {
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
    if (h_logits_pin_) { cudaFreeHost(h_logits_pin_); h_logits_pin_ = nullptr; }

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
}

bool HaruEngine::init(const EngineOptions& opts, std::string& err) {
    close();
    opts_ = opts;

    if (!probe_topology(opts.device, opts.peer_device, topo_, err)) return false;
    cudaSetDevice(topo_.main_device);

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

    // 1. Load non-LM modules onto main_device FIRST so LM expert auto-placement sees exact remaining free VRAM.
    SafeTensorsFile codec_st, audio_st;
    if (!codec_st.open(codec_st_path, err)) return false;
    if (!audio_st.open(audio_st_path, err)) return false;

    if (!codec_.load(codec_st, cfg_.codec, err)) return false;
    if (!user_proj_.load(audio_st, "user_audio_proj", cfg_.latent_dim, cfg_.hidden_size(), err)) return false;
    if (!model_proj_.load(audio_st, "model_audio_proj", cfg_.latent_dim, cfg_.hidden_size(), err)) return false;
    if (!mf_head_.load(audio_st, cfg_.head, err)) return false;

    const std::vector<int> stream_ids = {cfg_.pad_token_id, cfg_.eop_token_id, cfg_.lm.eos_token_id};
    if (!text_io_.load_from_gguf(gguf_path, cfg_.lm.vocab_size, cfg_.hidden_size(), stream_ids, opts.lm_head_int8, err))
        return false;

    const int H = cfg_.hidden_size();
    const int D = cfg_.latent_dim;
    const int F = cfg_.frame_samples;
    const int V = cfg_.lm.vocab_size;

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
        cudaMalloc(&d_stream_logits_, stream_ids.size() * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc(&h_logits_pin_, (size_t)V * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaMalloc/cudaHostAlloc failed for HaruEngine streaming buffers";
        return false;
    }
    last_model_latent_.assign(static_cast<size_t>(D), 0.0f);

    const size_t non_lm_vram = codec_.vram_bytes() + user_proj_.vram_bytes() + model_proj_.vram_bytes() +
                               mf_head_.vram_bytes() + text_io_.vram_bytes();
    std::fprintf(stderr,
                 "[strata-haru] Non-LM modules loaded on GPU %d (%s, sm_%d): %.2f GiB VRAM (Codec %.2f + MeanFlow %.2f + "
                 "Proj %.2f + TextIO %.2f), CPU embed %.2f GiB\n",
                 topo_.main_device, topo_.gpus[topo_.main_device].name.c_str(),
                 topo_.gpus[topo_.main_device].sm_version(), (double)non_lm_vram / (1 << 30),
                 (double)codec_.vram_bytes() / (1 << 30), (double)mf_head_.vram_bytes() / (1 << 30),
                 (double)(user_proj_.vram_bytes() + model_proj_.vram_bytes()) / (1 << 30),
                 (double)text_io_.vram_bytes() / (1 << 30), (double)text_io_.host_bytes() / (1 << 30));

    // 2. Open Strata LM backbone in standalone (zero-PyTorch-reserve) mode.
    set_env_str("STRATA_HARU_STANDALONE", "1");
    set_env_str("STRATA_HARU_DEVICE", std::to_string(topo_.main_device));
    set_env_str("STRATA_HARU_PEER_DEVICE", std::to_string(topo_.peer_device));
    set_env_str("STRATA_HARU_RESERVE_GIB", std::to_string(opts.reserve_gib));
    if (opts.peer_device >= 0) set_env_str("STRATA_HARU_PEER_RESERVE_GIB", std::to_string(opts.reserve_gib));
    if (opts.threads > 0) set_env_str("STRATA_HARU_THREADS", std::to_string(opts.threads));
    if (opts.host_topk >= 1 && opts.host_topk <= 8) {
        set_env_str("STRATA_HOST_TOPK", std::to_string(cfg_.host_topk));
    } else if (cfg_.host_topk >= 1 && cfg_.host_topk < 8) {
        set_env_str("STRATA_HOST_TOPK", std::to_string(cfg_.host_topk));
    }
    if (cfg_.host_topk < 8) {
        std::fprintf(stderr, "[strata-haru] Adaptive Host Top-K enabled: K=%d (prefill & last 4 layers forced K=8)\n",
                     cfg_.host_topk);
    }

    lm_ = strata::qwen35::haru_session_open(gguf_path.c_str(), opts.threads, opts.context, opts.batch, 0, err);
    if (!lm_) return false;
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
                       FrameResult& out_frame0, std::string& err) {
    const auto t_start = std::chrono::steady_clock::now();
    cudaSetDevice(topo_.main_device);

    sample_cfg_ = sample_cfg;
    guidance_scale_ = (guidance_scale > 0.0f) ? guidance_scale : cfg_.head.guidance_scale;
    rng_.seed(seed ? seed : 42ULL);
    force_text_ = speak_first ? 1 : 0;

    std::unordered_set<int> exempt = {cfg_.pad_token_id, cfg_.eop_token_id, cfg_.lm.eos_token_id};
    dry_ = std::make_unique<DryState>(sample_cfg_.dry, exempt);

    strata::qwen35::haru_session_reset(lm_);
    if (!codec_.reset_states(stream_, err)) return false;

    // Encode voice reference (if provided) in 8s chunks
    std::vector<float> ref_means;
    if (ref_audio && ref_samples > 0) {
        if (!codec_.encode_clip_host(cublas_, stream_, ref_audio, ref_samples, ref_means, 60, err)) return false;
        if (!codec_.reset_encoder_state(stream_, err)) return false;
    }
    const int D = cfg_.latent_dim;
    const int H = cfg_.hidden_size();
    const int F = cfg_.frame_samples;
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

    const int n_total = static_cast<int>(tokens.size());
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
    for (int s = 0; s < n_total; s += max_chunk) {
        const int cnt = std::min(max_chunk, n_total - s);
        for (int i = 0; i < cnt; ++i) {
            if (!text_io_.embed_token(tokens[s + i], d_chunk_emb + (size_t)i * H, stream_, err)) {
                ok = false;
                break;
            }
        }
        if (!ok) break;

        // Add model audio projection for reference positions [n_card, n_card + n_ref)
        const int ref_lo = std::max(s, n_card);
        const int ref_hi = std::min(s + cnt, n_card + n_ref);
        if (ref_hi > ref_lo) {
            const int rc = ref_hi - ref_lo;
            std::vector<uint16_t> scaled_f16((size_t)rc * D);
            for (int r = 0; r < rc; ++r) {
                const float* src = ref_latents.data() + (size_t)(ref_lo - n_card + r) * D;
                for (int d = 0; d < D; ++d) {
                    scaled_f16[(size_t)r * D + d] = f32_to_f16((src[d] + l_bias) * l_scale);
                }
            }
            cudaMemcpyAsync(d_chunk_lat, scaled_f16.data(), scaled_f16.size() * sizeof(__half), cudaMemcpyHostToDevice,
                            stream_);
            if (!model_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(ref_lo - s) * H, rc,
                                     /*add_to_out=*/true, err)) {
                ok = false;
                break;
            }
        }

        // Add room_tone (model) + silence_latent (user) on grid positions [grid_start, n_total)
        if (n_grid > 0) {
            const int g_lo = std::max(s, grid_start);
            const int g_hi = std::min(s + cnt, n_total);
            if (g_hi > g_lo) {
                const int gc = g_hi - g_lo;
                std::vector<uint16_t> m_f16((size_t)gc * D), u_f16((size_t)gc * D);
                for (int r = 0; r < gc; ++r) {
                    for (int d = 0; d < D; ++d) {
                        m_f16[(size_t)r * D + d] = f32_to_f16((room_tone_lat[d] + l_bias) * l_scale);
                        u_f16[(size_t)r * D + d] = f32_to_f16((silence_lat[d] + l_bias) * l_scale);
                    }
                }
                cudaMemcpyAsync(d_chunk_lat, m_f16.data(), m_f16.size() * sizeof(__half), cudaMemcpyHostToDevice,
                                stream_);
                if (!model_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(g_lo - s) * H, gc,
                                         /*add_to_out=*/true, err)) {
                    ok = false;
                    break;
                }
                cudaMemcpyAsync(d_chunk_lat, u_f16.data(), u_f16.size() * sizeof(__half), cudaMemcpyHostToDevice,
                                stream_);
                if (!user_proj_.forward(cublas_, stream_, d_chunk_lat, d_chunk_emb + (size_t)(g_lo - s) * H, gc,
                                        /*add_to_out=*/true, err)) {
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
            cudaMemcpyAsync(d_hidden_f16_, d_chunk_out + (size_t)(cnt - 1) * H, (size_t)H * sizeof(__half),
                            cudaMemcpyDeviceToDevice, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
    cudaFree(d_chunk_emb);
    cudaFree(d_chunk_out);
    cudaFree(d_chunk_lat);
    if (!ok) return false;

    pos_ = n_total;
    frame_index_ = 0;
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return emit_from_hidden(d_hidden_f16_, out_frame0, 0.0, prefill_ms, err);
}

bool HaruEngine::step(const float* user_audio_3200, FrameResult& out_frame, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    cudaSetDevice(topo_.main_device);

    const int D = cfg_.latent_dim;
    const int F = cfg_.frame_samples;
    const float l_scale = codec_.latent_scale();
    const float l_bias = codec_.latent_bias();

    // 1. Encode 1 user audio frame (3200 samples) -> 64-dim latent mean (CUDA Graph)
    cudaMemcpyAsync(d_user_aud_, user_audio_3200, (size_t)F * sizeof(float), cudaMemcpyHostToDevice, stream_);
    if (!codec_.encode_frame_t1(cublas_, stream_, d_user_aud_, d_user_lat_f32_, err)) return false;

    std::vector<float> user_mean(D), user_lat(D);
    cudaMemcpyAsync(user_mean.data(), d_user_lat_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    sample_latent_cpu(user_mean.data(), user_lat.data());

    const auto t1 = std::chrono::steady_clock::now();

    // 2. Sum the 3 streams: embed(last_token) + model_audio_proj(last_model_latent) + user_audio_proj(user_lat)
    std::vector<uint16_t> u_f16(D), m_f16(D);
    for (int d = 0; d < D; ++d) {
        u_f16[d] = f32_to_f16((user_lat[d] + l_bias) * l_scale);
        m_f16[d] = f32_to_f16((last_model_latent_[d] + l_bias) * l_scale);
    }
    if (!text_io_.embed_token(last_token_, d_emb_f16_, stream_, err)) return false;
    cudaMemcpyAsync(d_model_lat_f16_, m_f16.data(), (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_user_lat_f16_, u_f16.data(), (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_);
    if (!model_proj_.forward(cublas_, stream_, d_model_lat_f16_, d_emb_f16_, 1, /*add_to_out=*/true, err)) return false;
    if (!user_proj_.forward(cublas_, stream_, d_user_lat_f16_, d_emb_f16_, 1, /*add_to_out=*/true, err)) return false;

    // 3. LM 48-layer forward (zero-copy CUDA tensor handoff into Strata qwen35 engine)
    if (!strata::qwen35::haru_session_forward_cuda(lm_, d_emb_f16_, topo_.main_device, /*fp16=*/1, 1, pos_,
                                                   d_hidden_f16_, topo_.main_device, stream_, err))
        return false;
    cudaStreamSynchronize(stream_);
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

    // 1. Sample Gaussian noise [D] for MeanFlowHead
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    std::vector<uint16_t> noise_f16(D);
    for (int i = 0; i < D; ++i) noise_f16[i] = f32_to_f16(norm01(rng_));
    cudaMemcpyAsync(d_noise_f16_, noise_f16.data(), (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, stream_);

    // 2. Run MeanFlowHead (graphed on stream_) + lm_head/stream_logits (concurrent on aux_stream_ in INT8 mode)
    float stream_logits[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> norm_lat(D);
    if (opts_.lm_head_int8) {
        cudaEventRecord(ev_fork_, stream_);
        cudaStreamWaitEvent(aux_stream_, ev_fork_, 0);
        if (!text_io_.compute_logits(cublas_, aux_stream_, d_hidden_f16, d_logits_f32_, err)) return false;
        if (!text_io_.compute_fp32_stream_logits(aux_stream_, d_hidden_f16, d_stream_logits_, err)) return false;
        cudaMemcpyAsync(h_logits_pin_, d_logits_f32_, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, aux_stream_);
        cudaMemcpyAsync(stream_logits, d_stream_logits_, sizeof(stream_logits), cudaMemcpyDeviceToHost, aux_stream_);
        cudaEventRecord(ev_join_, aux_stream_);

        if (!mf_head_.sample_t1(cublas_, stream_, d_hidden_f16, d_noise_f16_, d_mf_out_f32_, guidance_scale_,
                                cfg_.head.num_steps, err))
            return false;
        cudaMemcpyAsync(norm_lat.data(), d_mf_out_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamWaitEvent(stream_, ev_join_, 0);
        cudaStreamSynchronize(stream_);
    } else {
        if (!mf_head_.sample_t1(cublas_, stream_, d_hidden_f16, d_noise_f16_, d_mf_out_f32_, guidance_scale_,
                                cfg_.head.num_steps, err))
            return false;
        if (!text_io_.compute_logits(cublas_, stream_, d_hidden_f16, d_logits_f32_, err)) return false;
        if (!text_io_.compute_fp32_stream_logits(stream_, d_hidden_f16, d_stream_logits_, err)) return false;
        cudaMemcpyAsync(norm_lat.data(), d_mf_out_f32_, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(h_logits_pin_, d_logits_f32_, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(stream_logits, d_stream_logits_, sizeof(stream_logits), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
    }

    // Patch exact FP32 PAD/EOP/EOS logits + DRY + eop_bias + force_text
    h_logits_pin_[cfg_.pad_token_id] = stream_logits[0];
    h_logits_pin_[cfg_.eop_token_id] = stream_logits[1];
    h_logits_pin_[cfg_.lm.eos_token_id] = stream_logits[2];
    if (sample_cfg_.use_dry && dry_) dry_->apply(h_logits_pin_, V);
    if (sample_cfg_.eop_bias != 0.0f) h_logits_pin_[cfg_.eop_token_id] += sample_cfg_.eop_bias;
    if (force_text_ > 0) {
        h_logits_pin_[cfg_.pad_token_id] = -std::numeric_limits<float>::infinity();
        h_logits_pin_[cfg_.eop_token_id] = -std::numeric_limits<float>::infinity();
        h_logits_pin_[cfg_.lm.eos_token_id] = -std::numeric_limits<float>::infinity();
        --force_text_;
    }

    const int token = sample_text_token(h_logits_pin_, V, sample_cfg_, rng_);
    if (sample_cfg_.use_dry && dry_) dry_->update(token);
    last_token_ = token;

    // Unscale latent: raw = norm / latent_scale - latent_bias
    const float inv_scale = 1.0f / codec_.latent_scale();
    const float l_bias = codec_.latent_bias();
    for (int i = 0; i < D; ++i) last_model_latent_[i] = norm_lat[i] * inv_scale - l_bias;

    const auto td0 = std::chrono::steady_clock::now();

    // 3. Decode 1 audio frame (3200 samples @ 24 kHz, CUDA Graph)
    cudaMemcpyAsync(d_model_lat_f32_, last_model_latent_.data(), (size_t)D * sizeof(float), cudaMemcpyHostToDevice,
                    stream_);
    if (!codec_.decode_frame_t1(cublas_, stream_, d_model_lat_f32_, d_model_aud_, err)) return false;
    out.audio.resize(static_cast<size_t>(F));
    cudaMemcpyAsync(out.audio.data(), d_model_aud_, (size_t)F * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    for (float& s : out.audio) s = std::max(-1.0f, std::min(1.0f, s));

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

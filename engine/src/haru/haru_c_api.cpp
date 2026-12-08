// src/haru/haru_c_api.cpp - Minimal C ABI for the zero-PyTorch standalone Haru C++/CUDA engine.
#include "strata/haru/bpe_tokenizer.hpp"
#include "strata/haru/haru_engine.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

struct StandaloneHandle {
    strata::haru::HaruEngine engine;
    strata::haru::BpeTokenizer tok;
    std::unique_ptr<strata::haru::StreamDetokenizer> detok;
    bool has_tok = false;
    strata::haru::FrameResult last;
};

void copy_str(const std::string& s, char* buf, int cap) {
    if (!buf || cap <= 0) return;
    const size_t n = std::min<size_t>(s.size(), static_cast<size_t>(cap - 1));
    if (n > 0) std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
}

std::string decode_delta(StandaloneHandle* h, int token) {
    if (!h->has_tok || !h->detok || token < 0) return {};
    return h->detok->push(token);
}

}  // namespace

extern "C" {

void* strata_haru_standalone_create(const char* model_dir, const char* quant, int device, int peer_device,
                                    int threads, int context, int lm_head_int8, int host_topk, double reserve_gib,
                                    char* err_buf, int err_cap) {
    try {
        auto h = std::make_unique<StandaloneHandle>();
        strata::haru::EngineOptions opts;
        opts.model_dir = model_dir ? model_dir : "";
        opts.quant = (quant && *quant) ? quant : "NVFP4";
        opts.device = device;
        opts.peer_device = peer_device;
        opts.threads = threads;
        opts.context = context > 0 ? context : 32768;
        opts.lm_head_int8 = (lm_head_int8 != 0);
        opts.host_topk = host_topk;
        opts.reserve_gib = reserve_gib >= 0.0 ? reserve_gib : 0.5;

        std::string err;
        const std::filesystem::path tok_path = std::filesystem::path(opts.model_dir) / "tokenizer.json";
        if (std::filesystem::exists(tok_path)) {
            if (h->tok.load(tok_path.string(), err)) {
                h->has_tok = true;
                std::fprintf(stderr, "[strata-haru-capi] Loaded BPE tokenizer (%zu entries)\n", h->tok.vocab_size());
            } else {
                std::fprintf(stderr, "[strata-haru-capi] Warning: tokenizer load failed: %s\n", err.c_str());
                err.clear();
            }
        }

        if (!h->engine.init(opts, err)) {
            copy_str(err, err_buf, err_cap);
            return nullptr;
        }
        if (h->has_tok) {
            const auto& cfg = h->engine.config();
            h->detok = std::make_unique<strata::haru::StreamDetokenizer>(
                h->tok, cfg.pad_token_id, cfg.eop_token_id, cfg.lm.eos_token_id);
        }
        return h.release();
    } catch (const std::exception& e) {
        copy_str(std::string("C++ exception in strata_haru_standalone_create: ") + e.what(), err_buf, err_cap);
        return nullptr;
    } catch (...) {
        copy_str("unknown C++ exception in strata_haru_standalone_create", err_buf, err_cap);
        return nullptr;
    }
}

void strata_haru_standalone_destroy(void* handle) {
    if (!handle) return;
    try {
        auto* h = static_cast<StandaloneHandle*>(handle);
        h->engine.close();
        delete h;
    } catch (...) {
    }
}

int strata_haru_standalone_start(void* handle, const char* system_prompt, const float* ref_audio, int ref_samples,
                                 int speak_first, int64_t seed, float guidance_scale, float temperature, int top_k,
                                 float top_p, float* out_audio_3200, char* out_text, int out_text_cap, int* out_token,
                                 int* out_done, double* out_seconds, char* err_buf, int err_cap) {
    if (!handle) {
        copy_str("null handle", err_buf, err_cap);
        return -1;
    }
    try {
        auto* h = static_cast<StandaloneHandle*>(handle);
        if (h->detok) h->detok->reset();

        std::vector<int> prompt_ids;
        if (h->has_tok && system_prompt && *system_prompt) {
            prompt_ids = h->tok.encode_system_prompt(system_prompt);
        }

        strata::haru::SampleConfig scfg;
        scfg.temperature = temperature;
        scfg.top_k = top_k;
        scfg.top_p = top_p;

        const bool has_seed = (seed >= 0);
        const uint64_t u_seed = has_seed ? static_cast<uint64_t>(seed) : 0ULL;

        std::string err;
        strata::haru::FrameResult fr;
        if (!h->engine.start(prompt_ids, ref_audio, ref_samples, speak_first != 0, u_seed, guidance_scale, scfg, fr,
                             err, has_seed)) {
            copy_str(err, err_buf, err_cap);
            return -1;
        }
        h->last = fr;
        const size_t n_samp = static_cast<size_t>(h->engine.config().frame_samples);
        if (out_audio_3200 && fr.audio.size() >= n_samp) {
            std::memcpy(out_audio_3200, fr.audio.data(), n_samp * sizeof(float));
        }
        const std::string delta = decode_delta(h, fr.token);
        copy_str(delta, out_text, out_text_cap);
        if (out_token) *out_token = fr.token;
        // Official DuplexSession never sets done on EOS; session ends only on max_frames or context exhaustion.
        if (out_done) *out_done = h->engine.context_exhausted() ? 1 : 0;
        if (out_seconds) *out_seconds = fr.total_ms * 1e-3;
        return 0;
    } catch (const std::exception& e) {
        copy_str(std::string("C++ exception in strata_haru_standalone_start: ") + e.what(), err_buf, err_cap);
        return -1;
    } catch (...) {
        copy_str("unknown C++ exception in strata_haru_standalone_start", err_buf, err_cap);
        return -1;
    }
}

int strata_haru_standalone_step(void* handle, const float* user_audio_3200, float* out_audio_3200, char* out_text,
                                int out_text_cap, int* out_token, int* out_done, double* out_seconds, char* err_buf,
                                int err_cap) {
    if (!handle || !user_audio_3200) {
        copy_str("null handle or audio", err_buf, err_cap);
        return -1;
    }
    try {
        auto* h = static_cast<StandaloneHandle*>(handle);
        std::string err;
        strata::haru::FrameResult fr;
        if (!h->engine.step(user_audio_3200, fr, err)) {
            copy_str(err, err_buf, err_cap);
            return -1;
        }
        h->last = fr;
        const size_t n_samp = static_cast<size_t>(h->engine.config().frame_samples);
        if (out_audio_3200 && fr.audio.size() >= n_samp) {
            std::memcpy(out_audio_3200, fr.audio.data(), n_samp * sizeof(float));
        }
        const std::string delta = decode_delta(h, fr.token);
        copy_str(delta, out_text, out_text_cap);
        if (out_token) *out_token = fr.token;
        if (out_done) *out_done = h->engine.context_exhausted() ? 1 : 0;
        if (out_seconds) *out_seconds = fr.total_ms * 1e-3;
        return 0;
    } catch (const std::exception& e) {
        copy_str(std::string("C++ exception in strata_haru_standalone_step: ") + e.what(), err_buf, err_cap);
        return -1;
    } catch (...) {
        copy_str("unknown C++ exception in strata_haru_standalone_step", err_buf, err_cap);
        return -1;
    }
}

}  // extern "C"

// src/haru/haru_c_api.cpp - Minimal C ABI for the zero-PyTorch standalone Haru C++/CUDA engine.
#include "strata/haru/bpe_tokenizer.hpp"
#include "strata/haru/haru_engine.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

struct StandaloneHandle {
    strata::haru::HaruEngine engine;
    strata::haru::BpeTokenizer tok;
    bool has_tok = false;
    std::string prev_decoded;
    std::vector<int> spoken_tokens;
    strata::haru::FrameResult last;
};

void copy_str(const std::string& s, char* buf, int cap) {
    if (!buf || cap <= 0) return;
    const size_t n = std::min<size_t>(s.size(), static_cast<size_t>(cap - 1));
    if (n > 0) std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
}

std::string decode_delta(StandaloneHandle* h, int token) {
    const auto& cfg = h->engine.config();
    if (token == cfg.pad_token_id || token == cfg.eop_token_id || token == cfg.lm.eos_token_id || token < 0) {
        return {};
    }
    if (!h->has_tok) return {};
    h->spoken_tokens.push_back(token);
    const std::string full = h->tok.decode(h->spoken_tokens);
    std::string delta;
    if (full.size() > h->prev_decoded.size() && full.compare(0, h->prev_decoded.size(), h->prev_decoded) == 0) {
        delta = full.substr(h->prev_decoded.size());
    } else if (full != h->prev_decoded) {
        delta = h->tok.decode_token_bytes(token);
    }
    h->prev_decoded = full;
    return delta;
}

}  // namespace

extern "C" {

void* strata_haru_standalone_create(const char* model_dir, const char* quant, int device, int peer_device,
                                    int threads, int context, int lm_head_int8, int host_topk, double reserve_gib,
                                    char* err_buf, int err_cap) {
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
    opts.reserve_gib = reserve_gib > 0.0 ? reserve_gib : 0.5;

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
    return h.release();
}

void strata_haru_standalone_destroy(void* handle) {
    if (!handle) return;
    auto* h = static_cast<StandaloneHandle*>(handle);
    h->engine.close();
    delete h;
}

int strata_haru_standalone_start(void* handle, const char* system_prompt, const float* ref_audio, int ref_samples,
                                 int speak_first, uint64_t seed, float guidance_scale, float temperature, int top_k,
                                 float top_p, float* out_audio_3200, char* out_text, int out_text_cap, int* out_token,
                                 int* out_done, double* out_seconds, char* err_buf, int err_cap) {
    if (!handle) {
        copy_str("null handle", err_buf, err_cap);
        return -1;
    }
    auto* h = static_cast<StandaloneHandle*>(handle);
    h->prev_decoded.clear();
    h->spoken_tokens.clear();

    std::vector<int> prompt_ids;
    if (h->has_tok && system_prompt && *system_prompt) {
        prompt_ids = h->tok.encode(system_prompt);
    }

    strata::haru::SampleConfig scfg;
    scfg.temperature = temperature;
    scfg.top_k = top_k;
    scfg.top_p = top_p;

    std::string err;
    strata::haru::FrameResult fr;
    if (!h->engine.start(prompt_ids, ref_audio, ref_samples, speak_first != 0, seed, guidance_scale, scfg, fr, err)) {
        copy_str(err, err_buf, err_cap);
        return -1;
    }
    h->last = fr;
    if (out_audio_3200 && fr.audio.size() >= 3200) {
        std::memcpy(out_audio_3200, fr.audio.data(), 3200 * sizeof(float));
    }
    const std::string delta = decode_delta(h, fr.token);
    copy_str(delta, out_text, out_text_cap);
    if (out_token) *out_token = fr.token;
    if (out_done) *out_done = (fr.token == h->engine.config().lm.eos_token_id) ? 1 : 0;
    if (out_seconds) *out_seconds = fr.total_ms * 1e-3;
    return 0;
}

int strata_haru_standalone_step(void* handle, const float* user_audio_3200, float* out_audio_3200, char* out_text,
                                int out_text_cap, int* out_token, int* out_done, double* out_seconds, char* err_buf,
                                int err_cap) {
    if (!handle || !user_audio_3200) {
        copy_str("null handle or audio", err_buf, err_cap);
        return -1;
    }
    auto* h = static_cast<StandaloneHandle*>(handle);
    std::string err;
    strata::haru::FrameResult fr;
    if (!h->engine.step(user_audio_3200, fr, err)) {
        copy_str(err, err_buf, err_cap);
        return -1;
    }
    h->last = fr;
    if (out_audio_3200 && fr.audio.size() >= 3200) {
        std::memcpy(out_audio_3200, fr.audio.data(), 3200 * sizeof(float));
    }
    const std::string delta = decode_delta(h, fr.token);
    copy_str(delta, out_text, out_text_cap);
    if (out_token) *out_token = fr.token;
    if (out_done) *out_done = (fr.token == h->engine.config().lm.eos_token_id) ? 1 : 0;
    if (out_seconds) *out_seconds = fr.total_ms * 1e-3;
    return 0;
}

}  // extern "C"

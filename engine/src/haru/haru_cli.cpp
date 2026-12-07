// src/haru/haru_cli.cpp - Zero-PyTorch standalone Haru full-duplex CLI & built-in WebUI server (`strata-haru`).
#include "strata/haru/bpe_tokenizer.hpp"
#include "strata/haru/haru_engine.hpp"
#include "strata/haru/wav_io.hpp"
#include "strata/haru/ws_server.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace strata::haru;

static void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model-dir <dir> [options]\n"
                 "  --serve              Start built-in WebUI + WebSocket server (zero Python)\n"
                 "  --host <addr>        Server bind address (default: 0.0.0.0)\n"
                 "  --port <N>           Server port (default: 8998)\n"
                 "  --quant <name>       NVFP4 (default) or IQ2_S-IQ4_XS\n"
                 "  --system-prompt <s>  Character card / system prompt text\n"
                 "  --user-wav <path>    Input 24 kHz WAV for offline dialogue\n"
                 "  --ref-wav <path>     Reference voice WAV (3s..180s)\n"
                 "  --out-wav <path>     Output reply WAV\n"
                 "  --frames <N>         Number of frames to run (default: from user-wav or 30)\n"
                 "  --device <id>        Main CUDA device (-1 = auto)\n"
                 "  --peer <id>          Peer CUDA device (-2 = auto P2P, -1 = single GPU)\n"
                 "  --threads <N>        CPU pool threads (0 = auto)\n"
                 "  --context <N>        Context length (default: 32768)\n"
                 "  --lm-head-int8       Quantize lm_head to per-row INT8 (saves ~0.7 GiB VRAM)\n"
                 "  --host-topk <1..8>   Active experts on Host-only layers (default: 8 = off; env STRATA_HOST_TOPK)\n"
                 "  --speak-first        Model opens the conversation\n"
                 "  --seed <N>           RNG seed (default: 42)\n",
                 prog);
}

int main(int argc, char** argv) {
    EngineOptions opts;
    ServerConfig scfg;
    bool serve_mode = false;
    std::string system_prompt, user_wav, ref_wav, out_wav;
    int max_frames = 30;
    bool speak_first = false;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model-dir") opts.model_dir = need("--model-dir");
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host") scfg.host = need("--host");
        else if (a == "--port") scfg.port = std::atoi(need("--port").c_str());
        else if (a == "--quant") opts.quant = need("--quant");
        else if (a == "--system-prompt") system_prompt = need("--system-prompt");
        else if (a == "--user-wav") user_wav = need("--user-wav");
        else if (a == "--ref-wav") ref_wav = need("--ref-wav");
        else if (a == "--out-wav") out_wav = need("--out-wav");
        else if (a == "--frames") max_frames = std::atoi(need("--frames").c_str());
        else if (a == "--device") opts.device = std::atoi(need("--device").c_str());
        else if (a == "--peer") opts.peer_device = std::atoi(need("--peer").c_str());
        else if (a == "--threads") opts.threads = std::atoi(need("--threads").c_str());
        else if (a == "--context") opts.context = std::atoi(need("--context").c_str());
        else if (a == "--lm-head-int8") opts.lm_head_int8 = true;
        else if (a == "--host-topk") {
            const int k = std::atoi(need("--host-topk").c_str());
            if (k < 1 || k > 8) {
                std::fprintf(stderr, "--host-topk must be in [1, 8] (got %d)\n", k);
                return 1;
            }
            opts.host_topk = k;
        }
        else if (a == "--speak-first") speak_first = true;
        else if (a == "--seed") seed = std::strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (opts.model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::string err;
    BpeTokenizer tokenizer;
    if (!tokenizer.load(opts.model_dir + "/tokenizer.json", err)) {
        std::fprintf(stderr, "BpeTokenizer::load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[strata-haru] Loaded BPE tokenizer (%zu vocab entries)\n", tokenizer.vocab_size());

    HaruEngine engine;
    if (!engine.init(opts, err)) {
        std::fprintf(stderr, "HaruEngine::init failed: %s\n", err.c_str());
        return 1;
    }

    if (serve_mode) {
        if (!run_ws_server(engine, tokenizer, scfg, err)) {
            std::fprintf(stderr, "run_ws_server failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::vector<float> ref_audio, user_audio;
    if (!ref_wav.empty() && !read_wav_mono_f32(ref_wav, engine.config().sample_rate, ref_audio, err)) {
        std::fprintf(stderr, "read_wav ref failed: %s\n", err.c_str());
        return 1;
    }
    if (!user_wav.empty() && !read_wav_mono_f32(user_wav, engine.config().sample_rate, user_audio, err)) {
        std::fprintf(stderr, "read_wav user failed: %s\n", err.c_str());
        return 1;
    }

    const int F = engine.config().frame_samples;
    if (!user_audio.empty()) {
        const int wav_frames = (static_cast<int>(user_audio.size()) + F - 1) / F;
        if (max_frames <= 0) max_frames = wav_frames;
    }
    if (user_audio.size() < static_cast<size_t>(max_frames) * F) {
        user_audio.resize(static_cast<size_t>(max_frames) * F, 0.0f);
    }

    std::vector<int> prompt_ids = tokenizer.encode_system_prompt(system_prompt);
    StreamDetokenizer detok(tokenizer, engine.config().pad_token_id, engine.config().eop_token_id,
                            engine.config().lm.eos_token_id);

    SampleConfig scfg_s;
    FrameResult f0;
    if (!engine.start(prompt_ids, ref_audio.empty() ? nullptr : ref_audio.data(), static_cast<int>(ref_audio.size()),
                      speak_first, seed, 1.5f, scfg_s, f0, err)) {
        std::fprintf(stderr, "HaruEngine::start failed: %s\n", err.c_str());
        return 1;
    }
    std::string transcript = detok.push(f0.token);
    std::printf("[strata-haru] start() prompt_tokens=%zu, prefill=%.1f ms, frame0 token=%d\n",
                prompt_ids.size(), f0.lm_ms, f0.token);

    std::vector<float> out_pcm;
    out_pcm.insert(out_pcm.end(), f0.audio.begin(), f0.audio.end());

    std::vector<double> tot_ms, enc_ms, lm_ms, post_ms, dec_ms;
    int speech_tokens = (f0.token != engine.config().pad_token_id && f0.token != engine.config().eop_token_id) ? 1 : 0;

    for (int f = 0; f < max_frames; ++f) {
        FrameResult fr;
        if (!engine.step(user_audio.data() + (size_t)f * F, fr, err)) {
            std::fprintf(stderr, "HaruEngine::step(%d) failed: %s\n", f, err.c_str());
            return 1;
        }
        out_pcm.insert(out_pcm.end(), fr.audio.begin(), fr.audio.end());
        transcript += detok.push(fr.token);
        if (fr.token != engine.config().pad_token_id && fr.token != engine.config().eop_token_id) ++speech_tokens;
        if (f >= 2) {
            tot_ms.push_back(fr.total_ms);
            enc_ms.push_back(fr.enc_ms);
            lm_ms.push_back(fr.lm_ms);
            post_ms.push_back(fr.post_ms);
            dec_ms.push_back(fr.dec_ms);
        }
    }

    auto mean = [](const std::vector<double>& v) {
        return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    const double avg_tot = mean(tot_ms);
    std::printf(
        "[strata-haru] Steady-state (%zu frames): total=%.2f ms/frame (RTF=%.3f) | enc=%.2f lm=%.2f post=%.2f dec=%.2f "
        "| non-silent tokens=%d\n",
        tot_ms.size(), avg_tot, avg_tot / 133.333, mean(enc_ms), mean(lm_ms), mean(post_ms), mean(dec_ms),
        speech_tokens);
    std::printf("[strata-haru] Transcript: %s\n", transcript.c_str());

    if (!out_wav.empty()) {
        if (!write_wav_pcm16(out_wav, out_pcm.data(), out_pcm.size(), engine.config().sample_rate, err)) {
            std::fprintf(stderr, "write_wav failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[strata-haru] Wrote %s (%.2f s @ %d Hz)\n", out_wav.c_str(),
                    (double)out_pcm.size() / engine.config().sample_rate, engine.config().sample_rate);
    }
    return 0;
}

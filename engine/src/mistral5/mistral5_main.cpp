#include "strata/mistral5/engine.hpp"
#include "mistral5_server.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model-dir <path> [options]\n"
        "  --prompt <text>         Input prompt (default: 'The capital of France is')\n"
        "  --image <path>          Input image for Pixtral Vision (auto-enables --vision)\n"
        "  --vision                Load Pixtral Vision encoder (FP16, ~3.08 GiB)\n"
        "  --max-tokens <N>        Tokens to generate (default: 128)\n"
        "  --ctx <N>               Max context length (default: 65536)\n"
        "  --vram-cache-gb <GB>    Expert cache size in GiB (0 = auto; rejected with --tp 2)\n"
        "  --vram-headroom-gb <GB> VRAM headroom in GiB for auto expert cache (default 1.5; ignored with --tp 2)\n"
        "  --gpu <id>              CUDA device ID for Stage 0 (default: 0)\n"
        "  --gpu2 <id>             CUDA device ID for Stage 1 (2-GPU layer-split; -1 = disabled)\n"
        "  --gpus <id0,id1>        Shorthand for 2-GPU layer-split (e.g. --gpus 0,1)\n"
        "  --tp <1|2>              Tensor-parallel degree (default: 1 = layer-split; 2 = exact 2-GPU TP=2;\n"
        "                          TP=2 requires native GGUF + OCP MXFP4 (no --split-half) and\n"
        "                          always uses the Q8_0 KV cache (--kv-q8 implied; FP16 KV unsupported))\n"
        "  --split-block <N>       Block index starting Stage 1 (-1 = auto VRAM-balanced)\n"
        "  --cpu-threads <N>       CPU AVX2 worker threads (0 = auto)\n"
        "  --temp <T>              Sampling temperature (default: 0.0 greedy; serve default: 1.0)\n"
        "  --top-p <P>             Nucleus top-p (default: 1.0)\n"
        "  --min-p <P>             Min-p relative floor (default: 0.005)\n"
        "  --top-k <K>             Top-k filter (default: 0 disabled)\n"
        "  --no-mtp                Disable MTP (depth 3) speculative decoding\n"
        "  --mtp-depth <1..8>      MTP speculative draft depth (default: 3)\n"
        "  --no-cuda-graph         Disable CUDA Graph capture for T=1 decode\n"
        "  --split-half            Use GGML split-half MXFP4 nibble order instead of OCP interleaved (not supported with --tp 2)\n"
        "  --kv-q8                 Use Q8_0 KV + DSA K cache (opt-in; always enabled for --tp 2)\n"
        "  --scaled-f16            Enable power-of-2 row-scaled FP16 packing [4096, 8192) + FP64 repair (#32)\n"
        "  --gpu-verify            Enable 32-byte GPU-resident verify state (FNV-1a hash, NaN/max_abs) (#32)\n"
        "  --moe-qgemm-ref         Use vm_qgemm4_tc-style 64x64x32 SMEM-dequant WMMA MoE kernel for A/B (#32)\n"
        "  --logits-chunk <V>      Tile greedy LM head + argmax in chunks of <V> vocab rows (#32)\n"
        "  --gpipe-chunk <N>       Opt-in 2-GPU P2P GPipe prefill chunk (64..2048 multiple of 64; default 2048) (#111)\n"
        "  --split-lm-draft-partial Opt-in 2-GPU draft partial max/sum-exp merge, drops logits P2P copy (#140)\n"
        "  --gpu-sampling          Opt-in GPU temp/min_p/top_p/top_k sampling for non-MTP stochastic decode (#149)\n"
        "  --dr-double <m>         d_R double buffer mode: on|off|auto (default: on for 2-GPU P2P) (#141)\n"
        "  --no-moe-m64            Disable M64 (MG=8) MoE tier at T>=1024 for A/B (default: enabled) (#166)\n"
        "  --decode-mqa-s <S>      Opt-in decode Q8 MQA mh_splitkv S override (default: 32 T=1, 16 else) (#189)\n"
        "  --draft-lmhead <m>      Draft-only MTP LMHead quantization: auto (default) | fp16 | int8 | mxfp4\n"
        "  --bench-runs <N>        Repeat full prefill+decode N times in one process (fresh state each)\n"
        "  --sweep-mtp-conf <csv>  Benchmark mtp_conf_threshold values in one loaded process\n"
        "  --sweep-mtp-depth <csv> Benchmark mtp_depth values in one loaded process\n"
        "  --quiet-out             Do not print prompt/generated text to stdout\n"
        "  --rebalance             Rebalance V100 expert cache after warmup pass and run 2nd pass\n"
        "  --serve <port>          Launch IKISUGI WebUI & OpenAI-compatible HTTP server on <port>\n"
        "  --host <ip>             Server bind address (default: 127.0.0.1; 0.0.0.0 for LAN)\n"
        "  --webui-dir <path>      Static WebUI directory (default: terminal/serve/web)\n",
        prog);
}

static bool parse_int_arg(const char* flag, const char* s, long long lo, long long hi, int& out) {
    if (!s || !*s) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        return false;
    }
    errno = 0;
    char* endp = nullptr;
    long long v = std::strtoll(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "invalid value for %s: '%s' (expected %lld..%lld)\n", flag, s, lo, hi);
        return false;
    }
    out = (int)v;
    return true;
}

static bool parse_double_arg(const char* flag, const char* s, double lo, double hi, double& out) {
    if (!s || !*s) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        return false;
    }
    errno = 0;
    char* endp = nullptr;
    double v = std::strtod(s, &endp);
    if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v) || v < lo || v > hi) {
        std::fprintf(stderr, "invalid value for %s: '%s' (expected %.6g..%.6g)\n", flag, s, lo, hi);
        return false;
    }
    out = v;
    return true;
}

int main(int argc, char** argv) {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
    std::string model_dir;
    std::string prompt = "The capital of France is";
    std::string image_path;
    std::string webui_dir = "terminal/serve/web";
    std::string bind_host = "127.0.0.1";
    strata::mistral5::Mistral5Options opts;
    strata::mistral5::GenerateParams gen;
    bool do_rebalance = false;
    int serve_port = 0;
    bool temp_set = false;
    int bench_runs = 1;
    bool quiet_out = false;
    std::vector<float> sweep_conf;
    std::vector<int> sweep_depth;
    auto parse_float_list = [](const std::string& csv, std::vector<float>& out) -> bool {
        std::stringstream ss(csv);
        std::string item;
        bool any = false;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            char* endp = nullptr;
            double v = std::strtod(item.c_str(), &endp);
            if (!endp || *endp != '\0' || !std::isfinite(v) || v < 0.0 || v > 0.999999) return false;
            out.push_back((float)v);
            any = true;
        }
        return any;
    };
    auto parse_int_list = [](const std::string& csv, std::vector<int>& out) -> bool {
        std::stringstream ss(csv);
        std::string item;
        bool any = false;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            char* endp = nullptr;
            long v = std::strtol(item.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || v < 1 || v > 8) return false;
            out.push_back((int)v);
            any = true;
        }
        return any;
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = need("--model-dir");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--image") { image_path = need("--image"); opts.enable_vision = true; }
        else if (a == "--vision") opts.enable_vision = true;
        else if (a == "--vision-ondemand") { opts.enable_vision = true; opts.vision_ondemand = true; }
        else if (a == "--vision-evict-sec") {
            if (!parse_int_arg("--vision-evict-sec", need("--vision-evict-sec"), 0, 86400, opts.vision_idle_evict_sec)) return 2;
        }
        else if (a == "--mtp-prefill-evict") {
            if (!parse_int_arg("--mtp-prefill-evict", need("--mtp-prefill-evict"), 0, 1048576, opts.mtp_prefill_evict_tokens)) return 2;
        }
        else if (a == "--max-tokens") {
            if (!parse_int_arg("--max-tokens", need("--max-tokens"), 1, 10000000, gen.max_tokens)) return 2;
        } else if (a == "--ctx") {
            if (!parse_int_arg("--ctx", need("--ctx"), 1, 10000000, opts.max_ctx)) return 2;
        } else if (a == "--gpu") {
            if (!parse_int_arg("--gpu", need("--gpu"), 0, 1024, opts.gpu_id)) return 2;
        } else if (a == "--gpu2") {
            if (!parse_int_arg("--gpu2", need("--gpu2"), -1, 1024, opts.gpu2_id)) return 2;
        } else if (a == "--gpus") {
            const char* s = need("--gpus");
            std::string val(s);
            auto comma = val.find(',');
            if (comma == std::string::npos) {
                if (!parse_int_arg("--gpus", val.c_str(), 0, 1024, opts.gpu_id)) return 2;
                opts.gpu2_id = -1;
            } else {
                std::string a0 = val.substr(0, comma);
                std::string a1 = val.substr(comma + 1);
                if (a0.empty() || a1.empty()) {
                    std::fprintf(stderr, "invalid value for --gpus: '%s' (expected id0,id1)\n", s);
                    return 2;
                }
                if (!parse_int_arg("--gpus", a0.c_str(), 0, 1024, opts.gpu_id)) return 2;
                if (!parse_int_arg("--gpus", a1.c_str(), -1, 1024, opts.gpu2_id)) return 2;
            }
        } else if (a == "--tp") {
            if (!parse_int_arg("--tp", need("--tp"), 1, 2, opts.tp_size)) return 2;
        } else if (a == "--split-block") {
            if (!parse_int_arg("--split-block", need("--split-block"), -1, 1024, opts.split_block)) return 2;
            if (opts.split_block == 0) {
                std::fprintf(stderr, "invalid value for --split-block: '0' (expected -1 or 1..1024)\n");
                return 2;
            }
        } else if (a == "--vram-cache-gb") {
            double v = 0.0;
            if (!parse_double_arg("--vram-cache-gb", need("--vram-cache-gb"), 0.0, 4096.0, v)) return 2;
            opts.vram_cache_gb = v;
        } else if (a == "--cpu-threads") {
            if (!parse_int_arg("--cpu-threads", need("--cpu-threads"), 0, 1024, opts.cpu_threads)) return 2;
        } else if (a == "--temp") {
            double v = 0.0;
            if (!parse_double_arg("--temp", need("--temp"), 0.0, 1000.0, v)) return 2;
            gen.temperature = (float)v;
            temp_set = true;
        } else if (a == "--top-p") {
            double v = 1.0;
            if (!parse_double_arg("--top-p", need("--top-p"), 1e-6, 1.0, v)) return 2;
            gen.top_p = (float)v;
        } else if (a == "--min-p") {
            double v = 0.0;
            if (!parse_double_arg("--min-p", need("--min-p"), 0.0, 0.999999, v)) return 2;
            gen.min_p = (float)v;
        } else if (a == "--top-k") {
            if (!parse_int_arg("--top-k", need("--top-k"), 0, 1000000, gen.top_k)) return 2;
        } else if (a == "--no-mtp") { opts.enable_mtp = false; gen.use_mtp = false; }
        else if (a == "--mtp-depth") {
            if (!parse_int_arg("--mtp-depth", need("--mtp-depth"), 1, 8, gen.mtp_depth)) return 2;
        } else if (a == "--mtp-conf") {
            double v = 0.0;
            if (!parse_double_arg("--mtp-conf", need("--mtp-conf"), 0.0, 0.999999, v)) return 2;
            gen.mtp_conf_threshold = (float)v;
        } else if (a == "--no-cuda-graph") opts.use_cuda_graph = false;
        else if (a == "--split-half") opts.mxfp4_split_half = true;
        else if (a == "--scaled-f16") opts.use_scaled_f16 = true;
        else if (a == "--gpu-verify") opts.enable_gpu_verify = true;
        else if (a == "--moe-qgemm-ref") opts.use_qgemm4_tc_ref = true;
        else if (a == "--logits-chunk") {
            if (!parse_int_arg("--logits-chunk", need("--logits-chunk"), 0, 10000000, opts.logits_chunk_vocab)) return 2;
        }
        else if (a == "--gpipe-chunk") {
            if (!parse_int_arg("--gpipe-chunk", need("--gpipe-chunk"), 64, 2048, opts.gpipe_chunk)) return 2;
            if ((opts.gpipe_chunk % 64) != 0) {
                std::fprintf(stderr, "invalid value for --gpipe-chunk: '%d' (expected 64..2048 multiple of 64)\n", opts.gpipe_chunk);
                return 2;
            }
        }
        else if (a == "--split-lm-draft-partial") opts.split_lm_draft_partial = true;
        else if (a == "--gpu-sampling") opts.gpu_sampling = true;
        else if (a == "--dr-double") {
            std::string v = need("--dr-double");
            if (v == "on" || v == "1") opts.dr_double_mode = 1;
            else if (v == "off" || v == "0") opts.dr_double_mode = 2;
            else if (v == "auto") opts.dr_double_mode = 3;
            else { std::fprintf(stderr, "invalid value for --dr-double: '%s' (on|off|auto)\n", v.c_str()); return 2; }
        }
        else if (a == "--no-moe-m64") opts.moe_m64 = false;
        else if (a == "--decode-mqa-s") {
            if (!parse_int_arg("--decode-mqa-s", need("--decode-mqa-s"), 1, 512, opts.decode_mqa_splitkv_s)) return 2;
        }
        else if (a == "--kv-q8") opts.kv_q8 = true;
        else if (a == "--vram-headroom-gb") {
            double v = 1.5;
            if (!parse_double_arg("--vram-headroom-gb", need("--vram-headroom-gb"), 0.25, 16.0, v)) return 2;
            opts.vram_headroom_gb = v;
        }
        else if (a == "--draft-lmhead") {
            std::string v = need("--draft-lmhead");
            if (v == "auto") opts.draft_lmhead = 0;
            else if (v == "fp16") opts.draft_lmhead = 1;
            else if (v == "int8") opts.draft_lmhead = 2;
            else if (v == "mxfp4") opts.draft_lmhead = 3;
            else { std::fprintf(stderr, "invalid value for --draft-lmhead: '%s' (auto|fp16|int8|mxfp4)\n", v.c_str()); return 2; }
        }
        else if (a == "--target-lmhead") {
            std::string v = need("--target-lmhead");
            if (v == "fp16" || v == "exact") opts.target_lmhead_mx = false;
            else if (v == "mxfp4" || v == "approx") opts.target_lmhead_mx = true;
            else { std::fprintf(stderr, "invalid value for --target-lmhead: '%s' (fp16|mxfp4)\n", v.c_str()); return 2; }
        }
        else if (a == "--bench-runs") {
            if (!parse_int_arg("--bench-runs", need("--bench-runs"), 1, 10000, bench_runs)) return 2;
        }
        else if (a == "--sweep-mtp-conf") {
            if (!parse_float_list(need("--sweep-mtp-conf"), sweep_conf)) { std::fprintf(stderr, "invalid --sweep-mtp-conf list\n"); return 2; }
        }
        else if (a == "--sweep-mtp-depth") {
            if (!parse_int_list(need("--sweep-mtp-depth"), sweep_depth)) { std::fprintf(stderr, "invalid --sweep-mtp-depth list\n"); return 2; }
        }
        else if (a == "--quiet-out") quiet_out = true;
        else if (a == "--rebalance") do_rebalance = true;
        else if (a == "--serve") {
            if (!parse_int_arg("--serve", need("--serve"), 1, 65535, serve_port)) return 2;
        } else if (a == "--host") {
            bind_host = need("--host");
            if (bind_host.empty()) {
                std::fprintf(stderr, "invalid value for --host: empty\n");
                return 2;
            }
        } else if (a == "--webui-dir") webui_dir = need("--webui-dir");
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "missing required --model-dir (see --help)\n");
        return 2;
    }

    strata::mistral5::Mistral5Engine engine;
    std::string err;
    if (!engine.load(model_dir, opts, err)) {
        std::fprintf(stderr, "ERROR loading model: %s\n", err.c_str());
        return 1;
    }

    if (serve_port > 0) {
        setenv("MISTRAL5_HOST", bind_host.c_str(), 1);
        float default_temp = temp_set ? gen.temperature : 1.0f;
        return strata::mistral5::run_http_server(
            engine, serve_port, default_temp, gen.top_p, gen.min_p, gen.top_k,
            gen.mtp_depth, opts.enable_vision, opts.enable_mtp, opts.max_ctx, webui_dir, bind_host, gen.mtp_conf_threshold);
    }

    auto stats_delta = [](const strata::mistral5::Mistral5Stats& a,
                          const strata::mistral5::Mistral5Stats& b) {
        strata::mistral5::Mistral5Stats d = b;
        d.expert_hits -= a.expert_hits;
        d.expert_misses -= a.expert_misses;
        d.prefill_ms -= a.prefill_ms;
        d.prefill_tokens -= a.prefill_tokens;
        d.decode_ms -= a.decode_ms;
        d.decode_tokens -= a.decode_tokens;
        d.mtp_proposed -= a.mtp_proposed;
        d.mtp_accepted -= a.mtp_accepted;
        d.mtp_early_exits -= a.mtp_early_exits;
        return d;
    };
    auto print_stats = [&](const strata::mistral5::Mistral5Stats& s, const char* tag) {
        uint64_t total_exp = s.expert_hits + s.expert_misses;
        double hit_pct = total_exp ? (100.0 * (double)s.expert_hits / (double)total_exp) : 0.0;
        double pf_tps = s.prefill_ms > 0 ? (1000.0 * s.prefill_tokens / s.prefill_ms) : 0.0;
        double dc_tps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
        if (s.mtp_proposed > 0) {
            double acc_pct = 100.0 * (double)s.mtp_accepted / (double)s.mtp_proposed;
            std::fprintf(stderr,
                "%s[stats] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s) | "
                "expert hit: %.1f%% (%llu/%llu) | mtp accept: %.1f%% (%llu/%llu, early_exit=%llu)\n",
                tag, s.prefill_tokens, s.prefill_ms, pf_tps,
                s.decode_tokens, s.decode_ms, dc_tps,
                hit_pct, (unsigned long long)s.expert_hits, (unsigned long long)total_exp,
                acc_pct, (unsigned long long)s.mtp_accepted, (unsigned long long)s.mtp_proposed,
                (unsigned long long)s.mtp_early_exits);
        } else {
            std::fprintf(stderr,
                "%s[stats] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s) | "
                "expert hit: %.1f%% (%llu/%llu)\n",
                tag, s.prefill_tokens, s.prefill_ms, pf_tps,
                s.decode_tokens, s.decode_ms, dc_tps,
                hit_pct, (unsigned long long)s.expert_hits, (unsigned long long)total_exp);
        }
        if (opts.enable_gpu_verify || opts.use_scaled_f16) {
            const auto& vs = s.verify_state;
            std::fprintf(stderr,
                "[verify] fnv1a=0x%08x steps=%u max_abs=%.4g nonfinite=%u overflow_rows=%u repaired=%u "
                "gpu_exp_hits=%u gpu_exp_miss=%u\n",
                vs.token_fnv1a, vs.step_count, (double)s.verify_max_abs,
                vs.nonfinite_count, vs.overflow_rows, vs.repair_rows,
                vs.expert_vram_hits, vs.expert_ram_misses);
        }
    };

    auto run_once = [&](const char* label) -> bool {
        std::fprintf(stderr, "\n=== %s ===\n", label);
        if (!quiet_out) {
            std::printf("%s", prompt.c_str());
            std::fflush(stdout);
        }
        auto cb = [&](int32_t, const std::string& piece) {
            if (!quiet_out) {
                std::printf("%s", piece.c_str());
                std::fflush(stdout);
            }
        };
        auto s0 = engine.stats();
        bool ok = image_path.empty()
            ? engine.generate(prompt, gen, cb, err)
            : engine.generate_with_image(prompt, image_path, gen, cb, err);
        if (!quiet_out) {
            std::printf("\n");
        }
        if (!ok) {
            std::fprintf(stderr, "ERROR during generation: %s\n", err.c_str());
            return false;
        }
        auto s1 = engine.stats();
        strata::mistral5::Mistral5Stats s = stats_delta(s0, s1);
        s.verify_state = s1.verify_state;
        s.verify_max_abs = s1.verify_max_abs;
        print_stats(s, "");
        return true;
    };

    // Sweep mode (profiling aid): STRATA_SWEEP="name:use_mtp:depth:conf:temp:max_tokens;..."
    // Runs several generation configs in one process (saves the 45 s model load per config).
    if (const char* sweep_env = std::getenv("STRATA_SWEEP"); sweep_env && *sweep_env) {
        std::string s(sweep_env);
        size_t start = 0;
        while (start < s.size()) {
            size_t end = s.find(';', start);
            if (end == std::string::npos) end = s.size();
            std::string item = s.substr(start, end - start);
            start = end + 1;
            if (item.empty()) continue;
            std::vector<std::string> f;
            size_t p = 0;
            while (true) {
                size_t q = item.find(':', p);
                if (q == std::string::npos) { f.push_back(item.substr(p)); break; }
                f.push_back(item.substr(p, q - p));
                p = q + 1;
            }
            if (f.size() < 6) { std::fprintf(stderr, "bad sweep item: %s\n", item.c_str()); return 2; }
            strata::mistral5::GenerateParams g = gen;
            int v_use_mtp = 0, v_depth = 0, v_max_tokens = 0;
            double v_conf = 0.0, v_temp = 0.0;
            if (!parse_int_arg("STRATA_SWEEP use_mtp", f[1].c_str(), 0, 1, v_use_mtp) ||
                !parse_int_arg("STRATA_SWEEP mtp_depth", f[2].c_str(), 1, 8, v_depth) ||
                !parse_double_arg("STRATA_SWEEP mtp_conf_threshold", f[3].c_str(), 0.0, 0.999999, v_conf) ||
                !parse_double_arg("STRATA_SWEEP temperature", f[4].c_str(), 0.0, 1000.0, v_temp) ||
                !parse_int_arg("STRATA_SWEEP max_tokens", f[5].c_str(), 1, 10000000, v_max_tokens)) {
                std::fprintf(stderr, "bad sweep item: %s\n", item.c_str());
                return 2;
            }
            g.use_mtp = v_use_mtp != 0;
            g.mtp_depth = v_depth;
            g.mtp_conf_threshold = (float)v_conf;
            g.temperature = (float)v_temp;
            g.max_tokens = v_max_tokens;
            std::string run_prompt = prompt;
            if (f.size() > 6 && !f[6].empty()) {
                std::string ppath = f[6];
                if (ppath[0] == '@') {
                    std::FILE* pf = std::fopen(ppath.c_str() + 1, "rb");
                    if (pf) {
                        std::fseek(pf, 0, SEEK_END);
                        long sz = std::ftell(pf);
                        std::fseek(pf, 0, SEEK_SET);
                        std::string txt((size_t)std::max(0L, sz), '\0');
                        if (sz > 0) (void)std::fread(&txt[0], 1, (size_t)sz, pf);
                        std::fclose(pf);
                        // Match run_bench.sh's `tr -d '\n'` (prompt files may contain internal newlines).
                        std::string stripped;
                        stripped.reserve(txt.size());
                        for (char ch : txt) if (ch != '\n' && ch != '\r') stripped.push_back(ch);
                        txt.swap(stripped);
                        run_prompt = txt;
                    }
                } else {
                    run_prompt = ppath;
                }
            }
            if (f.size() > 7 && !f[7].empty()) {
                int v_adaptive = 0;
                if (!parse_int_arg("STRATA_SWEEP use_adaptive_depth", f[7].c_str(), 0, 1, v_adaptive)) {
                    std::fprintf(stderr, "bad sweep item: %s\n", item.c_str());
                    return 2;
                }
                if (v_adaptive == 0) setenv("STRATA_NO_ADAPTIVE_DEPTH", "1", 1);
                else unsetenv("STRATA_NO_ADAPTIVE_DEPTH");
            }
            auto before = engine.stats();
            std::vector<int32_t> ids;
            std::string text;
            auto cb = [&](int32_t id, const std::string& piece) { ids.push_back(id); text += piece; };
            bool ok = image_path.empty()
                ? engine.generate(run_prompt, g, cb, err)
                : engine.generate_with_image(run_prompt, image_path, g, cb, err);
            auto after = engine.stats();
            double pf_ms = after.prefill_ms - before.prefill_ms;
            double dc_ms = after.decode_ms - before.decode_ms;
            int pf_tok = after.prefill_tokens - before.prefill_tokens;
            int dc_tok = after.decode_tokens - before.decode_tokens;
            uint64_t prop = after.mtp_proposed - before.mtp_proposed;
            uint64_t acc = after.mtp_accepted - before.mtp_accepted;
            uint64_t ee = after.mtp_early_exits - before.mtp_early_exits;
            uint32_t h = 2166136261u;
            for (int32_t id : ids) { h ^= (uint32_t)id; h *= 16777619u; }
            std::fprintf(stderr,
                "[sweep] %s ok=%d prefill=%d/%.1fms (%.1f tok/s) decode=%d/%.1fms (%.2f tok/s) mtp=%llu/%llu (%.1f%%) ee=%llu n_ids=%zu hash=%08x\n",
                f[0].c_str(), (int)ok, pf_tok, pf_ms, pf_ms > 0 ? 1000.0 * pf_tok / pf_ms : 0.0,
                dc_tok, dc_ms, dc_ms > 0 ? 1000.0 * dc_tok / dc_ms : 0.0,
                (unsigned long long)acc, (unsigned long long)prop, prop ? 100.0 * acc / prop : 0.0,
                (unsigned long long)ee, ids.size(), h);
            if (!ok) { std::fprintf(stderr, "ERROR during sweep %s: %s\n", f[0].c_str(), err.c_str()); return 1; }
            const char* dump_cfg = std::getenv("STRATA_SWEEP_DUMP_CFG");
            const char* dump_path = std::getenv("STRATA_SWEEP_DUMP");
            if (dump_cfg && dump_path && f[0] == dump_cfg) {
                std::string out = run_prompt + text + "\n";
                std::FILE* df = std::fopen(dump_path, "wb");
                if (df) { std::fwrite(out.data(), 1, out.size(), df); std::fclose(df); }
            }
        }
        return 0;
    }

    if (!sweep_conf.empty() || !sweep_depth.empty()) {
        std::vector<float> confs = sweep_conf.empty() ? std::vector<float>{gen.mtp_conf_threshold} : sweep_conf;
        std::vector<int> depths = sweep_depth.empty() ? std::vector<int>{gen.mtp_depth} : sweep_depth;
        for (float c : confs) {
            for (int d : depths) {
                gen.mtp_conf_threshold = c;
                gen.mtp_depth = d;
                // Keep prefix cache between sweep points: after the first full prefill, later points
                // restore the nearest mid-prompt checkpoint and only prefill the remaining suffix.
                auto s0 = engine.stats();
                std::string e;
                auto noop_cb = [](int32_t, const std::string&) {};
                bool ok = image_path.empty()
                    ? engine.generate(prompt, gen, noop_cb, e)
                    : engine.generate_with_image(prompt, image_path, gen, noop_cb, e);
                if (!ok) {
                    std::fprintf(stderr, "ERROR during sweep generation: %s\n", e.c_str());
                    return 1;
                }
                auto s1 = engine.stats();
                auto s = stats_delta(s0, s1);
                char tag[96];
                std::snprintf(tag, sizeof(tag), "[sweep conf=%.3f depth=%d] ", c, d);
                print_stats(s, tag);
            }
        }
        return 0;
    }

    for (int r = 0; r < bench_runs; ++r) {
        if (r > 0) engine.reset();
        char label[64];
        if (bench_runs > 1) std::snprintf(label, sizeof(label), "Run %d/%d", r + 1, bench_runs);
        else std::snprintf(label, sizeof(label), "Run 1");
        if (!run_once(label)) return 1;
    }
    if (do_rebalance) {
        int swaps = engine.rebalance_expert_cache();
        std::fprintf(stderr, "[mistral5] Rebalanced V100 expert cache: %d swaps\n", swaps);
        engine.reset();
        if (!run_once("Run 2 (after rebalance)")) return 1;
    }
    return 0;
}

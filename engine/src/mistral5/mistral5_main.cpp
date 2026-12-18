#include "strata/mistral5/engine.hpp"
#include "mistral5_server.hpp"

#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model-dir <path> [options]\n"
        "  --prompt <text>         Input prompt (default: 'The capital of France is')\n"
        "  --image <path>          Input image for Pixtral Vision (auto-enables --vision)\n"
        "  --vision                Load Pixtral Vision encoder (FP16, ~3.08 GiB)\n"
        "  --max-tokens <N>        Tokens to generate (default: 64)\n"
        "  --ctx <N>               Max context length (default: 65536)\n"
        "  --vram-cache-gb <GB>    Expert cache size in GiB (0 = auto)\n"
        "  --gpu <id>              CUDA device ID for Stage 0 (default: 0)\n"
        "  --gpu2 <id>             CUDA device ID for Stage 1 (2-GPU layer-split; -1 = disabled)\n"
        "  --gpus <id0,id1>        Shorthand for 2-GPU layer-split (e.g. --gpus 0,1)\n"
        "  --split-block <N>       Block index starting Stage 1 (-1 = auto VRAM-balanced)\n"
        "  --cpu-threads <N>       CPU AVX2 worker threads (0 = auto)\n"
        "  --temp <T>              Sampling temperature (default: 0.0 greedy; serve default: 1.0)\n"
        "  --top-p <P>             Nucleus top-p (default: 1.0)\n"
        "  --min-p <P>             Min-p relative floor (default: 0.005)\n"
        "  --top-k <K>             Top-k filter (default: 0 disabled)\n"
        "  --no-mtp                Disable MTP (depth 3) speculative decoding\n"
        "  --mtp-depth <1..3>      MTP speculative draft depth (default: 3)\n"
        "  --no-cuda-graph         Disable CUDA Graph capture for T=1 decode\n"
        "  --split-half            Use GGML split-half MXFP4 nibble order instead of OCP interleaved\n"
        "  --scaled-f16            Enable power-of-2 row-scaled FP16 packing [4096, 8192) + FP64 repair (#32)\n"
        "  --gpu-verify            Enable 32-byte GPU-resident verify state (FNV-1a hash, NaN/max_abs) (#32)\n"
        "  --moe-qgemm-ref         Use vm_qgemm4_tc-style 64x64x32 SMEM-dequant WMMA MoE kernel for A/B (#32)\n"
        "  --logits-chunk <V>      Tile greedy LM head + argmax in chunks of <V> vocab rows (#32)\n"
        "  --rebalance             Rebalance V100 expert cache after warmup pass and run 2nd pass\n"
        "  --serve <port>          Launch IKISUGI WebUI & OpenAI-compatible HTTP server on <port>\n"
        "  --webui-dir <path>      Static WebUI directory (default: /home/ryu/projects/IKISUGI-mistral5/terminal/serve/web)\n",
        prog);
}

int main(int argc, char** argv) {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
    std::string model_dir = "/mnt/data1/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL";
    std::string prompt = "The capital of France is";
    std::string image_path;
    std::string webui_dir = "/home/ryu/projects/IKISUGI-mistral5/terminal/serve/web";
    strata::mistral5::Mistral5Options opts;
    strata::mistral5::GenerateParams gen;
    bool do_rebalance = false;
    int serve_port = 0;
    bool temp_set = false;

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
        else if (a == "--max-tokens") gen.max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--ctx") opts.max_ctx = std::atoi(need("--ctx"));
        else if (a == "--gpu") opts.gpu_id = std::atoi(need("--gpu"));
        else if (a == "--gpu2") opts.gpu2_id = std::atoi(need("--gpu2"));
        else if (a == "--gpus") {
            std::string s = need("--gpus");
            size_t comma = s.find(',');
            if (comma == std::string::npos) {
                opts.gpu_id = std::atoi(s.c_str());
                opts.gpu2_id = -1;
            } else {
                opts.gpu_id = std::atoi(s.substr(0, comma).c_str());
                opts.gpu2_id = std::atoi(s.substr(comma + 1).c_str());
            }
        }
        else if (a == "--split-block") opts.split_block = std::atoi(need("--split-block"));
        else if (a == "--vram-cache-gb") opts.vram_cache_gb = std::atof(need("--vram-cache-gb"));
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(need("--cpu-threads"));
        else if (a == "--temp") { gen.temperature = (float)std::atof(need("--temp")); temp_set = true; }
        else if (a == "--top-p") gen.top_p = (float)std::atof(need("--top-p"));
        else if (a == "--min-p") gen.min_p = (float)std::atof(need("--min-p"));
        else if (a == "--top-k") gen.top_k = std::atoi(need("--top-k"));
        else if (a == "--no-mtp") { opts.enable_mtp = false; gen.use_mtp = false; }
        else if (a == "--mtp-depth") gen.mtp_depth = std::atoi(need("--mtp-depth"));
        else if (a == "--mtp-conf") gen.mtp_conf_threshold = (float)std::atof(need("--mtp-conf"));
        else if (a == "--no-cuda-graph") opts.use_cuda_graph = false;
        else if (a == "--split-half") opts.mxfp4_split_half = true;
        else if (a == "--scaled-f16") opts.use_scaled_f16 = true;
        else if (a == "--gpu-verify") opts.enable_gpu_verify = true;
        else if (a == "--moe-qgemm-ref") opts.use_qgemm4_tc_ref = true;
        else if (a == "--logits-chunk") opts.logits_chunk_vocab = std::atoi(need("--logits-chunk"));
        else if (a == "--rebalance") do_rebalance = true;
        else if (a == "--serve") serve_port = std::atoi(need("--serve"));
        else if (a == "--webui-dir") webui_dir = need("--webui-dir");
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }

    strata::mistral5::Mistral5Engine engine;
    std::string err;
    if (!engine.load(model_dir, opts, err)) {
        std::fprintf(stderr, "ERROR loading model: %s\n", err.c_str());
        return 1;
    }

    if (serve_port > 0) {
        float default_temp = temp_set ? gen.temperature : 1.0f;
        return strata::mistral5::run_http_server(
            engine, serve_port, default_temp, gen.top_p, gen.min_p, gen.top_k,
            gen.mtp_depth, opts.enable_vision, opts.enable_mtp, opts.max_ctx, webui_dir, gen.mtp_conf_threshold);
    }

    auto run_once = [&](const char* label) -> bool {
        std::fprintf(stderr, "\n=== %s ===\n", label);
        std::printf("%s", prompt.c_str());
        std::fflush(stdout);
        auto cb = [](int32_t, const std::string& piece) {
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
        };
        bool ok = image_path.empty()
            ? engine.generate(prompt, gen, cb, err)
            : engine.generate_with_image(prompt, image_path, gen, cb, err);
        std::printf("\n");
        if (!ok) {
            std::fprintf(stderr, "ERROR during generation: %s\n", err.c_str());
            return false;
        }
        auto s = engine.stats();
        uint64_t total_exp = s.expert_hits + s.expert_misses;
        double hit_pct = total_exp ? (100.0 * (double)s.expert_hits / (double)total_exp) : 0.0;
        double pf_tps = s.prefill_ms > 0 ? (1000.0 * s.prefill_tokens / s.prefill_ms) : 0.0;
        double dc_tps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
        if (s.mtp_proposed > 0) {
            double acc_pct = 100.0 * (double)s.mtp_accepted / (double)s.mtp_proposed;
            std::fprintf(stderr,
                "[stats] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s) | "
                "expert hit: %.1f%% (%llu/%llu) | mtp accept: %.1f%% (%llu/%llu, early_exit=%llu)\n",
                s.prefill_tokens, s.prefill_ms, pf_tps,
                s.decode_tokens, s.decode_ms, dc_tps,
                hit_pct, (unsigned long long)s.expert_hits, (unsigned long long)total_exp,
                acc_pct, (unsigned long long)s.mtp_accepted, (unsigned long long)s.mtp_proposed,
                (unsigned long long)s.mtp_early_exits);
        } else {
            std::fprintf(stderr,
                "[stats] prefill: %d tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s) | "
                "expert hit: %.1f%% (%llu/%llu)\n",
                s.prefill_tokens, s.prefill_ms, pf_tps,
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
        return true;
    };

    if (!run_once("Run 1")) return 1;
    if (do_rebalance) {
        int swaps = engine.rebalance_expert_cache();
        std::fprintf(stderr, "[mistral5] Rebalanced V100 expert cache: %d swaps\n", swaps);
        engine.reset();
        if (!run_once("Run 2 (after rebalance)")) return 1;
    }
    return 0;
}

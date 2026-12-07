// src/haru/haru_m2_test.cpp - Standalone C++/CUDA verification & benchmark for M1/M2 (zero PyTorch).
#include "strata/haru/audio_head.hpp"
#include "strata/haru/config.hpp"
#include "strata/haru/device_policy.hpp"
#include "strata/haru/safetensors.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::haru;

static void write_f32_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

int main(int argc, char** argv) {
    const std::string model_dir = (argc > 1) ? argv[1] : "/mnt/data1/models/Haru-122B-A10B-Preview-GGUF";
    const std::string quant = (argc > 2) ? argv[2] : "NVFP4";
    const bool dump_ref = (argc > 3 && std::string(argv[3]) == "--dump");

    std::string err;
    TopologyPlan topo;
    if (!probe_topology(-1, -2, topo, err)) {
        std::fprintf(stderr, "probe_topology failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M1] Detected %zu GPU(s), main=%d, peer=%d (p2p=%d)\n",
                topo.gpus.size(), topo.main_device, topo.peer_device, topo.peer_p2p ? 1 : 0);
    for (const auto& g : topo.gpus) {
        std::printf("  GPU %d: %s (sm_%d, %.2f / %.2f GiB free)\n",
                    g.device_id, g.name.c_str(), g.sm_version(),
                    (double)g.free_vram / (1 << 30), (double)g.total_vram / (1 << 30));
    }

    HaruConfig cfg;
    if (!load_haru_config(model_dir + "/config.json", cfg, err)) {
        std::fprintf(stderr, "load_haru_config failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M1] Config: sr=%d, frame=%d, latent=%d, H=%d, V=%d, head_layers=%d (ffn=%d, guidance=%.2f)\n",
                cfg.sample_rate, cfg.frame_samples, cfg.latent_dim, cfg.hidden_size(), cfg.lm.vocab_size,
                cfg.head.num_layers, cfg.head.ffn_dim(), cfg.head.guidance_scale);

    const std::string audio_st_path =
        model_dir + "/" + quant + "/Haru-122B-A10B-Preview-" + quant + "-audio.safetensors";
    const std::string gguf_path =
        model_dir + "/" + quant + "/Haru-122B-A10B-Preview-" + quant + "-00001-of-00002.gguf";

    SafeTensorsFile audio_st;
    if (!audio_st.open(audio_st_path, err)) {
        std::fprintf(stderr, "SafeTensorsFile::open failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M1] Opened %s (%zu tensors)\n", audio_st_path.c_str(), audio_st.tensors().size());

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    AudioProjector user_proj, model_proj;
    if (!user_proj.load(audio_st, "user_audio_proj", cfg.latent_dim, cfg.hidden_size(), err) ||
        !model_proj.load(audio_st, "model_audio_proj", cfg.latent_dim, cfg.hidden_size(), err)) {
        std::fprintf(stderr, "AudioProjector::load failed: %s\n", err.c_str());
        return 1;
    }

    MeanFlowHead mf_head;
    if (!mf_head.load(audio_st, cfg.head, err)) {
        std::fprintf(stderr, "MeanFlowHead::load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M2] Loaded AudioProjectors (%.1f MiB) + MeanFlowHead (%.1f MiB)\n",
                (double)(user_proj.vram_bytes() + model_proj.vram_bytes()) / (1024.0 * 1024.0),
                (double)mf_head.vram_bytes() / (1024.0 * 1024.0));

    // Deterministic test inputs (matching Python reference check script)
    const int H = cfg.hidden_size();
    const int D = cfg.latent_dim;
    std::vector<uint16_t> h_lat(D), h_hid(H), h_noise(D);
    for (int i = 0; i < D; ++i) {
        h_lat[i] = f32_to_f16(std::sin(0.13f * (float)(i + 1)));
        h_noise[i] = f32_to_f16(std::cos(0.17f * (float)(i + 1)));
    }
    for (int i = 0; i < H; ++i) {
        h_hid[i] = f32_to_f16(0.5f * std::sin(0.011f * (float)(i + 1)));
    }

    __half *d_lat = nullptr, *d_proj_out = nullptr, *d_hid = nullptr, *d_noise = nullptr;
    float* d_mf_out = nullptr;
    cudaMalloc(&d_lat, D * sizeof(__half));
    cudaMalloc(&d_proj_out, H * sizeof(__half));
    cudaMalloc(&d_hid, H * sizeof(__half));
    cudaMalloc(&d_noise, D * sizeof(__half));
    cudaMalloc(&d_mf_out, D * sizeof(float));
    cudaMemcpy(d_lat, h_lat.data(), D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hid, h_hid.data(), H * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_noise, h_noise.data(), D * sizeof(__half), cudaMemcpyHostToDevice);

    if (!user_proj.forward(cublas, stream, d_lat, d_proj_out, 1, false, err)) {
        std::fprintf(stderr, "user_proj.forward failed: %s\n", err.c_str());
        return 1;
    }
    if (!mf_head.sample(cublas, stream, d_hid, d_noise, d_mf_out, 1, cfg.head.guidance_scale, 1, err)) {
        std::fprintf(stderr, "mf_head.sample failed: %s\n", err.c_str());
        return 1;
    }
    cudaStreamSynchronize(stream);

    std::vector<uint16_t> proj_out_f16(H);
    std::vector<float> proj_out(H), mf_eager(D), mf_graph(D);
    cudaMemcpy(proj_out_f16.data(), d_proj_out, H * sizeof(__half), cudaMemcpyDeviceToHost);
    for (int i = 0; i < H; ++i) proj_out[i] = f16_to_f32(proj_out_f16[i]);
    cudaMemcpy(mf_eager.data(), d_mf_out, D * sizeof(float), cudaMemcpyDeviceToHost);

    // CUDA-graphed B=1 path + timing
    if (!mf_head.sample_t1(cublas, stream, d_hid, d_noise, d_mf_out, cfg.head.guidance_scale, 1, err)) {
        std::fprintf(stderr, "mf_head.sample_t1 failed: %s\n", err.c_str());
        return 1;
    }
    cudaStreamSynchronize(stream);
    cudaMemcpy(mf_graph.data(), d_mf_out, D * sizeof(float), cudaMemcpyDeviceToHost);

    float max_diff_graph = 0.0f;
    for (int i = 0; i < D; ++i) max_diff_graph = std::max(max_diff_graph, std::fabs(mf_eager[i] - mf_graph[i]));

    // Benchmark 100 iterations of graphed MeanFlowHead
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) {
        mf_head.sample_t1(cublas, stream, d_hid, d_noise, d_mf_out, cfg.head.guidance_scale, 1, err);
    }
    cudaStreamSynchronize(stream);
    const auto t1 = std::chrono::steady_clock::now();
    const double mf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;
    std::printf("[M2] MeanFlowHead eager vs graph max_diff=%.3e, graphed latency=%.3f ms/frame\n",
                max_diff_graph, mf_ms);

    // TextIOHead (GGUF embed_tokens on CPU + lm_head FP16 on GPU)
    TextIOHead text_io;
    const std::vector<int> stream_ids = {cfg.pad_token_id, cfg.eop_token_id, cfg.lm.eos_token_id};
    if (!text_io.load_from_gguf(gguf_path, cfg.lm.vocab_size, H, stream_ids, /*quantize_int8=*/false, err)) {
        std::fprintf(stderr, "TextIOHead::load_from_gguf failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M2] TextIOHead loaded: GPU=%.1f MiB, CPU embed=%.1f MiB\n",
                (double)text_io.vram_bytes() / (1024.0 * 1024.0),
                (double)text_io.host_bytes() / (1024.0 * 1024.0));

    float* d_logits = nullptr;
    float* d_stream_logits = nullptr;
    cudaMalloc(&d_logits, (size_t)cfg.lm.vocab_size * sizeof(float));
    cudaMalloc(&d_stream_logits, stream_ids.size() * sizeof(float));

    text_io.embed_token(cfg.pad_token_id, d_proj_out, stream, err);
    text_io.compute_logits(cublas, stream, d_hid, d_logits, err);
    text_io.compute_fp32_stream_logits(stream, d_hid, d_stream_logits, err);
    cudaStreamSynchronize(stream);

    const auto lt0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        text_io.compute_logits(cublas, stream, d_hid, d_logits, err);
        text_io.compute_fp32_stream_logits(stream, d_hid, d_stream_logits, err);
    }
    cudaStreamSynchronize(stream);
    const auto lt1 = std::chrono::steady_clock::now();
    const double lm_ms = std::chrono::duration<double, std::milli>(lt1 - lt0).count() / 20.0;

    std::vector<float> logits_host(cfg.lm.vocab_size), stream_logits_host(stream_ids.size());
    cudaMemcpy(logits_host.data(), d_logits, (size_t)cfg.lm.vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(stream_logits_host.data(), d_stream_logits, stream_ids.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("[M2] TextIOHead FP16 lm_head latency=%.3f ms/frame | PAD=%.4f EOP=%.4f EOS=%.4f\n",
                lm_ms, stream_logits_host[0], stream_logits_host[1], stream_logits_host[2]);

    if (dump_ref) {
        write_f32_bin("/tmp/haru_m2_proj.bin", proj_out);
        write_f32_bin("/tmp/haru_m2_mf.bin", mf_graph);
        write_f32_bin("/tmp/haru_m2_logits.bin", logits_host);
        write_f32_bin("/tmp/haru_m2_stream_logits.bin", stream_logits_host);
        std::printf("[M2] Dumped C++/CUDA outputs to /tmp/haru_m2_*.bin\n");
    }

    cudaFree(d_lat);
    cudaFree(d_proj_out);
    cudaFree(d_hid);
    cudaFree(d_noise);
    cudaFree(d_mf_out);
    cudaFree(d_logits);
    cudaFree(d_stream_logits);
    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return 0;
}

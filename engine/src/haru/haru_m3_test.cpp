// src/haru/haru_m3_test.cpp - Standalone C++/CUDA VibeVoiceCodec verification & benchmark (zero PyTorch).
#include "strata/haru/config.hpp"
#include "strata/haru/device_policy.hpp"
#include "strata/haru/safetensors.hpp"
#include "strata/haru/vibevoice_codec.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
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
    const bool dump_ref = (argc > 2 && std::string(argv[2]) == "--dump");

    std::string err;
    TopologyPlan topo;
    if (!probe_topology(-1, -2, topo, err)) {
        std::fprintf(stderr, "probe_topology failed: %s\n", err.c_str());
        return 1;
    }

    HaruConfig cfg;
    if (!load_haru_config(model_dir + "/config.json", cfg, err)) {
        std::fprintf(stderr, "load_haru_config failed: %s\n", err.c_str());
        return 1;
    }

    SafeTensorsFile codec_st;
    if (!codec_st.open(model_dir + "/codec.safetensors", err)) {
        std::fprintf(stderr, "SafeTensorsFile::open failed: %s\n", err.c_str());
        return 1;
    }

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    VibeVoiceCodec codec;
    if (!codec.load(codec_st, cfg.codec, err)) {
        std::fprintf(stderr, "VibeVoiceCodec::load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[M3] Loaded VibeVoiceCodec: VRAM=%.1f MiB, latent_scale=%.6f, latent_bias=%.6f\n",
                (double)codec.vram_bytes() / (1024.0 * 1024.0), codec.latent_scale(), codec.latent_bias());

    // 4-frame deterministic synthetic speech-like signal (12,800 samples @ 24 kHz)
    const int n_frames = 4;
    const int F = codec.frame_samples();
    const int D = codec.latent_dim();
    std::vector<float> audio((size_t)n_frames * F);
    for (int i = 0; i < n_frames * F; ++i) {
        float t = (float)i / 24000.0f;
        audio[i] = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * t) +
                   0.15f * std::sin(2.0f * 3.14159265f * 660.0f * t);
    }

    // 1) Chunked clip encode (chunk_frames=2 to test state carry-over across chunks)
    std::vector<float> lat_chunked;
    if (!codec.encode_clip_host(cublas, stream, audio.data(), (int)audio.size(), lat_chunked, 2, err)) {
        std::fprintf(stderr, "encode_clip_host failed: %s\n", err.c_str());
        return 1;
    }

    // 2) Streaming 1-frame graphed encode (frame by frame, 4 frames)
    if (!codec.reset_encoder_state(stream, err)) return 1;
    float *d_aud = nullptr, *d_lat = nullptr;
    cudaMalloc(&d_aud, (size_t)F * sizeof(float));
    cudaMalloc(&d_lat, (size_t)D * sizeof(float));
    std::vector<float> lat_stream((size_t)n_frames * D);
    for (int f = 0; f < n_frames; ++f) {
        cudaMemcpyAsync(d_aud, audio.data() + (size_t)f * F, (size_t)F * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (!codec.encode_frame_t1(cublas, stream, d_aud, d_lat, err)) {
            std::fprintf(stderr, "encode_frame_t1 failed: %s\n", err.c_str());
            return 1;
        }
        cudaMemcpyAsync(lat_stream.data() + (size_t)f * D, d_lat, (size_t)D * sizeof(float), cudaMemcpyDeviceToHost,
                        stream);
    }
    cudaStreamSynchronize(stream);

    float enc_stream_diff = 0.0f;
    for (size_t i = 0; i < lat_chunked.size(); ++i)
        enc_stream_diff = std::max(enc_stream_diff, std::fabs(lat_chunked[i] - lat_stream[i]));
    std::printf("[M3] Encoder chunked vs 1-frame graphed stream max_diff=%.3e\n", enc_stream_diff);

    // 3) Streaming 1-frame graphed decode (frame by frame, 4 frames)
    if (!codec.reset_decoder_state(stream, err)) return 1;
    std::vector<float> dec_stream((size_t)n_frames * F);
    for (int f = 0; f < n_frames; ++f) {
        cudaMemcpyAsync(d_lat, lat_stream.data() + (size_t)f * D, (size_t)D * sizeof(float), cudaMemcpyHostToDevice,
                        stream);
        if (!codec.decode_frame_t1(cublas, stream, d_lat, d_aud, err)) {
            std::fprintf(stderr, "decode_frame_t1 failed: %s\n", err.c_str());
            return 1;
        }
        cudaMemcpyAsync(dec_stream.data() + (size_t)f * F, d_aud, (size_t)F * sizeof(float), cudaMemcpyDeviceToHost,
                        stream);
    }
    cudaStreamSynchronize(stream);

    // 4) Benchmark 100 iterations of graphed encode_frame_t1 and decode_frame_t1
    const auto te0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) codec.encode_frame_t1(cublas, stream, d_aud, d_lat, err);
    cudaStreamSynchronize(stream);
    const auto te1 = std::chrono::steady_clock::now();

    const auto td0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) codec.decode_frame_t1(cublas, stream, d_lat, d_aud, err);
    cudaStreamSynchronize(stream);
    const auto td1 = std::chrono::steady_clock::now();

    const double enc_ms = std::chrono::duration<double, std::milli>(te1 - te0).count() / 100.0;
    const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count() / 100.0;
    std::printf("[M3] Graphed 1-frame latency (V100): encode=%.3f ms/frame, decode=%.3f ms/frame (total=%.3f ms)\n",
                enc_ms, dec_ms, enc_ms + dec_ms);

    if (dump_ref) {
        write_f32_bin("/tmp/haru_m3_enc.bin", lat_stream);
        write_f32_bin("/tmp/haru_m3_dec.bin", dec_stream);
        std::printf("[M3] Dumped C++/CUDA codec outputs to /tmp/haru_m3_*.bin\n");
    }

    cudaFree(d_aud);
    cudaFree(d_lat);
    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return 0;
}

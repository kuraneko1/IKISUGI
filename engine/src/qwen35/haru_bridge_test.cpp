#include "strata/qwen35/engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
const char* haru_llama_error(void);
void* haru_llama_open(const char* path, int threads, int context, int batch, int gpu_expert_layers);
void haru_llama_close(void* handle);
int haru_llama_n_embd(void* handle);
void haru_llama_reset(void* handle);
int haru_llama_forward(void* handle, const float* x, int n, int start, float* out);
int haru_llama_forward_cuda(void* handle, const void* x_dev, int x_device, int dtype_code, int n, int start,
                            void* out_dev, int out_device, void* torch_stream);
int haru_llama_snapshot_save(void* handle, const char* key, int pos);
int haru_llama_snapshot_restore(void* handle, const char* key);
}

static int run_synthetic_tests() {
    // C ABI null-safety & error reporting checks
    if (haru_llama_n_embd(nullptr) != 0) {
        std::fprintf(stderr, "[FAIL] haru_llama_n_embd(nullptr) != 0\n");
        return 1;
    }
    if (haru_llama_open(nullptr, 4, 64, 8, 48) != nullptr) {
        std::fprintf(stderr, "[FAIL] haru_llama_open(nullptr) succeeded\n");
        return 1;
    }
    if (!haru_llama_error() || !*haru_llama_error()) {
        std::fprintf(stderr, "[FAIL] haru_llama_error() empty after null open\n");
        return 1;
    }
    if (haru_llama_forward(nullptr, nullptr, 1, 0, nullptr) == 0) {
        std::fprintf(stderr, "[FAIL] haru_llama_forward(nullptr) succeeded\n");
        return 1;
    }
    if (haru_llama_forward_cuda(nullptr, nullptr, 0, 0, 1, 0, nullptr, 0, nullptr) == 0) {
        std::fprintf(stderr, "[FAIL] haru_llama_forward_cuda(nullptr) succeeded\n");
        return 1;
    }
    if (haru_llama_snapshot_save(nullptr, "k", 0) == 0) {
        std::fprintf(stderr, "[FAIL] haru_llama_snapshot_save(nullptr) succeeded\n");
        return 1;
    }
    if (haru_llama_snapshot_restore(nullptr, "k") >= 0) {
        std::fprintf(stderr, "[FAIL] haru_llama_snapshot_restore(nullptr) did not return error\n");
        return 1;
    }
    std::printf("[PASS] Haru C ABI (forward_cuda + snapshot_save/restore) null/error checks\n");

    // Lightweight CUDA/P2P/SplitGraph/Host-packet/Snapshot/StreamPF self-tests (minimal VRAM footprint)
    std::string err;
    if (!strata::qwen35::haru_phase1_self_test(err)) {
        std::fprintf(stderr, "[FAIL] haru_phase1_self_test: %s\n", err.c_str());
        return 1;
    }
    std::printf("haru_bridge_test: ALL SYNTHETIC TESTS PASSED\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        return run_synthetic_tests();
    }
    void* h = haru_llama_open(argv[1], 4, 512, 64, 48);
    if (!h) {
        std::fprintf(stderr, "haru_llama_open failed: %s\n", haru_llama_error());
        return 1;
    }
    const int n_embd = haru_llama_n_embd(h);
    std::printf("haru_bridge_test: opened n_embd=%d\n", n_embd);
    std::vector<float> x((size_t) 12 * n_embd), out_batch((size_t) 12 * n_embd), out_seq((size_t) 12 * n_embd);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.02f * std::sin((double) i * 0.13);

    // Run 10-frame prompt batch + 2 single-frame CUDA Graph steps
    if (haru_llama_forward(h, x.data(), 10, 0, out_batch.data()) != 0 ||
        haru_llama_forward(h, x.data() + 10 * n_embd, 1, 10, out_batch.data() + 10 * n_embd) != 0 ||
        haru_llama_forward(h, x.data() + 11 * n_embd, 1, 11, out_batch.data() + 11 * n_embd) != 0) {
        std::fprintf(stderr, "haru_llama_forward batch failed: %s\n", haru_llama_error());
        haru_llama_close(h);
        return 1;
    }

    // Reset and step 1 frame at a time (12 CUDA Graph steps) and compare!
    haru_llama_reset(h);
    for (int t = 0; t < 12; ++t) {
        if (haru_llama_forward(h, x.data() + (size_t) t * n_embd, 1, t, out_seq.data() + (size_t) t * n_embd) != 0) {
            std::fprintf(stderr, "haru_llama_forward step %d failed: %s\n", t, haru_llama_error());
            haru_llama_close(h);
            return 1;
        }
    }

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < n_embd; ++i) {
        const double a = out_batch[(size_t) 11 * n_embd + i];
        const double b = out_seq[(size_t) 11 * n_embd + i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            std::fprintf(stderr, "non-finite output at %d\n", i);
            haru_llama_close(h);
            return 1;
        }
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    std::printf("haru_bridge_test: frame 11 batch+graph vs 12x graph: cos=%.8f max_diff=%.6f\n", cos_sim, max_diff);
    haru_llama_close(h);
    return cos_sim > 0.995 ? 0 : 1;
}

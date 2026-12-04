#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
const char* haru_llama_error(void);
void* haru_llama_open(const char* path, int threads, int context, int batch, int gpu_expert_layers);
void haru_llama_close(void* handle);
int haru_llama_n_embd(void* handle);
void haru_llama_reset(void* handle);
int haru_llama_forward(void* handle, const float* x, int n, int start, float* out);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: haru_bridge_test <model.gguf>\n");
        return 2;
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

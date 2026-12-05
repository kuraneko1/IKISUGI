// src/qwen35/haru_bridge.cpp - C ABI drop-in bridge (`HARU_LLAMA_LIB`) for higurashi-ai/Haru (`haru_llama`).
// Exports the 6 legacy symbols, the zero-copy CUDA forward symbol (`haru_llama_forward_cuda`), and the KV+GDN state
// snapshot cache symbols (`haru_llama_snapshot_save`, `haru_llama_snapshot_restore`), backed by IKISUGI's
// `strata::qwen35` CUDA engine.
#include "strata/qwen35/engine.hpp"

#include <string>

namespace {
thread_local std::string g_last_error;
}  // namespace

extern "C" {

const char* haru_llama_error(void) { return g_last_error.c_str(); }

void* haru_llama_open(const char* path, int threads, int context, int batch, int gpu_expert_layers) {
    if (!path) {
        g_last_error = "null GGUF path";
        return nullptr;
    }
    std::string err;
    auto* s = strata::qwen35::haru_session_open(path, threads, context, batch, gpu_expert_layers, err);
    if (!s) g_last_error = err.empty() ? "haru_session_open failed" : err;
    return s;
}

void haru_llama_close(void* handle) {
    if (handle) strata::qwen35::haru_session_close(static_cast<strata::qwen35::HaruBridgeSession*>(handle));
}

int haru_llama_n_embd(void* handle) {
    return handle ? strata::qwen35::haru_session_n_embd(static_cast<const strata::qwen35::HaruBridgeSession*>(handle))
                  : 0;
}

void haru_llama_reset(void* handle) {
    if (handle) strata::qwen35::haru_session_reset(static_cast<strata::qwen35::HaruBridgeSession*>(handle));
}

int haru_llama_forward(void* handle, const float* x, int n, int start, float* out) {
    if (!handle || !x || !out) {
        g_last_error = "null argument to haru_llama_forward";
        return 1;
    }
    std::string err;
    if (!strata::qwen35::haru_session_forward(static_cast<strata::qwen35::HaruBridgeSession*>(handle), x, n, start,
                                              out, err)) {
        g_last_error = err.empty() ? "haru_session_forward failed" : err;
        return 1;
    }
    return 0;
}

int haru_llama_forward_cuda(void* handle, const void* x_dev, int x_device, int dtype_code, int n, int start,
                            void* out_dev, int out_device, void* torch_stream) {
    if (!handle || !x_dev || !out_dev) {
        g_last_error = "null argument to haru_llama_forward_cuda";
        return 1;
    }
    std::string err;
    if (!strata::qwen35::haru_session_forward_cuda(static_cast<strata::qwen35::HaruBridgeSession*>(handle), x_dev,
                                                   x_device, dtype_code, n, start, out_dev, out_device, torch_stream,
                                                   err)) {
        g_last_error = err.empty() ? "haru_session_forward_cuda failed" : err;
        return 1;
    }
    return 0;
}

int haru_llama_snapshot_save(void* handle, const char* key, int pos) {
    if (!handle || !key || !*key) {
        g_last_error = "null or empty argument to haru_llama_snapshot_save";
        return 1;
    }
    std::string err;
    if (!strata::qwen35::haru_session_snapshot_save(static_cast<strata::qwen35::HaruBridgeSession*>(handle), key, pos,
                                                    err)) {
        g_last_error = err.empty() ? "haru_session_snapshot_save failed" : err;
        return 1;
    }
    return 0;
}

int haru_llama_snapshot_restore(void* handle, const char* key) {
    if (!handle || !key || !*key) {
        g_last_error = "null or empty argument to haru_llama_snapshot_restore";
        return -1;
    }
    std::string err;
    const int rc =
        strata::qwen35::haru_session_snapshot_restore(static_cast<strata::qwen35::HaruBridgeSession*>(handle), key, err);
    if (rc < 0) {
        g_last_error = err.empty() ? "haru_session_snapshot_restore failed" : err;
        return -1;
    }
    return rc;
}

}  // extern "C"

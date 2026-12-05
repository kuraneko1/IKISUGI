// include/strata/qwen35/engine.hpp - the Qwen3.6 / Qwen3.5-MoE / Haru-122B (GGUF architecture qwen35moe) engine path:
// `strata` hands a qwen35moe model to it at the top of main() (the family switch), strata-q36 wraps `run()`, and
// `libstrata_haru` exposes the embeddings-in / hidden-states-out C ABI for Haru full-duplex speech.
#pragma once

#include <string>

namespace strata::qwen35 {

/// The engine's command line. Returns the process exit code.
int run(int argc, char** argv);

/// Opaque session for embeddings-in / hidden-states-out (Haru full-duplex speech backbone).
struct HaruBridgeSession;

HaruBridgeSession* haru_session_open(const char* gguf_path, int threads, int context, int batch, int gpu_expert_layers,
                                     std::string& err);
void haru_session_close(HaruBridgeSession* s);
int haru_session_n_embd(const HaruBridgeSession* s);
void haru_session_reset(HaruBridgeSession* s);
bool haru_session_forward(HaruBridgeSession* s, const float* x_host, int n, int start, float* out_host,
                          std::string& err);
bool haru_session_forward_cuda(HaruBridgeSession* s, const void* x_dev, int x_device, int dtype_code, int n, int start,
                               void* out_dev, int out_device, void* torch_stream, std::string& err);
bool haru_session_snapshot_save(HaruBridgeSession* s, const char* key, int pos, std::string& err);
/// Returns 0 on cache hit (restored), 1 on cache miss (not an error), -1 on error (details in `err`).
int haru_session_snapshot_restore(HaruBridgeSession* s, const char* key, std::string& err);
bool haru_phase1_self_test(std::string& err);

}  // namespace strata::qwen35

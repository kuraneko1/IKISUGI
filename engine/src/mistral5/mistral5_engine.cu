#include "strata/mistral5/engine.hpp"
#include "mistral5_gguf.hpp"
#include "mistral5_kernels.cuh"
#include "mistral5_mxfp4_cpu.hpp"
#include "mistral5_safetensors.hpp"
#include "mistral5_tekken.hpp"
#include "mistral5_vision.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

namespace {
struct NvtxScope {
    explicit NvtxScope(const char* name) { nvtxRangePushA(name); }
    ~NvtxScope() { nvtxRangePop(); }
};
} // namespace

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace strata::mistral5 {

static bool tensor_shape_elems(const TensorEntry& te, size_t expected) {
    if (te.shape.empty()) return false;
    size_t prod = 1;
    for (int64_t d : te.shape) {
        if (d <= 0) return false;
        if (prod > std::numeric_limits<size_t>::max() / (size_t)d) return false;
        prod *= (size_t)d;
    }
    return prod == expected;
}

static bool shape_is(const TensorEntry& te, std::initializer_list<int64_t> dims) {
    if (te.shape.size() != dims.size()) return false;
    size_t i = 0;
    for (int64_t d : dims) {
        if (te.shape[i++] != d) return false;
    }
    return true;
}

// ---- DSA indexer fast-path helpers (exact top-k semantics; bitwise-exact small-T scoring) ----
static bool dsa_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}
// Strict opt-in integer environment parser (issues #111/#141/#189): empty/unset leaves out unchanged.
static bool read_env_int_strict(const char* name, int lo, int hi, int& out, std::string& err) {
    const char* v = std::getenv(name);
    if (!v || !*v) return true;
    errno = 0;
    char* endp = nullptr;
    const long long val = std::strtoll(v, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || val < (long long)lo || val > (long long)hi) {
        err = std::string("invalid ") + name + "='" + v + "' (expected " +
              std::to_string(lo) + ".." + std::to_string(hi) + ")";
        return false;
    }
    out = (int)val;
    return true;
}
static bool dsa_use_legacy_topk() {
    static const bool v = dsa_env_on("STRATA_DSA_LEGACY_TOPK");
    return v;
}
static bool dsa_use_legacy_small() {
    static const bool v = dsa_env_on("STRATA_DSA_LEGACY_SMALL");
    return v;
}
static bool dsa_use_legacy_prefill() {
    static const bool v = dsa_env_on("STRATA_DSA_LEGACY_PREFILL");
    return v;
}
static constexpr uint32_t kDsaTopkSmemMaxBytes = 49152u;
static constexpr uint32_t kDsaTopkSmemHeaderBytes = (256u + 8u) * 4u;   // hist[256] + ctr[8]
static constexpr uint32_t kDsaTopkSmemCap = (kDsaTopkSmemMaxBytes - kDsaTopkSmemHeaderBytes) / 4u;
static constexpr int kDsaSmallWarpsPerBlock = 4;
static constexpr size_t kDsaSmallWarpSmemBytes = 32u * 132u + 32u * 4u * sizeof(__half);  // 4480
static size_t dsa_small_smem_bytes(int nt) {
    size_t q = (size_t)nt * 4u * 128u * sizeof(float);
    size_t w = (size_t)nt * 4u * sizeof(float);
    size_t p = (q + w + 15u) & ~size_t(15u);
    return p + (size_t)kDsaSmallWarpsPerBlock * kDsaSmallWarpSmemBytes + 64u;
}
static void launch_dsa_scores_small_warp(float* scores, const float* qi, const float* wi,
                                         const int8_t* idx_k_q8, const __half* idx_k_s,
                                         uint32_t T, uint32_t pos0, const int32_t* d_pos,
                                         uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride,
                                         cudaStream_t stream) {
    const int nt = (int)T;
    const size_t smem = dsa_small_smem_bytes(nt);
    dim3 grid(160u);
    switch (nt) {
        case 1:
            kernels::dsa_scores_q8_exact_warp_kernel<1><<<grid, 128u, smem, stream>>>(
                scores, qi, wi, idx_k_q8, idx_k_s, T, pos0, d_pos, IH, ID, top_k, stride);
            break;
        case 2:
            kernels::dsa_scores_q8_exact_warp_kernel<2><<<grid, 128u, smem, stream>>>(
                scores, qi, wi, idx_k_q8, idx_k_s, T, pos0, d_pos, IH, ID, top_k, stride);
            break;
        case 3:
            kernels::dsa_scores_q8_exact_warp_kernel<3><<<grid, 128u, smem, stream>>>(
                scores, qi, wi, idx_k_q8, idx_k_s, T, pos0, d_pos, IH, ID, top_k, stride);
            break;
        default:
            kernels::dsa_scores_q8_exact_warp_kernel<4><<<grid, 128u, smem, stream>>>(
                scores, qi, wi, idx_k_q8, idx_k_s, T, pos0, d_pos, IH, ID, top_k, stride);
            break;
    }
}
static void launch_dsa_scores_prefill_persist(float* scores, const float* qi, const float* wi,
                                              const int8_t* idx_k_q8, const __half* idx_k_s,
                                              uint32_t T, uint32_t pos0, uint32_t IH,
                                              uint32_t top_k, uint32_t stride, uint32_t max_seq,
                                              cudaStream_t stream) {
    const uint32_t qtiles = (T + 31u) / 32u;
    const uint32_t ktiles = (max_seq + 31u) / 32u;
    // 2 blocks/SM x 80 SMs = 160 resident slots on V100; fit one wave (splits=5 for T=1024).
    uint32_t splits = (qtiles >= 160u) ? 1u : (160u / qtiles);
    if (splits > ktiles) splits = ktiles;
    if (splits < 1u) splits = 1u;
    constexpr size_t kPersistSmem = (4u * 32u * 136u + 32u * 136u) * sizeof(__half)
                                  + 4u * 256u * sizeof(float);
    dim3 sg(splits, qtiles);
    kernels::dsa_scores_q8_wmma_persist32_kernel<<<sg, 128u, kPersistSmem, stream>>>(
        scores, qi, wi, idx_k_q8, idx_k_s, T, pos0, IH, top_k, stride);
}

#define M5_CUDA_CHECK(call) do {                                            \
    cudaError_t _e = (call);                                                \
    if (_e != cudaSuccess) {                                                \
        err = std::string(#call " [L") + std::to_string(__LINE__) +         \
              "] failed: " + cudaGetErrorString(_e);                        \
        return false;                                                       \
    }                                                                       \
} while (0)

#define M5_CUBLAS_CHECK(call) do {                                          \
    cublasStatus_t _s = (call);                                             \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
        err = std::string(#call " failed: status=") + std::to_string((int)_s); \
        return false;                                                       \
    }                                                                       \
} while (0)

struct GdpWeights {
    __half* w_qkvg = nullptr;   // Fused [QK + NH*QK + NH*V + V + VH + NH*VH, E] contiguous FP16
    __half* wq = nullptr;       // [3072, 3072]
    __half* wk = nullptr;       // [9216, 3072]
    __half* wv = nullptr;       // [4608, 3072]
    __half* wo = nullptr;       // [3072, 1536]
    __half* wo_gate = nullptr;  // [1536, 3072]
    __half* w_decay = nullptr;  // [24, 3072]
    __half* w_beta = nullptr;   // [72, 3072]
    float* q_conv = nullptr;    // [3072, 4]
    float* k_conv = nullptr;    // [9216, 4]
    float* v_conv = nullptr;    // [4608, 4]
    float* a_log = nullptr;     // [24]
    float* dt_bias = nullptr;   // [24]
    float* o_norm = nullptr;    // [1536]
};

struct MqaDsaWeights {
    __half* wq = nullptr;       // [4096, 3072]
    __half* wk = nullptr;       // [256, 3072]
    __half* wv = nullptr;       // [256, 3072]
    __half* wo = nullptr;       // [3072, 4096]
    // DSA indexer
    float* idx_q_norm_w = nullptr; // [3072]
    float* idx_q_norm_b = nullptr; // [3072]
    __half* idx_wq_b = nullptr;    // [512, 3072]
    __half* idx_wk = nullptr;      // [128, 3072]
    float* idx_k_norm_w = nullptr; // [128]
    float* idx_k_norm_b = nullptr; // [128]
    __half* idx_weights = nullptr; // [4, 3072]
};

struct MoeDenseWeights {
    float* sc_read = nullptr;   // [3]
    float* sc_norm = nullptr;   // [3072]
    float* ffn_read = nullptr;  // [3]
    float* ffn_norm = nullptr;  // [3072]
    float* ffn_write = nullptr; // [3]
    float* ffn_retain = nullptr;// [3]
    __half* gate = nullptr;     // [512, 3072]
    float* router_bias = nullptr;// [512]
    __half* down_proj = nullptr;// [768, 3072]
    float* up_norm = nullptr;   // [768]
    __half* up_proj = nullptr;  // [3072, 768]
    __half* sh_w1 = nullptr;    // [4096, 3072]
    __half* sh_w2 = nullptr;    // [3072, 4096]
};

struct DenseFfnWeights {
    float* ffn_read = nullptr;  // [3]
    float* ffn_norm = nullptr;  // [3072]
    float* ffn_write = nullptr; // [3]
    float* ffn_retain = nullptr;// [3]
    __half* w1 = nullptr;       // [12288, 3072]
    __half* w2 = nullptr;       // [3072, 12288]
};

struct BlockWeights {
    float* attn_read = nullptr;   // [3]
    float* attn_norm = nullptr;   // [3072]
    float* attn_write = nullptr;  // [3]
    float* attn_retain = nullptr; // [3]
    GdpWeights gdp;
    MqaDsaWeights mqa;
    MoeDenseWeights moe;
    DenseFfnWeights dense_ffn;
};

struct MtpWeights {
    bool loaded = false;
    int moe_idx = -1;
    float* norm_e = nullptr;      // [3072]
    float* norm_h = nullptr;      // [3072]
    float* norm_out = nullptr;    // [3072]
    __half* linear = nullptr;     // [3072, 6144]
    float* attn_norm = nullptr;   // [3072]
    MqaDsaWeights mqa;
    float* sc_norm = nullptr;     // [3072]
    float* ffn_norm = nullptr;    // [3072]
    __half* gate = nullptr;       // [512, 3072]
    float* router_bias = nullptr; // [512]
    __half* down_proj = nullptr;  // [768, 3072]
    float* up_norm = nullptr;     // [768]
    __half* up_proj = nullptr;    // [3072, 768]
    __half* sh_w1 = nullptr;      // [4096, 3072]
    __half* sh_w2 = nullptr;      // [3072, 4096]
};

struct DecodeGraphs {
    bool initialized = false;
    bool for_dsa = false;
    std::vector<cudaGraphExec_t> block_exec;
    std::vector<cudaGraphExec_t> moe_route_exec;
    std::vector<cudaGraphExec_t> moe_body_exec;
    std::vector<cudaGraphExec_t> moe_fin_cpu_exec;
    std::vector<cudaGraphExec_t> moe_fin_nocpu_exec;
    cudaGraphExec_t lm_head_exec = nullptr;
    cudaGraphExec_t lm_head_greedy_exec = nullptr;
    // Per-T full-stage CUDA Graphs for T>1 MTP Verify when ram_slots == 0 (supports dynamic T from confidence early-exit!)
    static constexpr int kMaxVerifyT = 4;
    bool verify_for_dsa[kMaxVerifyT + 1] = {};
    int verify_mode[kMaxVerifyT + 1] = {}; // 0=none, 1=greedy_gpu, 2=stoch_gpu, 3=stoch_cpu
    bool verify_split[kMaxVerifyT + 1] = {}; // greedy graph excludes LM head; split LM head runs after graph
    float verify_temp[kMaxVerifyT + 1] = {};
    float verify_min_p[kMaxVerifyT + 1] = {};
    cudaGraphExec_t verify_stage_exec[kMaxVerifyT + 1][2] = {};
    // Full CUDA Graph for T=1 MTP Draft when ram_slots == 0 (Issue #22 + confidence early-exit + GPU stochastic draft)
    bool mtp_for_dsa = false;
    int mtp_mode = 0; // 0=none, 1=greedy_conf, 2=stoch_gpu, 3=stoch_cpu
    bool mtp_split = false; // greedy graph excludes LM head; split LM head runs after graph
    float mtp_temp = 0.0f;
    float mtp_min_p = 0.0f;
    cudaGraphExec_t mtp_draft_exec = nullptr;
    cudaGraphExec_t mtp_draft_stoch_exec[3] = {nullptr, nullptr, nullptr};

    void destroy_verify_slot(int t) {
        if (t < 0 || t > kMaxVerifyT) return;
        auto kill = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        kill(verify_stage_exec[t][0]);
        kill(verify_stage_exec[t][1]);
        verify_mode[t] = 0;
        verify_split[t] = false;
    }

    void destroy_verify() {
        for (int t = 0; t <= kMaxVerifyT; ++t) destroy_verify_slot(t);
    }

    void destroy_mtp() {
        auto kill = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        kill(mtp_draft_exec);
        for (int d = 0; d < 3; ++d) kill(mtp_draft_stoch_exec[d]);
        mtp_mode = 0;
        mtp_split = false;
    }

    void destroy() {
        auto kill = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        for (auto& g : block_exec) kill(g);
        for (auto& g : moe_route_exec) kill(g);
        for (auto& g : moe_body_exec) kill(g);
        for (auto& g : moe_fin_cpu_exec) kill(g);
        for (auto& g : moe_fin_nocpu_exec) kill(g);
        kill(lm_head_exec);
        kill(lm_head_greedy_exec);
        destroy_verify();
        destroy_mtp();
        block_exec.clear();
        moe_route_exec.clear();
        moe_body_exec.clear();
        moe_fin_cpu_exec.clear();
        moe_fin_nocpu_exec.clear();
        initialized = false;
    }
};

// Issue #66: Exact FP32 2-GPU P2P AllReduce Engine (Decode spin-wait CUDA Graph + Prefill bidir PeerAsync)
struct P2PAllReduceCtx {
    bool initialized = false;
    int gpu[2] = {0, 1};
    size_t cap_floats = 0;
    float* d_recv[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}}; // [gpu][slot 0..1 for Ping-Pong]
    uint32_t* d_flag[2] = {nullptr, nullptr};
    uint32_t* d_seq[2] = {nullptr, nullptr};
    uint32_t* d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_ready[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_copied[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_done[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};

    bool init(int g0, int g1, size_t max_floats, std::string& err) {
        destroy();
        gpu[0] = g0;
        gpu[1] = g1;
        cap_floats = max_floats;
        for (int r = 0; r < 2; ++r) {
            cudaError_t ce = cudaSetDevice(gpu[r]);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            for (int sl = 0; sl < 2; ++sl) {
                ce = cudaMalloc(&d_recv[r][sl], max_floats * sizeof(float));
                if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
                ce = cudaEventCreateWithFlags(&ev_ready[r][sl], cudaEventDisableTiming);
                if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
                ce = cudaEventCreateWithFlags(&ev_copied[r][sl], cudaEventDisableTiming);
                if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
                ce = cudaEventCreateWithFlags(&ev_done[r][sl], cudaEventDisableTiming);
                if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            }
            ce = cudaMalloc(&d_flag[r], sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            ce = cudaMalloc(&d_seq[r], sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            ce = cudaMalloc(&d_done[r], sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            ce = cudaMemset(d_flag[r], 0, sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            ce = cudaMemset(d_seq[r], 0, sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
            ce = cudaMemset(d_done[r], 0, sizeof(uint32_t));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); destroy(); return false; }
        }
        initialized = true;
        return true;
    }

    bool check_capacity(int n_floats, const char* op, std::string& err) const {
        if (n_floats < 0 || (size_t)n_floats > cap_floats) {
            err = std::string("TP2 P2P ") + op + " payload " + std::to_string(n_floats) +
                  " floats exceeds d_recv capacity " + std::to_string(cap_floats) +
                  " (sized for T*max(E,LD)) (issue #160)";
            return false;
        }
        return true;
    }

    // Decode (T <= 8): zero-copy P2P spin-wait exact FP32 AllReduce (CUDA Graph safe!)
    bool launch_spin_wait(int rank, float* local_buf, int n_floats, cudaStream_t stream,
                          int slot, std::string& err) const {
        if (!check_capacity(n_floats, "allreduce", err)) return false;
        kernels::p2p_allreduce_fp32_kernel<<<1u, 256u, 0, stream>>>(
            local_buf, d_recv[rank][slot], d_recv[rank ^ 1][slot],
            d_flag[rank], d_flag[rank ^ 1], d_seq[rank],
            d_done[rank], d_done[rank ^ 1], n_floats);
        return true;
    }

    // Issue #94: split spin-wait allreduce into publish + wait-add so independent compute can
    // be scheduled between the two kernels on the same (CUDA-Graph-safe) compute stream.
    bool launch_spin_publish(int rank, const float* local_buf, int n_floats, cudaStream_t stream,
                             int slot, std::string& err) const {
        if (!check_capacity(n_floats, "allreduce publish", err)) return false;
        kernels::p2p_allreduce_publish_fp32_kernel<<<1u, 256u, 0, stream>>>(
            local_buf, d_recv[rank ^ 1][slot], d_flag[rank ^ 1], d_seq[rank], d_done[rank], n_floats);
        return true;
    }

    bool launch_spin_wait_add(int rank, float* local_buf, int n_floats, cudaStream_t stream,
                              int slot, std::string& err) const {
        if (!check_capacity(n_floats, "allreduce wait_add", err)) return false;
        kernels::p2p_allreduce_wait_add_fp32_kernel<<<1u, 256u, 0, stream>>>(
            local_buf, d_recv[rank][slot], d_flag[rank], d_seq[rank], d_done[rank ^ 1], n_floats);
        return true;
    }

    // Signals the peer (on its GPU) that this rank finished consuming its previous P2P exchange.
    void launch_signal_done(int rank, cudaStream_t stream) const {
        kernels::p2p_signal_done_kernel<<<1u, 1u, 0, stream>>>(d_done[rank ^ 1], d_seq[rank]);
    }

    // Prefill (large T): split async P2P copy & FP32 add so Dual-Microbatch Ping-Pong overlaps copy_stream with compute (#70)
    bool start_peer_copy(float* buf0, float* buf1, int n_floats, int slot,
                         cudaStream_t st0, cudaStream_t st1,
                         cudaStream_t cp0, cudaStream_t cp1, std::string& err) const {
        if (!check_capacity(n_floats, "peer copy", err)) return false;
        const size_t bytes = (size_t)n_floats * sizeof(float);
        cudaError_t ce;
        ce = cudaSetDevice(gpu[0]); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaEventRecord(ev_ready[0][slot], st0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(cp0, ev_ready[0][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(cp0, ev_done[1][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaMemcpyPeerAsync(d_recv[1][slot], gpu[1], buf0, gpu[0], bytes, cp0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaEventRecord(ev_copied[0][slot], cp0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }

        ce = cudaSetDevice(gpu[1]); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaEventRecord(ev_ready[1][slot], st1); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(cp1, ev_ready[1][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(cp1, ev_done[0][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaMemcpyPeerAsync(d_recv[0][slot], gpu[0], buf1, gpu[1], bytes, cp1); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaEventRecord(ev_copied[1][slot], cp1); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        return true;
    }

    bool finish_peer_add(float* buf0, float* buf1, int n_floats, int slot,
                         cudaStream_t st0, cudaStream_t st1, std::string& err) const {
        if (!check_capacity(n_floats, "peer add", err)) return false;
        const uint32_t blk = (uint32_t)(((n_floats >> 2) + 255) / 256);
        cudaError_t ce;
        ce = cudaSetDevice(gpu[0]); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(st0, ev_copied[0][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(st0, ev_copied[1][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        kernels::p2p_add_fp32_kernel<<<blk, 256u, 0, st0>>>(buf0, d_recv[0][slot], n_floats);
        ce = cudaEventRecord(ev_done[0][slot], st0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }

        ce = cudaSetDevice(gpu[1]); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(st1, ev_copied[1][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaStreamWaitEvent(st1, ev_copied[0][slot], 0); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        kernels::p2p_add_fp32_kernel<<<blk, 256u, 0, st1>>>(buf1, d_recv[1][slot], n_floats);
        ce = cudaEventRecord(ev_done[1][slot], st1); if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        return true;
    }

    bool allreduce_peer_async(float* buf0, float* buf1, int n_floats, int slot,
                              cudaStream_t st0, cudaStream_t st1,
                              cudaStream_t cp0, cudaStream_t cp1, std::string& err) const {
        if (!start_peer_copy(buf0, buf1, n_floats, slot, st0, st1, cp0, cp1, err)) return false;
        return finish_peer_add(buf0, buf1, n_floats, slot, st0, st1, err);
    }

    void destroy() {
        for (int r = 0; r < 2; ++r) {
            if (!initialized && !d_flag[r] && !d_seq[r] && !d_done[r] && !d_recv[r][0]) continue;
            cudaSetDevice(gpu[r]);
            for (int sl = 0; sl < 2; ++sl) {
                if (d_recv[r][sl]) { cudaFree(d_recv[r][sl]); d_recv[r][sl] = nullptr; }
                if (ev_ready[r][sl]) { cudaEventDestroy(ev_ready[r][sl]); ev_ready[r][sl] = nullptr; }
                if (ev_copied[r][sl]) { cudaEventDestroy(ev_copied[r][sl]); ev_copied[r][sl] = nullptr; }
                if (ev_done[r][sl]) { cudaEventDestroy(ev_done[r][sl]); ev_done[r][sl] = nullptr; }
            }
            if (d_flag[r]) { cudaFree(d_flag[r]); d_flag[r] = nullptr; }
            if (d_seq[r]) { cudaFree(d_seq[r]); d_seq[r] = nullptr; }
            if (d_done[r]) { cudaFree(d_done[r]); d_done[r] = nullptr; }
        }
        initialized = false;
    }
};

} // namespace strata::mistral5
#include "mistral5_tp2.cuh"
namespace strata::mistral5 {

// Host-side buffer that allocates without value-initializing (zeroing) on growth.
// Only use when every element that will be read is written before the first read.
template <typename T>
struct UninitHostBuffer {
    std::unique_ptr<T[]> p_;
    size_t n_ = 0;
    void ensure(size_t n) {
        if (n <= n_) return;
        p_ = std::make_unique_for_overwrite<T[]>(n);
        n_ = n;
    }
    T* data() { return p_.get(); }
    const T* data() const { return p_.get(); }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
};

// Persistent tiny worker pool for host-side weight conversion and expert packing.
// The caller thread participates, so n_threads = total parallelism.
struct LoaderWorkerPool {
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    int n_threads_ = 1;
    int parts_ = 0;
    const std::function<void(int)>* fn_ = nullptr;
    std::atomic<int> next_{0};
    std::atomic<int> done_{0};

    int num_threads() const { return n_threads_; }

    bool init(int n_threads, std::string& err) {
        shutdown();
        n_threads_ = std::max(1, n_threads);
        try {
            workers_.reserve((size_t)(n_threads_ - 1));
            for (int i = 0; i + 1 < n_threads_; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            err = "failed to start dense loader threads";
            shutdown();
            return false;
        }
        return true;
    }

    void work_parts(const std::function<void(int)>* fn, int parts) {
        for (;;) {
            int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= parts) break;
            (*fn)(i);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
            if (stop_) return;
            seen = epoch_;
            const std::function<void(int)>* fn = fn_;
            int parts = parts_;
            lk.unlock();
            work_parts(fn, parts);
            if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads_) {
                std::lock_guard<std::mutex> l2(mu_);
                cv_done_.notify_one();
            }
        }
    }

    void run(int parts, const std::function<void(int)>& fn) {
        if (parts <= 0) return;
        if (n_threads_ <= 1 || parts == 1) {
            for (int i = 0; i < parts; ++i) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        parts_ = parts;
        fn_ = &fn;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        ++epoch_;
        lk.unlock();
        cv_start_.notify_all();
        work_parts(&fn, parts);
        if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads_) {
            std::lock_guard<std::mutex> l2(mu_);
            cv_done_.notify_one();
        }
        lk.lock();
        cv_done_.wait(lk, [&]() {
            return done_.load(std::memory_order_acquire) == n_threads_;
        });
        fn_ = nullptr;
    }

    void shutdown() {
        if (workers_.empty()) {
            n_threads_ = 1;
            fn_ = nullptr;
            parts_ = 0;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        stop_ = false;
        epoch_ = 0;
        fn_ = nullptr;
        parts_ = 0;
        n_threads_ = 1;
    }
};

// Pinned staging ring for asynchronous dense/Vision H2D uploads.
// Four 8 MiB slots let conversion/read of chunk N+1 overlap the PCIe DMA of chunk N.
struct DenseStageRing {
    static constexpr int kSlots = 4;
    static constexpr size_t kSlotBytes = 8ull << 20;
    struct Slot {
        uint8_t* host = nullptr;
        cudaEvent_t ev = nullptr;
        int dev = -1;
        int ev_dev = -1;
        bool pending = false;
    };
    Slot slots[kSlots];
    LoaderWorkerPool pool;
    int next = 0;
    int cur_dev = -1;
    bool ready = false;

    ~DenseStageRing() { shutdown(); }

    bool init(int threads, std::string& err) {
        shutdown();
        if (!pool.init(threads, err)) return false;
        for (int i = 0; i < kSlots; ++i) {
            cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&slots[i].host), kSlotBytes, cudaHostAllocPortable);
            if (ce != cudaSuccess) {
                err = std::string("dense loader pinned ring alloc failed: ") + cudaGetErrorString(ce);
                shutdown();
                return false;
            }
            slots[i].ev = nullptr;
            slots[i].dev = -1;
            slots[i].ev_dev = -1;
            slots[i].pending = false;
        }
        cur_dev = -1;
        next = 0;
        ready = true;
        return true;
    }

    bool drain(std::string& err) {
        int was = -1;
        cudaGetDevice(&was);
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots[i];
            if (!s.pending) continue;
            M5_CUDA_CHECK(cudaSetDevice(s.dev));
            M5_CUDA_CHECK(cudaEventSynchronize(s.ev));
            s.pending = false;
        }
        if (was >= 0) M5_CUDA_CHECK(cudaSetDevice(was));
        return true;
    }

    bool ensure_device(int dev, std::string& err) {
        if (cur_dev == dev) return true;
        if (cur_dev >= 0 && !drain(err)) return false;
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots[i];
            if (!s.ev) continue;
            if (s.ev_dev >= 0) M5_CUDA_CHECK(cudaSetDevice(s.ev_dev));
            M5_CUDA_CHECK(cudaEventDestroy(s.ev));
            s.ev = nullptr;
            s.ev_dev = -1;
        }
        M5_CUDA_CHECK(cudaSetDevice(dev));
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots[i];
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming));
            s.ev_dev = dev;
        }
        cur_dev = dev;
        return true;
    }

    Slot* acquire(int dev, std::string& err) {
        if (!ready) { err = "dense loader ring not initialized"; return nullptr; }
        if (!ensure_device(dev, err)) return nullptr;
        Slot& s = slots[next];
        next = (next + 1) % kSlots;
        if (s.pending) {
            int was = -1;
            cudaGetDevice(&was);
            cudaError_t ce = cudaSetDevice(s.dev);
            if (ce != cudaSuccess) { err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce); return nullptr; }
            ce = cudaEventSynchronize(s.ev);
            if (ce != cudaSuccess) { err = std::string("cudaEventSynchronize failed: ") + cudaGetErrorString(ce); return nullptr; }
            s.pending = false;
            if (was >= 0) { ce = cudaSetDevice(was); if (ce != cudaSuccess) { err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce); return nullptr; } }
        }
        s.dev = dev;
        return &s;
    }

    bool copy_to_device(Slot& s, void* dst, size_t bytes, cudaStream_t stream, std::string& err) {
        if (bytes > kSlotBytes) { err = "dense loader chunk exceeds pinned slot"; return false; }
        M5_CUDA_CHECK(cudaMemcpyAsync(dst, s.host, bytes, cudaMemcpyHostToDevice, stream));
        M5_CUDA_CHECK(cudaEventRecord(s.ev, stream));
        s.pending = true;
        return true;
    }

    void shutdown() {
        if (cur_dev >= 0) {
            std::string ignored;
            (void)drain(ignored);
        }
        for (int i = 0; i < kSlots; ++i) {
            Slot& s = slots[i];
            if (s.ev) {
                if (s.ev_dev >= 0) cudaSetDevice(s.ev_dev);
                cudaEventDestroy(s.ev);
                s.ev = nullptr;
                s.ev_dev = -1;
            }
            if (s.host) {
                cudaFreeHost(s.host);
                s.host = nullptr;
            }
            s.dev = -1;
            s.pending = false;
        }
        cur_dev = -1;
        next = 0;
        ready = false;
        pool.shutdown();
    }
};

struct Mistral5Engine::Impl {
    std::unique_ptr<Tp2Runner> tp2; // Active when opts.tp_size == 2 (#66-#70)
    Mistral5Config cfg;
    Mistral5Options opts;
    TekkenTokenizer tokenizer;
    Mistral5Stats stats;
    struct DecodeProf {
        double draft_ms = 0.0, verify_ms = 0.0, restore_ms = 0.0, round_ms = 0.0;
        uint64_t draft_steps = 0, rounds = 0;
        uint64_t t_hist[10] = {};
        uint64_t nacc_hist[10] = {};
    } prof;
    mutable std::mutex stats_mu;
    int pos = 0;
    std::atomic<int> pos_pub{0};
    std::atomic<bool> stop_requested{false};

    void add_hits(uint64_t hits, uint64_t misses) {
        if (hits == 0 && misses == 0) return;
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.expert_hits += hits;
        stats.expert_misses += misses;
    }
    void add_prefill_stats(double ms, int toks) {
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.prefill_ms += ms;
        stats.prefill_tokens += toks;
    }
    void add_decode_stats(double ms, int toks) {
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.decode_ms += ms;
        stats.decode_tokens += toks;
    }
    void add_mtp_stats(uint64_t proposed, uint64_t accepted) {
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.mtp_proposed += proposed;
        stats.mtp_accepted += accepted;
    }

    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t aux_stream = nullptr;          // intra-layer routed-MoE / mixer overlap
    cudaEvent_t ev_aux_dep = nullptr;
    cudaEvent_t ev_aux_done = nullptr;
    bool moe_overlap_enabled = true;
    bool alias_2gpu_active = false;
    bool alias_1gpu_active = false; // opt-in (STRATA_1GPU_ALIAS=1): aux-stream-safe 1-GPU workspace alias (#98)
    cublasHandle_t cublas = nullptr;
    std::unique_ptr<Mxfp4CpuPool> cpu_pool;

    // Track all GPU allocations for clean teardown
    std::vector<void*> gpu_allocs;
    struct PinnedAlloc { void* ptr = nullptr; size_t bytes = 0; };
    std::vector<PinnedAlloc> pinned_allocs;
    // Issue #148: per-stage live GPU allocation counters (bytes)
    struct StageMem {
        size_t dense = 0;
        size_t kv = 0;
        size_t expert = 0;
        size_t draft = 0;
        size_t lm_split = 0;
        size_t vision = 0;
        size_t total = 0;
    };
    StageMem stage_mem[2];
    size_t vision_temp_peak_bytes = 0;

    // Zero-copy host reference to tok_embeddings [vocab_size, dim] in BF16 (safetensors) or
    // FP16 (GGUF). Normally points into a read-only mmap owned by safetensors_store or
    // gguf_reader for the engine's lifetime; h_tok_embd_copy is only used as a fallback when
    // the source range is unaligned or cannot be mapped (Issue #151).
    const uint16_t* h_tok_embd = nullptr;
    UninitHostBuffer<uint16_t> h_tok_embd_copy;
    bool tok_embd_is_f16 = false;
    GgufReader gguf_reader;
    SafetensorsStore safetensors_store;
    bool use_gguf = false;

    static inline float f16_bits_to_f32(uint16_t h) {
        return __half2float(*reinterpret_cast<const __half*>(&h));
    }

    // Top-level GPU weights
    float* d_wr_readout = nullptr;  // [3]
    float* d_out_norm = nullptr;    // [3072]
    __half* d_lm_head = nullptr;    // [vocab_size, 3072]
    int8_t* d_lm_head_i8 = nullptr; // [vocab_size, 3072] INT8 draft-only LMHead (Issue #46, 2x faster MTP draft!)
    float* d_lm_head_scale = nullptr; // [vocab_size]
    uint8_t* d_lm_head_mx = nullptr;  // [V*(E/32)*16B quants + V*(E/32) E8M0 scales] draft-only MXFP4 SOA LMHead (428 MiB)

    // Exact 2-GPU LM head split: rows [lm_split_V, vocab_size) live on Stage 0 (d_lm_head_hi),
    // rows [0, lm_split_V) stay in d_lm_head on Stage 1. Both GPUs run their half GEMV concurrently.
    int lm_split_V = 0;             // 0 = disabled (full LM head on Stage 1 only)
    __half* d_lm_head_hi = nullptr; // Stage 0 GPU: [vocab_size - lm_split_V, dim]
    float* d_lm_hi_x = nullptr;     // Stage 0 GPU: [mtp_max_verify, dim] copy of d_x
    float* d_lm_logits_hi = nullptr;// Stage 0 GPU: [mtp_max_verify, vocab_size - lm_split_V]
    float* d_lm_logits_lo = nullptr;// Stage 1 GPU: [mtp_max_verify, lm_split_V]
    kernels::LmHeadPartial* d_lm_part_hi = nullptr; // Stage 0 GPU
    kernels::LmHeadPartial* d_lm_part_lo = nullptr; // Stage 1 GPU
    kernels::LmHeadPartial* d_lm_part_hi_mirror = nullptr; // Stage 1 GPU mirror of d_lm_part_hi
    cudaEvent_t ev_lm_hi_done = nullptr;
    bool mxfp4_soa_enabled = false; // Load-time 16B-aligned SOA MXFP4 layout (Issue #45, +0B VRAM!)
    bool moe_ntile256 = true;        // Issue #171: N_TILE=256 8-warp M64 grouped MXFP4 GEMM (default on; STRATA_MOE_NTILE256=0 disables)
    bool mqa_rego = false;           // Issue #172: opt-in register-resident O for 16-head MQA prefill (STRATA_MQA_REGO=1)
    int moe_down_variant = 0;       // Decode down-kernel selector (0=bit-exact monolithic; 1=r2w5 faster, FP reorder)
    int gemv_1r_mode = 0;           // 1-row/warp decode GEMV selector (0=bit-exact; 2=opt-in small-out/fused T=1)
    bool verify_int8_lm = false;    // Opt-in approximate verify LM head (INT8 weights; default off = exact FP16)

    // Per-block dense weights
    std::vector<BlockWeights> blocks;
    MtpWeights mtp;
    PixtralVisionWeights vision;
    DecodeGraphs decode_graphs;

    // FP16 KV Cache + FP16 DSA Indexer K Cache (for 8 MQA layers, max_ctx = 65536)
    std::vector<__half*> kv_k;      // [8] each [max_ctx, 256] (FP16 mode)
    std::vector<__half*> kv_v;      // [8] each [max_ctx, 256]
    std::vector<__half*> idx_k;     // [8] each [max_ctx, 128]
    std::vector<int8_t*> kv_k_q8;   // [8] each [max_ctx, 256] (Q8_0 mode)
    std::vector<__half*> kv_k_s;    // [8] each [max_ctx, 8]
    std::vector<int8_t*> kv_v_q8;   // [8] each [max_ctx, 256]
    std::vector<__half*> kv_v_s;    // [8] each [max_ctx, 8]
    std::vector<int8_t*> idx_k_q8;  // [8] each [max_ctx, 128]
    std::vector<__half*> idx_k_s;   // [8] each [max_ctx, 4]

    // MTP KV Cache + DSA K Cache (1 MQA layer)
    __half* mtp_kv_k = nullptr;
    __half* mtp_kv_v = nullptr;
    __half* mtp_idx_k = nullptr;
    int8_t* mtp_kv_k_q8 = nullptr;
    __half* mtp_kv_k_s = nullptr;
    int8_t* mtp_kv_v_q8 = nullptr;
    __half* mtp_kv_v_s = nullptr;
    int8_t* mtp_idx_k_q8 = nullptr;
    __half* mtp_idx_k_s = nullptr;
    int dsa_batch = 64;             // Dynamic DSA scoring batch (8 at >256K ctx to cap d_dsa_scores at 32 MiB/GPU)
    int mtp_pos = 0;

    // GDP recurrent + conv1d states (for 32 GDP layers)
    std::vector<float*> gdp_S;      // [32] each [24, 128, 64]
    std::vector<float*> gdp_q_hist; // [32] each [3, 3072]
    std::vector<float*> gdp_k_hist; // [32] each [3, 9216]
    std::vector<float*> gdp_v_hist; // [32] each [3, 4608]

    // GDP rollback snapshots for MTP speculative verification [mtp_depth + 1]
    int mtp_max_verify = 4; // 1 + depth(3)
    std::vector<float*> gdp_S_snap;
    std::vector<float*> gdp_q_hist_snap;
    std::vector<float*> gdp_k_hist_snap;
    std::vector<float*> gdp_v_hist_snap;
    // Packed per-stage GDP live state + snapshot buffers: layout [layer][S, q_hist, k_hist, v_hist],
    // snapshots [t][all layers of that stage] so rollback is ONE D2D copy per stage.
    float* gdp_live_base[2] = {nullptr, nullptr};
    float* gdp_snap_base[2] = {nullptr, nullptr};
    size_t gdp_live_total[2] = {0, 0};
    std::vector<uint64_t> gdp_layer_off;
    bool gdp_snap_ready = false; // Issue #124: allocated lazily on first real MTP verify save
    bool prewarm_mode = false;   // load-time graph prewarm must not force snapshot allocation

    // Strata 2-Tier MXFP4 Expert Storage
    size_t w1_row_bytes = 0;
    size_t w2_row_bytes = 0;
    size_t w1_bytes = 0;
    size_t expert_bytes = 0; // 3,342,336 bytes (3.1875 MiB)
    int n_moe_total = 0;     // 28 (or 29 with MTP)
    int vram_slots = 0;
    uint8_t* d_expert_cache = nullptr;      // [vram_slots * expert_bytes] on V100 VRAM
    UninitHostBuffer<uint8_t> h_ram_experts;     // contiguous Host RAM arena for non-VRAM experts
    int ram_slots = 0;

    // Residency maps:
    // h_slot_of[m][e] >= 0  -> VRAM slot index
    // h_slot_of[m][e] == -1 -> in Host RAM at h_ram_slot_of[m][e]
    std::vector<std::vector<int32_t>> h_slot_of;
    std::vector<std::vector<int32_t>> h_ram_slot_of;
    int32_t* d_slot_of = nullptr;           // [n_moe_total * NE]
    uint32_t* d_hits = nullptr;             // [n_moe_total * NE]

    // Persistent 4-thread pool for copying pageable RAM experts -> pinned staging (zero per-wave thread spawn)
    struct WaveCopyPool {
        std::vector<std::thread> workers;
        std::mutex mu;
        std::condition_variable cv_start, cv_done;
        bool stop = false;
        uint64_t epoch = 0;
        int done = 0;
        const uint8_t* ram_base = nullptr;
        uint8_t* dst_base = nullptr;
        const int* slots = nullptr;
        int count = 0;
        size_t exp_bytes = 0;

        explicit WaveCopyPool(int n_threads) {
            int nt = std::max(1, n_threads);
            workers.reserve((size_t)nt);
            for (int tid = 0; tid < nt; ++tid) {
                workers.emplace_back([this, tid, nt]() {
                    uint64_t seen = 0;
                    for (;;) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_start.wait(lk, [&]() { return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                        const uint8_t* rb = ram_base;
                        uint8_t* db = dst_base;
                        const int* sl = slots;
                        int cnt = count;
                        size_t eb = exp_bytes;
                        lk.unlock();

                        for (int k = tid; k < cnt; k += nt) {
                            std::memcpy(db + (size_t)k * eb, rb + (size_t)sl[k] * eb, eb);
                        }

                        lk.lock();
                        if (++done == nt) cv_done.notify_one();
                    }
                });
            }
        }
        ~WaveCopyPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_all();
            for (auto& w : workers) if (w.joinable()) w.join();
        }
        void copy_wave(const uint8_t* rb, uint8_t* db, const int* sl, int cnt, size_t eb) {
            if (cnt <= 0) return;
            if (cnt < 4 || workers.size() <= 1) {
                for (int k = 0; k < cnt; ++k) {
                    std::memcpy(db + (size_t)k * eb, rb + (size_t)sl[k] * eb, eb);
                }
                return;
            }
            std::unique_lock<std::mutex> lk(mu);
            ram_base = rb;
            dst_base = db;
            slots = sl;
            count = cnt;
            exp_bytes = eb;
            done = 0;
            ++epoch;
            cv_start.notify_all();
            cv_done.wait(lk, [&]() { return done == (int)workers.size(); });
        }
    };
    std::unique_ptr<WaveCopyPool> wave_copy_pool;
    std::unique_ptr<DenseStageRing> dense_loader;

    // Pre-allocated host scratch for MoE prefill grouping (zero per-layer heap allocs)
    struct ExpGrp { int exp; int slot; int off; int cnt; };
    std::vector<int> h_moe_counts;
    std::vector<int> h_moe_write_pos;
    std::vector<ExpGrp> h_vram_grps;
    std::vector<ExpGrp> h_ram_grps;
    std::vector<int> h_wave_slots;

    // Activation & prefill workspaces (base = 2048 for 2-GPU 6K prefill push, prompt-adaptive up to 8192)
    int max_batch_T = 2048;
    int prefill_gpipe_chunk = 2048; // Issue #111: opt-in 2-GPU P2P GPipe chunk (default 2048)
    bool moe_w2_fused = true;        // Issue #142: W2 grouped epilogue -> weighted atomicAdd (no d_moe_y_f32/scatter)
    static constexpr int kBaseBatchT = 2048;
    static constexpr int kMaxSlabT = 8192;
    static constexpr int kDsaBatch = 64;     // Sub-batch DSA scoring to keep d_dsa_scores at 16 MiB
    static constexpr int kDsaSelMaxTokens = 512; // Issue #125: cap d_dsa_sel to this many tokens (reused per sub-batch)
    static constexpr int kPpStageBufs = 3;   // 3-buffer ring eliminates MoE_Wait_StageSlot bubbles!
    static constexpr int kPpStageSlots = 32; // 32 experts/wave = 102 MiB per staging buffer
    static constexpr int kMaxHBatchRows = 20480; // 160 MiB d_moe_h_f16 -> 1 single launch/layer at 2K prefill (0 sync drains!)
    static constexpr int kMaxMoETiles = 65536;   // 2 MiB tile table for fused WMMA grouped GEMM
    int moe_h_batch_tokens = 0;                  // #143 opt-in MoE prefill token sub-batch (0 = legacy single batch)
    int moe_h_cap_rows = kMaxHBatchRows;         // allocated rows in d_moe_h_f16 (opt-in smaller cap for #143)
    uint8_t* d_pp_stage[kPpStageBufs] = {nullptr, nullptr, nullptr};
    uint8_t* h_pp_stage_pin[kPpStageBufs] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_pp_copy[kPpStageBufs] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_pp_used[kPpStageBufs] = {nullptr, nullptr, nullptr};
    bool pp_slot_used[kPpStageBufs] = {false, false, false};
    int pinned_ram_slots = 0;                // prefix of h_ram_experts registered via cudaHostRegister
    bool ram_registered = false;
    int phase_backup_cap = 0;                // tail VRAM slots backed up in h_ram_experts for Phase-Split slab
    int phase_borrowed = 0;                  // currently borrowed tail VRAM slots during large-slab prefill
    bool slab_eager_restore = false;         // opt-in STRATA_SLAB_RESTORE_EAGER=1 restores old eager slab exit
    bool slab_stats = false;                 // opt-in STRATA_SLAB_STATS=1 prints borrowed/restored slot diagnostics
    std::vector<std::pair<int, int>> phase_tail_owner; // [phase_backup_cap] -> (mi, e)
    std::vector<uint8_t> phase_slot_free;    // [phase_backup_cap] 1 = borrowed tail slot free for demand restore (#139)
    kernels::MoETile* d_moe_tiles[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
    kernels::MoETile* h_moe_tiles_pin[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
    __half* d_moe_x_f16 = nullptr;          // [T * K, LD] gathered FP16 latent inputs
    __half* d_moe_h_f16 = nullptr;          // [moe_h_cap_rows, FE] FP16 intermediate after fused W1+SqReLU
    float* d_moe_y_f32 = nullptr;           // legacy [T * K, LD] W2 staging (nullptr with fused epilogue, #142)
    int32_t* d_moe_tok_idx = nullptr;       // [T * K]
    float* d_moe_tok_w = nullptr;           // [T * K]
    int32_t* d_gpu_moe_cursors = nullptr;   // [NE] GPU-resident tile builder cursors (#52)
    int32_t* d_gpu_moe_tile_cnts = nullptr; // [4] GPU-resident tile counts [t1_16, t1_32, t2_16, t2_32] (#52)
    int32_t* h_moe_tok_idx_pin = nullptr;   // [kMaxSlabT * K]
    float* h_moe_tok_w_pin = nullptr;       // [kMaxSlabT * K]

    // Saved base (1024-tok) device pointers for Phase-Split slab borrow/restore
    struct BatchPtrs {
        float *d_R, *d_x, *d_rx, *d_sx, *d_u, *d_u2;
        float *d_q, *d_k, *d_v, *d_qc, *d_kc, *d_vc;
        float *d_dec, *d_beta, *d_gate, *d_gdp_o, *d_gdp_on;
        float *d_idx_qn, *d_idx_qi, *d_idx_k_tmp, *d_idx_wi;
        int32_t *d_dsa_sel;
        float *d_ffn_h, *d_router_logits;
        int32_t *d_top_idx, *d_top_slot;
        float *d_top_w, *d_latent, *d_routed_lat, *d_routed_lat_n, *d_cpu_lat_sum;
        __half *d_x_f16, *d_moe_x_f16;
        float *d_moe_y_f32;
        int32_t *d_moe_tok_idx;
        float *d_moe_tok_w;
        float *d_mtp_h, *d_mtp_emb, *d_mtp_res;
    };
    BatchPtrs base_ptrs{};

    // Multi-checkpoint Prefix Cache (GDP recurrent state 30.19 MiB + MTP h per checkpoint)
    static constexpr int kPrefixCkptInterval = 4096;
    static constexpr size_t kMaxPrefixCkpts = 24;
    static constexpr size_t kMaxPendingCkpts = 4; // #130: bound deferred checkpoint pinned buffers during long prefill
    static constexpr int kMainEmbRing = 8;   // pinned main-embedding H2D ring (deep enough that prefill host never stalls)
    static constexpr int kMtpEmbRing = 8;    // pinned MTP-embedding H2D ring (prefill+decode)
    struct PinnedFloatBuf {
        float* ptr = nullptr;
        size_t count = 0;
        std::atomic<size_t>* live_bytes = nullptr; // optional owner counter (Issue #130/#148)
        PinnedFloatBuf() = default;
        ~PinnedFloatBuf() { free_ptr(); }
        PinnedFloatBuf(const PinnedFloatBuf&) = delete;
        PinnedFloatBuf& operator=(const PinnedFloatBuf&) = delete;
        PinnedFloatBuf(PinnedFloatBuf&& o) noexcept
            : ptr(o.ptr), count(o.count), live_bytes(o.live_bytes) {
            o.ptr = nullptr; o.count = 0; o.live_bytes = nullptr;
        }
        PinnedFloatBuf& operator=(PinnedFloatBuf&& o) noexcept {
            if (this != &o) {
                free_ptr();
                ptr = o.ptr; count = o.count; live_bytes = o.live_bytes;
                o.ptr = nullptr; o.count = 0; o.live_bytes = nullptr;
            }
            return *this;
        }
        void set_live_counter(std::atomic<size_t>* c) { live_bytes = c; }
        void free_ptr() {
            if (ptr) {
                if (live_bytes) live_bytes->fetch_sub(count * sizeof(float), std::memory_order_relaxed);
                cudaFreeHost(ptr);
                ptr = nullptr;
                count = 0;
            }
        }
        bool alloc(size_t n, std::string& err) {
            free_ptr();
            cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(float), cudaHostAllocDefault);
            if (e != cudaSuccess) {
                ptr = nullptr;
                err = std::string("cudaHostAlloc prefix checkpoint failed: ") + cudaGetErrorString(e);
                return false;
            }
            count = n;
            if (live_bytes) live_bytes->fetch_add(count * sizeof(float), std::memory_order_relaxed);
            return true;
        }
        float* data() { return ptr; }
        const float* data() const { return ptr; }
        size_t size() const { return count; }
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        PinnedFloatBuf gdp_blob;
        PinnedFloatBuf mtp_h;
        cudaEvent_t ev_ready[2] = {nullptr, nullptr};
        cudaEvent_t ev_done[2] = {nullptr, nullptr};
    };
    std::atomic<size_t> prefix_pinned_bytes{0};
    std::vector<PinnedFloatBuf> gdp_pinned_pool; // one recycled GDP blob buffer avoids alloc/free churn during pruning
    bool prefix_valid = false;
    std::vector<int32_t> prefix_tokens;
    std::vector<PrefixCheckpoint> prefix_ckpts;
    std::vector<PrefixCheckpoint> pending_ckpts;
    int last_ckpt_pos = 0;
    std::vector<float> last_prompt_logits; // exact logits for the end-of-prompt checkpoint (full-prompt reuse)
    int last_prompt_len = -1;

    // 2-GPU Layer-Split (Pipeline-Parallel) context: Stage 0 = blocks [0..split_block-1] + Vision,
    // Stage 1 = blocks [split_block..43] + LMHead + MTP. Only d_R [T, 3, 3072] crosses PCIe once!
    struct StageCtx {
        int gpu_id = 0;
        int sm_count = 80;
        float* d_R_base = nullptr;
        cudaStream_t stream = nullptr;
        cudaStream_t copy_stream = nullptr;
        cudaStream_t aux_stream = nullptr;
        cudaEvent_t ev_aux_dep = nullptr;
        cudaEvent_t ev_aux_done = nullptr;
        cublasHandle_t cublas = nullptr;
        uint8_t* d_expert_cache = nullptr;
        int vram_slots = 0;
        int32_t* d_slot_of = nullptr;
        uint32_t* d_hits = nullptr;
        uint8_t* d_pp_stage[kPpStageBufs] = {nullptr, nullptr, nullptr};
        uint8_t* h_pp_stage_pin[kPpStageBufs] = {nullptr, nullptr, nullptr};
        cudaEvent_t ev_pp_copy[kPpStageBufs] = {nullptr, nullptr, nullptr};
        cudaEvent_t ev_pp_used[kPpStageBufs] = {nullptr, nullptr, nullptr};
        bool pp_slot_used[kPpStageBufs] = {false, false, false};
        kernels::MoETile* d_moe_tiles[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
        kernels::MoETile* h_moe_tiles_pin[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
        int32_t* h_top_idx_pin = nullptr;
        int32_t* h_top_slot_pin = nullptr;
        float* h_top_w_pin = nullptr;
        int32_t* h_moe_tok_idx_pin = nullptr;
        float* h_moe_tok_w_pin = nullptr;
        float* d_dsa_scores = nullptr;
        float* d_moe_h = nullptr;
        __half* d_moe_h_f16 = nullptr;
        int32_t* d_pos = nullptr;
        int32_t* d_gpu_moe_cursors = nullptr;
        int32_t* d_gpu_moe_tile_cnts = nullptr;
        int16_t* d_row_exp = nullptr;
        int16_t* d_moe_x_exp = nullptr;
        Mistral5VerifyState* d_verify_state = nullptr;
        BatchPtrs ptrs{};
        std::vector<void*> gpu_allocs;
    };
    StageCtx stages[2]{};
    int n_stages = 1;
    int split_block = 44;
    int active_stage = 0;
    bool p2p_ok = false;
    bool p2p_rev_ok = false;
    cudaEvent_t ev_handoff_0 = nullptr;
    cudaEvent_t ev_stage1_done = nullptr;      // GPipe (#53): GPU 1 finished reading stages[1].ptrs.d_R
    bool stage1_r_busy = false;
    // Double-buffered residual handoff for 2-GPU prefill GPipe (pipeline agent)
    bool dR_double = false;
    bool dR_auto_pending = false; // Issue #141: defer opt-in auto mode until workspace allocations are known
    size_t dR_stride_elems = 0;
    int dR_cur_buf = 0;
    bool dR_async_chunk = false;
    int prefill_pipe_chunk = 0;
    cudaStream_t handoff_stream = nullptr;
    cudaEvent_t ev_hbuf_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_hbuf_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_s1buf_done[2] = {nullptr, nullptr};
    int ev_s1buf_done_gpu = -1;
    bool hbuf_stage0_used[2] = {false, false};
    bool hbuf_stage1_used[2] = {false, false};
    cudaEvent_t ev_emb_done[kMainEmbRing] = {}; // GPU 0 finished H2D from h_emb_pin ring slot
    bool emb_buf_busy[kMainEmbRing] = {};
    int emb_buf_idx = 0;
    cudaEvent_t ev_emb_host_done = nullptr; // single-buffer h_emb_pin H2D completion (non-P2P/slab fallback)
    bool emb_host_busy = false;
    cudaEvent_t ev_mtp_host_done = nullptr; // last-stage MTP single-buffer h_emb_pin H2D completion fallback
    bool mtp_host_busy = false;
    cudaEvent_t ev_mtp_emb_done[kMtpEmbRing] = {}; // GPU 1 finished H2D from h_mtp_emb_ring slot
    bool mtp_emb_busy[kMtpEmbRing] = {};
    int mtp_emb_idx = 0;
    float* h_handoff_R_pin = nullptr;
    std::vector<int> moe_stage;   // [n_moe_total] -> 0 or 1
    std::vector<int> gdp_stage;   // [n_gdp_layers] -> 0 or 1
    std::vector<int> attn_stage;  // [n_attn_layers] -> 0 or 1

    void save_stage_state(int s) {
        auto& st = stages[s];
        st.stream = stream; st.copy_stream = copy_stream; st.cublas = cublas;
        st.aux_stream = aux_stream; st.ev_aux_dep = ev_aux_dep; st.ev_aux_done = ev_aux_done;
        st.d_expert_cache = d_expert_cache; st.d_slot_of = d_slot_of; st.d_hits = d_hits;
        for (int b = 0; b < kPpStageBufs; ++b) {
            st.d_pp_stage[b] = d_pp_stage[b];
            st.h_pp_stage_pin[b] = h_pp_stage_pin[b];
            st.ev_pp_copy[b] = ev_pp_copy[b];
            st.ev_pp_used[b] = ev_pp_used[b];
            st.pp_slot_used[b] = pp_slot_used[b];
        }
        for (int i = 0; i < kPpStageBufs + 1; ++i) {
            st.d_moe_tiles[i] = d_moe_tiles[i];
            st.h_moe_tiles_pin[i] = h_moe_tiles_pin[i];
        }
        st.h_top_idx_pin = h_top_idx_pin;
        st.h_top_slot_pin = h_top_slot_pin;
        st.h_top_w_pin = h_top_w_pin;
        st.h_moe_tok_idx_pin = h_moe_tok_idx_pin;
        st.h_moe_tok_w_pin = h_moe_tok_w_pin;
        st.d_dsa_scores = d_dsa_scores; st.d_moe_h = d_moe_h;
        st.d_moe_h_f16 = d_moe_h_f16; st.d_pos = d_pos;
        st.d_gpu_moe_cursors = d_gpu_moe_cursors; st.d_gpu_moe_tile_cnts = d_gpu_moe_tile_cnts;
        st.d_row_exp = d_row_exp; st.d_moe_x_exp = d_moe_x_exp;
        st.d_verify_state = d_verify_state;
        st.ptrs = {
            st.d_R_base ? st.d_R_base : d_R, d_x, d_rx, d_sx, d_u, d_u2,
            d_q, d_k, d_v, d_qc, d_kc, d_vc,
            d_dec, d_beta, d_gate, d_gdp_o, d_gdp_on,
            d_idx_qn, d_idx_qi, d_idx_k_tmp, d_idx_wi,
            d_dsa_sel, d_ffn_h, d_router_logits,
            d_top_idx, d_top_slot, d_top_w, d_latent, d_routed_lat, d_routed_lat_n, d_cpu_lat_sum,
            d_x_f16, d_moe_x_f16, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w,
            d_mtp_h, d_mtp_emb, d_mtp_res
        };
    }

    void bind_stage_state(int s) {
        const auto& st = stages[s];
        stream = st.stream; copy_stream = st.copy_stream; cublas = st.cublas;
        aux_stream = st.aux_stream; ev_aux_dep = st.ev_aux_dep; ev_aux_done = st.ev_aux_done;
        d_expert_cache = st.d_expert_cache; d_slot_of = st.d_slot_of; d_hits = st.d_hits;
        for (int b = 0; b < kPpStageBufs; ++b) {
            d_pp_stage[b] = st.d_pp_stage[b];
            h_pp_stage_pin[b] = st.h_pp_stage_pin[b];
            ev_pp_copy[b] = st.ev_pp_copy[b];
            ev_pp_used[b] = st.ev_pp_used[b];
            pp_slot_used[b] = st.pp_slot_used[b];
        }
        for (int i = 0; i < kPpStageBufs + 1; ++i) {
            d_moe_tiles[i] = st.d_moe_tiles[i];
            h_moe_tiles_pin[i] = st.h_moe_tiles_pin[i];
        }
        h_top_idx_pin = st.h_top_idx_pin;
        h_top_slot_pin = st.h_top_slot_pin;
        h_top_w_pin = st.h_top_w_pin;
        h_moe_tok_idx_pin = st.h_moe_tok_idx_pin;
        h_moe_tok_w_pin = st.h_moe_tok_w_pin;
        d_dsa_scores = st.d_dsa_scores; d_moe_h = st.d_moe_h;
        d_moe_h_f16 = st.d_moe_h_f16; d_pos = st.d_pos;
        d_gpu_moe_cursors = st.d_gpu_moe_cursors; d_gpu_moe_tile_cnts = st.d_gpu_moe_tile_cnts;
        d_row_exp = st.d_row_exp; d_moe_x_exp = st.d_moe_x_exp;
        d_verify_state = st.d_verify_state;
        const auto& p = st.ptrs;
        d_R = st.d_R_base
            ? (st.d_R_base + (dR_double ? (size_t)dR_cur_buf * dR_stride_elems : 0))
            : p.d_R;
        d_x = p.d_x; d_rx = p.d_rx; d_sx = p.d_sx; d_u = p.d_u; d_u2 = p.d_u2;
        d_q = p.d_q; d_k = p.d_k; d_v = p.d_v; d_qc = p.d_qc; d_kc = p.d_kc; d_vc = p.d_vc;
        d_dec = p.d_dec; d_beta = p.d_beta; d_gate = p.d_gate; d_gdp_o = p.d_gdp_o; d_gdp_on = p.d_gdp_on;
        d_idx_qn = p.d_idx_qn; d_idx_qi = p.d_idx_qi; d_idx_k_tmp = p.d_idx_k_tmp; d_idx_wi = p.d_idx_wi;
        d_dsa_sel = p.d_dsa_sel; d_ffn_h = p.d_ffn_h; d_router_logits = p.d_router_logits;
        d_top_idx = p.d_top_idx; d_top_slot = p.d_top_slot; d_top_w = p.d_top_w;
        d_latent = p.d_latent; d_routed_lat = p.d_routed_lat; d_routed_lat_n = p.d_routed_lat_n;
        d_cpu_lat_sum = p.d_cpu_lat_sum;
        d_x_f16 = p.d_x_f16; d_moe_x_f16 = p.d_moe_x_f16; d_moe_y_f32 = p.d_moe_y_f32;
        d_moe_tok_idx = p.d_moe_tok_idx; d_moe_tok_w = p.d_moe_tok_w;
        if (s == n_stages - 1) {
            d_mtp_h = p.d_mtp_h; d_mtp_emb = p.d_mtp_emb; d_mtp_res = p.d_mtp_res;
        }
    }

    bool switch_stage(int s, std::string& err) {
        if (n_stages <= 1) return true;
        // Always set thread-local CUDA device: HTTP server handles each request on a new std::thread!
        M5_CUDA_CHECK(cudaSetDevice(stages[s].gpu_id));
        if (active_stage == s) return true;
        save_stage_state(active_stage);
        bind_stage_state(s);
        active_stage = s;
        return true;
    }

    bool handoff_R_0_to_1(int T, std::string& err) {
        if (n_stages <= 1) return true;
        NvtxScope _nv_ho("GPU0_to_GPU1_Handoff_R");
        const size_t bytes = (size_t)T * (size_t)cfg.wr_count * (size_t)cfg.dim * sizeof(float);
        save_stage_state(0);
        if (p2p_ok) {
            if (dR_double && dR_async_chunk && handoff_stream) {
                const int p = dR_cur_buf;
                float* src = stages[0].d_R_base + (size_t)p * dR_stride_elems;
                float* dst = stages[1].d_R_base + (size_t)p * dR_stride_elems;
                M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
                M5_CUDA_CHECK(cudaEventRecord(ev_hbuf_ready[p], stages[0].stream));
                M5_CUDA_CHECK(cudaStreamWaitEvent(handoff_stream, ev_hbuf_ready[p], 0));
                if (hbuf_stage1_used[p]) {
                    M5_CUDA_CHECK(cudaStreamWaitEvent(handoff_stream, ev_s1buf_done[p], 0));
                }
                M5_CUDA_CHECK(cudaMemcpyPeerAsync(dst, stages[1].gpu_id,
                                                  src, stages[0].gpu_id,
                                                  bytes, handoff_stream));
                M5_CUDA_CHECK(cudaEventRecord(ev_hbuf_done[p], handoff_stream));
                hbuf_stage0_used[p] = true;
                hbuf_stage1_used[p] = true;
                M5_CUDA_CHECK(cudaSetDevice(stages[1].gpu_id));
                bind_stage_state(1);
                active_stage = 1;
                M5_CUDA_CHECK(cudaStreamWaitEvent(stages[1].stream, ev_hbuf_done[p], 0));
            } else {
                if (stage1_r_busy && ev_stage1_done) {
                    M5_CUDA_CHECK(cudaStreamWaitEvent(stages[0].stream, ev_stage1_done, 0));
                }
                M5_CUDA_CHECK(cudaMemcpyPeerAsync(stages[1].ptrs.d_R, stages[1].gpu_id,
                                                  stages[0].ptrs.d_R, stages[0].gpu_id,
                                                  bytes, stages[0].stream));
                M5_CUDA_CHECK(cudaEventRecord(ev_handoff_0, stages[0].stream));
                M5_CUDA_CHECK(cudaSetDevice(stages[1].gpu_id));
                bind_stage_state(1);
                active_stage = 1;
                M5_CUDA_CHECK(cudaStreamWaitEvent(stages[1].stream, ev_handoff_0, 0));
            }
        } else {
            M5_CUDA_CHECK(cudaMemcpyAsync(h_handoff_R_pin, stages[0].ptrs.d_R, bytes,
                                          cudaMemcpyDeviceToHost, stages[0].stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stages[0].stream));
            M5_CUDA_CHECK(cudaSetDevice(stages[1].gpu_id));
            bind_stage_state(1);
            active_stage = 1;
            M5_CUDA_CHECK(cudaMemcpyAsync(stages[1].ptrs.d_R, h_handoff_R_pin, bytes,
                                          cudaMemcpyHostToDevice, stages[1].stream));
        }
        return true;
    }
    float* d_R = nullptr;                   // [T, WR, E]
    float* d_x = nullptr;                   // [T, E]
    float* d_rx = nullptr;                  // [T, E]
    float* d_sx = nullptr;                  // [T, E]
    float* d_u = nullptr;                   // [T, E]
    float* d_u2 = nullptr;                  // [T, E]
    float* d_q = nullptr;                   // [T, max(4096, 3072)]
    float* d_k = nullptr;                   // [T, 9216]
    float* d_v = nullptr;                   // [T, 4608]
    float* d_qc = nullptr;                  // [T, 3072]
    float* d_kc = nullptr;                  // [T, 9216]
    float* d_vc = nullptr;                  // [T, 4608]
    float* d_dec = nullptr;                 // [T, 24]
    float* d_beta = nullptr;                // [T, 72]
    float* d_gate = nullptr;                // [T, 1536]
    float* d_gdp_o = nullptr;               // [T, 1536]
    float* d_gdp_on = nullptr;              // [T, 1536]
    float* d_idx_qn = nullptr;              // [T, 3072]
    float* d_idx_qi = nullptr;              // [T, 512]
    float* d_idx_k_tmp = nullptr;           // [T, 128]
    float* d_idx_wi = nullptr;              // [T, 4]
    float* d_dsa_scores = nullptr;          // [T, max_ctx]
    int32_t* d_dsa_sel = nullptr;           // [min(T, kDsaSelMaxTokens), dsa_top_k] (Issue #125: reused per sub-batch)
    int dsa_sel_cap = 0;                    // allocated token rows in d_dsa_sel
    float* d_ffn_h = nullptr;               // [T, 12288]
    float* d_router_logits = nullptr;       // [T, 512]
    int32_t* d_top_idx = nullptr;           // [T, 10]
    int32_t* d_top_slot = nullptr;          // [T, 10]
    float* d_top_w = nullptr;               // [T, 10]
    float* d_latent = nullptr;              // [T, 768]
    float* d_moe_h = nullptr;               // [T * 10, 4096]
    float* d_routed_lat = nullptr;          // [T, 768]
    float* d_routed_lat_n = nullptr;        // [T, 768]
    float* d_cpu_lat_sum = nullptr;         // [T, 768]
    __half* d_x_f16 = nullptr;              // [T, 12288] FP16 scratch for cuBLAS Tensor Core GEMM
    float* d_logits = nullptr;              // [mtp_max_verify * vocab_size]
    int32_t* d_pos = nullptr;               // [1] device-side pos for CUDA Graph decode
    int32_t* d_argmax = nullptr;            // [mtp_max_verify] GPU greedy argmax output
    float* d_argmax_best_v = nullptr;       // [mtp_max_verify] running max logit for chunked argmax (#32)
    kernels::ArgmaxConfPart* d_argmax_conf_parts = nullptr; // [16] multi-CTA draft argmax partials
    int logits_alloc_V = 0;                 // Allocated vocab rows in d_logits (full vocab or chunked #32)
    int16_t* d_row_exp = nullptr;           // [kMaxSlabT + 8] row power-of-2 exponent + corrupt flag (#32)
    int16_t* d_moe_x_exp = nullptr;         // [kMaxSlabT * K + 8] routed MoE input row exponent (#32)
    Mistral5VerifyState* d_verify_state = nullptr; // [1] 32-byte GPU-resident verify state (#32)

    // MTP activation buffers
    float* d_mtp_h = nullptr;               // [max_batch_T, E]
    float* d_mtp_h_next = nullptr;          // [E]
    float* d_mtp_emb = nullptr;             // T*E uint16 values stored in T*E/2 floats ([max_batch_T, E] u16)
    float* d_mtp_res = nullptr;             // [max_batch_T, E]
    // GPU-resident MTP Draft/Verify state buffers (Stage n_stages-1)
    kernels::MtpDraftSample* d_draft_sample = nullptr;   // [1] {tok, prob}
    kernels::MtpVerifyResult* d_mtp_verify_res = nullptr; // [1] {n_accept, bonus}
    int32_t* d_verify_draft_toks = nullptr; // [mtp_max_verify]
    float* d_draft_q_probs = nullptr;       // [mtp_max_verify]
    float* d_draft_logits_save = nullptr;   // [max_D * vocab_size] for exact GPU residual sampling
    uint64_t* d_rng_seed = nullptr;         // [1] per-step RNG seed for CUDA Graph safe GPU sampling

    // Pinned host staging buffers for sub-microsecond Shortcut MoE CPU/GPU handoff
    uint8_t* h_emb_pin = nullptr;           // pinned main-embedding H2D staging: uint16 rows for text/MTP, float rows when vision is loaded
    size_t h_emb_slot_bytes = 0;            // byte stride between ring slots (0 = single buffer)
    float* h_mtp_emb_ring[kMtpEmbRing] = {}; // each [kBaseBatchT, E] uint16 MTP H2D ring buffer
    int32_t* h_top_idx_pin = nullptr;       // [T, 10]
    int32_t* h_top_slot_pin = nullptr;      // [T, 10]
    float* h_top_w_pin = nullptr;           // [T, 10]
    float* h_latent_pin = nullptr;          // [T, 768]
    float* h_cpu_lat_sum_pin = nullptr;     // [T, 768]
    int32_t* h_argmax_pin = nullptr;        // [mtp_max_verify]
    kernels::MtpDraftSample* h_draft_sample_pin = nullptr;   // [1]
    kernels::MtpVerifyResult* h_mtp_verify_res_pin = nullptr; // [1]
    UninitHostBuffer<float> h_cpu_job_outs;      // [T * 10 * 768]
    std::vector<Mxfp4CpuPool::Job> cpu_jobs;

    // Issue #37: On-demand Pixtral Vision slab in pinned Host RAM + hysteresis VRAM cache
    struct VisionSlabSlot { void** ptr_field; size_t offset; size_t nbytes; };
    std::vector<VisionSlabSlot> vision_slab_slots;
    uint8_t* h_vision_blob_pin = nullptr;
    uint8_t* d_vision_blob = nullptr;
    size_t vision_slab_bytes = 0;
    bool vision_in_vram = false;
    std::chrono::steady_clock::time_point vision_last_used{};
    double last_vision_dma_ms = 0.0;
    int vision_load_failures = 0;
    std::chrono::steady_clock::time_point vision_load_retry_after{};
    // Issue #87/#102: reusable, capacity-variable temporary GPU workspace (lifetime-aliased inside encode_image).
    void* vision_ws = nullptr;
    size_t vision_ws_bytes = 0;
    std::chrono::steady_clock::time_point vision_ws_last_used{};

    int vision_device() const { return stages[0].gpu_id; }

    bool acquire_vision_workspace(size_t need_bytes, std::string& err) {
        if (vision_ws && vision_ws_bytes >= need_bytes) {
            vision_ws_last_used = std::chrono::steady_clock::now();
            return true;
        }
        if (vision_ws) release_vision_workspace("resize");
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(vision_device());
        void* raw = nullptr;
        cudaError_t ce = cudaMalloc(&raw, need_bytes);
        std::string ce_msg = cudaGetErrorString(ce);
        if (ce != cudaSuccess) cudaGetLastError();
        cudaSetDevice(prev_dev);
        if (ce != cudaSuccess) {
            err = std::string("vision workspace cudaMalloc failed (") + std::to_string(need_bytes) +
                  " bytes): " + ce_msg;
            return false;
        }
        vision_ws = raw;
        vision_ws_bytes = need_bytes;
        vision_ws_last_used = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stage_mem[0].total += need_bytes;
            if (need_bytes > vision_temp_peak_bytes) vision_temp_peak_bytes = need_bytes;
        }
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] Vision workspace: %.1f MiB (reused across images, released after idle timeout/eviction)\n",
                         (double)need_bytes / (1024.0 * 1024.0));
        }
        return true;
    }

    void release_vision_workspace(const char* reason = nullptr) {
        if (!vision_ws) return;
        const size_t old_bytes = vision_ws_bytes;
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(vision_device());
        cudaFree(vision_ws);
        cudaSetDevice(prev_dev);
        vision_ws = nullptr;
        vision_ws_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            if (stage_mem[0].total >= old_bytes) stage_mem[0].total -= old_bytes;
        }
        if (opts.verbose && reason) {
            std::fprintf(stderr, "[mistral5] Vision workspace released (%s)\n", reason);
        }
    }

    void maybe_release_vision_workspace(bool force = false) {
        if (!vision_ws) return;
        bool release = force;
        if (!release) {
            if (opts.vision_idle_evict_sec > 0) {
                auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - vision_ws_last_used).count();
                release = elapsed >= opts.vision_idle_evict_sec;
            } else {
                release = true;
            }
        }
        if (release) release_vision_workspace("idle timeout");
    }

    void point_vision_to_pinned() {
        for (const auto& sl : vision_slab_slots) {
            *sl.ptr_field = h_vision_blob_pin
                ? static_cast<void*>(h_vision_blob_pin + sl.offset)
                : nullptr;
        }
    }

    bool ensure_vision_in_vram(std::string& err) {
        if (!vision.loaded) {
            err = "Pixtral Vision not loaded (pass --vision or --vision-ondemand)";
            return false;
        }
        if (!opts.vision_ondemand || vision_in_vram) {
            vision_last_used = std::chrono::steady_clock::now();
            return true;
        }
        if (!switch_stage(0, err)) return false;
        const auto now = std::chrono::steady_clock::now();
        if (vision_load_failures > 0 && now < vision_load_retry_after) {
            // Issue #110: OOM retry backoff — stay on pinned-RAM streaming instead of retrying the
            // 3.08 GiB slab allocation on every image request.
            point_vision_to_pinned();
            vision_last_used = now;
            return true;
        }
        // Release any cached temporary workspace first so the on-demand slab can fit under VRAM pressure.
        release_vision_workspace("vision slab load");
        auto t0 = now;
        void* raw = nullptr;
        cudaError_t ce = cudaMalloc(&raw, vision_slab_bytes);
        if (ce != cudaSuccess) {
            // Clear sticky OOM error and fall back to zero-VRAM-pressure pinned-RAM streaming.
            const std::string ce_msg = cudaGetErrorString(ce);
            cudaGetLastError();
            point_vision_to_pinned();
            vision_in_vram = false;
            ++vision_load_failures;
            const int shift = std::min(vision_load_failures - 1, 5);
            const int delay_sec = std::min(60, 2 << shift);
            vision_load_retry_after = now + std::chrono::seconds(delay_sec);
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] On-demand Vision: GPU 0 VRAM full (%s) -> streaming %.2f GiB from pinned RAM (retry in %ds)\n",
                             ce_msg.c_str(), (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0), delay_sec);
            }
            vision_last_used = now;
            return true;
        }
        d_vision_blob = static_cast<uint8_t*>(raw);
        cudaError_t cpy = cudaMemcpyAsync(d_vision_blob, h_vision_blob_pin, vision_slab_bytes,
                                          cudaMemcpyHostToDevice, stream);
        if (cpy == cudaSuccess) cpy = cudaStreamSynchronize(stream);
        if (cpy != cudaSuccess) {
            const std::string cpy_msg = cudaGetErrorString(cpy);
            cudaGetLastError();
            cudaFree(d_vision_blob);
            d_vision_blob = nullptr;
            point_vision_to_pinned();
            vision_in_vram = false;
            ++vision_load_failures;
            const int shift = std::min(vision_load_failures - 1, 5);
            const int delay_sec = std::min(60, 2 << shift);
            vision_load_retry_after = now + std::chrono::seconds(delay_sec);
            err = "on-demand vision slab upload failed: " + cpy_msg;
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stage_mem[0].vision += vision_slab_bytes;
            stage_mem[0].total += vision_slab_bytes;
        }
        for (const auto& sl : vision_slab_slots) {
            *sl.ptr_field = static_cast<void*>(d_vision_blob + sl.offset);
        }
        vision_in_vram = true;
        vision_load_failures = 0;
        vision_load_retry_after = std::chrono::steady_clock::time_point{};
        vision_last_used = now;
        last_vision_dma_ms = std::chrono::duration<double, std::milli>(vision_last_used - t0).count();
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] On-demand Vision loaded to GPU 0: %.2f GiB in %.1f ms (%.2f GB/s)\n",
                         (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0),
                         last_vision_dma_ms,
                         (last_vision_dma_ms > 0.0) ? ((double)vision_slab_bytes / 1e6 / last_vision_dma_ms) : 0.0);
        }
        return true;
    }

    void maybe_evict_vision_if_idle(bool force = false) {
        bool evict_slab = false;
        if (opts.vision_ondemand && vision_in_vram && d_vision_blob) {
            evict_slab = force;
            if (!evict_slab) {
                if (opts.vision_idle_evict_sec > 0) {
                    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - vision_last_used).count();
                    if (elapsed >= opts.vision_idle_evict_sec) evict_slab = true;
                } else {
                    evict_slab = true;
                }
            }
        }
        if (evict_slab) maybe_release_vision_workspace(/*force=*/true);
        else maybe_release_vision_workspace(force);
        if (!evict_slab) return;
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(vision_device());
        cudaFree(d_vision_blob);
        d_vision_blob = nullptr;
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            if (stage_mem[0].vision >= vision_slab_bytes) stage_mem[0].vision -= vision_slab_bytes;
            if (stage_mem[0].total >= vision_slab_bytes) stage_mem[0].total -= vision_slab_bytes;
        }
        vision_in_vram = false;
        point_vision_to_pinned();
        cudaSetDevice(prev_dev);
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] On-demand Vision evicted from GPU 0 (freed %.2f GiB VRAM)\n",
                         (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    ~Impl() {
        if (dense_loader) dense_loader.reset();
        {
            std::string dummy_err;
            flush_pending_checkpoint(false, dummy_err);
        }
        maybe_evict_vision_if_idle(/*force=*/true);
        if (h_vision_blob_pin) { cudaFreeHost(h_vision_blob_pin); h_vision_blob_pin = nullptr; }
        decode_graphs.destroy();
        wave_copy_pool.reset();
        cpu_pool.reset();
        if (ram_registered && !h_ram_experts.empty()) {
            cudaHostUnregister(h_ram_experts.data());
            ram_registered = false;
        }
        if (n_stages > 1) save_stage_state(active_stage);
        if (ev_handoff_0) {
            cudaSetDevice(stages[0].gpu_id);
            cudaEventDestroy(ev_handoff_0);
        }
        for (int i = 0; i < kMainEmbRing; ++i) {
            if (ev_emb_done[i]) {
                cudaSetDevice(stages[0].gpu_id);
                cudaEventDestroy(ev_emb_done[i]);
            }
        }
        if (ev_emb_host_done) {
            cudaSetDevice(stages[0].gpu_id);
            cudaEventDestroy(ev_emb_host_done);
            ev_emb_host_done = nullptr;
        }
        if (ev_mtp_host_done) {
            cudaSetDevice(stages[n_stages - 1].gpu_id);
            cudaEventDestroy(ev_mtp_host_done);
            ev_mtp_host_done = nullptr;
        }
        if (ev_stage1_done) {
            cudaSetDevice(stages[n_stages - 1].gpu_id);
            cudaEventDestroy(ev_stage1_done);
        }
        for (int i = 0; i < kMtpEmbRing; ++i) {
            if (ev_mtp_emb_done[i]) {
                cudaSetDevice(stages[n_stages - 1].gpu_id);
                cudaEventDestroy(ev_mtp_emb_done[i]);
            }
        }
        if (ev_lm_hi_done) {
            cudaSetDevice(stages[0].gpu_id);
            cudaEventDestroy(ev_lm_hi_done);
            ev_lm_hi_done = nullptr;
        }
        if (handoff_stream) {
            cudaSetDevice(stages[0].gpu_id);
            cudaStreamSynchronize(handoff_stream);
            cudaStreamDestroy(handoff_stream);
            handoff_stream = nullptr;
        }
        for (int p = 0; p < 2; ++p) {
            if (ev_hbuf_ready[p]) { cudaSetDevice(stages[0].gpu_id); cudaEventDestroy(ev_hbuf_ready[p]); ev_hbuf_ready[p] = nullptr; }
            if (ev_hbuf_done[p]) { cudaSetDevice(stages[0].gpu_id); cudaEventDestroy(ev_hbuf_done[p]); ev_hbuf_done[p] = nullptr; }
            if (ev_s1buf_done[p]) {
                cudaSetDevice(ev_s1buf_done_gpu >= 0 ? ev_s1buf_done_gpu : stages[n_stages - 1].gpu_id);
                cudaEventDestroy(ev_s1buf_done[p]);
                ev_s1buf_done[p] = nullptr;
            }
        }
        for (int s = 0; s < n_stages; ++s) {
            cudaSetDevice(stages[s].gpu_id);
            auto& st = stages[s];
            for (int b = 0; b < kPpStageBufs; ++b) {
                if (st.ev_pp_copy[b]) cudaEventDestroy(st.ev_pp_copy[b]);
                if (st.ev_pp_used[b]) cudaEventDestroy(st.ev_pp_used[b]);
            }
            if (st.ev_aux_dep) cudaEventDestroy(st.ev_aux_dep);
            if (st.ev_aux_done) cudaEventDestroy(st.ev_aux_done);
            if (st.cublas) cublasDestroy(st.cublas);
            if (st.aux_stream) cudaStreamDestroy(st.aux_stream);
            if (st.copy_stream) cudaStreamDestroy(st.copy_stream);
            if (st.stream) cudaStreamDestroy(st.stream);
            for (void* p : st.gpu_allocs) cudaFree(p);
        }
        for (const auto& p : pinned_allocs) cudaFreeHost(p.ptr);
    }

    template <typename T>
    bool gpu_alloc(T*& ptr, size_t count, std::string& err, bool zero = false) {
        size_t bytes = count * sizeof(T);
        void* raw = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&raw, bytes));
        if (zero) M5_CUDA_CHECK(cudaMemset(raw, 0, bytes));
        stages[active_stage].gpu_allocs.push_back(raw);
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stage_mem[active_stage].total += bytes;
        }
        ptr = static_cast<T*>(raw);
        return true;
    }

    // Optional raw allocation helpers for the LM-head split (graceful failure leaves split disabled).
    void* stage_raw_alloc(int s, size_t bytes) {
        if (bytes == 0) return nullptr;
        cudaSetDevice(stages[s].gpu_id);
        void* raw = nullptr;
        if (cudaMalloc(&raw, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        stages[s].gpu_allocs.push_back(raw);
        stage_mem[s].total += bytes;
        return raw;
    }
    void stage_raw_free(int s, void* p, size_t bytes) {
        if (!p) return;
        auto& allocs = stages[s].gpu_allocs;
        auto it = std::find(allocs.begin(), allocs.end(), p);
        if (it != allocs.end()) allocs.erase(it);
        cudaSetDevice(stages[s].gpu_id);
        cudaFree(p);
        if (stage_mem[s].total >= bytes) stage_mem[s].total -= bytes;
    }

    template <typename T>
    bool pin_alloc(T*& ptr, size_t count, std::string& err) {
        void* raw = nullptr;
        M5_CUDA_CHECK(cudaHostAlloc(&raw, count * sizeof(T), cudaHostAllocDefault));
        pinned_allocs.push_back({raw, count * sizeof(T)});
        ptr = static_cast<T*>(raw);
        return true;
    }

    size_t stage_workspace_bytes(int s) const {
        const auto& m = stage_mem[s];
        const size_t known = m.dense + m.kv + m.expert + m.draft + m.lm_split + m.vision;
        return m.total >= known ? m.total - known : 0;
    }

    void fill_derived_stats(Mistral5Stats& out) const {
        // TP=2 runs its allocations through Tp2Runner and reports per-GPU totals set at load
        // (#177). Keep those fields instead of overwriting them with the stage_mem counters.
        if (tp2) return;
        size_t dense = 0, kv = 0, expert = 0, draft = 0, lm_split = 0, vision = 0, total = 0, workspace = 0;
        for (int s = 0; s < 2; ++s) {
            const auto& m = stage_mem[s];
            dense += m.dense; kv += m.kv; expert += m.expert; draft += m.draft;
            lm_split += m.lm_split; vision += m.vision; total += m.total;
            workspace += stage_workspace_bytes(s);
            out.vram_stage_bytes[s] = m.total;
        }
        out.vram_dense_bytes = dense;
        out.vram_kv_state_bytes = kv;
        out.vram_expert_cache_bytes = expert;
        out.vram_workspace_bytes = workspace;
        out.vram_draft_lmhead_bytes = draft;
        out.vram_lm_split_bytes = lm_split;
        out.vram_vision_bytes = vision;
        out.vram_vision_temp_peak_bytes = vision_temp_peak_bytes;
        out.vram_total_bytes = total;
        out.pinned_host_checkpoint_bytes = prefix_pinned_bytes.load(std::memory_order_relaxed);
        out.pinned_host_ram_expert_bytes = ram_registered ? (size_t)pinned_ram_slots * expert_bytes : 0;
        size_t pin = 0;
        for (const auto& p : pinned_allocs) pin += p.bytes;
        if (h_vision_blob_pin) pin += vision_slab_bytes;
        pin += out.pinned_host_checkpoint_bytes + out.pinned_host_ram_expert_bytes;
        out.pinned_host_bytes = pin;
    }

    // Issue #148: worst-case temporary VRAM workspace for encode_image (image at max size).
    size_t vision_temp_max_bytes() const {
        if (!opts.enable_vision || !cfg.has_vision) return 0;
        const int P = cfg.vis_patch, M = cfg.vis_spatial_merge;
        const int mult = P * M;
        const int max_sz = (cfg.vis_max_image_size / mult) * mult;
        if (max_sz < mult) return 0;
        const size_t gh = (size_t)(max_sz / P), gw = gh;
        const size_t N = gh * gw;
        const size_t Nm = (size_t)(max_sz / mult) * (size_t)(max_sz / mult);
        const size_t VD = (size_t)cfg.vis_dim, VF = (size_t)cfg.vis_ff, E = (size_t)cfg.dim;
        const size_t PD = (size_t)3 * (size_t)P * (size_t)P;
        auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
        const size_t u_bytes = N * VD * sizeof(float);
        const size_t vf_bytes = N * VF * sizeof(float);
        const size_t off_vm = align256(Nm * 4u * VD * sizeof(float));
        const size_t off_va = align256(off_vm + Nm * VD * sizeof(float));
        const size_t off_vout = align256(off_va + Nm * E * sizeof(float));
        const size_t post_bytes = align256(off_vout + Nm * E * sizeof(float));
        const size_t A_bytes = std::max({(size_t)3 * u_bytes, vf_bytes, post_bytes});
        const size_t B_bytes = std::max(u_bytes, vf_bytes);
        const size_t conv_small_elems = std::max({N * PD, N * VD, Nm * 4u * VD, Nm * VD, Nm * E});
        const size_t conv_small_bytes = align256(conv_small_elems * sizeof(__half));
        size_t ws_off = 0;
        auto reserve = [&](size_t bytes) {
            ws_off = align256(ws_off) + bytes;
        };
        reserve(A_bytes);
        reserve(B_bytes);
        reserve(u_bytes);
        reserve(u_bytes);
        reserve(conv_small_bytes);
        if (opts.vision_ondemand) {
            const size_t max_w = std::max({VF * VD, VD * 4u * VD, E * E});
            reserve(align256(max_w * sizeof(__half)));
            reserve(align256((size_t)VD * sizeof(float)));
        }
        return align256(ws_off);
    }

    enum class DenseSrcKind { ST_F32, ST_F16, ST_BF16, GGUF_F32, GGUF_F16, GGUF_BF16 };
    struct DenseSrc {
        DenseSrcKind kind = DenseSrcKind::ST_F32;
        const uint8_t* st_ptr = nullptr;
        const GgufTensorEntry* ge = nullptr;
    };

    bool resolve_f32_src(const SafetensorsStore& st, const std::string& key, size_t expected_elems,
                         DenseSrc& out, std::string& err) {
        if (use_gguf) {
            const GgufTensorEntry* ge = gguf_reader.find(key);
            if (!ge) { err = "missing GGUF tensor: " + key; return false; }
            if (ge->ggml_type == 0) {
                if (ge->nbytes != expected_elems * 4) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_F32;
            } else if (ge->ggml_type == 1) {
                if (ge->nbytes != expected_elems * 2) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_F16;
            } else if (ge->ggml_type == 30) {
                if (ge->nbytes != expected_elems * 2) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_BF16;
            } else {
                err = "unsupported GGUF type for f32 tensor " + key; return false;
            }
            out.ge = ge;
            return true;
        }
        const TensorEntry* te = st.find(key);
        if (!te) { err = "missing tensor: " + key; return false; }
        if (!tensor_shape_elems(*te, expected_elems)) {
            err = "tensor shape mismatch for " + key;
            return false;
        }
        out.st_ptr = st.ptr(*te);
        if (te->dtype == "F32") {
            if (te->nbytes != expected_elems * 4) { err = "tensor size mismatch for " + key; return false; }
            out.kind = DenseSrcKind::ST_F32;
        } else if (te->dtype == "BF16") {
            if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
            out.kind = DenseSrcKind::ST_BF16;
        } else {
            err = "unsupported dtype " + te->dtype + " for f32 tensor " + key;
            return false;
        }
        return true;
    }

    bool resolve_f16_src(const SafetensorsStore& st, const std::string& key, size_t expected_elems,
                         DenseSrc& out, std::string& err) {
        if (use_gguf) {
            const GgufTensorEntry* ge = gguf_reader.find(key);
            if (!ge) { err = "missing GGUF tensor: " + key; return false; }
            if (ge->ggml_type == 1) {
                if (ge->nbytes != expected_elems * 2) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_F16;
            } else if (ge->ggml_type == 0) {
                if (ge->nbytes != expected_elems * 4) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_F32;
            } else if (ge->ggml_type == 30) {
                if (ge->nbytes != expected_elems * 2) { err = "GGUF tensor size mismatch for " + key; return false; }
                out.kind = DenseSrcKind::GGUF_BF16;
            } else {
                err = "unsupported GGUF type for f16 matrix " + key; return false;
            }
            out.ge = ge;
            return true;
        }
        const TensorEntry* te = st.find(key);
        if (!te) { err = "missing tensor: " + key; return false; }
        if (!tensor_shape_elems(*te, expected_elems)) {
            err = "tensor shape mismatch for " + key;
            return false;
        }
        out.st_ptr = st.ptr(*te);
        if (te->dtype == "BF16") {
            if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
            out.kind = DenseSrcKind::ST_BF16;
        } else if (te->dtype == "F16") {
            if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
            out.kind = DenseSrcKind::ST_F16;
        } else if (te->dtype == "F32") {
            if (te->nbytes != expected_elems * 4) { err = "tensor size mismatch for " + key; return false; }
            out.kind = DenseSrcKind::ST_F32;
        } else {
            err = "unsupported dtype " + te->dtype + " for f16 matrix " + key;
            return false;
        }
        return true;
    }

    void parallel_elems(size_t n, const std::function<void(size_t, size_t)>& fn) {
        if (n == 0) return;
        const int parts = dense_loader ? dense_loader->pool.num_threads() : 1;
        if (parts <= 1 || n < 262144u) { fn(0, n); return; }
        dense_loader->pool.run(parts, [&](int tid) {
            const size_t i0 = n * (size_t)tid / (size_t)parts;
            const size_t i1 = n * (size_t)(tid + 1) / (size_t)parts;
            if (i0 < i1) fn(i0, i1);
        });
    }

    bool fill_f32_from_src(const DenseSrc& src, size_t off, size_t count, float* dst,
                           const std::string& key, std::string& err) {
        switch (src.kind) {
            case DenseSrcKind::ST_F32: {
                const float* sf = reinterpret_cast<const float*>(src.st_ptr) + off;
                std::memcpy(dst, sf, count * sizeof(float));
                return true;
            }
            case DenseSrcKind::ST_BF16: {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src.st_ptr) + off;
                parallel_elems(count, [&](size_t a, size_t b) {
                    for (size_t i = a; i < b; ++i) dst[i] = bf16_to_f32(s16[i]);
                });
                return true;
            }
            case DenseSrcKind::GGUF_F32: {
                if (!gguf_reader.read_bytes_range(src.ge->file_offset + off * 4, dst, count * 4)) {
                    err = "failed reading GGUF tensor: " + key;
                    return false;
                }
                return true;
            }
            case DenseSrcKind::GGUF_F16:
            case DenseSrcKind::GGUF_BF16: {
                uint8_t* p = reinterpret_cast<uint8_t*>(dst);
                if (!gguf_reader.read_bytes_range(src.ge->file_offset + off * 2, p, count * 2)) {
                    err = "failed reading GGUF tensor: " + key;
                    return false;
                }
                for (size_t i = count; i-- > 0;) {
                    uint16_t bits = 0;
                    std::memcpy(&bits, p + i * 2, 2);
                    const float f = (src.kind == DenseSrcKind::GGUF_F16) ? f16_bits_to_f32(bits) : bf16_to_f32(bits);
                    std::memcpy(p + i * 4, &f, 4);
                }
                return true;
            }
            default: err = "unsupported source for f32 tensor " + key; return false;
        }
    }

    bool fill_f16_from_src(const DenseSrc& src, size_t off, size_t count, uint16_t* dst,
                           float* f32_scratch, const std::string& key, std::string& err) {
        switch (src.kind) {
            case DenseSrcKind::ST_F16: {
                std::memcpy(dst, src.st_ptr + off * 2, count * 2);
                return true;
            }
            case DenseSrcKind::ST_BF16: {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src.st_ptr) + off;
                parallel_elems(count, [&](size_t a, size_t b) {
                    for (size_t i = a; i < b; ++i) dst[i] = f32_to_f16(bf16_to_f32(s16[i]));
                });
                return true;
            }
            case DenseSrcKind::ST_F32: {
                const float* sf = reinterpret_cast<const float*>(src.st_ptr) + off;
                parallel_elems(count, [&](size_t a, size_t b) {
                    for (size_t i = a; i < b; ++i) dst[i] = f32_to_f16(sf[i]);
                });
                return true;
            }
            case DenseSrcKind::GGUF_F16: {
                if (!gguf_reader.read_bytes_range(src.ge->file_offset + off * 2, dst, count * 2)) {
                    err = "failed reading GGUF tensor: " + key;
                    return false;
                }
                return true;
            }
            case DenseSrcKind::GGUF_BF16: {
                if (!gguf_reader.read_bytes_range(src.ge->file_offset + off * 2, dst, count * 2)) {
                    err = "failed reading GGUF tensor: " + key;
                    return false;
                }
                parallel_elems(count, [&](size_t a, size_t b) {
                    for (size_t i = a; i < b; ++i) dst[i] = f32_to_f16(bf16_to_f32(dst[i]));
                });
                return true;
            }
            case DenseSrcKind::GGUF_F32: {
                float* tmp = f32_scratch ? f32_scratch : reinterpret_cast<float*>(dst);
                uint8_t* tmp_bytes = reinterpret_cast<uint8_t*>(tmp);
                if (!gguf_reader.read_bytes_range(src.ge->file_offset + off * 4, tmp_bytes, count * 4)) {
                    err = "failed reading GGUF tensor: " + key;
                    return false;
                }
                uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(dst);
                for (size_t i = 0; i < count; ++i) {
                    float v = 0.0f;
                    std::memcpy(&v, tmp_bytes + i * 4, 4);
                    const uint16_t h = f32_to_f16(v);
                    std::memcpy(dst_bytes + i * 2, &h, 2);
                }
                return true;
            }
            default: err = "unsupported source for f16 matrix " + key; return false;
        }
    }

    bool upload_f32_tensor(const SafetensorsStore& st, const std::string& key,
                           float*& d_ptr, size_t expected_elems, std::string& err) {
        DenseSrc src;
        if (!resolve_f32_src(st, key, expected_elems, src, err)) return false;
        if (!gpu_alloc(d_ptr, expected_elems, err)) return false;
        if (!dense_loader) { err = "dense loader not initialized"; return false; }
        const int dev = stages[active_stage].gpu_id;
        const size_t chunk_elems = DenseStageRing::kSlotBytes / sizeof(float);
        for (size_t off = 0; off < expected_elems; off += chunk_elems) {
            const size_t count = std::min(chunk_elems, expected_elems - off);
            DenseStageRing::Slot* slot = dense_loader->acquire(dev, err);
            if (!slot) return false;
            if (!fill_f32_from_src(src, off, count, reinterpret_cast<float*>(slot->host), key, err)) return false;
            if (!dense_loader->copy_to_device(*slot, d_ptr + off, count * sizeof(float), stream, err)) return false;
        }
        stats.vram_dense_bytes += expected_elems * sizeof(float);
        stage_mem[active_stage].dense += expected_elems * sizeof(float);
        return true;
    }

    bool upload_f16_matrix(const SafetensorsStore& st, const std::string& key,
                           __half*& d_ptr, size_t expected_elems,
                           UninitHostBuffer<uint16_t>& host_scratch, std::string& err) {
        (void)host_scratch;
        DenseSrc src;
        if (!resolve_f16_src(st, key, expected_elems, src, err)) return false;
        if (!d_ptr) {
            if (!gpu_alloc(d_ptr, expected_elems, err)) return false;
        }
        if (!dense_loader) { err = "dense loader not initialized"; return false; }
        const int dev = stages[active_stage].gpu_id;
        const size_t chunk_elems = (src.kind == DenseSrcKind::GGUF_F32)
            ? (DenseStageRing::kSlotBytes / 4) : (DenseStageRing::kSlotBytes / 2);
        for (size_t off = 0; off < expected_elems; off += chunk_elems) {
            const size_t count = std::min(chunk_elems, expected_elems - off);
            DenseStageRing::Slot* slot = dense_loader->acquire(dev, err);
            if (!slot) return false;
            uint16_t* dst = reinterpret_cast<uint16_t*>(slot->host);
            float* f32_scratch = (src.kind == DenseSrcKind::GGUF_F32) ? reinterpret_cast<float*>(slot->host) : nullptr;
            if (!fill_f16_from_src(src, off, count, dst, f32_scratch, key, err)) return false;
            if (!dense_loader->copy_to_device(*slot, reinterpret_cast<uint8_t*>(d_ptr) + off * 2,
                                              count * 2, stream, err)) return false;
        }
        stats.vram_dense_bytes += expected_elems * sizeof(__half);
        stage_mem[active_stage].dense += expected_elems * sizeof(__half);
        return true;
    }

    // Direct host conversions used by --vision-ondemand (no GPU round trip).
    bool upload_f32_tensor_to_host(const SafetensorsStore& st, const std::string& key,
                                   float* dst, size_t expected_elems, std::string& err) {
        if (!dst) { err = "null host destination for " + key; return false; }
        DenseSrc src;
        if (!resolve_f32_src(st, key, expected_elems, src, err)) return false;
        const size_t chunk_elems = DenseStageRing::kSlotBytes / sizeof(float);
        for (size_t off = 0; off < expected_elems; off += chunk_elems) {
            const size_t count = std::min(chunk_elems, expected_elems - off);
            if (!fill_f32_from_src(src, off, count, dst + off, key, err)) return false;
        }
        return true;
    }

    bool upload_f16_matrix_to_host(const SafetensorsStore& st, const std::string& key,
                                   uint16_t* dst, size_t expected_elems, std::string& err) {
        if (!dst) { err = "null host destination for " + key; return false; }
        DenseSrc src;
        if (!resolve_f16_src(st, key, expected_elems, src, err)) return false;
        if (src.kind == DenseSrcKind::GGUF_F32) {
            const size_t chunk_elems = DenseStageRing::kSlotBytes / sizeof(float);
            std::unique_ptr<float[]> tmp(new float[chunk_elems]);
            for (size_t off = 0; off < expected_elems; off += chunk_elems) {
                const size_t count = std::min(chunk_elems, expected_elems - off);
                if (!fill_f16_from_src(src, off, count, dst + off, tmp.get(), key, err)) return false;
            }
            return true;
        }
        return fill_f16_from_src(src, 0, expected_elems, dst, nullptr, key, err);
    }

    bool linear_fp16(float* d_out, const __half* d_W, const float* d_in,
                     int T, int out_dim, int in_dim, std::string& err,
                     bool reuse_f16_in = false,
                     bool f16_in_from_sqrelu = false) {
        const bool use_1r = (gemv_1r_mode == 1) || (gemv_1r_mode >= 2 && out_dim <= 1024);
        if (T == 1) {
            if (use_1r) {
                dim3 grid((uint32_t)((out_dim + 3) / 4), 1u);
                kernels::fp16_gemv_batch_1r_kernel<1><<<grid, 128, 0, stream>>>(
                    d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
                return true;
            }
            dim3 grid((uint32_t)((out_dim + 7) / 8), 1u);
            kernels::fp16_gemv_kernel<<<grid, 128, 0, stream>>>(
                d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
            return true;
        }
        if (T <= 4) {
            if (use_1r) {
                dim3 grid((uint32_t)((out_dim + 3) / 4), 1u);
                if (T == 2) {
                    kernels::fp16_gemv_batch_1r_kernel<2><<<grid, 128, 0, stream>>>(
                        d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
                } else if (T == 3) {
                    kernels::fp16_gemv_batch_1r_kernel<3><<<grid, 128, 0, stream>>>(
                        d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
                } else {
                    kernels::fp16_gemv_batch_1r_kernel<4><<<grid, 128, 0, stream>>>(
                        d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
                }
                return true;
            }
            dim3 grid((uint32_t)((out_dim + 7) / 8), 1u);
            if (T == 2) {
                kernels::fp16_gemv_batch_kernel<2><<<grid, 128, 0, stream>>>(
                    d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
            } else if (T == 3) {
                kernels::fp16_gemv_batch_kernel<3><<<grid, 128, 0, stream>>>(
                    d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
            } else {
                kernels::fp16_gemv_batch_kernel<4><<<grid, 128, 0, stream>>>(
                    d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
            }
            return true;
        }
        // Prefill (T >= 5): V100 sm_70 FP16 Tensor Core GEMM via cuBLAS
        // Pad N=T to multiple of 8 so cuBLAS always selects volta_s884gemm_fp16_* instead of slow Kernel2!
        const int T_gemm = (T <= max_batch_T && d_out != d_logits) ? ((T + 7) & ~7) : T;
        if (!reuse_f16_in) {
            if (opts.use_scaled_f16 && d_row_exp != nullptr) {
                kernels::pack_scaled_f16_rows_kernel<false><<<(uint32_t)T_gemm, 256, 0, stream>>>(
                    d_x_f16, d_row_exp, d_in, (uint32_t)T, (uint32_t)in_dim, (uint32_t)T_gemm,
                    0.0f, opts.enable_gpu_verify ? d_verify_state : nullptr);
            } else {
                size_t n_in = (size_t)T * (size_t)in_dim;
                kernels::f32_to_f16_kernel<<<(uint32_t)((((n_in >> 2) + 255) / 256) ? (((n_in >> 2) + 255) / 256) : 1), 256, 0, stream>>>(d_x_f16, d_in, n_in);
                if (T_gemm > T) {
                    M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + n_in, 0,
                        (size_t)(T_gemm - T) * (size_t)in_dim * sizeof(__half), stream));
                }
            }
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        M5_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, T_gemm, in_dim,
            &alpha,
            d_W, CUDA_R_16F, in_dim,
            d_x_f16, CUDA_R_16F, in_dim,
            &beta,
            d_out, CUDA_R_32F, out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (opts.use_scaled_f16 && d_row_exp != nullptr) {
            dim3 ug((uint32_t)((out_dim + 255) / 256), (uint32_t)T);
            kernels::unscale_pow2_rows_kernel<<<ug, 256, 0, stream>>>(
                d_out, d_row_exp, (uint32_t)T, (uint32_t)out_dim);
            if (f16_in_from_sqrelu) {
                kernels::repair_corrupted_rows_f64_f16w_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                    d_out, d_row_exp, d_in, d_W, (uint32_t)T, (uint32_t)out_dim, (uint32_t)in_dim,
                    cfg.sqrelu_clamp_scale, d_verify_state);
            } else {
                kernels::repair_corrupted_rows_f64_f16w_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                    d_out, d_row_exp, d_in, d_W, (uint32_t)T, (uint32_t)out_dim, (uint32_t)in_dim,
                    0.0f, d_verify_state);
            }
        }
        return true;
    }

    // Fused SqReLU + W2 linear helper: uses sqrelu_f32_to_f16_kernel (or scaled FP16 packing) for T >= 5 prefill!
    bool sqrelu_and_linear_fp16(float* d_out, const __half* d_W2, float* d_h_io,
                                int T, int out_dim, int h_dim, std::string& err) {
        if (T < 5) {
            kernels::sqrelu_kernel<<<(uint32_t)(((size_t)T * h_dim + 255) / 256), 256, 0, stream>>>(
                d_h_io, (uint32_t)(T * h_dim), cfg.sqrelu_clamp_scale);
            return linear_fp16(d_out, d_W2, d_h_io, T, out_dim, h_dim, err);
        }
        const int T_pad = (T <= max_batch_T) ? ((T + 7) & ~7) : T;
        if (opts.use_scaled_f16 && d_row_exp != nullptr) {
            kernels::pack_scaled_f16_rows_kernel<true><<<(uint32_t)T_pad, 256, 0, stream>>>(
                d_x_f16, d_row_exp, d_h_io, (uint32_t)T, (uint32_t)h_dim, (uint32_t)T_pad,
                cfg.sqrelu_clamp_scale, opts.enable_gpu_verify ? d_verify_state : nullptr);
            return linear_fp16(d_out, d_W2, d_h_io, T, out_dim, h_dim, err,
                               /*reuse_f16_in=*/true, /*f16_in_from_sqrelu=*/true);
        }
        const size_t n_h = (size_t)T * (size_t)h_dim;
        kernels::sqrelu_f32_to_f16_kernel<<<(uint32_t)((n_h + 255) / 256), 256, 0, stream>>>(
            d_x_f16, d_h_io, (uint32_t)n_h, cfg.sqrelu_clamp_scale);
        if (T_pad > T) {
            M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + n_h, 0,
                (size_t)(T_pad - T) * (size_t)h_dim * sizeof(__half), stream));
        }
        return linear_fp16(d_out, d_W2, d_h_io, T, out_dim, h_dim, err, /*reuse_f16_in=*/true);
    }

    // Target (verified/final) LM head logits -> d_logits [T, V]. Exact FP16 by default; optional approximate MXFP4.
    bool emit_target_lm_head_logits(const float* d_x, int T, std::string& err, bool reuse_f16_in = false) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        if (opts.target_lmhead_mx && d_lm_head_mx != nullptr && (E & 31) == 0 && T >= 1 && T <= 4) {
            const uint32_t grid = (uint32_t)((V + 7) / 8);
            if (T == 1) {
                kernels::mxfp4_lmhead_gemv_kernel<<<grid, 128u, 0, stream>>>(
                    d_logits, d_lm_head_mx, d_x, (uint32_t)V, (uint32_t)E);
            } else if (T == 2) {
                kernels::mxfp4_lmhead_gemv_batch_kernel<2><<<grid, 128u, 0, stream>>>(
                    d_logits, d_lm_head_mx, d_x, (uint32_t)V, (uint32_t)E);
            } else if (T == 3) {
                kernels::mxfp4_lmhead_gemv_batch_kernel<3><<<grid, 128u, 0, stream>>>(
                    d_logits, d_lm_head_mx, d_x, (uint32_t)V, (uint32_t)E);
            } else {
                kernels::mxfp4_lmhead_gemv_batch_kernel<4><<<grid, 128u, 0, stream>>>(
                    d_logits, d_lm_head_mx, d_x, (uint32_t)V, (uint32_t)E);
            }
            return true;
        }
        if (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr) {
            return run_split_lm_full_logits(d_x, T, err);
        }
        return linear_fp16(d_logits, d_lm_head, d_x, T, V, E, err, reuse_f16_in);
    }

    // Issue #32: Full or chunked greedy LM Head + GPU argmax -> d_argmax[0..T-1] (CUDA Graph safe).
    bool emit_lm_head_argmax_gpu(const float* d_in_x, int T, std::string& err, bool reuse_f16_in = false) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        if (logits_alloc_V <= 0 || logits_alloc_V >= V) {
            if (verify_int8_lm && T >= 2 && T <= 4 && d_lm_head_i8 != nullptr && (E & 15) == 0) {
                dim3 vg((uint32_t)((V + 7) / 8), 1u);
                if (T == 2) {
                    kernels::int8_gemv_batch_kernel<2><<<vg, 128, 0, stream>>>(
                        d_logits, d_lm_head_i8, d_lm_head_scale, d_in_x, (uint32_t)V, (uint32_t)E);
                } else if (T == 3) {
                    kernels::int8_gemv_batch_kernel<3><<<vg, 128, 0, stream>>>(
                        d_logits, d_lm_head_i8, d_lm_head_scale, d_in_x, (uint32_t)V, (uint32_t)E);
                } else {
                    kernels::int8_gemv_batch_kernel<4><<<vg, 128, 0, stream>>>(
                        d_logits, d_lm_head_i8, d_lm_head_scale, d_in_x, (uint32_t)V, (uint32_t)E);
                }
                kernels::argmax_f32_kernel<<<(uint32_t)T, 1024, 0, stream>>>(
                    d_argmax, d_logits, (uint32_t)T, (uint32_t)V);
                return true;
            }
            if (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr &&
                !(opts.target_lmhead_mx && d_lm_head_mx != nullptr)) {
                if (!run_split_lm_full_logits(d_in_x, T, err)) return false;
            } else if (!emit_target_lm_head_logits(d_in_x, T, err, reuse_f16_in)) {
                return false;
            }
            kernels::argmax_f32_kernel<<<(uint32_t)T, 1024, 0, stream>>>(
                d_argmax, d_logits, (uint32_t)T, (uint32_t)V);
            return true;
        }
        for (int v0 = 0; v0 < V; v0 += logits_alloc_V) {
            const int vc = std::min(logits_alloc_V, V - v0);
            const __half* w_chunk = d_lm_head + (size_t)v0 * (size_t)E;
            if (!linear_fp16(d_logits, w_chunk, d_in_x, T, vc, E, err, /*reuse_f16_in=*/(reuse_f16_in || v0 > 0))) return false;
            kernels::argmax_f32_chunk_kernel<<<(uint32_t)T, 1024, 0, stream>>>(
                d_argmax, d_argmax_best_v, d_logits, (uint32_t)T, (uint32_t)vc, (uint32_t)v0);
        }
        return true;
    }

    // Draft-only LM head (T=1): prefer MXFP4 SOA, then INT8, then FP16. Never touches the verified FP16 target path.
    bool emit_draft_lm_head(const float* d_x, std::string& err) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        if (d_lm_head_mx != nullptr && (E & 31) == 0) {
            kernels::mxfp4_lmhead_gemv_kernel<<<(uint32_t)((V + 7) / 8), 128u, 0, stream>>>(
                d_logits, d_lm_head_mx, d_x, (uint32_t)V, (uint32_t)E);
            return true;
        }
        if (d_lm_head_i8 != nullptr && (E & 15) == 0) {
            kernels::int8_gemv_kernel<<<(uint32_t)((V + 7) / 8), 128u, 0, stream>>>(
                d_logits, d_lm_head_i8, d_lm_head_scale, d_x, (uint32_t)V, (uint32_t)E);
            return true;
        }
        if (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr) {
            return run_split_lm_full_logits(d_x, 1, err);
        }
        return linear_fp16(d_logits, d_lm_head, d_x, 1, V, E, err);
    }

    bool validate_config(std::string& err) const {
        auto fail = [&](const std::string& msg) {
            err = "unsupported Mistral5 config: " + msg;
            return false;
        };
        if (opts.max_ctx <= 0) return fail("max_ctx must be > 0");
        if (cfg.max_position_embeddings <= 0 || opts.max_ctx > cfg.max_position_embeddings)
            return fail("max_ctx exceeds max_position_embeddings");
        if (cfg.dim <= 0 || cfg.dim > 4096 || (cfg.dim % 4) != 0)
            return fail("dim out of supported range (must be >0, <=4096, multiple of 4)");
        if (cfg.hidden_dim <= 0 || (cfg.hidden_dim % 32) != 0)
            return fail("hidden_dim must be >0 and multiple of 32");
        if (cfg.vocab_size <= 0) return fail("vocab_size must be > 0");
        if (cfg.wr_count <= 0 || cfg.wr_count > 8)
            return fail("wr_count must be in 1..8");
        if (!(cfg.wr_max_forget >= 0.0f && cfg.wr_max_forget <= 1.0f))
            return fail("wr_max_forget must be in [0,1]");
        if (cfg.n_experts <= 0 || cfg.n_experts > 512)
            return fail("n_experts must be in 1..512");
        if (cfg.top_k <= 0 || cfg.top_k > 16 || cfg.top_k > cfg.n_experts)
            return fail("top_k must be in 1..16 and <= n_experts");
        if (cfg.n_shared_experts != 1)
            return fail("only n_shared_experts=1 is supported");
        if (cfg.expert_hidden_dim <= 0 || (cfg.expert_hidden_dim % 32) != 0)
            return fail("expert_hidden_dim must be >0 and multiple of 32");
        if (cfg.expert_latent_dim <= 0 || cfg.expert_latent_dim > 1024 ||
            (cfg.expert_latent_dim % 32) != 0)
            return fail("expert_latent_dim must be in 1..1024 and multiple of 32");
        if (cfg.gdp_qk_heads <= 0 || cfg.gdp_v_heads <= 0 ||
            cfg.gdp_qk_heads > cfg.gdp_v_heads ||
            (cfg.gdp_v_heads % cfg.gdp_qk_heads) != 0)
            return fail("gdp_qk_heads/gdp_v_heads invalid (v_heads must be a multiple of qk_heads)");
        if (cfg.gdp_qk_head_dim <= 0 || cfg.gdp_qk_head_dim > 128)
            return fail("gdp_qk_head_dim must be in 1..128");
        if (cfg.gdp_v_head_dim <= 0 || cfg.gdp_v_head_dim > 256)
            return fail("gdp_v_head_dim must be in 1..256");
        if (cfg.gdp_conv_kernel <= 0 || cfg.gdp_conv_kernel - 1 > 8)
            return fail("gdp_conv_kernel must be in 1..9");
        if (cfg.gdp_num_householder <= 0 || cfg.gdp_num_householder > 32)
            return fail("gdp_num_householder must be in 1..32");
        if (cfg.dsa_n_heads <= 0 || cfg.dsa_n_heads > 64)
            return fail("dsa_n_heads must be in 1..64");
        if (cfg.dsa_head_dim <= 0 || cfg.dsa_head_dim > 256)
            return fail("dsa_head_dim must be in 1..256");
        if (cfg.dsa_top_k <= 0 || cfg.dsa_top_k > 1048576)
            return fail("dsa_top_k out of range");
        if (cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.n_kv_heads > cfg.n_heads ||
            (cfg.n_heads % cfg.n_kv_heads) != 0)
            return fail("n_heads/n_kv_heads invalid (n_heads must be a multiple of n_kv_heads)");
        if (cfg.head_dim <= 0 || cfg.head_dim > 256 || (cfg.head_dim % 32) != 0)
            return fail("head_dim must be in 1..256 and multiple of 32");
        if (cfg.has_mtp && (cfg.mtp_depth < 0 || cfg.mtp_depth > 8))
            return fail("mtp_depth must be in 0..8");
        if (opts.enable_vision && cfg.has_vision) {
            if (cfg.vis_dim <= 0 || cfg.vis_dim > 8192) return fail("vis_dim out of range");
            if (cfg.vis_ff <= 0) return fail("vis_ff must be > 0");
            if (cfg.vis_layers <= 0 || cfg.vis_layers > 128) return fail("vis_layers out of range");
            if (cfg.vis_heads <= 0 || (cfg.vis_dim % cfg.vis_heads) != 0)
                return fail("vis_heads invalid (vis_dim must be divisible by vis_heads)");
            if (cfg.vis_patch <= 0 || cfg.vis_spatial_merge <= 0)
                return fail("vis_patch/vis_spatial_merge must be > 0");
            const int mult = cfg.vis_patch * cfg.vis_spatial_merge;
            if (cfg.vis_max_image_size < mult)
                return fail("vis_max_image_size too small");
        }
        return true;
    }

    // Issue #32: Full or chunked LM Head -> host std::vector<float> [T, V] (used by prefill last-token & stochastic sampling).
    bool compute_lm_head_host(const float* d_in_x, int T, std::vector<float>& host_out,
                              bool can_use_t1_graph, std::string& err, bool reuse_f16_in = false) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        host_out.resize((size_t)T * (size_t)V);
        if (logits_alloc_V <= 0 || logits_alloc_V >= V) {
            auto run_lm = [&]() -> bool {
                return emit_target_lm_head_logits(d_in_x, T, err, reuse_f16_in);
            };
            if (can_use_t1_graph && T == 1) {
                if (decode_graphs.lm_head_exec) {
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.lm_head_exec, stream));
                } else {
                    if (!capture_and_launch(decode_graphs.lm_head_exec, run_lm, err)) return false;
                }
            } else {
                if (!run_lm()) return false;
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(host_out.data(), d_logits,
                                          (size_t)T * (size_t)V * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            return true;
        }
        for (int v0 = 0; v0 < V; v0 += logits_alloc_V) {
            const int vc = std::min(logits_alloc_V, V - v0);
            const __half* w_chunk = d_lm_head + (size_t)v0 * (size_t)E;
            if (!linear_fp16(d_logits, w_chunk, d_in_x, T, vc, E, err, /*reuse_f16_in=*/(reuse_f16_in || v0 > 0))) return false;
            for (int t = 0; t < T; ++t) {
                M5_CUDA_CHECK(cudaMemcpyAsync(host_out.data() + (size_t)t * (size_t)V + (size_t)v0,
                                              d_logits + (size_t)t * (size_t)vc,
                                              (size_t)vc * sizeof(float),
                                              cudaMemcpyDeviceToHost, stream));
            }
        }
        M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }


    // Exact 2-GPU LM-head split setup (Issue #107): unlike the old design that kept the full
    // FP16 LM head on Stage 1 and duplicated tail rows on Stage 0, this is called after the Stage 0
    // expert cache has been sized and allocates Stage 0 tail rows [lm_split_V, V) directly, then
    // replaces Stage 1's full d_lm_head with only the low rows [0, lm_split_V). Total VRAM drops
    // by hi_rows * E * 2 bytes; all full-vocab paths use run_split_lm_full_logits().
    bool try_split_lm_head_after_stage0(std::string& err) {
        lm_split_V = 0;
        if (n_stages != 2 || !p2p_ok || !p2p_rev_ok || d_lm_head == nullptr) return true;
        if (opts.logits_chunk_vocab > 0 && opts.logits_chunk_vocab < cfg.vocab_size) return true;
        if (std::max(1, mtp_max_verify) > 4) return true;
        const int E = cfg.dim, V = cfg.vocab_size;
        if ((E & 7) != 0 || (V & 7) != 0) return true;
        const int maxT = std::max(1, mtp_max_verify);
        const int g0 = stages[0].gpu_id, g1 = stages[1].gpu_id;
        cudaSetDevice(g0);
        size_t free_b = 0, tot_b = 0;
        M5_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        const size_t reserve = (size_t)160ull << 20;
        const size_t fixed = (size_t)maxT * (size_t)E * 4u + (size_t)maxT * sizeof(kernels::LmHeadPartial) + (4ull << 20);
        if (free_b <= reserve + fixed) return true;
        const size_t avail = free_b - reserve;
        const size_t denom = (size_t)2 * (size_t)E + (size_t)4 * (size_t)maxT;
        int hi_rows = (int)((avail - fixed) / denom);
        hi_rows = (hi_rows / 8) * 8;
        const int half_rows = (V / 2) & ~7;
        if (hi_rows > half_rows) hi_rows = half_rows;
        if (hi_rows < V / 16) return true;
        const int v_split = V - hi_rows;
        const size_t w_hi_bytes = (size_t)hi_rows * (size_t)E * sizeof(__half);
        const size_t hi_x_bytes = (size_t)maxT * (size_t)E * sizeof(float);
        const size_t hi_logits_bytes = (size_t)maxT * (size_t)hi_rows * sizeof(float);
        const size_t hi_part_bytes = (size_t)maxT * sizeof(kernels::LmHeadPartial);
        const size_t lo_bytes = (size_t)v_split * (size_t)E * sizeof(__half);
        const size_t lo_logits_bytes = (size_t)maxT * (size_t)v_split * sizeof(float);
        const size_t lo_part_bytes = (size_t)maxT * sizeof(kernels::LmHeadPartial);
        const size_t mirror_part_bytes = (size_t)maxT * sizeof(kernels::LmHeadPartial);

        __half* w_hi = reinterpret_cast<__half*>(stage_raw_alloc(0, w_hi_bytes));
        float* hi_x = reinterpret_cast<float*>(stage_raw_alloc(0, hi_x_bytes));
        float* hi_logits = reinterpret_cast<float*>(stage_raw_alloc(0, hi_logits_bytes));
        kernels::LmHeadPartial* part_hi = reinterpret_cast<kernels::LmHeadPartial*>(stage_raw_alloc(0, hi_part_bytes));
        float* lo_logits = reinterpret_cast<float*>(stage_raw_alloc(1, lo_logits_bytes));
        kernels::LmHeadPartial* part_lo = reinterpret_cast<kernels::LmHeadPartial*>(stage_raw_alloc(1, lo_part_bytes));
        kernels::LmHeadPartial* mirror = reinterpret_cast<kernels::LmHeadPartial*>(stage_raw_alloc(1, mirror_part_bytes));
        __half* lo_buf = reinterpret_cast<__half*>(stage_raw_alloc(1, lo_bytes));
        auto cleanup_all = [&]() {
            d_lm_hi_x = nullptr; d_lm_logits_hi = nullptr; d_lm_part_hi = nullptr;
            d_lm_logits_lo = nullptr; d_lm_part_lo = nullptr; d_lm_part_hi_mirror = nullptr;
            stage_raw_free(0, w_hi, w_hi_bytes);
            stage_raw_free(0, hi_x, hi_x_bytes);
            stage_raw_free(0, hi_logits, hi_logits_bytes);
            stage_raw_free(0, part_hi, hi_part_bytes);
            stage_raw_free(1, lo_logits, lo_logits_bytes);
            stage_raw_free(1, part_lo, lo_part_bytes);
            stage_raw_free(1, mirror, mirror_part_bytes);
            stage_raw_free(1, lo_buf, lo_bytes);
        };
        if (!w_hi || !hi_x || !hi_logits || !part_hi || !lo_logits || !part_lo || !mirror || !lo_buf) {
            cleanup_all();
            return true;
        }
        d_lm_hi_x = hi_x; d_lm_logits_hi = hi_logits; d_lm_part_hi = part_hi;
        d_lm_logits_lo = lo_logits; d_lm_part_lo = part_lo; d_lm_part_hi_mirror = mirror;

        // Copy tail rows from the full Stage-1 LM head into the new Stage-0 buffer.
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaStreamSynchronize(stages[1].stream));
        bool ok = false;
        {
            const size_t bytes = w_hi_bytes;
            cudaError_t ce = cudaMemcpyPeerAsync(w_hi, g0, d_lm_head + (size_t)v_split * (size_t)E, g1,
                                                 bytes, stages[1].copy_stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stages[1].copy_stream);
            if (ce == cudaSuccess) ok = true;
            else cudaGetLastError();
        }
        if (!ok) {
            const size_t chunk_rows = std::max<size_t>(1, (32ull << 20) / ((size_t)E * sizeof(__half)));
            uint16_t* hstage = nullptr;
            cudaSetDevice(g0);
            if (cudaHostAlloc(reinterpret_cast<void**>(&hstage), chunk_rows * (size_t)E * sizeof(__half), cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                hstage = nullptr;
            }
            if (hstage) ok = true;
            for (int r0 = 0; ok && r0 < hi_rows; r0 += (int)chunk_rows) {
                const int nr = std::min<int>((int)chunk_rows, hi_rows - r0);
                const size_t bytes = (size_t)nr * (size_t)E * sizeof(__half);
                cudaSetDevice(g1);
                if (cudaMemcpyAsync(hstage, d_lm_head + (size_t)(v_split + r0) * (size_t)E, bytes,
                                    cudaMemcpyDeviceToHost, stages[1].copy_stream) != cudaSuccess ||
                    cudaStreamSynchronize(stages[1].copy_stream) != cudaSuccess) { ok = false; break; }
                cudaSetDevice(g0);
                if (cudaMemcpyAsync(w_hi + (size_t)r0 * (size_t)E, hstage, bytes,
                                    cudaMemcpyHostToDevice, stages[0].copy_stream) != cudaSuccess ||
                    cudaStreamSynchronize(stages[0].copy_stream) != cudaSuccess) { ok = false; break; }
            }
            if (hstage) cudaFreeHost(hstage);
            cudaGetLastError();
        }
        if (!ok) { cleanup_all(); return true; }

        // Copy the low rows into a separate Stage-1 buffer while the full head is still alive.
        M5_CUDA_CHECK(cudaSetDevice(g1));
        cudaError_t ce_lo = cudaMemcpyAsync(lo_buf, d_lm_head, lo_bytes, cudaMemcpyDeviceToDevice, stages[1].stream);
        if (ce_lo == cudaSuccess) ce_lo = cudaStreamSynchronize(stages[1].stream);
        if (ce_lo != cudaSuccess) { cudaGetLastError(); cleanup_all(); return true; }

        cudaSetDevice(g0);
        cudaError_t ev_ce = cudaEventCreateWithFlags(&ev_lm_hi_done, cudaEventDisableTiming);
        if (ev_ce != cudaSuccess) { cudaGetLastError(); ev_lm_hi_done = nullptr; cleanup_all(); return true; }
        bool xdev_ok = true;
        cudaSetDevice(g0);
        if (cudaMemcpyPeerAsync(d_lm_part_hi_mirror, g1, d_lm_part_hi, g0,
                                sizeof(kernels::LmHeadPartial), stages[0].stream) != cudaSuccess ||
            cudaStreamSynchronize(stages[0].stream) != cudaSuccess) xdev_ok = false;
        cudaSetDevice(g1);
        if (xdev_ok && (cudaMemcpyPeerAsync(d_lm_hi_x, g0, stages[1].ptrs.d_x, g1, (size_t)E * sizeof(float), stages[1].stream) != cudaSuccess ||
                        cudaStreamSynchronize(stages[1].stream) != cudaSuccess)) xdev_ok = false;
        cudaGetLastError();
        if (!xdev_ok) {
            cudaSetDevice(g0);
            cudaEventDestroy(ev_lm_hi_done);
            ev_lm_hi_done = nullptr;
            cleanup_all();
            return true;
        }

        // Commit: free the full Stage-1 LM head and keep only the low-rows buffer.
        const size_t old_full_bytes = (size_t)V * (size_t)E * sizeof(__half);
        cudaSetDevice(g1);
        cudaError_t fe = cudaFree(d_lm_head);
        if (fe != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(g0);
            cudaEventDestroy(ev_lm_hi_done);
            ev_lm_hi_done = nullptr;
            cleanup_all();
            return true;
        }
        auto& a1 = stages[1].gpu_allocs;
        auto it = std::find(a1.begin(), a1.end(), static_cast<void*>(d_lm_head));
        if (it != a1.end()) a1.erase(it);
        if (stage_mem[1].total >= old_full_bytes) stage_mem[1].total -= old_full_bytes;
        if (stage_mem[1].dense >= w_hi_bytes) stage_mem[1].dense -= w_hi_bytes;
        if (stats.vram_dense_bytes >= w_hi_bytes) stats.vram_dense_bytes -= w_hi_bytes;
        d_lm_head = lo_buf;
        d_lm_head_hi = w_hi;
        lm_split_V = v_split;
        stage_mem[0].lm_split += w_hi_bytes + hi_x_bytes + hi_logits_bytes + hi_part_bytes;
        stage_mem[1].lm_split += lo_logits_bytes + lo_part_bytes + mirror_part_bytes;
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] LM head split across GPUs: %d rows Stage1 + %d rows Stage0 (%.1f%% offloaded, deduplicated %.1f MiB)\n",
                         v_split, hi_rows, 100.0 * (double)hi_rows / (double)V,
                         (double)w_hi_bytes / (1024.0 * 1024.0));
        }
        return true;
    }

    // Compute full [T, V] logits into d_logits on Stage 1 from the two split LM-head halves.
    // Each half uses the same per-row GEMV kernel as the full FP16 head, so logits are bit-identical.
    bool run_split_lm_full_logits(const float* d_in_x, int T, std::string& err) {
        const int E = cfg.dim, V = cfg.vocab_size;
        const int v_lo = lm_split_V, v_hi = V - v_lo;
        const int maxT = std::max(1, mtp_max_verify);
        if (T <= 0 || T > maxT || T > 4) {
            err = "split LM head T out of supported range";
            return false;
        }
        const int g0 = stages[0].gpu_id, g1 = stages[n_stages - 1].gpu_id;
        cudaStream_t s0 = stages[0].stream;
        cudaStream_t s1 = stages[n_stages - 1].stream;
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // d_in_x ready
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_lm_hi_x, g0, d_in_x, g1,
                                          (size_t)T * (size_t)E * sizeof(float), s0));
        M5_CUDA_CHECK(cudaStreamSynchronize(s0)); // x copy visible before Stage 0 GEMV
        launch_lm_half_gemv(s0, d_lm_head_hi, d_lm_hi_x, d_lm_logits_hi, T, v_hi);
        M5_CUDA_CHECK(cudaEventRecord(ev_lm_hi_done, s0));
        M5_CUDA_CHECK(cudaSetDevice(g1));
        launch_lm_half_gemv(s1, d_lm_head, d_in_x, d_lm_logits_lo, T, v_lo);
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaEventSynchronize(ev_lm_hi_done));
        M5_CUDA_CHECK(cudaSetDevice(g1));
        for (int t = 0; t < T; ++t) {
            M5_CUDA_CHECK(cudaMemcpyAsync(d_logits + (size_t)t * (size_t)V,
                                          d_lm_logits_lo + (size_t)t * (size_t)v_lo,
                                          (size_t)v_lo * sizeof(float),
                                          cudaMemcpyDeviceToDevice, s1));
        }
        for (int t = 0; t < T; ++t) {
            M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_logits + (size_t)t * (size_t)V + (size_t)v_lo,
                                              g1,
                                              d_lm_logits_hi + (size_t)t * (size_t)v_hi,
                                              g0,
                                              (size_t)v_hi * sizeof(float), s1));
        }
        return true;
    }

    void launch_lm_half_gemv(cudaStream_t st, const __half* W, const float* x, float* out, int T, int vpart) {
        const int E = cfg.dim;
        const bool use_1r = (gemv_1r_mode == 1) || (gemv_1r_mode >= 2 && vpart <= 1024);
        if (T == 1) {
            if (use_1r) {
                dim3 grid((uint32_t)((vpart + 3) / 4), 1u);
                kernels::fp16_gemv_batch_1r_kernel<1><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
            } else {
                const uint32_t grid = (uint32_t)((vpart + 7) / 8);
                kernels::fp16_gemv_kernel<<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
            }
        } else if (T >= 2 && T <= 4) {
            const uint32_t grid = use_1r ? (uint32_t)((vpart + 3) / 4) : (uint32_t)((vpart + 7) / 8);
            if (use_1r) {
                if (T == 2) {
                    kernels::fp16_gemv_batch_1r_kernel<2><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
                } else if (T == 3) {
                    kernels::fp16_gemv_batch_1r_kernel<3><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
                } else {
                    kernels::fp16_gemv_batch_1r_kernel<4><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
                }
            } else if (T == 2) {
                kernels::fp16_gemv_batch_kernel<2><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
            } else if (T == 3) {
                kernels::fp16_gemv_batch_kernel<3><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
            } else {
                kernels::fp16_gemv_batch_kernel<4><<<grid, 128, 0, st>>>(out, W, x, (uint32_t)vpart, (uint32_t)E);
            }
        }
    }

    // Verify greedy split LM head (T=2..4). d_x was produced on Stage 1 stream; host-sync that
    // stream, launch both half GEMVs concurrently on their own streams, host-sync the Stage 0
    // half (overlapped with Stage 1 half), then copy the tiny partial-max structs via P2P and merge.
    bool run_split_lm_greedy_verify(int T, std::string& err) {
        const int E = cfg.dim, V = cfg.vocab_size;
        const int v_lo = lm_split_V, v_hi = V - v_lo;
        const int g0 = stages[0].gpu_id, g1 = stages[n_stages - 1].gpu_id;
        cudaStream_t s0 = stages[0].stream;
        cudaStream_t s1 = stages[n_stages - 1].stream;
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // d_x complete
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_lm_hi_x, g0, d_x, g1, (size_t)T * (size_t)E * sizeof(float), s0));
        M5_CUDA_CHECK(cudaStreamSynchronize(s0)); // x copy visible before Stage 0 GEMV
        launch_lm_half_gemv(s0, d_lm_head_hi, d_lm_hi_x, d_lm_logits_hi, T, v_hi);
        kernels::lm_head_partial_max_kernel<<<T, 1024, 0, s0>>>(d_lm_part_hi, d_lm_logits_hi, (uint32_t)v_hi, (uint32_t)T);
        M5_CUDA_CHECK(cudaEventRecord(ev_lm_hi_done, s0));
        M5_CUDA_CHECK(cudaSetDevice(g1));
        launch_lm_half_gemv(s1, d_lm_head, d_x, d_lm_logits_lo, T, v_lo);
        kernels::lm_head_partial_max_kernel<<<T, 1024, 0, s1>>>(d_lm_part_lo, d_lm_logits_lo, (uint32_t)v_lo, (uint32_t)T);
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaEventSynchronize(ev_lm_hi_done)); // Stage 0 half done (overlaps Stage 1 half)
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_lm_part_hi_mirror, g1, d_lm_part_hi, g0,
                                          (size_t)T * sizeof(kernels::LmHeadPartial), s1));
        M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // lo GEMV + partial copy complete before merge
        kernels::lm_head_merge_argmax_kernel<<<1, 32, 0, s1>>>(d_argmax, d_lm_part_lo, d_lm_part_hi_mirror, (uint32_t)T, (uint32_t)v_lo);
        if (opts.enable_gpu_verify && d_verify_state != nullptr) {
            kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, s1>>>(d_verify_state, d_x, (uint32_t)(T * E), nullptr, 0u, nullptr, 0u);
        }
        kernels::mtp_verify_greedy_gpu_kernel<<<1u, 256u, 0, s1>>>(
            d_mtp_verify_res, d_mtp_h, d_verify_draft_toks, d_argmax,
            (opts.enable_gpu_verify ? d_verify_state : nullptr), (uint32_t)(T - 1), (uint32_t)E);
        M5_CUDA_CHECK(cudaMemcpyAsync(h_mtp_verify_res_pin, d_mtp_verify_res, sizeof(kernels::MtpVerifyResult),
                                      cudaMemcpyDeviceToHost, s1));
        return true;
    }

    // MTP greedy draft split LM head (T=1): d_x already ready on Stage 1 stream.
    // Default: writes the low-vocab half straight into d_logits and P2P-copies the high-vocab half
    // logits into d_logits[v_lo..V) so argmax_conf_f32_kernel sees bit-identical full logits
    // (identical greedy draft token AND identical confidence probability).
    // Issue #140 opt-in (--split-lm-draft-partial / STRATA_SPLIT_LM_DRAFT_PARTIAL=1): exchanges only
    // 16-byte LmHeadPartial structs and merges the two halves on Stage 1. The argmax token is exact
    // (same tie-breaking), but the confidence sum-exp grouping differs from the full-vocab kernel, so
    // the default stays on the logits-copy path until early-exit/output equivalence is measured.
    bool run_split_lm_greedy_draft(std::string& err) {
        const int E = cfg.dim, V = cfg.vocab_size;
        const int v_lo = lm_split_V, v_hi = V - v_lo;
        const int g0 = stages[0].gpu_id, g1 = stages[n_stages - 1].gpu_id;
        cudaStream_t s0 = stages[0].stream;
        cudaStream_t s1 = stages[n_stages - 1].stream;
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // MTP layer graph produced d_x
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_lm_hi_x, g0, d_x, g1, (size_t)E * sizeof(float), s0));
        M5_CUDA_CHECK(cudaStreamSynchronize(s0)); // x copy visible before Stage 0 GEMV
        launch_lm_half_gemv(s0, d_lm_head_hi, d_lm_hi_x, d_lm_logits_hi, 1, v_hi);
        if (opts.split_lm_draft_partial) {
            kernels::lm_head_partial_conf_kernel<<<1u, 1024u, 0, s0>>>(
                d_lm_part_hi, d_lm_logits_hi, (uint32_t)v_hi, 1u);
            M5_CUDA_CHECK(cudaEventRecord(ev_lm_hi_done, s0));
            M5_CUDA_CHECK(cudaSetDevice(g1));
            launch_lm_half_gemv(s1, d_lm_head, d_x, d_logits, 1, v_lo);
            kernels::lm_head_partial_conf_kernel<<<1u, 1024u, 0, s1>>>(
                d_lm_part_lo, d_logits, (uint32_t)v_lo, 1u);
            M5_CUDA_CHECK(cudaSetDevice(g0));
            M5_CUDA_CHECK(cudaEventSynchronize(ev_lm_hi_done));
            M5_CUDA_CHECK(cudaSetDevice(g1));
            M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_lm_part_hi_mirror, g1, d_lm_part_hi, g0,
                                              sizeof(kernels::LmHeadPartial), s1));
            M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // lo partial + hi partial copy complete
            kernels::lm_head_merge_conf_kernel<<<1u, 32u, 0, s1>>>(
                d_draft_sample, d_lm_part_lo, d_lm_part_hi_mirror, (uint32_t)v_lo);
            M5_CUDA_CHECK(cudaMemcpyAsync(h_draft_sample_pin, d_draft_sample, sizeof(kernels::MtpDraftSample),
                                          cudaMemcpyDeviceToHost, s1));
            return true;
        }
        M5_CUDA_CHECK(cudaEventRecord(ev_lm_hi_done, s0));
        M5_CUDA_CHECK(cudaSetDevice(g1));
        launch_lm_half_gemv(s1, d_lm_head, d_x, d_logits, 1, v_lo);
        M5_CUDA_CHECK(cudaSetDevice(g0));
        M5_CUDA_CHECK(cudaEventSynchronize(ev_lm_hi_done));
        M5_CUDA_CHECK(cudaSetDevice(g1));
        M5_CUDA_CHECK(cudaMemcpyPeerAsync(d_logits + (size_t)v_lo, g1, d_lm_logits_hi, g0,
                                          (size_t)v_hi * sizeof(float), s1));
        M5_CUDA_CHECK(cudaStreamSynchronize(s1)); // lo GEMV + hi logits copy complete before argmax
        kernels::argmax_conf_f32_kernel<<<1u, 1024u, 0, s1>>>(d_draft_sample, d_logits, (uint32_t)V);
        M5_CUDA_CHECK(cudaMemcpyAsync(h_draft_sample_pin, d_draft_sample, sizeof(kernels::MtpDraftSample),
                                      cudaMemcpyDeviceToHost, s1));
        return true;
    }

    template <int NM>
    void linear_fp16_fused(const kernels::FusedGemvSpec<NM>& spec, const float* d_in, int T, int in_dim) {
        const uint32_t total_blks = spec.blk_end[NM - 1];
        if ((gemv_1r_mode == 1) || (gemv_1r_mode >= 2 && NM <= 2 && T == 1)) {
            uint32_t total4 = 0u;
            #pragma unroll
            for (int m = 0; m < NM; ++m) total4 += (spec.out_dim[m] + 3u) / 4u;
            if (T == 1) {
                kernels::fp16_gemv_batch_fused_1r_kernel<1, NM><<<total4, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
            } else if (T == 2) {
                kernels::fp16_gemv_batch_fused_1r_kernel<2, NM><<<total4, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
            } else if (T == 3) {
                kernels::fp16_gemv_batch_fused_1r_kernel<3, NM><<<total4, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
            } else {
                kernels::fp16_gemv_batch_fused_1r_kernel<4, NM><<<total4, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
            }
            return;
        }
        if (T == 1) {
            kernels::fp16_gemv_batch_fused_kernel<1, NM><<<total_blks, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
        } else if (T == 2) {
            kernels::fp16_gemv_batch_fused_kernel<2, NM><<<total_blks, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
        } else if (T == 3) {
            kernels::fp16_gemv_batch_fused_kernel<3, NM><<<total_blks, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
        } else {
            kernels::fp16_gemv_batch_fused_kernel<4, NM><<<total_blks, 128, 0, stream>>>(spec, d_in, (uint32_t)in_dim);
        }
    }

    void launch_moe_down(float* out, const __half* h_in, const int32_t* top_slot, const float* top_w,
                         int T, int K, int FE, int LD) {
        if (mxfp4_soa_enabled && moe_down_variant > 0) {
            if (moe_down_variant == 1) {
                dim3 dg((uint32_t)((LD + 1) / 2), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<2, 5><<<dg, 160, 0, stream>>>(
                    out, h_in, top_slot, top_w, d_expert_cache, (uint32_t)T, (uint32_t)K,
                    (uint32_t)FE, (uint32_t)LD, w1_bytes, expert_bytes);
            } else if (moe_down_variant == 2) {
                dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<4, 5><<<dg, 160, 0, stream>>>(
                    out, h_in, top_slot, top_w, d_expert_cache, (uint32_t)T, (uint32_t)K,
                    (uint32_t)FE, (uint32_t)LD, w1_bytes, expert_bytes);
            } else if (moe_down_variant == 3) {
                dim3 dg((uint32_t)LD, (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<1, 5><<<dg, 160, 0, stream>>>(
                    out, h_in, top_slot, top_w, d_expert_cache, (uint32_t)T, (uint32_t)K,
                    (uint32_t)FE, (uint32_t)LD, w1_bytes, expert_bytes);
            } else if (moe_down_variant == 4) {
                dim3 dg((uint32_t)((LD + 1) / 2), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<2, 10><<<dg, 320, 0, stream>>>(
                    out, h_in, top_slot, top_w, d_expert_cache, (uint32_t)T, (uint32_t)K,
                    (uint32_t)FE, (uint32_t)LD, w1_bytes, expert_bytes);
            } else {
                dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<4, 10><<<dg, 320, 0, stream>>>(
                    out, h_in, top_slot, top_w, d_expert_cache, (uint32_t)T, (uint32_t)K,
                    (uint32_t)FE, (uint32_t)LD, w1_bytes, expert_bytes);
            }
            return;
        }
        dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
        kernels::mxfp4_moe_down_accum_kernel<<<dg, 320, 0, stream>>>(
            out, h_in, top_slot, top_w, d_expert_cache,
            (uint32_t)T, (uint32_t)K, (uint32_t)FE, (uint32_t)LD,
            w1_bytes, w2_row_bytes, expert_bytes, opts.mxfp4_split_half, mxfp4_soa_enabled);
    }

    void launch_moe_up(__half* h_out, const float* latent, const int32_t* top_slot,
                       int T, int K, int FE, int LD) {
        dim3 ug((uint32_t)((FE + 15) / 16), (uint32_t)(T * K));
        if (mxfp4_soa_enabled && LD == 768) {
            // Keep PRMT decoding here: the shared-LUT dot is faster in the down kernel, but in
            // this 4-row/warp up kernel LUT shared-memory bank conflicts measured 112 ms vs
            // 73 ms for PRMT in the decode profile (the specialized PRMT kernel also beats the
            // generic 78 ms baseline by ~5 ms with lower register pressure).
            kernels::mxfp4_moe_up_sqrelu_soa768_kernel<<<ug, 128, 0, stream>>>(
                h_out, latent, top_slot, d_expert_cache, (uint32_t)T, (uint32_t)K,
                (uint32_t)FE, expert_bytes, cfg.sqrelu_clamp_scale);
            return;
        }
        kernels::mxfp4_moe_up_sqrelu_kernel<<<ug, 128, 0, stream>>>(
            h_out, latent, top_slot, d_expert_cache,
            (uint32_t)T, (uint32_t)K, (uint32_t)LD, (uint32_t)FE,
            w1_row_bytes, expert_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, mxfp4_soa_enabled);
    }

    bool load(const std::string& model_dir, const Mistral5Options& opt, std::string& err) {
        opts = opt;
        {
            const char* ov = std::getenv("STRATA_MOE_MIXER_OVERLAP");
            moe_overlap_enabled = !(ov != nullptr && ov[0] == '0');
        }
        {
            const char* ev = std::getenv("STRATA_SLAB_RESTORE_EAGER");
            slab_eager_restore = (ev != nullptr && ev[0] == '1');
            const char* sv = std::getenv("STRATA_SLAB_STATS");
            slab_stats = (sv != nullptr && sv[0] == '1');
        }
        const bool request_alias_1gpu = []() {
            const char* v = std::getenv("STRATA_1GPU_ALIAS");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (const char* e = std::getenv("STRATA_MOE_DOWN_VARIANT")) moe_down_variant = std::atoi(e);
        if (const char* e = std::getenv("STRATA_SPLIT_LM_DRAFT_PARTIAL")) {
            if (e[0] == '1') opts.split_lm_draft_partial = true;
        }
        if (const char* e = std::getenv("STRATA_NO_MOE_M64")) {
            if (e[0] == '1') opts.moe_m64 = false;
        }
        if (const char* e = std::getenv("STRATA_MOE_M64")) {
            if (e[0] == '0' && e[1] == '\0') opts.moe_m64 = false;
        }
        if (const char* e = std::getenv("STRATA_MOE_NTILE256")) {
            moe_ntile256 = !(e[0] == '0' && e[1] == '\0');
        }
        if (const char* e = std::getenv("STRATA_MQA_REGO")) {
            mqa_rego = (e[0] == '1');
        }
        if (opts.verbose && !opts.moe_m64) {
            std::fprintf(stderr, "[mistral5] MoE M64 (MG=8) tier disabled by opt-in (#166); M16/M32 only.\n");
        }
        moe_w2_fused = true;
        if (const char* e = std::getenv("STRATA_MOE_FUSED_W2")) {
            if (e[0] == '0' && e[1] == '\0') moe_w2_fused = false;
            else if (e[0] == '1' && e[1] == '\0') moe_w2_fused = true;
        }
        if (opts.verbose && !moe_w2_fused) {
            std::fprintf(stderr, "[mistral5] MoE W2 fused epilogue disabled (STRATA_MOE_FUSED_W2=0); legacy d_moe_y_f32 + scatter.\n");
        }
        // Issue #189: opt-in decode Q8 MQA mh_splitkv S override (default stays 32 at T=1, 16 otherwise;
        // partial-sum merge order changes FP32 rounding, so default is unchanged).
        if (opts.decode_mqa_splitkv_s == 0) {
            int ev = 0;
            if (!read_env_int_strict("STRATA_MQA_SPLITKV_S", 0, 512, ev, err)) return false;
            if (ev != 0) opts.decode_mqa_splitkv_s = ev;
        }
        if (opts.decode_mqa_splitkv_s < 0 || opts.decode_mqa_splitkv_s > 512) {
            err = "invalid decode MQA mh_splitkv S " + std::to_string(opts.decode_mqa_splitkv_s) +
                  " (expected 0 for default or 1..512)";
            return false;
        }
        // Issue #141: resolve d_R double-buffer mode (CLI > STRATA_DR_DOUBLE > legacy STRATA_NO_DR_DOUBLE > default).
        {
            int m = opts.dr_double_mode;
            if (m < 0 || m > 3) {
                err = "invalid dR double-buffer mode " + std::to_string(m) + " (expected 0..3)";
                return false;
            }
            if (m == 0) {
                if (const char* dv = std::getenv("STRATA_DR_DOUBLE")) {
                    if (*dv) {
                        const std::string s(dv);
                        if (s == "on" || s == "1") m = 1;
                        else if (s == "off" || s == "0") m = 2;
                        else if (s == "auto") m = 3;
                        else {
                            err = std::string("invalid STRATA_DR_DOUBLE='") + dv +
                                  "' (expected on|off|auto|1|0)";
                            return false;
                        }
                    }
                }
            }
            opts.dr_double_mode = m;
        }
        // Issue #111: opt-in 2-GPU P2P GPipe prefill chunk (default 2048 unchanged; CLI wins over env).
        {
            int chunk = opts.gpipe_chunk;
            if (chunk == 0) {
                int ev = 0;
                if (!read_env_int_strict("STRATA_GPIPE_CHUNK", 0, 2048, ev, err)) return false;
                chunk = (ev != 0) ? ev : 2048;
            }
            if (chunk < 64 || chunk > 2048 || (chunk % 64) != 0) {
                err = "invalid 2-GPU GPipe prefill chunk " + std::to_string(chunk) +
                      " (expected 64..2048 in multiples of 64, e.g. 512/1024/1536/2048)";
                return false;
            }
            prefill_gpipe_chunk = chunk;
        }
        // Issue #131: opt-in smaller base activation workspace for 2-GPU layer-split. Tying the
        // workspace/prefill chunk T to the actual configured chunk shrinks the T*T-sized activation
        // buffers (default 2048 unchanged).
        int workspace_tokens_opt = 0;
        if (!read_env_int_strict("STRATA_WORKSPACE_TOKENS", 0, 2048, workspace_tokens_opt, err)) return false;
        if (workspace_tokens_opt != 0 &&
            (workspace_tokens_opt < 64 || (workspace_tokens_opt % 64) != 0)) {
            err = "invalid STRATA_WORKSPACE_TOKENS=" + std::to_string(workspace_tokens_opt) +
                  " (expected 0 or 64..2048 in multiples of 64)";
            return false;
        }
        if (const char* e = std::getenv("STRATA_GEMV_1R")) gemv_1r_mode = std::atoi(e);
        if (const char* e = std::getenv("STRATA_INT8_VERIFY")) verify_int8_lm = (std::atoi(e) != 0);
        auto t0 = std::chrono::steady_clock::now();

        const bool allow_any_gpu = (std::getenv("STRATA_ALLOW_ANY_GPU") != nullptr &&
                                    std::getenv("STRATA_ALLOW_ANY_GPU")[0] == '1');
        n_stages = (opts.gpu2_id >= 0 && opts.gpu2_id != opts.gpu_id) ? 2 : 1;
        if (workspace_tokens_opt > 0) {
            if (n_stages != 2 || opts.tp_size == 2) {
                err = "STRATA_WORKSPACE_TOKENS is an opt-in 2-GPU layer-split workspace cap (not TP=2 / 1-GPU)";
                return false;
            }
            max_batch_T = std::min(kBaseBatchT, workspace_tokens_opt);
            if (opts.verbose) {
                std::fprintf(stderr,
                    "[mistral5] Workspace cap active: max_batch_T=%d (STRATA_WORKSPACE_TOKENS, Issue #131 opt-in)\n",
                    max_batch_T);
            }
        }
        stages[0].gpu_id = opts.gpu_id;
        stages[1].gpu_id = (n_stages == 2) ? opts.gpu2_id : opts.gpu_id;
        active_stage = 0;

        for (int s = 0; s < n_stages; ++s) {
            M5_CUDA_CHECK(cudaSetDevice(stages[s].gpu_id));
            cudaDeviceProp prop{};
            M5_CUDA_CHECK(cudaGetDeviceProperties(&prop, stages[s].gpu_id));
            stages[s].sm_count = prop.multiProcessorCount;
            if (!allow_any_gpu && (prop.major != 7 || prop.minor != 0)) {
                err = std::string("Refusing non-V100 GPU ") + std::to_string(stages[s].gpu_id) + ": " +
                      prop.name + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                      "). Set CUDA_DEVICE_ORDER=PCI_BUS_ID for Tesla V100 (or STRATA_ALLOW_ANY_GPU=1).";
                return false;
            }
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] Stage %d -> GPU %d: %s (sm_%d%d, %.2f GiB VRAM)\n",
                             s, stages[s].gpu_id, prop.name, prop.major, prop.minor,
                             (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
            }
        }
        p2p_ok = false;
        p2p_rev_ok = false;
        if (n_stages == 2) {
            int can01 = 0;
            cudaDeviceCanAccessPeer(&can01, stages[0].gpu_id, stages[1].gpu_id);
            if (can01) {
                M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
                cudaError_t pe = cudaDeviceEnablePeerAccess(stages[1].gpu_id, 0);
                if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                    p2p_ok = true;
                    cudaGetLastError();
                } else {
                    cudaGetLastError();
                }
            }
            int can10 = 0;
            cudaDeviceCanAccessPeer(&can10, stages[1].gpu_id, stages[0].gpu_id);
            if (can10) {
                M5_CUDA_CHECK(cudaSetDevice(stages[1].gpu_id));
                cudaError_t pe = cudaDeviceEnablePeerAccess(stages[0].gpu_id, 0);
                if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                    p2p_rev_ok = true;
                    cudaGetLastError();
                } else {
                    cudaGetLastError();
                }
                M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
            }
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] 2-GPU Layer-Split: GPU %d -> GPU %d (P2P=%s)\n",
                             stages[0].gpu_id, stages[1].gpu_id, p2p_ok ? "ON (cudaMemcpyPeerAsync)" : "OFF (pinned-host bounce)");
            }
        }
        M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));

        use_gguf = (model_dir.size() >= 5 && model_dir.compare(model_dir.size() - 5, 5, ".gguf") == 0);
        h_tok_embd = nullptr;
        tok_embd_is_f16 = false;
        SafetensorsStore& st = safetensors_store;
        if (use_gguf) {
            safetensors_store.close();
            if (!gguf_reader.open(model_dir, err)) return false;
            const std::string* arch = gguf_reader.kv_str("general.architecture");
            if (!arch) {
                err = "GGUF missing general.architecture (expected 'mistral5')";
                return false;
            }
            if (*arch != "mistral5") {
                err = "GGUF general.architecture mismatch: expected 'mistral5', got '" + *arch + "'";
                return false;
            }
            const std::string* pj = gguf_reader.kv_str("mistral5.params_json");
            const std::string* tj = gguf_reader.kv_str("mistral5.tekken_json");
            if (!pj || !tj) { err = "GGUF missing mistral5.params_json or mistral5.tekken_json"; return false; }
            if (!parse_mistral5_config_str(*pj, cfg, err)) return false;
            if (!tokenizer.load_from_string(*tj, err)) return false;
            if (opts.verbose) std::fprintf(stderr, "[mistral5] Loading native GGUF v3 (FP16 dense + pre-packed MXFP4): %s\n", model_dir.c_str());
        } else {
            gguf_reader.close();
            if (!parse_mistral5_config(model_dir, cfg, err)) return false;
            if (!tokenizer.load(model_dir + "/tekken.json", err)) return false;
            if (!st.open_dir(model_dir, err)) return false;
        }
        if (!validate_config(err)) return false;
        moe_h_batch_tokens = 0;
        moe_h_cap_rows = kMaxHBatchRows;
        if (n_stages == 1 && opts.tp_size != 2) {
            if (const char* e = std::getenv("STRATA_MOE_H_BATCH_TOKENS")) {
                const int req = std::atoi(e);
                if (req > 0) {
                    const int Kk = std::max(1, cfg.top_k);
                    const int max_tokens = std::max(16, kMaxHBatchRows / Kk);
                    const int tokens = std::min(std::max(req, 16), max_tokens);
                    moe_h_batch_tokens = tokens;
                    moe_h_cap_rows = tokens * Kk;
                }
            }
        }
        if (opts.split_block >= 0) {
            const int n_blocks = (int)cfg.blocks.size();
            if (opts.split_block < 1 || opts.split_block >= n_blocks) {
                err = "invalid split_block " + std::to_string(opts.split_block) +
                      " (expected -1 for auto or 1.." + std::to_string(n_blocks - 1) + ")";
                return false;
            }
        }

        // Create streams & cuBLAS handle on each stage (TP=2 uses Tp2Runner's own per-rank resources)
        const int n_init_stages = (opts.tp_size == 2) ? 1 : n_stages;
        for (int s = 0; s < n_init_stages; ++s) {
            M5_CUDA_CHECK(cudaSetDevice(stages[s].gpu_id));
            M5_CUDA_CHECK(cudaStreamCreate(&stages[s].stream));
            M5_CUDA_CHECK(cudaStreamCreate(&stages[s].copy_stream));
            M5_CUDA_CHECK(cudaStreamCreateWithFlags(&stages[s].aux_stream, cudaStreamNonBlocking));
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&stages[s].ev_aux_dep, cudaEventDisableTiming));
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&stages[s].ev_aux_done, cudaEventDisableTiming));
            M5_CUBLAS_CHECK(cublasCreate(&stages[s].cublas));
            M5_CUBLAS_CHECK(cublasSetStream(stages[s].cublas, stages[s].stream));
            M5_CUBLAS_CHECK(cublasSetMathMode(stages[s].cublas, CUBLAS_TENSOR_OP_MATH));
        }
        M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
        stream = stages[0].stream;
        copy_stream = stages[0].copy_stream;
        aux_stream = stages[0].aux_stream;
        ev_aux_dep = stages[0].ev_aux_dep;
        ev_aux_done = stages[0].ev_aux_done;
        cublas = stages[0].cublas;
        {
            const bool dr_base_ok = (n_stages == 2 && p2p_ok && opts.tp_size != 2);
            dR_double = false;
            dR_auto_pending = false;
            if (opts.dr_double_mode == 0) {
                const char* no_dr = std::getenv("STRATA_NO_DR_DOUBLE");
                dR_double = dr_base_ok && !(no_dr != nullptr && no_dr[0] == '1');
            } else if (opts.dr_double_mode == 1) {
                dR_double = dr_base_ok;
            } else if (opts.dr_double_mode == 2) {
                dR_double = false;
            } else {
                // Issue #141 opt-in auto: keep double buffering only if both stages can hold all
                // their experts plus a 512 MiB margin after every other allocation (decided below).
                dR_double = dr_base_ok;
                dR_auto_pending = dr_base_ok;
            }
        }
        if (dR_double) {
            M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
            M5_CUDA_CHECK(cudaStreamCreate(&handoff_stream));
            for (int p = 0; p < 2; ++p) {
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_hbuf_ready[p], cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_hbuf_done[p], cudaEventDisableTiming));
            }
            M5_CUDA_CHECK(cudaSetDevice(stages[1].gpu_id));
            ev_s1buf_done_gpu = stages[1].gpu_id;
            for (int p = 0; p < 2; ++p) {
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_s1buf_done[p], cudaEventDisableTiming));
            }
            M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
        }

        // Compute VRAM-balanced split_block for 2-GPU Layer-Split
        if (n_stages == 1) {
            split_block = (int)cfg.blocks.size();
        } else if (opts.split_block > 0) {
            split_block = opts.split_block;
        } else {
            // Balance total VRAM (dense + KV + Vision + LMHead + MTP + all experts) across GPU 0 and GPU 1
            double best_diff = 1e30;
            int best_sb = (int)cfg.blocks.size() / 2;
            const double vis_gb = (opts.enable_vision && !opts.vision_ondemand && cfg.has_vision) ? 3.11 : 0.0;
            const double kv_per_attn_gb = (double)opts.max_ctx * (opts.kv_q8 ? 680.0 : 1280.0) / (1024.0 * 1024.0 * 1024.0);
            const double lm_mtp_gb = 1.50 + ((opts.enable_mtp && cfg.has_mtp) ? (1.82 + kv_per_attn_gb) : 0.0);
            for (int sb = 1; sb < (int)cfg.blocks.size(); ++sb) {
                double g0 = vis_gb, g1 = lm_mtp_gb;
                for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
                    const auto& sp = cfg.blocks[(size_t)bi];
                    double b_gb = 0.0;
                    if (sp.mixer == 'M') b_gb += 0.116;
                    else if (sp.mixer == '*') b_gb += 0.132 + kv_per_attn_gb;
                    if (sp.ffn == 'E') b_gb += 1.653; // 0.059 dense + 1.594 experts
                    else if (sp.ffn == '-') b_gb += 0.144;
                    if (bi < sb) g0 += b_gb; else g1 += b_gb;
                }
                double diff = std::fabs(g0 - g1);
                if (diff < best_diff) { best_diff = diff; best_sb = sb; }
            }
            split_block = best_sb;
        }
        gdp_stage.assign((size_t)cfg.n_gdp_layers, 0);
        attn_stage.assign((size_t)cfg.n_attn_layers, 0);
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            int stg = (n_stages == 2 && (int)bi >= split_block) ? 1 : 0;
            if (cfg.blocks[bi].gdp_idx >= 0) gdp_stage[(size_t)cfg.blocks[bi].gdp_idx] = stg;
            if (cfg.blocks[bi].attn_idx >= 0) attn_stage[(size_t)cfg.blocks[bi].attn_idx] = stg;
        }
        if (n_stages == 2 && opts.verbose) {
            int m0 = 0, m1 = 0;
            for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
                if (cfg.blocks[bi].ffn == 'E') { if ((int)bi < split_block) ++m0; else ++m1; }
            }
            std::fprintf(stderr, "[mistral5] Layer-Split boundary: block %d / %zu (Stage 0: blocks 0..%d [%d MoE + Vision], Stage 1: blocks %d..%zu [%d MoE + MTP + LMHead])\n",
                         split_block, cfg.blocks.size(), split_block - 1, m0, split_block, cfg.blocks.size() - 1, m1);
        }

        cpu_pool = std::make_unique<Mxfp4CpuPool>(opts.cpu_threads);
        wave_copy_pool = std::make_unique<WaveCopyPool>(cpu_pool->num_threads());
        h_moe_counts.resize((size_t)cfg.n_experts);
        h_moe_write_pos.resize((size_t)cfg.n_experts);
        h_vram_grps.reserve((size_t)cfg.n_experts);
        h_ram_grps.reserve((size_t)cfg.n_experts);
        h_wave_slots.resize((size_t)kPpStageSlots);
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] Config: dim=%d blocks=%zu (GDP=%d MQA=%d MoE=%d DenseFFN=%d) ctx=%d cpu_threads=%d\n",
                         cfg.dim, cfg.blocks.size(), cfg.n_gdp_layers, cfg.n_attn_layers,
                         cfg.n_moe_layers, cfg.n_dense_ffn_layers, opts.max_ctx, cpu_pool->num_threads());
        }

        const int E = cfg.dim;
        const int WR = cfg.wr_count;
        const int NE = cfg.n_experts;
        const int LD = cfg.expert_latent_dim;
        const int FE = cfg.expert_hidden_dim;
        const int FD = cfg.hidden_dim;
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int CK = cfg.gdp_conv_kernel;
        const int Q_DIM = cfg.n_heads * cfg.head_dim;
        const int KV_DIM = cfg.n_kv_heads * cfg.head_dim;
        const int IH = cfg.dsa_n_heads;
        const int ID = cfg.dsa_head_dim;

        // 1. Reference tok_embeddings directly from the read-only model mmap (no 1.5 GiB host
        //    copy) so VRAM stays free for experts and host RAM is not duplicated (Issue #151).
        //    Mapped F16/BF16 bytes are little-endian uint16 rows exactly like the old memcpy.
        bool tok_embd_mapped = false;
        int tok_embd_shard = -1;
        uint64_t tok_embd_file_offset = 0;
        uint64_t tok_embd_nbytes = 0;
        {
            size_t elems = (size_t)cfg.vocab_size * (size_t)E;
            if (use_gguf) {
                const GgufTensorEntry* ge = gguf_reader.find("tok_embeddings.weight");
                if (!ge) { err = "tok_embeddings.weight missing in GGUF"; return false; }
                if ((ge->ggml_type != 1 && ge->ggml_type != 30) || ge->nbytes != elems * 2) {
                    err = "tok_embeddings.weight GGUF type/size mismatch (type=" + std::to_string(ge->ggml_type) +
                          " nbytes=" + std::to_string(ge->nbytes) + " expected=" + std::to_string(elems * 2) + ")";
                    return false;
                }
                tok_embd_is_f16 = (ge->ggml_type == 1);
                const uint8_t* mapped = nullptr;
                std::string map_err;
                if (gguf_reader.mmap_range(ge->file_offset, ge->nbytes, mapped, map_err) && mapped &&
                    (reinterpret_cast<uintptr_t>(mapped) % alignof(uint16_t)) == 0) {
                    h_tok_embd = reinterpret_cast<const uint16_t*>(mapped);
                    tok_embd_mapped = true;
                    tok_embd_file_offset = ge->file_offset;
                    tok_embd_nbytes = ge->nbytes;
                } else {
                    // Unaligned or mmap-unavailable fallback keeps the previous read/copy path.
                    h_tok_embd_copy.ensure(elems);
                    if (!gguf_reader.read_tensor(*ge, h_tok_embd_copy.data())) {
                        err = "failed reading tok_embeddings.weight";
                        return false;
                    }
                    h_tok_embd = h_tok_embd_copy.data();
                }
            } else {
                const TensorEntry* te = st.find("tok_embeddings.weight");
                if (!te || te->dtype != "BF16") { err = "tok_embeddings.weight missing or not BF16"; return false; }
                if (!tensor_shape_elems(*te, elems) || te->nbytes != elems * 2) {
                    err = "tok_embeddings.weight shape/size mismatch";
                    return false;
                }
                const uint8_t* p = st.ptr(*te);
                if (p && (reinterpret_cast<uintptr_t>(p) % alignof(uint16_t)) == 0) {
                    h_tok_embd = reinterpret_cast<const uint16_t*>(p);
                    tok_embd_mapped = true;
                    tok_embd_shard = te->shard_idx;
                    tok_embd_file_offset = te->byte_offset;
                    tok_embd_nbytes = te->nbytes;
                } else {
                    if (!p) { err = "tok_embeddings.weight missing in safetensors"; return false; }
                    h_tok_embd_copy.ensure(elems);
                    std::memcpy(h_tok_embd_copy.data(), p, elems * 2);
                    h_tok_embd = h_tok_embd_copy.data();
                }
                tok_embd_is_f16 = false;
            }
            if (!h_tok_embd) { err = "tok_embeddings.weight unavailable"; return false; }
        }

        // Issue #67-#70: Exact 2-GPU Tensor Parallel (TP=2) + Split-KV fast path
        if (opts.tp_size == 2) {
            if (opts.gpu2_id < 0) { err = "--tp 2 requires --gpus <id0,id1> (or --gpu2)"; return false; }
            if (!use_gguf) { err = "--tp 2 currently requires native GGUF model"; return false; }
            tp2 = std::make_unique<Tp2Runner>();
            if (!tp2->load(gguf_reader, cfg, opts, h_tok_embd, tok_embd_is_f16, err)) {
                tp2.reset();
                return false;
            }
            mtp.loaded = tp2->r[0].mtp.loaded;
            stats.vram_expert_cache_bytes = tp2->mem_expert_bytes_per_gpu;
            stats.vram_kv_state_bytes = tp2->mem_kv_state_bytes_per_gpu;
            stats.vram_dense_bytes = tp2->mem_dense_workspace_bytes_per_gpu;
            stats.vram_expert_slots = tp2->total_experts_loaded;
            stats.total_experts = tp2->total_experts_loaded;
            stats.ram_expert_bytes = 0;
            max_batch_T = 2 * Tp2Runner::kTpBatchT;
            n_stages = 1;
            p2p_ok = true;
            pos = 0;
            mtp_pos = 0;
            return true;
        }

        // 2. Upload top-level + per-block Dense weights to Stage 0 / Stage 1 in FP16/FP32.
        dense_loader = std::make_unique<DenseStageRing>();
        if (!dense_loader->init(cpu_pool->num_threads(), err)) return false;
        UninitHostBuffer<uint16_t> f16_scratch;
        if (!switch_stage(n_stages - 1, err)) return false;
        if (!upload_f32_tensor(st, "wide_residual_readout.read_logit", d_wr_readout, (size_t)WR, err)) return false;
        if (!upload_f32_tensor(st, "norm.weight", d_out_norm, (size_t)E, err)) return false;
        if (!upload_f16_matrix(st, "output.weight", d_lm_head, (size_t)cfg.vocab_size * E, f16_scratch, err)) return false;
        // Note (#55): d_lm_head_i8 (769 MiB) allocation is deferred until after Step 5 d_expert_cache
        // so Stage 1 achieves 100% VRAM expert residency (ram_slots == 0) even at 1M ctx!

        blocks.resize(cfg.blocks.size());
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            if (!switch_stage((n_stages == 2 && (int)bi >= split_block) ? 1 : 0, err)) return false;
            const auto& spec = cfg.blocks[bi];
            auto& bw = blocks[bi];
            std::string lp = "layers." + std::to_string(spec.safetensors_layer);

            if (spec.mixer != 0) {
                if (!upload_f32_tensor(st, lp + ".attention_connection.reader.read_logit", bw.attn_read, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention_norm.weight", bw.attn_norm, (size_t)E, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention_connection.writer.write_logit", bw.attn_write, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention_connection.writer.discount.retention_logit", bw.attn_retain, (size_t)WR, err)) return false;
            }
            if (spec.mixer == 'M') {
                auto& g = bw.gdp;
                const size_t qkvg_rows = (size_t)(NH * QK_DIM) + (size_t)(NH * V_DIM)
                                       + (size_t)QK_DIM + (size_t)V_DIM + (size_t)cfg.gdp_v_heads + (size_t)(NH * cfg.gdp_v_heads);
                if (!gpu_alloc(g.w_qkvg, qkvg_rows * (size_t)E, err)) return false;
                __half* p = g.w_qkvg;
                // Layout: [wk (9216), wv (4608)] (13824 rows = 108 MiB) + [wq (3072), wo_gate (1536), w_decay (24), w_beta (72)] (4704 rows = 36.75 MiB)
                g.wk = p;      p += (size_t)(NH * QK_DIM) * E;
                g.wv = p;      p += (size_t)(NH * V_DIM) * E;
                g.wq = p;      p += (size_t)QK_DIM * E;
                g.wo_gate = p; p += (size_t)V_DIM * E;
                g.w_decay = p; p += (size_t)cfg.gdp_v_heads * E;
                g.w_beta = p;
                if (!upload_f16_matrix(st, lp + ".attention.wq.weight", g.wq, (size_t)QK_DIM * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wk.weight", g.wk, (size_t)(NH * QK_DIM) * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wv.weight", g.wv, (size_t)(NH * V_DIM) * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wo.weight", g.wo, (size_t)E * V_DIM, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wo_gate.weight", g.wo_gate, (size_t)V_DIM * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.w_decay.weight", g.w_decay, (size_t)cfg.gdp_v_heads * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.w_beta.weight", g.w_beta, (size_t)(NH * cfg.gdp_v_heads) * E, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.q_conv1d.weight", g.q_conv, (size_t)QK_DIM * CK, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.k_conv1d.weight", g.k_conv, (size_t)(NH * QK_DIM) * CK, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.v_conv1d.weight", g.v_conv, (size_t)(NH * V_DIM) * CK, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.decay.A_log", g.a_log, (size_t)cfg.gdp_v_heads, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.decay.dt_bias", g.dt_bias, (size_t)cfg.gdp_v_heads, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.o_norm.weight", g.o_norm, (size_t)V_DIM, err)) return false;
            } else if (spec.mixer == '*') {
                auto& a = bw.mqa;
                if (!upload_f16_matrix(st, lp + ".attention.wq.weight", a.wq, (size_t)Q_DIM * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wk.weight", a.wk, (size_t)KV_DIM * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wv.weight", a.wv, (size_t)KV_DIM * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.wo.weight", a.wo, (size_t)E * Q_DIM, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.indexer.q_input_norm.weight", a.idx_q_norm_w, (size_t)E, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.indexer.q_input_norm.bias", a.idx_q_norm_b, (size_t)E, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.indexer.wq_b.weight", a.idx_wq_b, (size_t)(IH * ID) * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.indexer.wk.weight", a.idx_wk, (size_t)ID * E, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.indexer.k_norm.weight", a.idx_k_norm_w, (size_t)ID, err)) return false;
                if (!upload_f32_tensor(st, lp + ".attention.indexer.k_norm.bias", a.idx_k_norm_b, (size_t)ID, err)) return false;
                if (!upload_f16_matrix(st, lp + ".attention.indexer.weights_proj.weight", a.idx_weights, (size_t)IH * E, f16_scratch, err)) return false;
            }

            if (spec.ffn == 'E') {
                auto& m = bw.moe;
                if (!upload_f32_tensor(st, lp + ".shortcut_moe_reader.read_logit", m.sc_read, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".shortcut_moe_pre_norm.weight", m.sc_norm, (size_t)E, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.reader.read_logit", m.ffn_read, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_norm.weight", m.ffn_norm, (size_t)E, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.writer.write_logit", m.ffn_write, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.writer.discount.retention_logit", m.ffn_retain, (size_t)WR, err)) return false;
                if (!upload_f16_matrix(st, lp + ".gate.weight", m.gate, (size_t)NE * E, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, lp + ".router_biases", m.router_bias, (size_t)NE, err)) return false;
                if (!upload_f16_matrix(st, lp + ".routed_expert_down_proj.weight", m.down_proj, (size_t)LD * E, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, lp + ".routed_expert_norm.weight", m.up_norm, (size_t)LD, err)) return false;
                if (!upload_f16_matrix(st, lp + ".routed_expert_up_proj.weight", m.up_proj, (size_t)E * LD, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".shared_experts.w1.weight", m.sh_w1, (size_t)FE * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".shared_experts.w2.weight", m.sh_w2, (size_t)E * FE, f16_scratch, err)) return false;
            } else if (spec.ffn == '-') {
                auto& f = bw.dense_ffn;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.reader.read_logit", f.ffn_read, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_norm.weight", f.ffn_norm, (size_t)E, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.writer.write_logit", f.ffn_write, (size_t)WR, err)) return false;
                if (!upload_f32_tensor(st, lp + ".ffn_connection.writer.discount.retention_logit", f.ffn_retain, (size_t)WR, err)) return false;
                if (!upload_f16_matrix(st, lp + ".ffn.ffn.w1.weight", f.w1, (size_t)FD * E, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, lp + ".ffn.ffn.w2.weight", f.w2, (size_t)E * FD, f16_scratch, err)) return false;
            }
        }

        // 2b. Load MTP dense weights (FP16) on Stage (n_stages - 1) if enabled
        auto has_tensor = [&](const std::string& k) -> bool {
            return use_gguf ? (gguf_reader.find(k) != nullptr) : (st.find(k) != nullptr);
        };
        if (opts.enable_mtp && cfg.has_mtp && has_tensor("mtp_linear.weight")) {
            if (!switch_stage(n_stages - 1, err)) return false;
            mtp.loaded = true;
            mtp.moe_idx = cfg.n_moe_layers;
            mtp_max_verify = 1 + std::max(1, cfg.mtp_depth);
            if (!upload_f32_tensor(st, "mtp_norm_e.weight", mtp.norm_e, (size_t)E, err)) return false;
            if (!upload_f32_tensor(st, "mtp_norm_h.weight", mtp.norm_h, (size_t)E, err)) return false;
            if (!upload_f32_tensor(st, "mtp_norm.weight", mtp.norm_out, (size_t)E, err)) return false;
            if (!upload_f16_matrix(st, "mtp_linear.weight", mtp.linear, (size_t)E * (2 * E), f16_scratch, err)) return false;
            const std::string mp = "mtp_layers.0";
            if (!upload_f32_tensor(st, mp + ".attention_norm.weight", mtp.attn_norm, (size_t)E, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.wq.weight", mtp.mqa.wq, (size_t)Q_DIM * E, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.wk.weight", mtp.mqa.wk, (size_t)KV_DIM * E, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.wv.weight", mtp.mqa.wv, (size_t)KV_DIM * E, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.wo.weight", mtp.mqa.wo, (size_t)E * Q_DIM, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, mp + ".attention.indexer.q_input_norm.weight", mtp.mqa.idx_q_norm_w, (size_t)E, err)) return false;
            if (!upload_f32_tensor(st, mp + ".attention.indexer.q_input_norm.bias", mtp.mqa.idx_q_norm_b, (size_t)E, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.indexer.wq_b.weight", mtp.mqa.idx_wq_b, (size_t)(IH * ID) * E, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.indexer.wk.weight", mtp.mqa.idx_wk, (size_t)ID * E, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, mp + ".attention.indexer.k_norm.weight", mtp.mqa.idx_k_norm_w, (size_t)ID, err)) return false;
            if (!upload_f32_tensor(st, mp + ".attention.indexer.k_norm.bias", mtp.mqa.idx_k_norm_b, (size_t)ID, err)) return false;
            if (!upload_f16_matrix(st, mp + ".attention.indexer.weights_proj.weight", mtp.mqa.idx_weights, (size_t)IH * E, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, mp + ".shortcut_moe_pre_norm.weight", mtp.sc_norm, (size_t)E, err)) return false;
            if (!upload_f32_tensor(st, mp + ".ffn_norm.weight", mtp.ffn_norm, (size_t)E, err)) return false;
            if (!upload_f16_matrix(st, mp + ".gate.weight", mtp.gate, (size_t)NE * E, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, mp + ".router_biases", mtp.router_bias, (size_t)NE, err)) return false;
            if (!upload_f16_matrix(st, mp + ".routed_expert_down_proj.weight", mtp.down_proj, (size_t)LD * E, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, mp + ".routed_expert_norm.weight", mtp.up_norm, (size_t)LD, err)) return false;
            if (!upload_f16_matrix(st, mp + ".routed_expert_up_proj.weight", mtp.up_proj, (size_t)E * LD, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".shared_experts.w1.weight", mtp.sh_w1, (size_t)FE * E, f16_scratch, err)) return false;
            if (!upload_f16_matrix(st, mp + ".shared_experts.w2.weight", mtp.sh_w2, (size_t)E * FE, f16_scratch, err)) return false;
        }

        // 2c. Load Pixtral Vision Encoder weights (FP16, ~3.08 GiB) on Stage 0 if enabled
        if (opts.enable_vision && cfg.has_vision && has_tensor("vision_encoder.patch_conv.weight")) {
            if (!switch_stage(0, err)) return false;
            vision.loaded = true;
            const int VD = cfg.vis_dim;
            const int VF = cfg.vis_ff;
            const int VP = cfg.vis_patch;
            const int VM = cfg.vis_spatial_merge;
            vision.layers.resize((size_t)cfg.vis_layers);
            if (opts.vision_ondemand) {
                // Issue #37/#86: load Vision weights directly into one contiguous pinned Host RAM slab
                // (no temporary VRAM upload + D2H round trip). Layout/256B alignment is unchanged.
                auto add_slot = [&](auto*& p, size_t cnt) {
                    size_t nb = cnt * sizeof(*p);
                    size_t off = (vision_slab_bytes + 255ull) & ~255ull;
                    vision_slab_slots.push_back({reinterpret_cast<void**>(&p), off, nb});
                    vision_slab_bytes = off + nb;
                };
                vision_slab_slots.clear();
                vision_slab_bytes = 0;
                add_slot(vision.patch_conv, (size_t)VD * 3 * VP * VP);
                add_slot(vision.ln_pre, (size_t)VD);
                for (int vl = 0; vl < cfg.vis_layers; ++vl) {
                    auto& vw = vision.layers[(size_t)vl];
                    add_slot(vw.attn_norm, (size_t)VD);
                    add_slot(vw.wq, (size_t)VD * VD);
                    add_slot(vw.wk, (size_t)VD * VD);
                    add_slot(vw.wv, (size_t)VD * VD);
                    add_slot(vw.wo, (size_t)VD * VD);
                    add_slot(vw.ffn_norm, (size_t)VD);
                    add_slot(vw.w1, (size_t)VF * VD);
                    add_slot(vw.w2, (size_t)VD * VF);
                    add_slot(vw.w3, (size_t)VF * VD);
                }
                add_slot(vision.pre_proj_norm, (size_t)VD);
                add_slot(vision.patch_merge, (size_t)VD * (VD * VM * VM));
                add_slot(vision.adapter_in, (size_t)E * VD);
                add_slot(vision.adapter_out, (size_t)E * E);

                void* hraw = nullptr;
                cudaError_t hce = cudaHostAlloc(&hraw, vision_slab_bytes, cudaHostAllocDefault);
                if (hce != cudaSuccess) {
                    err = std::string("on-demand vision cudaHostAlloc failed: ") + cudaGetErrorString(hce);
                    return false;
                }
                h_vision_blob_pin = static_cast<uint8_t*>(hraw);
                size_t si = 0;
                auto slab_u16 = [&](size_t nb) -> uint16_t* {
                    if (si >= vision_slab_slots.size() || vision_slab_slots[si].nbytes != nb) {
                        err = "on-demand Vision slab layout mismatch";
                        return nullptr;
                    }
                    return reinterpret_cast<uint16_t*>(h_vision_blob_pin + vision_slab_slots[si++].offset);
                };
                auto slab_f32 = [&](size_t nb) -> float* {
                    if (si >= vision_slab_slots.size() || vision_slab_slots[si].nbytes != nb) {
                        err = "on-demand Vision slab layout mismatch";
                        return nullptr;
                    }
                    return reinterpret_cast<float*>(h_vision_blob_pin + vision_slab_slots[si++].offset);
                };
                const size_t kBlk = (size_t)VD * 3 * VP * VP;
                if (!upload_f16_matrix_to_host(st, "vision_encoder.patch_conv.weight", slab_u16(kBlk * 2), kBlk, err)) return false;
                if (!upload_f32_tensor_to_host(st, "vision_encoder.ln_pre.weight", slab_f32((size_t)VD * 4), (size_t)VD, err)) return false;
                for (int vl = 0; vl < cfg.vis_layers; ++vl) {
                    auto& vw = vision.layers[(size_t)vl];
                    std::string vp = "vision_encoder.transformer.layers." + std::to_string(vl);
                    const size_t nvd2 = (size_t)VD * VD * 2, nvdf = (size_t)VF * VD * 2;
                    if (!upload_f32_tensor_to_host(st, vp + ".attention_norm.weight", slab_f32((size_t)VD * 4), (size_t)VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".attention.wq.weight", slab_u16(nvd2), (size_t)VD * VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".attention.wk.weight", slab_u16(nvd2), (size_t)VD * VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".attention.wv.weight", slab_u16(nvd2), (size_t)VD * VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".attention.wo.weight", slab_u16(nvd2), (size_t)VD * VD, err)) return false;
                    if (!upload_f32_tensor_to_host(st, vp + ".ffn_norm.weight", slab_f32((size_t)VD * 4), (size_t)VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".feed_forward.w1.weight", slab_u16(nvdf), (size_t)VF * VD, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".feed_forward.w2.weight", slab_u16(nvdf), (size_t)VD * VF, err)) return false;
                    if (!upload_f16_matrix_to_host(st, vp + ".feed_forward.w3.weight", slab_u16(nvdf), (size_t)VF * VD, err)) return false;
                    (void)vw;
                }
                const size_t nmerge = (size_t)VD * (VD * VM * VM) * 2;
                const size_t nin = (size_t)E * VD * 2;
                const size_t nout = (size_t)E * E * 2;
                if (!upload_f32_tensor_to_host(st, "pre_mm_projector_norm.weight", slab_f32((size_t)VD * 4), (size_t)VD, err)) return false;
                if (!upload_f16_matrix_to_host(st, "patch_merger.merging_layer.weight", slab_u16(nmerge), (size_t)VD * (VD * VM * VM), err)) return false;
                if (!upload_f16_matrix_to_host(st, "vision_language_adapter.w_in.weight", slab_u16(nin), (size_t)E * VD, err)) return false;
                if (!upload_f16_matrix_to_host(st, "vision_language_adapter.w_out.weight", slab_u16(nout), (size_t)E * E, err)) return false;
                if (si != vision_slab_slots.size()) {
                    err = "on-demand Vision slab layout mismatch";
                    return false;
                }
                for (const auto& sl : vision_slab_slots) *sl.ptr_field = nullptr;
                vision_in_vram = false;
                if (opts.verbose) {
                    std::fprintf(stderr, "[mistral5] On-demand Vision staged in pinned RAM: %.2f GiB (0.00 GiB VRAM resident, evict=%ds)\n",
                                 (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0), opts.vision_idle_evict_sec);
                }
            } else {
                if (!upload_f16_matrix(st, "vision_encoder.patch_conv.weight", vision.patch_conv, (size_t)VD * 3 * VP * VP, f16_scratch, err)) return false;
                if (!upload_f32_tensor(st, "vision_encoder.ln_pre.weight", vision.ln_pre, (size_t)VD, err)) return false;
                for (int vl = 0; vl < cfg.vis_layers; ++vl) {
                    auto& vw = vision.layers[(size_t)vl];
                    std::string vp = "vision_encoder.transformer.layers." + std::to_string(vl);
                    if (!upload_f32_tensor(st, vp + ".attention_norm.weight", vw.attn_norm, (size_t)VD, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".attention.wq.weight", vw.wq, (size_t)VD * VD, f16_scratch, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".attention.wk.weight", vw.wk, (size_t)VD * VD, f16_scratch, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".attention.wv.weight", vw.wv, (size_t)VD * VD, f16_scratch, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".attention.wo.weight", vw.wo, (size_t)VD * VD, f16_scratch, err)) return false;
                    if (!upload_f32_tensor(st, vp + ".ffn_norm.weight", vw.ffn_norm, (size_t)VD, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".feed_forward.w1.weight", vw.w1, (size_t)VF * VD, f16_scratch, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".feed_forward.w2.weight", vw.w2, (size_t)VD * VF, f16_scratch, err)) return false;
                    if (!upload_f16_matrix(st, vp + ".feed_forward.w3.weight", vw.w3, (size_t)VF * VD, f16_scratch, err)) return false;
                }
                if (!upload_f32_tensor(st, "pre_mm_projector_norm.weight", vision.pre_proj_norm, (size_t)VD, err)) return false;
                if (!upload_f16_matrix(st, "patch_merger.merging_layer.weight", vision.patch_merge, (size_t)VD * (VD * VM * VM), f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, "vision_language_adapter.w_in.weight", vision.adapter_in, (size_t)E * VD, f16_scratch, err)) return false;
                if (!upload_f16_matrix(st, "vision_language_adapter.w_out.weight", vision.adapter_out, (size_t)E * E, f16_scratch, err)) return false;
                vision_in_vram = true;
            }
        }
        if (!dense_loader->drain(err)) return false;
        // 3. Allocate FP16 or Q8_0 KV Cache + DSA Indexer K Cache + GDP states on their owning stage.
        // Issue #99: KV/DSA/MTP KV caches are not zeroed. Every slot at [0, seq_len) is written by kv_store/
        // layernorm_to_*cache before being read, and every attention/scorer/top-k kernel bounds reads to
        // j < seq_len (sparse selections are only consumed when seq_len > top_k and contain written indices;
        // split-KV scratch parts with no keys write l=0 and are skipped by the reduce).
        dsa_batch = (opts.max_ctx > 262144) ? 8 : kDsaBatch;
        if (opts.decode_mqa_splitkv_s > 0 && cfg.n_heads == 16 && cfg.n_kv_heads == 1) {
            const size_t splitkv_floats = 258ull * 16ull * 64ull;
            const size_t part_cap = std::max((size_t)dsa_batch * (size_t)opts.max_ctx, splitkv_floats);
            // The splitkv decode path only handles T<=4; validate worst-case part-buffer usage.
            const size_t need_part_floats = 4ull * 16ull * (size_t)opts.decode_mqa_splitkv_s * 258ull;
            if (need_part_floats > part_cap) {
                err = "decode MQA mh_splitkv S=" + std::to_string(opts.decode_mqa_splitkv_s) +
                      " needs " + std::to_string(need_part_floats) + " floats at T=4 but d_dsa_scores scratch holds " +
                      std::to_string(part_cap) + " at max_ctx=" + std::to_string(opts.max_ctx);
                return false;
            }
            if (opts.verbose) {
                std::fprintf(stderr,
                             "[mistral5] Decode Q8 MQA mh_splitkv S=%d override (opt-in #189; default 32 at T=1, 16 else).\n",
                             opts.decode_mqa_splitkv_s);
            }
        }
        if (opts.kv_q8) {
            kv_k_q8.resize((size_t)cfg.n_attn_layers);
            kv_k_s.resize((size_t)cfg.n_attn_layers);
            kv_v_q8.resize((size_t)cfg.n_attn_layers);
            kv_v_s.resize((size_t)cfg.n_attn_layers);
            idx_k_q8.resize((size_t)cfg.n_attn_layers);
            idx_k_s.resize((size_t)cfg.n_attn_layers);
            const size_t kv_nb = (size_t)KV_DIM / 32u;
            const size_t id_nb = (size_t)ID / 32u;
            for (int i = 0; i < cfg.n_attn_layers; ++i) {
                if (!switch_stage(attn_stage[(size_t)i], err)) return false;
                if (!gpu_alloc(kv_k_q8[i], (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(kv_k_s[i],  (size_t)opts.max_ctx * kv_nb,  err)) return false;
                if (!gpu_alloc(kv_v_q8[i], (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(kv_v_s[i],  (size_t)opts.max_ctx * kv_nb,  err)) return false;
                if (!gpu_alloc(idx_k_q8[i], (size_t)opts.max_ctx * ID,    err)) return false;
                if (!gpu_alloc(idx_k_s[i],  (size_t)opts.max_ctx * id_nb, err)) return false;
                const size_t kv_bytes = (size_t)opts.max_ctx * ((2u * KV_DIM + ID) + (2u * kv_nb + id_nb) * sizeof(__half));
                stats.vram_kv_state_bytes += kv_bytes;
                stage_mem[active_stage].kv += kv_bytes;
            }
        } else {
            kv_k.resize((size_t)cfg.n_attn_layers);
            kv_v.resize((size_t)cfg.n_attn_layers);
            idx_k.resize((size_t)cfg.n_attn_layers);
            for (int i = 0; i < cfg.n_attn_layers; ++i) {
                if (!switch_stage(attn_stage[(size_t)i], err)) return false;
                if (!gpu_alloc(kv_k[i], (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(kv_v[i], (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(idx_k[i], (size_t)opts.max_ctx * ID, err)) return false;
                const size_t kv_bytes = (size_t)opts.max_ctx * (2 * KV_DIM + ID) * sizeof(__half);
                stats.vram_kv_state_bytes += kv_bytes;
                stage_mem[active_stage].kv += kv_bytes;
            }
        }
        gdp_S.resize((size_t)cfg.n_gdp_layers);
        gdp_q_hist.resize((size_t)cfg.n_gdp_layers);
        gdp_k_hist.resize((size_t)cfg.n_gdp_layers);
        gdp_v_hist.resize((size_t)cfg.n_gdp_layers);
        const int ht = std::max(1, CK - 1);
        const size_t gdp_s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t gdp_qh_el = (size_t)ht * QK_DIM;
        const size_t gdp_kh_el = (size_t)ht * NH * QK_DIM;
        const size_t gdp_vh_el = (size_t)ht * NH * V_DIM;
        const size_t gdp_layer_el = gdp_s_el + gdp_qh_el + gdp_kh_el + gdp_vh_el;
        gdp_layer_off.assign((size_t)cfg.n_gdp_layers, 0);
        for (int s = 0; s < n_stages; ++s) {
            uint64_t total = 0;
            for (int i = 0; i < cfg.n_gdp_layers; ++i) {
                if (gdp_stage[(size_t)i] != s) continue;
                gdp_layer_off[(size_t)i] = total;
                total += (uint64_t)gdp_layer_el;
            }
            gdp_live_total[s] = (size_t)total;
            if (total > 0) {
                if (!switch_stage(s, err)) return false;
                if (!gpu_alloc(gdp_live_base[s], (size_t)total, err, true)) return false;
            }
        }
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            const int s = gdp_stage[(size_t)i];
            float* base = gdp_live_base[s] + gdp_layer_off[(size_t)i];
            gdp_S[i] = base;
            gdp_q_hist[i] = base + gdp_s_el;
            gdp_k_hist[i] = base + gdp_s_el + gdp_qh_el;
            gdp_v_hist[i] = base + gdp_s_el + gdp_qh_el + gdp_kh_el;
            stats.vram_kv_state_bytes += gdp_layer_el * sizeof(float);
            stage_mem[s].kv += gdp_layer_el * sizeof(float);
        }
        if (mtp.loaded) {
            if (!switch_stage(n_stages - 1, err)) return false;
            if (opts.kv_q8) {
                const size_t kv_nb = (size_t)KV_DIM / 32u;
                const size_t id_nb = (size_t)ID / 32u;
                if (!gpu_alloc(mtp_kv_k_q8, (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(mtp_kv_k_s,  (size_t)opts.max_ctx * kv_nb,  err)) return false;
                if (!gpu_alloc(mtp_kv_v_q8, (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(mtp_kv_v_s,  (size_t)opts.max_ctx * kv_nb,  err)) return false;
                if (!gpu_alloc(mtp_idx_k_q8, (size_t)opts.max_ctx * ID,    err)) return false;
                if (!gpu_alloc(mtp_idx_k_s,  (size_t)opts.max_ctx * id_nb, err)) return false;
                const size_t kv_bytes = (size_t)opts.max_ctx * ((2u * KV_DIM + ID) + (2u * kv_nb + id_nb) * sizeof(__half));
                stats.vram_kv_state_bytes += kv_bytes;
                stage_mem[active_stage].kv += kv_bytes;
            } else {
                if (!gpu_alloc(mtp_kv_k, (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(mtp_kv_v, (size_t)opts.max_ctx * KV_DIM, err)) return false;
                if (!gpu_alloc(mtp_idx_k, (size_t)opts.max_ctx * ID, err)) return false;
                const size_t kv_bytes = (size_t)opts.max_ctx * (2 * KV_DIM + ID) * sizeof(__half);
                stats.vram_kv_state_bytes += kv_bytes;
                stage_mem[active_stage].kv += kv_bytes;
            }

            // Issue #124: keep per-layer snapshot pointers valid (null) for code paths that index
            // them, but defer the actual VRAM allocation until a real MTP verify needs to save state.
            gdp_S_snap.assign((size_t)cfg.n_gdp_layers, nullptr);
            gdp_q_hist_snap.assign((size_t)cfg.n_gdp_layers, nullptr);
            gdp_k_hist_snap.assign((size_t)cfg.n_gdp_layers, nullptr);
            gdp_v_hist_snap.assign((size_t)cfg.n_gdp_layers, nullptr);
        }

        // 4. Allocate activation + prefill workspaces on EACH stage (Stage 0 and Stage 1).
        const int T = max_batch_T;
        dsa_sel_cap = std::min(T, kDsaSelMaxTokens);
        const size_t moe_h_rows = std::max<size_t>((size_t)16 * cfg.top_k, (size_t)T);
        // Workspace aliasing plan for 2-GPU Layer-Split (fixed T<=1024, 28 MoE): the default V100
        // config has no Phase-Split slab, so several large prefill/MTP buffers have disjoint live
        // ranges and can share the existing 96 MiB d_moe_h_f16 and 30 MiB d_moe_y_f32 allocations.
        // This reclaims ~185 MiB on Stage 1, enough to keep the 768 MiB INT8 draft LM head resident
        // together with the 100% expert cache (instead of silently disabling it at 0.61 GiB free).
        // Layout (all aliases are only enabled for ws_alias: 2 stages, T>=256, LD=768 model):
        //  d_moe_h_f16[0..48) d_ffn_h / d_moe_h / d_dsa_scores; [0..36) d_kc (GDP only);
        //  [48..72) d_x_f16 / d_vc (conv+gdp only); [72..80) d_dsa_sel (MQA only);
        //  [80..95) d_moe_x_f16 (MoE prefill gather; h output ends at 80 MiB).
        //  d_moe_y_f32: h/res/cpu_lat/draft_save for MTP and GDP gate/gdp_o/gdp_on for decode;
        //  gate/gdp live only in the mixer, MTP slices only in draft/prefill (same stream order).
        //  d_rx=d_u2, d_qc=d_idx_qn also live in disjoint phases of each block.
        const size_t ffn_h_bytes = (size_t)T * (size_t)FD * sizeof(float);
        const size_t x_f16_bytes = (size_t)T * (size_t)FD * sizeof(__half);
        const size_t moe_h_f16_bytes = (size_t)moe_h_cap_rows * (size_t)FE * sizeof(__half);
        const size_t moe_y_bytes = (size_t)T * cfg.top_k * LD * sizeof(float);
        const size_t gate_bytes = (size_t)T * V_DIM * sizeof(float);
        const size_t kc_bytes = (size_t)T * (NH * QK_DIM) * sizeof(float);
        const size_t vc_bytes = (size_t)T * (NH * V_DIM) * sizeof(float);
        const size_t sel_bytes = (size_t)T * cfg.dsa_top_k * sizeof(float);
        const size_t moe_x_bytes = (size_t)T * cfg.top_k * LD * sizeof(__half);
        const size_t moe_h_max_bytes = (((size_t)T * cfg.top_k + 31u) / 32u * 32u) * (size_t)FE * sizeof(__half);
        const size_t dsa_sel_off = ffn_h_bytes + x_f16_bytes;
        const size_t moe_x_off = (moe_h_max_bytes + 255u) & ~size_t(255u);
        const size_t mtp_h_bytes = (size_t)T * E * sizeof(float);
        const size_t cpu_lat_bytes = (size_t)T * LD * sizeof(float);
        const size_t draft_save_bytes = (size_t)std::max(1, cfg.mtp_depth) * (size_t)cfg.vocab_size * sizeof(float);
        const size_t off_mtp_h = 0;
        const size_t off_mtp_res = off_mtp_h + mtp_h_bytes;
        const size_t off_cpu_lat = (off_mtp_res + mtp_h_bytes + 15u) & ~size_t(15u);
        const size_t off_draft_save = (off_cpu_lat + cpu_lat_bytes + 15u) & ~size_t(15u);
        // Workspace aliasing is disabled: it conflicts with the mixer/routed two-stream overlap
        // (d_q/d_k/d_dsa_sel aliases overlap d_moe_h_f16 used concurrently by the routed MoE stream).
        const bool ws_alias = false;
        w1_row_bytes = (size_t)(LD / 32) * 17;
        w2_row_bytes = (size_t)(FE / 32) * 17;
        w1_bytes = (size_t)FE * w1_row_bytes;
        expert_bytes = w1_bytes + (size_t)LD * w2_row_bytes; // 3,342,336 B (3.1875 MiB)

        // Pinned host buffers (shared across stages; per-stage MoE pinned buffers are allocated below
        // to avoid concurrent Stage 0 / Stage 1 GPipe races on h_moe_tiles_pin / h_top_*_pin / h_moe_tok_*_pin!)
        // Issue #120: size the pinned main-embedding staging to the active path instead of always
        // reserving float-precision 192 MiB. Text/MTP rows are uint16 (raw BF16/FP16 weights copied
        // straight through), while the image-injection path writes FP32 embeddings and needs float
        // capacity when Pixtral Vision is loaded. 2-GPU P2P prefills use the 8-slot ring up to
        // kBaseBatchT; single-buffer fallbacks need at most the stage's max chunk T.
        const bool emb_ring = (n_stages == 2 && p2p_ok);
        const int emb_max_T = emb_ring ? kBaseBatchT : ((n_stages == 2) ? kBaseBatchT : kMaxSlabT);
        const size_t emb_row_bytes = (vision.loaded ? sizeof(float) : sizeof(uint16_t)) * (size_t)E;
        if (emb_ring) {
            h_emb_slot_bytes = (size_t)kBaseBatchT * emb_row_bytes;
            if (!pin_alloc(h_emb_pin, (size_t)kMainEmbRing * h_emb_slot_bytes, err)) return false;
        } else {
            h_emb_slot_bytes = 0;
            if (!pin_alloc(h_emb_pin, (size_t)emb_max_T * emb_row_bytes, err)) return false;
        }
        // Issue #122: the MTP embedding ring is only consumed by the 2-GPU P2P pipeline (all other
        // paths fall back to the shared h_emb_pin buffer above). Avoid reserving 96 MiB otherwise.
        if (n_stages == 2 && p2p_ok && mtp.loaded) {
            for (int i = 0; i < kMtpEmbRing; ++i) {
                // Stored as float* but holds kBaseBatchT * E uint16_t embedding values (half the float byte count).
                if (!pin_alloc(h_mtp_emb_ring[i], (size_t)kBaseBatchT * (size_t)E / 2, err)) return false;
            }
        }
        if (!pin_alloc(h_latent_pin, (size_t)T * LD, err)) return false;
        if (!pin_alloc(h_cpu_lat_sum_pin, (size_t)T * LD, err)) return false;
        if (!pin_alloc(h_argmax_pin, (size_t)mtp_max_verify, err)) return false;
        if (!pin_alloc(h_draft_sample_pin, 1, err)) return false;
        if (!pin_alloc(h_mtp_verify_res_pin, 1, err)) return false;
        if (n_stages == 2 && !p2p_ok) {
            // Issue #129: 2-GPU layer-split never uses the Phase-Split slab (T <= max_batch_T),
            // so size the host bounce buffer to the real chunk limit instead of kMaxSlabT.
            if (!pin_alloc(h_handoff_R_pin, (size_t)max_batch_T * (size_t)WR * (size_t)E, err)) return false;
        }
        h_cpu_job_outs.ensure((size_t)T * cfg.top_k * LD);
        cpu_jobs.reserve((size_t)T * cfg.top_k);

        const int n_pp_bufs_stage = (n_stages == 2) ? 2 : kPpStageBufs;
        bool mqa_dedicated_s[2] = {false, false};
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            if (!pin_alloc(h_top_idx_pin, (size_t)kMaxSlabT * cfg.top_k, err)) return false;
            if (!pin_alloc(h_top_slot_pin, (size_t)kMaxSlabT * cfg.top_k, err)) return false;
            if (!pin_alloc(h_top_w_pin, (size_t)kMaxSlabT * cfg.top_k, err)) return false;
            if (!pin_alloc(h_moe_tok_idx_pin, (size_t)kMaxSlabT * cfg.top_k, err)) return false;
            if (!pin_alloc(h_moe_tok_w_pin, (size_t)kMaxSlabT * cfg.top_k, err)) return false;
            for (int b = 0; b < n_pp_bufs_stage; ++b) {
                if (!pin_alloc(h_pp_stage_pin[b], (size_t)kPpStageSlots * expert_bytes, err)) return false;
            }
            for (int ti = 0; ti < kPpStageBufs + 1; ++ti) {
                if (!pin_alloc(h_moe_tiles_pin[ti], (size_t)kMaxMoETiles, err)) return false;
            }
            cudaFuncSetAttribute(kernels::gdp_chunkwise_wmma_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sizeof(kernels::GdpChunkSmem));
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_kernel<true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::dsa_topk_smem_v2_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)kDsaTopkSmemMaxBytes);
            cudaFuncSetAttribute(kernels::dsa_topk_smem_v2_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::dsa_scores_q8_wmma_persist32_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_8w8b_kernel<true, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_8w8b_kernel<false, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            const size_t splitkv_floats =
                (size_t)258 * (size_t)cfg.n_heads *
                ((cfg.n_heads == 16 && cfg.n_kv_heads == 1) ? 64u : 32u);
            const size_t dsa_scores_elems = std::max((size_t)dsa_batch * (size_t)opts.max_ctx,
                                                     splitkv_floats);
            const size_t dsa_scores_bytes = dsa_scores_elems * sizeof(float);
            const size_t q_bytes = (size_t)T * (size_t)std::max(Q_DIM, QK_DIM) * sizeof(float);
            const size_t qgdb_dim_chk = (size_t)QK_DIM + (size_t)V_DIM + (size_t)cfg.gdp_v_heads + (size_t)(NH * cfg.gdp_v_heads);
            const bool alias_shape_ok =
                ffn_h_bytes + x_f16_bytes <= moe_h_f16_bytes &&
                dsa_scores_bytes + q_bytes + x_f16_bytes <= moe_h_f16_bytes &&
                moe_h_rows * (size_t)FE * sizeof(float) <= moe_h_f16_bytes &&
                qgdb_dim_chk <= (size_t)(NH * QK_DIM - QK_DIM) &&
                (size_t)FE * 6u <= (size_t)(NH * QK_DIM) * 4u &&
                (size_t)(NH * QK_DIM) >= (size_t)(E + cfg.dsa_top_k + IH * ID + E) &&
                (size_t)(NH * V_DIM) >= (size_t)E;
            const bool alias_2gpu = (n_stages == 2 && !ws_alias && alias_shape_ok);
            const bool alias_1gpu = (n_stages == 1 && !ws_alias && request_alias_1gpu && alias_shape_ok);
            const bool alias_layers = alias_2gpu || alias_1gpu;
            // Issue #95: keep the MQA scratch (d_dsa_scores + d_q) separate from d_moe_h_f16 so the
            // MQA mixer can run on aux_stream while routed MoE GEMMs use d_moe_h_f16 on the main stream.
            // The VRAM gate below drops them back to the alias when experts/LMHead would not fit.
            const bool mqa_dedicated_stage = alias_2gpu && moe_overlap_enabled;
            mqa_dedicated_s[s] = mqa_dedicated_stage;
            if (alias_2gpu) alias_2gpu_active = true;
            if (alias_1gpu) alias_1gpu_active = true;
            if (!alias_layers) {
                if (!gpu_alloc(d_x, (size_t)T * E, err)) return false;
            }
            if (!ws_alias && !alias_layers) { if (!gpu_alloc(d_rx, (size_t)T * E, err)) return false; }
            if (!gpu_alloc(d_sx, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_u, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_u2, (size_t)T * E, err)) return false;
            if (!alias_layers) {
                if (!gpu_alloc(d_q, (size_t)T * std::max(Q_DIM, QK_DIM), err)) return false;
            }
            if (!gpu_alloc(d_k, (size_t)T * (NH * QK_DIM), err)) return false;
            if (!alias_layers) {
                if (!gpu_alloc(d_v, (size_t)T * (NH * V_DIM), err)) return false;
            }
            if (!ws_alias) {
                if (!alias_layers) {
                    if (!gpu_alloc(d_qc, (size_t)T * QK_DIM, err)) return false;
                }
                if (!gpu_alloc(d_kc, (size_t)T * (NH * QK_DIM), err)) return false;
                if (!gpu_alloc(d_vc, (size_t)T * (NH * V_DIM), err)) return false;
            }
            if (!gpu_alloc(d_dec, (size_t)T * cfg.gdp_v_heads, err)) return false;
            if (!gpu_alloc(d_beta, (size_t)T * (NH * cfg.gdp_v_heads), err)) return false;
            if (!ws_alias) {
                if (!gpu_alloc(d_gate, (size_t)T * V_DIM, err)) return false;
                if (!alias_layers) {
                    if (!gpu_alloc(d_gdp_o, (size_t)T * V_DIM, err)) return false;
                    if (!gpu_alloc(d_gdp_on, (size_t)T * V_DIM, err)) return false;
                }
            }
            if (!alias_layers) {
                if (!gpu_alloc(d_idx_qn, (size_t)T * E, err)) return false;
                if (!gpu_alloc(d_idx_qi, (size_t)T * IH * ID, err)) return false;
                if (!ws_alias) { if (!gpu_alloc(d_dsa_sel, (size_t)dsa_sel_cap * cfg.dsa_top_k, err)) return false; }
            }
            if (!gpu_alloc(d_idx_k_tmp, (size_t)T * ID, err)) return false;
            if (!gpu_alloc(d_idx_wi, (size_t)T * IH, err)) return false;
            if (!gpu_alloc(d_router_logits, (size_t)T * NE, err)) return false;
            if (!gpu_alloc(d_top_idx, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_top_slot, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_top_w, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_latent, (size_t)T * LD, err)) return false;
            if (!gpu_alloc(d_routed_lat, (size_t)T * LD, err)) return false;
            if (!gpu_alloc(d_routed_lat_n, (size_t)T * LD, err)) return false;
            if (!ws_alias && (!alias_layers || moe_w2_fused)) { if (!gpu_alloc(d_cpu_lat_sum, (size_t)T * LD, err)) return false; }
            // Issue #55: Allocate 96 MiB d_moe_h_f16 first; on 2-GPU (fixed T <= 1024, no Phase-Split slab),
            // alias strictly disjoint buffers (d_ffn_h [0..48 MiB], d_dsa_scores [0..48 MiB], d_moe_h [0..16 MiB],
            // d_x_f16 [48..72 MiB]) onto d_moe_h_f16 to reclaim 120 MiB/GPU!
            if (!gpu_alloc(d_moe_h_f16, (size_t)moe_h_cap_rows * FE, err)) return false;
            const bool alias_pre_buffers = (n_stages == 2 || alias_1gpu) &&
                ffn_h_bytes + x_f16_bytes <= moe_h_f16_bytes &&
                moe_h_rows * (size_t)FE * sizeof(float) <= moe_h_f16_bytes;
            if (alias_pre_buffers) {
                d_ffn_h = reinterpret_cast<float*>(d_moe_h_f16);
                d_moe_h = reinterpret_cast<float*>(d_moe_h_f16);
                d_x_f16 = d_moe_h_f16 + ((moe_h_f16_bytes - x_f16_bytes) / sizeof(__half)); // top 48 MiB -> leaves 112 MiB [0..112 MiB)!
                if (mqa_dedicated_stage) {
                    if (!gpu_alloc(d_dsa_scores, dsa_scores_elems, err)) return false;
                } else if (dsa_scores_bytes <= ffn_h_bytes) {
                    d_dsa_scores = reinterpret_cast<float*>(d_moe_h_f16);
                } else {
                    if (!gpu_alloc(d_dsa_scores, dsa_scores_elems, err)) return false;
                }
            } else {
                if (!gpu_alloc(d_dsa_scores, dsa_scores_elems, err)) return false;
                if (!gpu_alloc(d_ffn_h, (size_t)T * FD, err)) return false;
                if (!gpu_alloc(d_moe_h, moe_h_rows * FE, err)) return false;
                if (!gpu_alloc(d_x_f16, (size_t)T * FD, err)) return false;
            }
            if (ws_alias) {
                uint8_t* mh = reinterpret_cast<uint8_t*>(d_moe_h_f16);
                d_rx = d_u2;
                d_qc = d_idx_qn;
                d_kc = reinterpret_cast<float*>(mh);
                d_vc = reinterpret_cast<float*>(mh + ffn_h_bytes);
                d_dsa_sel = reinterpret_cast<int32_t*>(mh + dsa_sel_off);
                d_moe_x_f16 = reinterpret_cast<__half*>(mh + moe_x_off);
            }
            if (!gpu_alloc(d_pos, 1, err, true)) return false;
            for (int b = 0; b < kPpStageBufs; ++b) {
                d_pp_stage[b] = nullptr; // Deferred until after Step 5 d_expert_cache (#55)
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pp_copy[b], cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pp_used[b], cudaEventDisableTiming));
                pp_slot_used[b] = false;
            }
            for (int ts = 0; ts < kPpStageBufs + 1; ++ts) {
                if (!gpu_alloc(d_moe_tiles[ts], (size_t)kMaxMoETiles, err)) return false;
            }
            if (!ws_alias) { if (!gpu_alloc(d_moe_x_f16, (size_t)T * cfg.top_k * LD, err)) return false; }
            if (!moe_w2_fused) {
                if (!gpu_alloc(d_moe_y_f32, (size_t)T * cfg.top_k * LD, err)) return false;
            } else {
                d_moe_y_f32 = nullptr; // Issue #142: fused W2 epilogue accumulates directly into routed_out
            }
            if (alias_layers) {
                // Disjoint aux-stream-safe aliasing (2-GPU default, 1-GPU opt-in via STRATA_1GPU_ALIAS=1):
                // d_k (72 MiB) is the private aux_stream scratchpad (NEVER touches d_moe_h_f16 / d_moe_y_f32!).
                // Enables 100.0% VRAM experts + 408 MiB MXFP4 Draft LMHead + >=46 MiB CUDA Graph headroom + full aux_stream overlap!
                uint8_t* mh = reinterpret_cast<uint8_t*>(d_moe_h_f16);
                d_x      = d_u;                                             // [0..24 MiB) (d_x dead before d_u written)
                d_rx     = d_u2;                                            // [0..24 MiB) (d_rx dead before ev_aux_dep; d_u2 written at end of aux_stream)
                if (mqa_dedicated_stage) {
                    if (!gpu_alloc(d_q, (size_t)T * std::max(Q_DIM, QK_DIM), err)) return false;
                } else {
                    d_q  = reinterpret_cast<float*>(mh + dsa_scores_bytes); // [64..96 MiB) (MQA & GDP T<16 only; NEVER touched by aux_stream!)
                }
                d_v      = d_k + (size_t)T * std::max(Q_DIM, QK_DIM);       // d_k[32..36 MiB) (MQA [T,256] or GDP T<16)
                d_qc     = d_k + (size_t)T * (NH * QK_DIM - QK_DIM);        // d_k[48..72 MiB) (GDP-only, disjoint from d_k[0..36.75 MiB) qgdb & d_gdp_o/on!)
                d_gdp_o  = d_k;                                             // d_k[0..12 MiB) (GDP-only, after conv1d)
                d_gdp_on = d_k + (size_t)T * V_DIM;                         // d_k[12..24 MiB) (GDP-only, after conv1d)
                if (!moe_w2_fused) d_cpu_lat_sum = d_moe_y_f32;              // legacy alias; fused path allocated it above
                // MQA-only buffers [48 MiB total] aliased onto GDP-only d_kc (72 MiB), leaving [48..72 MiB) for d_mtp_h!
                d_idx_qn  = d_kc;                                           // [0..24 MiB)
                d_dsa_sel = reinterpret_cast<int32_t*>(d_kc + (size_t)T * E); // [24..40 MiB)
                d_idx_qi  = d_kc + (size_t)T * E + (size_t)T * cfg.dsa_top_k; // [40..48 MiB)
            }
            if (ws_alias) {
                uint8_t* my = reinterpret_cast<uint8_t*>(d_moe_y_f32);
                d_cpu_lat_sum = reinterpret_cast<float*>(my + off_cpu_lat);
                // GDP gate/raw/output live during the mixer (before routed W2 writes d_moe_y_f32);
                // they are disjoint in time from the MTP scratch slices at the same offsets.
                d_gate = reinterpret_cast<float*>(my);
                d_gdp_o = reinterpret_cast<float*>(my + gate_bytes);
                d_gdp_on = reinterpret_cast<float*>(my + 2 * gate_bytes);
            }
            if (!gpu_alloc(d_moe_tok_idx, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_moe_tok_w, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_gpu_moe_cursors, (size_t)cfg.n_experts, err, true)) return false;
            if (!gpu_alloc(d_gpu_moe_tile_cnts, 6, err, true)) return false;
            if (opts.use_scaled_f16) {
                if (!gpu_alloc(d_row_exp, (size_t)kMaxSlabT + 8, err, true)) return false;
                if (!gpu_alloc(d_moe_x_exp, (size_t)kMaxSlabT * cfg.top_k + 8, err, true)) return false;
            } else {
                d_row_exp = nullptr;
                d_moe_x_exp = nullptr;
            }
            if (!gpu_alloc(d_verify_state, 1, err, true)) return false;
            kernels::verify_init_kernel<<<1, 1, 0, stream>>>(d_verify_state);
            if (s == 0) {
                if (n_stages == 2) {
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_handoff_0, cudaEventDisableTiming));
                }
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_emb_host_done, cudaEventDisableTiming));
                for (int i = 0; i < kMainEmbRing; ++i) {
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_emb_done[i], cudaEventDisableTiming));
                }
            }
            if (s == n_stages - 1) {
                if (n_stages == 2) {
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage1_done, cudaEventDisableTiming));
                }
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_mtp_host_done, cudaEventDisableTiming));
                if (n_stages == 2 && p2p_ok && mtp.loaded) {
                    for (int i = 0; i < kMtpEmbRing; ++i) {
                        M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_mtp_emb_done[i], cudaEventDisableTiming));
                    }
                }
                logits_alloc_V = (opts.logits_chunk_vocab > 0 && opts.logits_chunk_vocab < cfg.vocab_size)
                    ? (int)std::max<long long>(512, ((long long)opts.logits_chunk_vocab + 7) & ~7LL)
                    : cfg.vocab_size;
                if (!gpu_alloc(d_logits, (size_t)mtp_max_verify * (size_t)logits_alloc_V, err)) return false;
                if (!gpu_alloc(d_argmax, (size_t)mtp_max_verify, err, true)) return false;
                if (!gpu_alloc(d_argmax_best_v, (size_t)mtp_max_verify, err, true)) return false;
                if (!gpu_alloc(d_argmax_conf_parts, 16, err)) return false;
                if (!gpu_alloc(d_draft_sample, 1, err, true)) return false;
                if (!gpu_alloc(d_rng_seed, 1, err, true)) return false;
                if (mtp.loaded) {
                    if (!ws_alias) {
                        if (alias_layers) {
                            d_mtp_h = d_kc + (size_t)T * (E + cfg.dsa_top_k + IH * ID); // d_kc[44..68 MiB)
                        } else {
                            if (!gpu_alloc(d_mtp_h, (size_t)T * E, err)) return false;
                        }
                    }
                    if (!gpu_alloc(d_mtp_h_next, (size_t)E, err)) return false;
                    if (!ws_alias) {
                        if (n_stages == 2) {
                            // During MTP T=1 decode MoE uses only the bottom 80 KiB of 160 MiB d_moe_h_f16
                            // (Prefill KV-only skips MoE) -> +84 MiB!
                            if (!gpu_alloc(d_mtp_emb, (size_t)T * E / 2, err)) return false;
                            d_mtp_res = alias_2gpu
                                ? d_vc
                                : reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_moe_h_f16) + moe_h_f16_bytes - x_f16_bytes - (size_t)T * E * sizeof(float));
                        } else {
                            if (!gpu_alloc(d_mtp_emb, (size_t)T * E / 2, err)) return false;
                            if (alias_1gpu) {
                                d_mtp_res = d_vc;
                            } else if (!gpu_alloc(d_mtp_res, (size_t)T * E, err)) {
                                return false;
                            }
                        }
                    } else {
                        uint8_t* my = reinterpret_cast<uint8_t*>(d_moe_y_f32);
                        d_mtp_h = reinterpret_cast<float*>(my + off_mtp_h);
                        d_mtp_res = reinterpret_cast<float*>(my + off_mtp_res);
                        // Keep full-T uint16 embeddings in a dedicated 6 MiB buffer so the KV-only
                        // prefill needs ONE async H2D (no per-subchunk host sync that would break
                        // 2-GPU chunk pipelining). 6 MiB still fits the 40 MiB stage-1 margin.
                        if (!gpu_alloc(d_mtp_emb, (size_t)T * E / 2, err)) return false;
                    }
                    if (!gpu_alloc(d_mtp_verify_res, 1, err, true)) return false;
                    if (!gpu_alloc(d_verify_draft_toks, (size_t)mtp_max_verify, err, true)) return false;
                    if (!gpu_alloc(d_draft_q_probs, (size_t)mtp_max_verify, err, true)) return false;
                    if (logits_alloc_V == cfg.vocab_size) {
                        if (!ws_alias) {
                            if (!gpu_alloc(d_draft_logits_save, (size_t)std::max(1, cfg.mtp_depth) * (size_t)cfg.vocab_size, err)) return false;
                        } else {
                            uint8_t* my = reinterpret_cast<uint8_t*>(d_moe_y_f32);
                            d_draft_logits_save = reinterpret_cast<float*>(my + off_draft_save);
                        }
                    }
                }
            }
            save_stage_state(s);
        }
        if (alias_1gpu_active && opts.verbose) {
            std::fprintf(stderr, "[mistral5] 1-GPU aux-stream-safe workspace alias active (STRATA_1GPU_ALIAS=1)\n");
        }
        if (moe_h_batch_tokens > 0 && opts.verbose) {
            std::fprintf(stderr, "[mistral5] MoE prefill token sub-batch active: %d tokens (%d rows, %.1f MiB d_moe_h_f16; STRATA_MOE_H_BATCH_TOKENS)\n",
                         moe_h_batch_tokens, moe_h_cap_rows,
                         (double)moe_h_cap_rows * (double)FE * sizeof(__half) / (1024.0 * 1024.0));
        }

        // 5. Strata 2-Tier MXFP4 Expert Cache: auto-size per GPU stage!
        n_moe_total = cfg.n_moe_layers + (mtp.loaded ? 1 : 0);
        const int total_experts = n_moe_total * NE;
        moe_stage.assign((size_t)n_moe_total, 0);
        int stage_moe_layers[2] = {0, 0};
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            if (cfg.blocks[bi].ffn == 'E') {
                int stg = (n_stages == 2 && (int)bi >= split_block) ? 1 : 0;
                moe_stage[(size_t)cfg.blocks[bi].moe_idx] = stg;
                ++stage_moe_layers[stg];
            }
        }
        if (mtp.loaded) {
            moe_stage[(size_t)mtp.moe_idx] = n_stages - 1;
            ++stage_moe_layers[n_stages - 1];
        }

        // Issue #141: allocate d_R (1x, or 2x for the GPipe async handoff) after all other per-stage
        // workspaces. The opt-in auto mode checks both stages' remaining free VRAM before expert-cache
        // sizing and drops the second buffer unless every stage can hold all of its MoE experts plus a
        // 512 MiB margin; the default mode preserves the previous behavior exactly.
        {
            const size_t d_r_elems = (size_t)T * WR * E;
            const size_t d_r_bytes = d_r_elems * sizeof(float);
            dR_stride_elems = d_r_elems;
            if (dR_auto_pending) {
                const size_t auto_margin = 512ull << 20;
                bool keep_double = true;
                size_t free_b[2] = {0, 0};
                for (int s = 0; s < n_stages; ++s) {
                    if (!switch_stage(s, err)) return false;
                    size_t tot_b = 0;
                    M5_CUDA_CHECK(cudaMemGetInfo(&free_b[s], &tot_b));
                    const size_t experts_bytes = (size_t)stage_moe_layers[s] * (size_t)NE * expert_bytes;
                    const size_t need = experts_bytes + auto_margin;
                    if (free_b[s] < 2u * d_r_bytes || (free_b[s] - 2u * d_r_bytes) < need) {
                        keep_double = false;
                        break;
                    }
                }
                dR_double = keep_double;
                dR_auto_pending = false;
                if (opts.verbose) {
                    std::fprintf(stderr,
                                 "[mistral5] d_R double buffer auto: %s (Issue #141 opt-in; Stage0 free=%.2f GiB Stage1 free=%.2f GiB)\n",
                                 dR_double ? "ON" : "OFF (VRAM tight, reclaimed second buffer)",
                                 (double)free_b[0] / (1024.0 * 1024.0 * 1024.0),
                                 n_stages > 1 ? (double)free_b[1] / (1024.0 * 1024.0 * 1024.0) : 0.0);
                }
            }
            for (int s = 0; s < n_stages; ++s) {
                if (!switch_stage(s, err)) return false;
                if (!gpu_alloc(d_R, d_r_elems * (dR_double ? 2u : 1u), err)) return false;
                stages[s].d_R_base = d_R;
                stages[s].ptrs.d_R = d_R; // d_R is allocated after save_stage_state(); keep slab restore valid
            }
        }
        // Issue #95: gate the dedicated MQA scratch (d_dsa_scores + d_q) on VRAM. The routed MoE can
        // overlap the MQA mixer only while both buffers are disjoint from d_moe_h_f16. Keep them only
        // when each stage still fits 100% of its experts plus the draft LMHead / split-head reserve;
        // otherwise free them and fall back to the aliased layout with MQA overlap disabled.
        if (n_stages == 2 && moe_overlap_enabled) {
            const size_t splitkv_floats_chk = (size_t)258 * (size_t)cfg.n_heads *
                ((cfg.n_heads == 16 && cfg.n_kv_heads == 1) ? 64u : 32u);
            const size_t dsa_elems_chk = std::max((size_t)dsa_batch * (size_t)opts.max_ctx, splitkv_floats_chk);
            const size_t q_elems_chk = (size_t)T * (size_t)std::max(Q_DIM, QK_DIM);
            const size_t ffn_bytes_chk = (size_t)T * (size_t)FD * sizeof(float);
            const size_t dsa_bytes_chk = dsa_elems_chk * sizeof(float);
            const size_t lm_mx_bytes_chk = ((E & 31) == 0)
                ? ((size_t)cfg.vocab_size * (size_t)(E / 32) * 17ull) : 0ull;
            for (int s = 0; s < n_stages; ++s) {
                if (!mqa_dedicated_s[s]) continue;
                if (!switch_stage(s, err)) return false;
                size_t free_b = 0, tot_b = 0;
                M5_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
                const size_t experts_all = (size_t)stage_moe_layers[s] * (size_t)NE * expert_bytes;
                size_t reserve = 256ull << 20;
                if (s == n_stages - 1 && mtp.loaded && (opts.draft_lmhead == 0 || opts.draft_lmhead == 3) &&
                    opts.mxfp4_split_half == false && lm_mx_bytes_chk > 0) {
                    const size_t lm_need = lm_mx_bytes_chk + (40ull << 20);
                    if (lm_need > reserve) reserve = lm_need;
                }
                if (free_b >= experts_all + reserve) continue;
                auto drop_alloc = [&](void* p, size_t bytes) {
                    if (!p) return;
                    auto& allocs = stages[s].gpu_allocs;
                    auto it = std::find(allocs.begin(), allocs.end(), p);
                    if (it != allocs.end()) allocs.erase(it);
                    cudaFree(p);
                    if (stage_mem[s].total >= bytes) stage_mem[s].total -= bytes;
                };
                uint8_t* mh = reinterpret_cast<uint8_t*>(d_moe_h_f16);
                float* const old_q = d_q;
                float* const old_dsa = d_dsa_scores;
                drop_alloc(old_q, q_elems_chk * sizeof(float));
                d_q = reinterpret_cast<float*>(mh + dsa_bytes_chk);
                stages[s].ptrs.d_q = d_q;
                if (dsa_bytes_chk <= ffn_bytes_chk) {
                    drop_alloc(old_dsa, dsa_elems_chk * sizeof(float));
                    d_dsa_scores = reinterpret_cast<float*>(d_moe_h_f16);
                    stages[s].d_dsa_scores = d_dsa_scores;
                }
                if (opts.verbose) {
                    std::fprintf(stderr,
                                 "[mistral5] Issue #95: dedicated MQA scratch dropped on stage %d (free=%.2f GiB < experts=%.2f GiB + reserve=%.0f MiB); MQA overlap stays off\n",
                                 s, (double)free_b / (1024.0 * 1024.0 * 1024.0),
                                 (double)experts_all / (1024.0 * 1024.0 * 1024.0),
                                 (double)reserve / (1024.0 * 1024.0));
                }
            }
        }
        if (!switch_stage(0, err)) return false;
        base_ptrs = stages[0].ptrs;

        vram_slots = 0;
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            size_t free_vram = 0, total_vram = 0;
            M5_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] Stage %d free VRAM before expert cache: %.2f GiB\n",
                             s, (double)free_vram / (1024.0 * 1024.0 * 1024.0));
            }
            size_t headroom = (size_t)(opts.vram_headroom_gb * (1024.0 * 1024.0 * 1024.0));
            // In 2-GPU mode, allow tighter headroom (256 MiB) if needed to reach 100% VRAM residency at T=2048!
            if (n_stages == 2 && headroom > (256ull << 20)) headroom = (256ull << 20);
            size_t target_cache = (opts.vram_cache_gb > 0.0)
                ? (size_t)(opts.vram_cache_gb * (1024.0 * 1024.0 * 1024.0))
                : (free_vram > headroom ? free_vram - headroom : 0);
            if (free_vram > (256ull << 20) && target_cache > free_vram - (256ull << 20)) {
                target_cache = free_vram - (256ull << 20);
            }
            int stage_total_exp = stage_moe_layers[s] * NE;
            int s_slots = (int)std::min<size_t>(target_cache / expert_bytes, (size_t)stage_total_exp);
            stages[s].vram_slots = s_slots;
            if (s_slots > 0) {
                if (!gpu_alloc(d_expert_cache, (size_t)s_slots * expert_bytes, err)) return false;
                stage_mem[s].expert += (size_t)s_slots * expert_bytes;
            }
            if (!gpu_alloc(d_slot_of, (size_t)total_experts, err)) return false;
            if (!gpu_alloc(d_hits, (size_t)total_experts, err, true)) return false;
            {
                size_t fb = 0, tb = 0;
                M5_CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
                if (opts.verbose) {
                    std::fprintf(stderr, "[mistral5] Stage %d free VRAM after expert cache: %.2f GiB\n",
                                 s, (double)fb / (1024.0 * 1024.0 * 1024.0));
                }
            }
            save_stage_state(s);
            vram_slots += s_slots;
            if (s == 0 && n_stages == 2) {
                if (!try_split_lm_head_after_stage0(err)) return false;
            }
            if (n_stages == 2 && opts.verbose) {
                std::fprintf(stderr, "[mistral5] Stage %d (GPU %d) Expert Cache: %.2f GiB (%d/%d = %.1f%%)\n",
                             s, stages[s].gpu_id, (double)((size_t)s_slots * expert_bytes) / (1024.0 * 1024.0 * 1024.0),
                             s_slots, stage_total_exp, 100.0 * s_slots / std::max(1, stage_total_exp));
            }
        }
        if (!switch_stage(0, err)) return false;
        ram_slots = total_experts - vram_slots;

        // Issue #55: Allocate d_pp_stage only on stages with RAM overflow (saves 102 MiB/GPU when 100% VRAM-resident!)
        const int n_pp_bufs_alloc = (n_stages == 2) ? 1 : kPpStageBufs;
        for (int s = 0; s < n_stages; ++s) {
            const int stage_total_exp = stage_moe_layers[s] * NE;
            if (stages[s].vram_slots < stage_total_exp) {
                if (!switch_stage(s, err)) return false;
                for (int b = 0; b < n_pp_bufs_alloc; ++b) {
                    if (!gpu_alloc(d_pp_stage[b], (size_t)kPpStageSlots * expert_bytes, err)) return false;
                }
                save_stage_state(s);
            }
        }
        // Issue #55: Deferred draft-only quantized LMHead on Stage (n_stages - 1) ONLY if 100% experts fit in VRAM.
        // Prefer MXFP4 SOA (428 MiB, ~3.7x less HBM2 traffic than FP16) when it fits the headroom; fall back to INT8
        // (769 MiB) only when MXFP4 is unavailable or does not fit but INT8 does. Draft-only => verified output exact.
        // Issue #128: only reserve it when something actually consumes it: an MTP layer is loaded (draft path)
        // or --target-lmhead-mx opts into the approximate MXFP4 target head. Loading with --no-mtp therefore
        // avoids the 408/768 MiB draft-only head entirely while leaving default MTP behavior unchanged.
        const bool need_draft_lmhead = mtp.loaded;
        if (ram_slots == 0 && d_lm_head != nullptr && (need_draft_lmhead || opts.target_lmhead_mx)) {
            if (!switch_stage(n_stages - 1, err)) return false;
            const size_t lm_i8_bytes = (size_t)cfg.vocab_size * (size_t)E * sizeof(int8_t);
            const size_t mx_blocks = (size_t)cfg.vocab_size * (size_t)(E / 32);
            const size_t lm_mx_bytes = mx_blocks * 16ull + mx_blocks; // quants + scales
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            const bool allow_mx = opts.target_lmhead_mx || (need_draft_lmhead && (opts.draft_lmhead == 0 || opts.draft_lmhead == 3));
            const bool allow_i8 = need_draft_lmhead && (opts.draft_lmhead == 0 || opts.draft_lmhead == 2);
            const bool need_mx = allow_mx || opts.target_lmhead_mx;
            if (need_mx && opts.mxfp4_split_half == false && (E & 31) == 0 && free_b > lm_mx_bytes + (40ull << 20)) {
                if (gpu_alloc(d_lm_head_mx, lm_mx_bytes, err)) {
                    stage_mem[active_stage].draft += lm_mx_bytes;
                    if (lm_split_V > 0 && d_lm_head_hi != nullptr) {
                        const uint64_t bpr = (uint64_t)(E / 32);
                        const uint64_t lo_blocks = (uint64_t)lm_split_V * bpr;
                        const uint64_t hi_blocks = (uint64_t)(cfg.vocab_size - lm_split_V) * bpr;
                        kernels::fp16_to_mxfp4_soa_kernel<<<(uint32_t)((lo_blocks + 255ull) / 256ull), 256u, 0, stream>>>(
                            d_lm_head_mx, d_lm_head, lo_blocks, 0ull, mx_blocks);
                        kernels::fp16_to_mxfp4_soa_kernel<<<(uint32_t)((hi_blocks + 255ull) / 256ull), 256u, 0, stream>>>(
                            d_lm_head_mx, d_lm_head_hi, hi_blocks, lo_blocks, mx_blocks);
                    } else {
                        kernels::fp16_to_mxfp4_soa_kernel<<<(uint32_t)((mx_blocks + 255ull) / 256ull), 256u, 0, stream>>>(
                            d_lm_head_mx, d_lm_head, mx_blocks, 0ull, mx_blocks);
                    }
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (opts.verbose) {
                        std::fprintf(stderr, "[mistral5] LMHead: MXFP4 SOA (%.0f MiB, HBM traffic 3.7x lower than FP16; free=%.0f MiB; %s)\n",
                                     (double)lm_mx_bytes / (1024.0 * 1024.0), (double)free_b / (1024.0 * 1024.0),
                                     opts.target_lmhead_mx ? "TARGET APPROXIMATE" : "draft-only, target FP16 exact");
                    }
                }
            } else if (allow_i8 && free_b > lm_i8_bytes + (64ull << 20)) {
                const bool i8_ok = gpu_alloc(d_lm_head_i8, (size_t)cfg.vocab_size * E, err);
                if (i8_ok) stage_mem[active_stage].draft += lm_i8_bytes;
                if (i8_ok && gpu_alloc(d_lm_head_scale, (size_t)cfg.vocab_size, err)) {
                    stage_mem[active_stage].draft += (size_t)cfg.vocab_size * sizeof(float);
                    if (lm_split_V > 0 && d_lm_head_hi != nullptr) {
                        const int v_lo = lm_split_V, v_hi = cfg.vocab_size - v_lo;
                        kernels::fp16_to_int8_rowwise_kernel<<<(uint32_t)v_lo, 256, 0, stream>>>(
                            d_lm_head_i8, d_lm_head_scale, d_lm_head, (uint32_t)v_lo, (uint32_t)E);
                        kernels::fp16_to_int8_rowwise_kernel<<<(uint32_t)v_hi, 256, 0, stream>>>(
                            d_lm_head_i8 + (size_t)v_lo * (size_t)E, d_lm_head_scale + v_lo,
                            d_lm_head_hi, (uint32_t)v_hi, (uint32_t)E);
                    } else {
                        kernels::fp16_to_int8_rowwise_kernel<<<(uint32_t)cfg.vocab_size, 256, 0, stream>>>(
                            d_lm_head_i8, d_lm_head_scale, d_lm_head, (uint32_t)cfg.vocab_size, (uint32_t)E);
                    }
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (opts.verbose) {
                        std::fprintf(stderr, "[mistral5] MTP draft LMHead: INT8 (%.0f MiB; free=%.0f MiB)\n",
                                     (double)lm_i8_bytes / (1024.0 * 1024.0), (double)free_b / (1024.0 * 1024.0));
                    }
                }
            } else if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] MTP draft LMHead: FP16 (free=%.0f MiB too small for quantized draft head)\n",
                             (double)free_b / (1024.0 * 1024.0));
            }
        }

        if (!switch_stage(0, err)) return false;

        stats.vram_expert_cache_bytes = (size_t)vram_slots * expert_bytes;
        stats.vram_expert_slots = vram_slots;
        stats.total_experts = total_experts;
        stats.ram_expert_bytes = (size_t)ram_slots * expert_bytes;

        if (stats.ram_expert_bytes > (38ull << 30)) {
            err = "Refusing Host RAM expert arena > 38 GiB (got " +
                  std::to_string(stats.ram_expert_bytes >> 30) + " GiB); check V100 free VRAM.";
            return false;
        }
        // Phase-Split tail backup only needed in single-GPU mode when experts overflow to Host RAM
        phase_backup_cap = (n_stages == 1 && ram_slots > 0) ? std::min(vram_slots / 3, 1200) : 0;
        // Issue #45/#147: SOA layout for VRAM-resident MXFP4 experts. Decided before loading so
        // the host packer can emit SOA bytes directly (RAM/CPU experts stay AOS).
        mxfp4_soa_enabled = ((ram_slots == 0 || (n_stages == 2 && phase_backup_cap == 0)) && !opts.mxfp4_split_half);
        phase_tail_owner.assign((size_t)phase_backup_cap, {-1, -1});
        phase_slot_free.assign((size_t)phase_backup_cap, 0);
        h_ram_experts.ensure((size_t)(ram_slots + phase_backup_cap) * expert_bytes);
        h_slot_of.assign((size_t)n_moe_total, std::vector<int32_t>((size_t)NE, -1));
        h_ram_slot_of.assign((size_t)n_moe_total, std::vector<int32_t>((size_t)NE, -1));

        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] Loading %d MXFP4 experts (%s)...\n",
                         total_experts, n_stages == 2 ? "2x GPU Layer-Split + Host RAM" : "V100 + Host RAM");
        }

        // Issue #16: 4-thread parallel MXFP4 packing + double-buffered pinned cudaMemcpyAsync into GPU(s) & Host RAM!
        int next_vram_slot_s[2] = {0, 0};
        int stage_layer_seen[2] = {0, 0};
        int next_ram_slot = 0;
        int base_per_layer_s[2] = {
            stages[0].vram_slots / std::max(1, stage_moe_layers[0]),
            (n_stages == 2) ? (stages[1].vram_slots / std::max(1, stage_moe_layers[1])) : 0
        };
        int extra_layers_s[2] = {
            stages[0].vram_slots % std::max(1, stage_moe_layers[0]),
            (n_stages == 2) ? (stages[1].vram_slots % std::max(1, stage_moe_layers[1])) : 0
        };
        const int load_threads = std::max(1, cpu_pool->num_threads());
        int load_pp_seq[2] = {0, 0};
        bool load_pp_pending[2][2] = {{false, false}, {false, false}};
        const uint64_t mxfp4_w1_blks = (uint64_t)FE * (uint64_t)(LD >> 5);
        const uint64_t mxfp4_w2_blks = (uint64_t)LD * (uint64_t)(FE >> 5);
        std::vector<std::unique_ptr<uint8_t[]>> gguf_soa_tmp;
        if (use_gguf && mxfp4_soa_enabled && vram_slots > 0) {
            gguf_soa_tmp.resize((size_t)load_threads);
            for (auto& p : gguf_soa_tmp) p.reset(new uint8_t[expert_bytes]);
        }

        auto load_moe_layer_experts = [&](int m, const std::string& lp) -> bool {
            const int stg = moe_stage[(size_t)m];
            if (!switch_stage(stg, err)) return false;
            const int lidx = stage_layer_seen[stg]++;
            const int layer_vram = base_per_layer_s[stg] + (lidx < extra_layers_s[stg] ? 1 : 0);
            struct ExpPtrs {
                const uint8_t* w1 = nullptr; const uint8_t* s1 = nullptr;
                const uint8_t* w2 = nullptr; const uint8_t* s2 = nullptr;
                const GgufTensorEntry* gguf_packed = nullptr;
            };
            std::vector<ExpPtrs> ptrs((size_t)NE);
            for (int e = 0; e < NE; ++e) {
                std::string ep = lp + ".experts." + std::to_string(e);
                if (use_gguf) {
                    const GgufTensorEntry* ge = gguf_reader.find(ep + ".packed");
                    if (!ge || ge->nbytes != expert_bytes) { err = "missing GGUF expert: " + ep + ".packed"; return false; }
                    ptrs[(size_t)e].gguf_packed = ge;
                } else {
                    const TensorEntry* w1_te = st.find(ep + ".w1.weight");
                    const TensorEntry* s1_te = st.find(ep + ".w1.weight_scale");
                    const TensorEntry* w2_te = st.find(ep + ".w2.weight");
                    const TensorEntry* s2_te = st.find(ep + ".w2.weight_scale");
                    if (!w1_te || !s1_te || !w2_te || !s2_te) {
                        err = "missing MXFP4 expert tensor: " + ep;
                        return false;
                    }
                    const bool shapes_ok =
                        shape_is(*w1_te, {(int64_t)FE, (int64_t)(LD / 2)}) &&
                        shape_is(*s1_te, {(int64_t)FE, (int64_t)(LD / 32)}) &&
                        shape_is(*w2_te, {(int64_t)LD, (int64_t)(FE / 2)}) &&
                        shape_is(*s2_te, {(int64_t)LD, (int64_t)(FE / 32)});
                    const bool sizes_ok =
                        w1_te->nbytes == (size_t)FE * (size_t)(LD / 2) &&
                        s1_te->nbytes == (size_t)FE * (size_t)(LD / 32) &&
                        w2_te->nbytes == (size_t)LD * (size_t)(FE / 2) &&
                        s2_te->nbytes == (size_t)LD * (size_t)(FE / 32);
                    const bool dtypes_ok =
                        (w1_te->dtype == "U8" || w1_te->dtype == "I8") &&
                        (s1_te->dtype == "U8" || s1_te->dtype == "I8") &&
                        (w2_te->dtype == "U8" || w2_te->dtype == "I8") &&
                        (s2_te->dtype == "U8" || s2_te->dtype == "I8");
                    if (!shapes_ok || !sizes_ok || !dtypes_ok) {
                        err = "invalid MXFP4 expert tensor shape/size/type: " + ep;
                        return false;
                    }
                    ptrs[(size_t)e] = {st.ptr(*w1_te), st.ptr(*s1_te), st.ptr(*w2_te), st.ptr(*s2_te), nullptr};
                }
            }

            // 1. Parallel pack/pread + double-buffered pinned H2D for VRAM experts (overlaps CPU/disk with PCIe DMA!)
            int n_waves = (layer_vram + kPpStageSlots - 1) / kPpStageSlots;
            for (int w = 0; w < n_waves; ++w) {
                int e0 = w * kPpStageSlots;
                int e1 = std::min(layer_vram, e0 + kPpStageSlots);
                int cnt = e1 - e0;
                const int b = load_pp_seq[stg] & 1;
                ++load_pp_seq[stg];
                if (load_pp_pending[stg][b]) {
                    M5_CUDA_CHECK(cudaEventSynchronize(ev_pp_copy[b]));
                    load_pp_pending[stg][b] = false;
                }
                uint8_t* h_dst = h_pp_stage_pin[b];
                std::atomic<bool> io_ok{true};
                dense_loader->pool.run(load_threads, [&](int tid) {
                    for (int i = tid; i < cnt; i += load_threads) {
                        int e = e0 + i;
                        uint8_t* dst = h_dst + (size_t)i * expert_bytes;
                        if (use_gguf) {
                            if (mxfp4_soa_enabled) {
                                uint8_t* tmp = gguf_soa_tmp[(size_t)tid].get();
                                if (!gguf_reader.read_tensor(*ptrs[(size_t)e].gguf_packed, tmp)) {
                                    io_ok.store(false);
                                    return;
                                }
                                aos_to_soa_mxfp4_host(dst, tmp, mxfp4_w1_blks);
                                aos_to_soa_mxfp4_host(dst + w1_bytes, tmp + w1_bytes, mxfp4_w2_blks);
                            } else if (!gguf_reader.read_tensor(*ptrs[(size_t)e].gguf_packed, dst)) {
                                io_ok.store(false);
                                return;
                            }
                        } else if (mxfp4_soa_enabled) {
                            pack_mxfp4_matrix_soa(dst, ptrs[(size_t)e].w1, ptrs[(size_t)e].s1, FE, LD);
                            pack_mxfp4_matrix_soa(dst + w1_bytes, ptrs[(size_t)e].w2, ptrs[(size_t)e].s2, LD, FE);
                        } else {
                            pack_mxfp4_matrix(dst, ptrs[(size_t)e].w1, ptrs[(size_t)e].s1, FE, LD);
                            pack_mxfp4_matrix(dst + w1_bytes, ptrs[(size_t)e].w2, ptrs[(size_t)e].s2, LD, FE);
                        }
                    }
                });
                if (!io_ok.load()) { err = "GGUF read_tensor failed for VRAM experts layer " + std::to_string(m); return false; }
                int slot0 = next_vram_slot_s[stg];
                const int tail_start = stages[stg].vram_slots - phase_backup_cap;
                for (int i = 0; i < cnt; ++i) {
                    int s = next_vram_slot_s[stg]++;
                    h_slot_of[(size_t)m][(size_t)(e0 + i)] = s;
                    if (phase_backup_cap > 0 && stg == 0 && s >= tail_start) {
                        int ti = s - tail_start;
                        phase_tail_owner[(size_t)ti] = {m, e0 + i};
                        std::memcpy(h_ram_experts.data() + (size_t)(ram_slots + ti) * expert_bytes,
                                    h_dst + (size_t)i * expert_bytes, expert_bytes);
                    }
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(d_expert_cache + (size_t)slot0 * expert_bytes,
                                              h_dst, (size_t)cnt * expert_bytes,
                                              cudaMemcpyHostToDevice, copy_stream));
                M5_CUDA_CHECK(cudaEventRecord(ev_pp_copy[b], copy_stream));
                load_pp_pending[stg][b] = true;
            }

            // 2. Parallel pack/pread RAM experts directly into h_ram_experts (overlaps with last VRAM PCIe wave!)
            int ram_cnt = NE - layer_vram;
            if (ram_cnt > 0) {
                int rslot0 = next_ram_slot;
                for (int i = 0; i < ram_cnt; ++i) h_ram_slot_of[(size_t)m][(size_t)(layer_vram + i)] = next_ram_slot++;
                std::atomic<bool> io_ok{true};
                dense_loader->pool.run(load_threads, [&](int tid) {
                    for (int i = tid; i < ram_cnt; i += load_threads) {
                        int e = layer_vram + i;
                        uint8_t* dst = h_ram_experts.data() + (size_t)(rslot0 + i) * expert_bytes;
                        if (use_gguf) {
                            if (!gguf_reader.read_tensor(*ptrs[(size_t)e].gguf_packed, dst)) {
                                io_ok.store(false);
                                return;
                            }
                        } else {
                            pack_mxfp4_matrix(dst, ptrs[(size_t)e].w1, ptrs[(size_t)e].s1, FE, LD);
                            pack_mxfp4_matrix(dst + w1_bytes, ptrs[(size_t)e].w2, ptrs[(size_t)e].s2, LD, FE);
                        }
                    }
                });
                if (!io_ok.load()) { err = "GGUF read_tensor failed for RAM experts layer " + std::to_string(m); return false; }
            }
            return true;
        };

        for (const auto& spec : cfg.blocks) {
            if (spec.ffn != 'E') continue;
            if (!load_moe_layer_experts(spec.moe_idx, "layers." + std::to_string(spec.safetensors_layer))) return false;
        }
        if (mtp.loaded) {
            if (!load_moe_layer_experts(mtp.moe_idx, "mtp_layers.0")) return false;
        }
        // Finish all pipelined expert H2D transfers once at the end of loading (not per layer).
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        }
        if (!switch_stage(0, err)) return false;
        dense_loader.reset();

        // Issue #121: the host MoE staging buffers are only needed during expert loading and when
        // a stage has RAM-expert overflow. Release the unused ones now (2-GPU keeps 1 of 2 per
        // overflow stage; when everything fits in VRAM all buffers are unused after load).
        {
            const int prev_active = active_stage;
            for (int s = 0; s < n_stages; ++s) {
                const int stage_total_exp = stage_moe_layers[s] * NE;
                int keep = 0;
                if (n_stages == 2) keep = (stages[s].vram_slots < stage_total_exp) ? 1 : 0;
                else keep = (ram_slots > 0) ? kPpStageBufs : 0;
                if (keep >= kPpStageBufs) continue;
                if (!switch_stage(s, err)) return false;
                M5_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
                for (int b = keep; b < kPpStageBufs; ++b) {
                    uint8_t* raw = h_pp_stage_pin[b];
                    if (!raw) continue;
                    auto it = std::find_if(pinned_allocs.begin(), pinned_allocs.end(),
                                           [&](const PinnedAlloc& a) { return a.ptr == raw; });
                    if (it != pinned_allocs.end()) pinned_allocs.erase(it);
                    M5_CUDA_CHECK(cudaFreeHost(raw));
                    h_pp_stage_pin[b] = nullptr;
                    stages[s].h_pp_stage_pin[b] = nullptr;
                }
                save_stage_state(s);
            }
            if (active_stage != prev_active) {
                if (!switch_stage(prev_active, err)) return false;
            }
        }
        if (!switch_stage(0, err)) return false;

        // Drop page cache once after every weight has been consumed (never per MoE layer:
        // per-layer DONTNEED discarded readahead pages needed by the following layers).
        // Keep the mmap range backing the zero-copy tok_embeddings reference out of DONTNEED,
        // and release all other safetensors shards after load.
        if (use_gguf) {
            if (tok_embd_mapped) gguf_reader.advise_dontneed_excluding(tok_embd_file_offset, tok_embd_nbytes);
            else gguf_reader.advise_dontneed();
        } else if (tok_embd_mapped && tok_embd_shard >= 0) {
            st.advise_dontneed_excluding(tok_embd_shard, tok_embd_file_offset, tok_embd_nbytes);
            st.retain_shard(tok_embd_shard);
        } else {
            st.advise_dontneed();
            st.close();
        }

        // Load-time SOA (Issue #45) is emitted directly by the host packer above (#147):
        // VRAM experts in d_expert_cache are already SOA (enabling #51 m8n8k4 + #52 GPU Zero-Sync),
        // while staged RAM experts and CPU decode keep AOS format.

        // Upload residency table d_slot_of [n_moe_total * NE] to each stage.
        std::vector<int32_t> flat_slots((size_t)total_experts);
        for (int m = 0; m < n_moe_total; ++m) {
            std::memcpy(flat_slots.data() + (size_t)m * NE, h_slot_of[(size_t)m].data(), (size_t)NE * sizeof(int32_t));
        }
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaMemcpy(d_slot_of, flat_slots.data(), (size_t)total_experts * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (!switch_stage(0, err)) return false;

        // Register a ~5.6 GiB prefix of h_ram_experts as pinned host memory (within ulimit -l = 8 GiB)
        // so those cold experts DMA directly on copy_stream without CPU memcpy!
        pinned_ram_slots = 0;
        ram_registered = false;
        if (ram_slots > 0) {
            int try_slots = std::min(ram_slots, 1800);
            cudaError_t reg_err = cudaHostRegister(h_ram_experts.data(), (size_t)try_slots * expert_bytes, cudaHostRegisterDefault);
            if (reg_err == cudaSuccess) {
                pinned_ram_slots = try_slots;
                ram_registered = true;
            } else {
                cudaGetLastError();
            }
        }
        if (opts.verbose && ram_registered) {
            std::fprintf(stderr, "[mistral5] Pinned %d/%d Host RAM experts (%.2f GiB) for zero-copy PCIe DMA; Phase-Split backup=%d tail slots.\n",
                         pinned_ram_slots, ram_slots, (double)((size_t)pinned_ram_slots * expert_bytes) / (1024.0 * 1024.0 * 1024.0),
                         phase_backup_cap);
        }
        if (opts.verbose) {
            // Issue #148: report actual persistent allocations (per GPU + category) after load-time
            // staging buffers have been released and the RAM-expert prefix registration resolved.
            Mistral5Stats mem_s = stats;
            fill_derived_stats(mem_s);
            const double gb = 1024.0 * 1024.0 * 1024.0;
            const double mb = 1024.0 * 1024.0;
            for (int s = 0; s < n_stages; ++s) {
                const auto& sm = stage_mem[s];
                std::fprintf(stderr,
                    "[mistral5] Memory plan Stage %d (GPU %d): total=%.2f GiB | Dense+LMHead=%.2f GiB | "
                    "KV+State=%.2f GiB | ExpertCache=%.2f GiB | Workspace=%.2f GiB | DraftLMHead=%.2f GiB | "
                    "LMSplit=%.2f GiB | OnDemandVision=%.2f GiB\n",
                    s, stages[s].gpu_id, (double)sm.total / gb,
                    (double)sm.dense / gb, (double)sm.kv / gb, (double)sm.expert / gb,
                    (double)stage_workspace_bytes(s) / gb, (double)sm.draft / gb,
                    (double)sm.lm_split / gb, (double)sm.vision / gb);
            }
            std::fprintf(stderr,
                "[mistral5] Memory plan: GPU total=%.2f GiB | Host RAM Experts=%.2f GiB (%d) | "
                "Pinned host=%.2f GiB (checkpoints=%.2f GiB, pinned RAM experts=%.2f GiB) | "
                "Vision temp max=%.1f MiB\n",
                (double)mem_s.vram_total_bytes / gb,
                (double)mem_s.ram_expert_bytes / gb, ram_slots,
                (double)mem_s.pinned_host_bytes / gb,
                (double)mem_s.pinned_host_checkpoint_bytes / gb,
                (double)mem_s.pinned_host_ram_expert_bytes / gb,
                (double)vision_temp_max_bytes() / mb);
        }

        // Warmup cuBLAS Tensor Core GEMM on each stage so first prefill doesn't pay lazy JIT latency.
        if (!blocks.empty() && blocks[0].gdp.wq) {
            if (!switch_stage(0, err)) return false;
            M5_CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)4 * E * sizeof(float), stream));
            if (!linear_fp16(d_q, blocks[0].gdp.wq, d_x, 4, QK_DIM, E, err)) return false;
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (n_stages > 1 && d_lm_head) {
            if (!switch_stage(n_stages - 1, err)) return false;
            M5_CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)4 * E * sizeof(float), stream));
            if (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr) {
                if (!run_split_lm_full_logits(d_x, 1, err)) return false;
            } else if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) {
                return false;
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!switch_stage(0, err)) return false;
        }

        // Pre-capture the decode CUDA graphs (MTP verify T=2..4 + MTP draft) once at load time
        // instead of paying lazy capture/instantiate on the first decode iterations (counted in decode_ms!).
        if (opts.use_cuda_graph && opts.enable_mtp && mtp.loaded && ram_slots == 0) {
            const int warm_pos = cfg.dsa_top_k + 16;
            const int maxT = std::min(DecodeGraphs::kMaxVerifyT, mtp_max_verify);
            if (warm_pos + maxT <= opts.max_ctx) {
                auto saved_stats = stats;
                pos = warm_pos;
                mtp_pos = warm_pos;
                int32_t dummy_toks[4] = {0, 0, 0, 0};
                int32_t dummy_draft[3] = {0, 0, 0};
                prewarm_mode = true;
                for (int T = 2; T <= maxT; ++T) {
                    kernels::MtpVerifyResult vres{};
                    if (!forward_chunk(dummy_toks, T, false, nullptr, err, nullptr, 0, nullptr,
                                       /*save_gdp_snap=*/true, /*all_logits_argmax=*/false, nullptr,
                                       /*save_mtp_h=*/true, nullptr, &vres, dummy_draft, nullptr, false,
                                       0.0f, 0.0f, 0)) { prewarm_mode = false; return false; }
                }
                prewarm_mode = false;
                if (!switch_stage(n_stages - 1, err)) return false;
                M5_CUDA_CHECK(cudaMemsetAsync(d_mtp_h, 0, (size_t)cfg.dim * sizeof(float), stream));
                M5_CUDA_CHECK(cudaMemsetAsync(d_mtp_h_next, 0, (size_t)cfg.dim * sizeof(float), stream));
                int32_t draft_tok = 0;
                float draft_conf = 0.0f;
                if (!mtp_forward(dummy_toks, d_mtp_h, 1, warm_pos, /*compute_next_tok=*/true,
                                 d_mtp_h_next, &draft_tok, err, nullptr, &draft_conf)) return false;
                stats = saved_stats;
                reset();
                if (opts.verbose) {
                    std::fprintf(stderr, "[mistral5] Decode CUDA graphs pre-warmed (MTP verify T=2..%d + MTP draft).\n", maxT);
                }
            } else if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] Skipping decode CUDA graph prewarm (max_ctx=%d < warm_pos=%d + maxT=%d).\n",
                             opts.max_ctx, warm_pos, maxT);
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        if (opts.verbose) {
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (n_stages > 1) {
                std::fprintf(stderr, "[mistral5] Loaded in %.2fs. Ready on 2-GPU Layer-Split GPU %d+%d (split_block=%d P2P=%s) [MTP=%s Vision=%s Graph=%s].\n",
                             sec, stages[0].gpu_id, stages[1].gpu_id, split_block,
                             p2p_ok ? "ON" : "host-bounce",
                             mtp.loaded ? "ON" : "OFF",
                             vision.loaded ? "ON" : "OFF",
                             opts.use_cuda_graph ? "ON" : "OFF");
            } else {
                std::fprintf(stderr, "[mistral5] Loaded in %.2fs. Ready on GPU %d (V100) [MTP=%s Vision=%s Graph=%s].\n",
                             sec, opts.gpu_id,
                             mtp.loaded ? "ON" : "OFF",
                             vision.loaded ? "ON" : "OFF",
                             opts.use_cuda_graph ? "ON" : "OFF");
            }
        }
        return true;
    }

    void reset() {
        std::string dummy_err;
        flush_pending_checkpoint(false, dummy_err);
        maybe_release_vision_workspace(false);
        if (handoff_stream) {
            cudaSetDevice(stages[0].gpu_id);
            cudaStreamSynchronize(handoff_stream);
            cudaSetDevice(stages[active_stage].gpu_id);
        }
        prefill_pipe_chunk = 0;
        dR_cur_buf = 0;
        dR_async_chunk = false;
        for (int p = 0; p < 2; ++p) {
            hbuf_stage0_used[p] = false;
            hbuf_stage1_used[p] = false;
        }
        pos = 0;
        pos_pub.store(0, std::memory_order_relaxed);
        mtp_pos = 0;
        prefix_valid = false;
        prefix_tokens.clear();
        prefix_ckpts.clear();
        last_ckpt_pos = 0;
        last_prompt_logits.clear();
        last_prompt_len = -1;
        stage1_r_busy = false;
        for (int i = 0; i < kMainEmbRing; ++i) emb_buf_busy[i] = false;
        for (int i = 0; i < kMtpEmbRing; ++i) mtp_emb_busy[i] = false;
        emb_host_busy = false;
        mtp_host_busy = false;
        if (tp2) {
            tp2->reset();
            return;
        }
        // KV / DSA indexer caches need no clearing: every position [0, pos) is written by the current
        // prefill/decode before causal attention can read it (positions >= seq_len are never read).
        for (int s = 0; s < n_stages; ++s) {
            if (gdp_live_total[s] == 0 || gdp_live_base[s] == nullptr) continue;
            switch_stage(s, dummy_err);
            cudaMemsetAsync(gdp_live_base[s], 0, gdp_live_total[s] * sizeof(float), stream);
        }
        for (int s = 0; s < n_stages; ++s) {
            switch_stage(s, dummy_err);
            if (d_verify_state) kernels::verify_init_kernel<<<1, 1, 0, stream>>>(d_verify_state);
            cudaStreamSynchronize(stream);
        }
        switch_stage(0, dummy_err);
    }

    // Helper: capture a CUDA graph exec from a lambda emitting work on `stream`, then launch it once.
    template <typename Fn>
    bool capture_and_launch(cudaGraphExec_t& exec, Fn&& fn, std::string& err) {
        M5_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool ok = fn();
        cudaGraph_t graph = nullptr;
        cudaError_t ce = cudaStreamEndCapture(stream, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess) {
            err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess) {
            err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ie);
            return false;
        }
        M5_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        return true;
    }

    // Issue #124: snapshot VRAM is only needed when MTP speculative verification actually saves GDP state.
    // Allocating here (instead of unconditionally at load) saves ~2.83 MiB/GDP layer for non-MTP runs.
    bool ensure_gdp_snapshots(std::string& err) {
        if (gdp_snap_ready) return true;
        if (!mtp.loaded || cfg.n_gdp_layers <= 0) { gdp_snap_ready = true; return true; }
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        const size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t qh_el = (size_t)ht * QK_DIM;
        const size_t kh_el = (size_t)ht * NH * QK_DIM;
        const int snap_count = std::max(1, cfg.mtp_depth);
        const int prev_stage = active_stage;
        size_t stage_snap_bytes[2] = {0, 0};
        for (int s = 0; s < n_stages; ++s) {
            if (gdp_live_total[s] == 0) continue;
            if (!switch_stage(s, err)) return false;
            if (!gpu_alloc(gdp_snap_base[s], (size_t)snap_count * gdp_live_total[s], err, false)) return false;
            stage_snap_bytes[s] = (size_t)snap_count * gdp_live_total[s] * sizeof(float);
        }
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            const int s = gdp_stage[(size_t)i];
            float* base = gdp_snap_base[s] + gdp_layer_off[(size_t)i];
            gdp_S_snap[(size_t)i] = base;
            gdp_q_hist_snap[(size_t)i] = base + s_el;
            gdp_k_hist_snap[(size_t)i] = base + s_el + qh_el;
            gdp_v_hist_snap[(size_t)i] = base + s_el + qh_el + kh_el;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            for (int s = 0; s < n_stages; ++s) {
                stage_mem[s].kv += stage_snap_bytes[s];
                stats.vram_kv_state_bytes += stage_snap_bytes[s];
            }
        }
        gdp_snap_ready = true;
        // Verify graphs captured during load-time prewarm embedded the null snapshot pointers; drop
        // them so the next actual verify captures with the real snapshot buffers.
        decode_graphs.destroy_verify();
        if (active_stage != prev_stage) {
            if (!switch_stage(prev_stage, err)) return false;
        }
        return true;
    }

    bool restore_gdp_snapshot(int snap_idx, std::string& err) {
        if (tp2) return tp2->restore_gdp_snapshot(snap_idx, err);
        for (int s = 0; s < n_stages; ++s) {
            if (gdp_live_total[s] == 0 || gdp_live_base[s] == nullptr || gdp_snap_base[s] == nullptr) continue;
            if (!switch_stage(s, err)) return false;
            const size_t bytes = gdp_live_total[s] * sizeof(float);
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_live_base[s],
                                          gdp_snap_base[s] + (size_t)snap_idx * gdp_live_total[s],
                                          bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (!switch_stage(n_stages - 1, err)) return false;
        return true;
    }

    // Issue #139: lazy/demand restore of slab-borrowed tail experts. enter_prefill_slab marks the
    // borrowed owners as RAM (backup copy in h_ram_experts[ram_slots+ti]) and the tail slots free.
    // exit_prefill_slab leaves them RAM-mapped; each expert is copied back to its designated tail
    // slot only when a router actually selects it.
    bool sync_slot_table(std::string& err) {
        std::vector<int32_t> flat((size_t)n_moe_total * cfg.n_experts);
        for (int m = 0; m < n_moe_total; ++m) {
            std::memcpy(flat.data() + (size_t)m * cfg.n_experts,
                        h_slot_of[(size_t)m].data(), (size_t)cfg.n_experts * sizeof(int32_t));
        }
        M5_CUDA_CHECK(cudaMemcpy(d_slot_of, flat.data(), flat.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice));
        return true;
    }

    bool try_restore_phase_expert(int mi, int e, bool& restored, std::string& err) {
        restored = false;
        // While a slab is active the borrowed tail slots are live activation workspace: never
        // restore into them during prefill; only demand-restore after exit_prefill_slab.
        if (phase_backup_cap <= 0 || n_stages > 1 || phase_borrowed > 0) return true;
        if (mi < 0 || mi >= n_moe_total || e < 0 || e >= cfg.n_experts) return true;
        if (h_slot_of[(size_t)mi][(size_t)e] >= 0) return true;
        const int rslot = h_ram_slot_of[(size_t)mi][(size_t)e];
        if (rslot < ram_slots || rslot >= ram_slots + phase_backup_cap) return true;
        const int ti = rslot - ram_slots;
        if (ti < 0 || ti >= (int)phase_slot_free.size() || !phase_slot_free[(size_t)ti]) return true;
        const int tail_start = vram_slots - phase_backup_cap;
        const int vslot = tail_start + ti;
        const auto ts0 = std::chrono::steady_clock::now();
        M5_CUDA_CHECK(cudaMemcpy(d_expert_cache + (size_t)vslot * expert_bytes,
                                 h_ram_experts.data() + (size_t)rslot * expert_bytes,
                                 expert_bytes, cudaMemcpyHostToDevice));
        if (slab_stats) {
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - ts0).count();
            std::fprintf(stderr, "[slab] demand_restore slot=%d expert=%d/%d bytes=%zu us=%.1f\n",
                         vslot, mi, e, expert_bytes, us);
        }
        phase_slot_free[(size_t)ti] = 0;
        h_slot_of[(size_t)mi][(size_t)e] = vslot;
        h_ram_slot_of[(size_t)mi][(size_t)e] = -1;
        restored = true;
        return true;
    }

    bool restore_all_free_phase_slots(std::string& err) {
        if (phase_backup_cap <= 0 || phase_borrowed > 0) return true;
        bool any = false;
        const int tail_start = vram_slots - phase_backup_cap;
        for (int ti = 0; ti < phase_backup_cap; ++ti) {
            if (!phase_slot_free[(size_t)ti]) continue;
            auto [mi, e] = phase_tail_owner[(size_t)ti];
            if (mi < 0 || e < 0) { phase_slot_free[(size_t)ti] = 0; any = true; continue; }
            const int rslot = ram_slots + ti;
            const int vslot = tail_start + ti;
            if (h_ram_slot_of[(size_t)mi][(size_t)e] != rslot || h_slot_of[(size_t)mi][(size_t)e] >= 0) {
                phase_slot_free[(size_t)ti] = 0;
                continue;
            }
            M5_CUDA_CHECK(cudaMemcpy(d_expert_cache + (size_t)vslot * expert_bytes,
                                     h_ram_experts.data() + (size_t)rslot * expert_bytes,
                                     expert_bytes, cudaMemcpyHostToDevice));
            h_slot_of[(size_t)mi][(size_t)e] = vslot;
            h_ram_slot_of[(size_t)mi][(size_t)e] = -1;
            phase_slot_free[(size_t)ti] = 0;
            any = true;
        }
        if (any) return sync_slot_table(err);
        return true;
    }

    // Phase-Split VRAM Elasticity (Issue #18): temporarily borrow tail slots of d_expert_cache
    // to form a contiguous 4096- or 8192-token prefill slab with ZERO cudaMalloc and ZERO OOM risk!
    bool enter_prefill_slab(int target_T, std::string& err) {
        if (n_stages > 1 || target_T <= kBaseBatchT || phase_backup_cap <= 0) return true;
        target_T = std::min(target_T, kMaxSlabT);
        const int E = cfg.dim;
        const int WR = cfg.wr_count;
        const int NE = cfg.n_experts;
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        const int FD = cfg.hidden_dim;
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int Q_DIM = cfg.n_heads * cfg.head_dim;
        const int IH = cfg.dsa_n_heads;
        const int ID = cfg.dsa_head_dim;

        auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
        auto calc_bytes = [&](int T) -> size_t {
            size_t b = 0;
            auto add = [&](size_t bytes) { b = align256(b) + align256(bytes); };
            add((size_t)T * WR * E * 4);
            add((size_t)T * E * 4 * 5); // x, rx, sx, u, u2
            add((size_t)T * std::max(Q_DIM, QK_DIM) * 4);
            add((size_t)T * (NH * QK_DIM) * 4 * 2); // k, kc
            add((size_t)T * (NH * V_DIM) * 4 * 2);  // v, vc
            add((size_t)T * QK_DIM * 4);
            add((size_t)T * cfg.gdp_v_heads * 4);
            add((size_t)T * (NH * cfg.gdp_v_heads) * 4);
            add((size_t)T * V_DIM * 4 * 3); // gate, gdp_o, gdp_on
            add((size_t)T * E * 4);         // idx_qn
            add((size_t)T * IH * ID * 4);   // idx_qi
            add((size_t)T * ID * 4);        // idx_k_tmp
            add((size_t)T * IH * 4);        // idx_wi
            add((size_t)std::min(T, kDsaSelMaxTokens) * cfg.dsa_top_k * 4);
            add((size_t)T * FD * 4);
            add((size_t)T * NE * 4);
            add((size_t)T * K * 4 * 3);     // top_idx, top_slot, top_w
            add((size_t)T * LD * 4 * 4);    // latent, routed_lat, routed_lat_n, cpu_lat_sum
            add((size_t)T * FD * 2);        // x_f16
            add((size_t)T * K * LD * 2);    // moe_x_f16
            if (!moe_w2_fused) add((size_t)T * K * LD * 4); // moe_y_f32 (Issue #142: omitted when W2 fusion is on)
            add((size_t)T * K * 4 * 2);     // moe_tok_idx, moe_tok_w
            if (mtp.loaded) add((size_t)T * E * (4 + 2 + 4)); // mtp_h (f32), emb (u16), res (f32)
            return b + 4096;
        };

        size_t need_bytes = calc_bytes(target_T);
        int need_slots = (int)((need_bytes + expert_bytes - 1) / expert_bytes);
        if (need_slots > phase_backup_cap) {
            // Clamp target_T to what fits in phase_backup_cap
            if (target_T > 4096) {
                target_T = 4096;
                need_bytes = calc_bytes(target_T);
                need_slots = (int)((need_bytes + expert_bytes - 1) / expert_bytes);
            }
            if (need_slots > phase_backup_cap) return true; // stay on base 1024 slab
        }

        if (slab_stats) {
            std::fprintf(stderr, "[slab] enter T=%d borrowed_slots=%d bytes=%zu (%.2f MiB) free_before=%d\n",
                         target_T, need_slots, (size_t)need_slots * expert_bytes,
                         (double)((size_t)need_slots * expert_bytes) / (1024.0 * 1024.0),
                         (int)std::count(phase_slot_free.begin(), phase_slot_free.end(), (uint8_t)1));
        }
        // Decode/verify CUDA graphs embed the base workspace pointers. Finish any in-flight
        // graph work and destroy them before swapping workspaces into the borrowed arena.
        M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        decode_graphs.destroy();

        // Borrow [vram_slots - need_slots .. vram_slots) from d_expert_cache
        phase_borrowed = need_slots;
        const int tail_start = vram_slots - phase_backup_cap;
        const int borrow_start = vram_slots - need_slots;
        for (int s = borrow_start; s < vram_slots; ++s) {
            int ti = s - tail_start;
            if (ti >= 0 && ti < (int)phase_slot_free.size()) phase_slot_free[(size_t)ti] = 1;
            auto [mi, e] = phase_tail_owner[(size_t)ti];
            if (mi >= 0 && e >= 0) {
                h_slot_of[(size_t)mi][(size_t)e] = -1;
                h_ram_slot_of[(size_t)mi][(size_t)e] = ram_slots + ti;
            }
        }
        // Sync updated d_slot_of
        std::vector<int32_t> flat((size_t)n_moe_total * NE);
        for (int m = 0; m < n_moe_total; ++m) {
            std::memcpy(flat.data() + (size_t)m * NE, h_slot_of[(size_t)m].data(), (size_t)NE * sizeof(int32_t));
        }
        M5_CUDA_CHECK(cudaMemcpyAsync(d_slot_of, flat.data(), flat.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        // Bump-allocate T-sized workspaces inside borrowed tail of d_expert_cache
        uint8_t* arena = d_expert_cache + (size_t)borrow_start * expert_bytes;
        size_t cur = 0;
        auto bump = [&](auto*& ptr, size_t count) {
            cur = align256(cur);
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(arena + cur);
            cur += align256(count * sizeof(*ptr));
        };
        const int T = target_T;
        dsa_sel_cap = std::min(T, kDsaSelMaxTokens);
        bump(d_R, (size_t)T * WR * E);
        bump(d_x, (size_t)T * E);
        bump(d_rx, (size_t)T * E);
        bump(d_sx, (size_t)T * E);
        bump(d_u, (size_t)T * E);
        bump(d_u2, (size_t)T * E);
        bump(d_q, (size_t)T * std::max(Q_DIM, QK_DIM));
        bump(d_k, (size_t)T * (NH * QK_DIM));
        bump(d_v, (size_t)T * (NH * V_DIM));
        bump(d_qc, (size_t)T * QK_DIM);
        bump(d_kc, (size_t)T * (NH * QK_DIM));
        bump(d_vc, (size_t)T * (NH * V_DIM));
        bump(d_dec, (size_t)T * cfg.gdp_v_heads);
        bump(d_beta, (size_t)T * (NH * cfg.gdp_v_heads));
        bump(d_gate, (size_t)T * V_DIM);
        bump(d_gdp_o, (size_t)T * V_DIM);
        bump(d_gdp_on, (size_t)T * V_DIM);
        bump(d_idx_qn, (size_t)T * E);
        bump(d_idx_qi, (size_t)T * IH * ID);
        bump(d_idx_k_tmp, (size_t)T * ID);
        bump(d_idx_wi, (size_t)T * IH);
        bump(d_dsa_sel, (size_t)dsa_sel_cap * cfg.dsa_top_k);
        bump(d_ffn_h, (size_t)T * FD);
        bump(d_router_logits, (size_t)T * NE);
        bump(d_top_idx, (size_t)T * K);
        bump(d_top_slot, (size_t)T * K);
        bump(d_top_w, (size_t)T * K);
        bump(d_latent, (size_t)T * LD);
        bump(d_routed_lat, (size_t)T * LD);
        bump(d_routed_lat_n, (size_t)T * LD);
        bump(d_cpu_lat_sum, (size_t)T * LD);
        bump(d_x_f16, (size_t)T * FD);
        bump(d_moe_x_f16, (size_t)T * K * LD);
        if (!moe_w2_fused) bump(d_moe_y_f32, (size_t)T * K * LD);
        else d_moe_y_f32 = nullptr;
        bump(d_moe_tok_idx, (size_t)T * K);
        bump(d_moe_tok_w, (size_t)T * K);
        if (mtp.loaded) {
            bump(d_mtp_h, (size_t)T * E);
            bump(d_mtp_emb, (size_t)T * E / 2);
            bump(d_mtp_res, (size_t)T * E);
        }
        max_batch_T = T;
        return true;
    }

    bool exit_prefill_slab(std::string& err) {
        if (phase_borrowed <= 0) return true;
        // Preserve d_mtp_h[0..E-1] back into base_ptrs.d_mtp_h before restoring pointers!
        if (mtp.loaded && d_mtp_h != base_ptrs.d_mtp_h) {
            M5_CUDA_CHECK(cudaMemcpyAsync(base_ptrs.d_mtp_h, d_mtp_h, (size_t)cfg.dim * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
        }
        M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        // Graphs captured with slab pointers must not survive restoration of the base pointers.
        decode_graphs.destroy();

        // Restore base workspace pointers (d_R is restored from base_ptrs.d_R fixed at load).
        d_R = base_ptrs.d_R; d_x = base_ptrs.d_x; d_rx = base_ptrs.d_rx;
        d_sx = base_ptrs.d_sx; d_u = base_ptrs.d_u; d_u2 = base_ptrs.d_u2;
        d_q = base_ptrs.d_q; d_k = base_ptrs.d_k; d_v = base_ptrs.d_v;
        d_qc = base_ptrs.d_qc; d_kc = base_ptrs.d_kc; d_vc = base_ptrs.d_vc;
        d_dec = base_ptrs.d_dec; d_beta = base_ptrs.d_beta; d_gate = base_ptrs.d_gate;
        d_gdp_o = base_ptrs.d_gdp_o; d_gdp_on = base_ptrs.d_gdp_on;
        d_idx_qn = base_ptrs.d_idx_qn; d_idx_qi = base_ptrs.d_idx_qi;
        d_idx_k_tmp = base_ptrs.d_idx_k_tmp; d_idx_wi = base_ptrs.d_idx_wi;
        d_dsa_sel = base_ptrs.d_dsa_sel; d_ffn_h = base_ptrs.d_ffn_h;
        dsa_sel_cap = std::min(kBaseBatchT, kDsaSelMaxTokens);
        d_router_logits = base_ptrs.d_router_logits;
        d_top_idx = base_ptrs.d_top_idx; d_top_slot = base_ptrs.d_top_slot;
        d_top_w = base_ptrs.d_top_w; d_latent = base_ptrs.d_latent;
        d_routed_lat = base_ptrs.d_routed_lat; d_routed_lat_n = base_ptrs.d_routed_lat_n;
        d_cpu_lat_sum = base_ptrs.d_cpu_lat_sum;
        d_x_f16 = base_ptrs.d_x_f16; d_moe_x_f16 = base_ptrs.d_moe_x_f16;
        d_moe_y_f32 = base_ptrs.d_moe_y_f32; d_moe_tok_idx = base_ptrs.d_moe_tok_idx;
        d_moe_tok_w = base_ptrs.d_moe_tok_w;
        d_mtp_h = base_ptrs.d_mtp_h; d_mtp_emb = base_ptrs.d_mtp_emb;
        d_mtp_res = base_ptrs.d_mtp_res;
        max_batch_T = kBaseBatchT;

        if (slab_eager_restore) {
            // Opt-in legacy behavior: restore every borrowed slot eagerly via 3-buffer staging ring.
            const int tail_start = vram_slots - phase_backup_cap;
            const int borrow_start = vram_slots - phase_borrowed;
            int n_waves = (phase_borrowed + kPpStageSlots - 1) / kPpStageSlots;
            for (int w = 0; w < n_waves; ++w) {
                int s0 = borrow_start + w * kPpStageSlots;
                int cnt = std::min(kPpStageSlots, vram_slots - s0);
                int b = w % kPpStageBufs;
                if (w >= kPpStageBufs) M5_CUDA_CHECK(cudaEventSynchronize(ev_pp_copy[b]));
                for (int i = 0; i < cnt; ++i) {
                    int ti = (s0 + i) - tail_start;
                    h_wave_slots[(size_t)i] = ram_slots + ti;
                }
                wave_copy_pool->copy_wave(h_ram_experts.data(), h_pp_stage_pin[b], h_wave_slots.data(), cnt, expert_bytes);
                M5_CUDA_CHECK(cudaMemcpyAsync(d_expert_cache + (size_t)s0 * expert_bytes,
                                              h_pp_stage_pin[b], (size_t)cnt * expert_bytes,
                                              cudaMemcpyHostToDevice, copy_stream));
                M5_CUDA_CHECK(cudaEventRecord(ev_pp_copy[b], copy_stream));
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
            for (int s = borrow_start; s < vram_slots; ++s) {
                int ti = s - tail_start;
                if (ti >= 0 && ti < (int)phase_slot_free.size()) phase_slot_free[(size_t)ti] = 0;
                auto [mi, e] = phase_tail_owner[(size_t)ti];
                if (mi >= 0 && e >= 0) {
                    h_slot_of[(size_t)mi][(size_t)e] = s;
                    h_ram_slot_of[(size_t)mi][(size_t)e] = -1;
                }
            }
            std::vector<int32_t> flat((size_t)n_moe_total * cfg.n_experts);
            for (int m = 0; m < n_moe_total; ++m) {
                std::memcpy(flat.data() + (size_t)m * cfg.n_experts, h_slot_of[(size_t)m].data(),
                            (size_t)cfg.n_experts * sizeof(int32_t));
            }
            M5_CUDA_CHECK(cudaMemcpy(d_slot_of, flat.data(), flat.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (slab_stats) {
            std::fprintf(stderr, "[slab] exit borrowed_slots=%d mode=%s free_after=%d\n",
                         phase_borrowed, slab_eager_restore ? "eager" : "lazy",
                         (int)std::count(phase_slot_free.begin(), phase_slot_free.end(), (uint8_t)1));
        }
        // Default lazy path: enter_prefill_slab already marked borrowed owners h_slot_of=-1 /
        // h_ram_slot_of=ram_slots+ti and synced d_slot_of; tail slots remain free in
        // phase_slot_free for try_restore_phase_expert() on first real use.
        phase_borrowed = 0;
        return true;
    }

    // Multi-checkpoint Prefix Cache: snapshot/restore 30.19 MiB GDP recurrent state + MTP h.
    // Pipeline-friendly asynchronous version: submits D2H on each stage's copy_stream, makes subsequent
    // stage writes wait only for the copy itself (not for the whole host round-trip), and defers the
    // pinned->host memcpy until the next checkpoint/end-of-request flush. Previously this function
    // host-synced inside the chunk loop, draining the 2-GPU GPipe and adding ~245 ms per checkpoint.
    void recycle_gdp_buf(PinnedFloatBuf&& b) {
        if (!b.data()) return;
        if (gdp_pinned_pool.empty()) gdp_pinned_pool.push_back(std::move(b));
        // otherwise b's destructor releases the buffer immediately
    }

    void store_prefix_checkpoint(PrefixCheckpoint&& cp) {
        if (!prefix_ckpts.empty() && prefix_ckpts.back().pos == cp.pos) {
            recycle_gdp_buf(std::move(prefix_ckpts.back().gdp_blob));
            prefix_ckpts.back() = std::move(cp);
        } else {
            while (!prefix_ckpts.empty() && prefix_ckpts.back().pos > cp.pos) {
                recycle_gdp_buf(std::move(prefix_ckpts.back().gdp_blob));
                prefix_ckpts.pop_back();
            }
            prefix_ckpts.push_back(std::move(cp));
        }
        if (prefix_ckpts.size() > kMaxPrefixCkpts) {
            std::vector<PrefixCheckpoint> kept;
            kept.reserve(kMaxPrefixCkpts);
            const size_t n = prefix_ckpts.size();
            for (size_t i = 0; i < n; ++i) {
                if (i == 0 || i + 4 >= n || (i & 1u) == 0u) {
                    kept.push_back(std::move(prefix_ckpts[i]));
                } else {
                    recycle_gdp_buf(std::move(prefix_ckpts[i].gdp_blob));
                }
            }
            prefix_ckpts = std::move(kept);
        }
    }

    bool materialize_pending_front(std::string& err) {
        if (pending_ckpts.empty()) return true;
        if (tp2) {
            int prev_dev = 0;
            M5_CUDA_CHECK(cudaGetDevice(&prev_dev));
            PrefixCheckpoint& front = pending_ckpts.front();
            for (int rk = 0; rk < 2; ++rk) {
                if (front.ev_done[rk]) {
                    M5_CUDA_CHECK(cudaSetDevice(tp2->r[rk].gpu_id));
                    M5_CUDA_CHECK(cudaEventSynchronize(front.ev_done[rk]));
                    M5_CUDA_CHECK(cudaEventDestroy(front.ev_done[rk]));
                    front.ev_done[rk] = nullptr;
                }
                if (front.ev_ready[rk]) {
                    M5_CUDA_CHECK(cudaSetDevice(tp2->r[rk].gpu_id));
                    M5_CUDA_CHECK(cudaEventDestroy(front.ev_ready[rk]));
                    front.ev_ready[rk] = nullptr;
                }
            }
            PrefixCheckpoint cp = std::move(front);
            pending_ckpts.erase(pending_ckpts.begin());
            M5_CUDA_CHECK(cudaSetDevice(prev_dev));
            store_prefix_checkpoint(std::move(cp));
            return true;
        }
        const int prev_stage = active_stage;
        for (int s = 0; s < n_stages; ++s) {
            if (pending_ckpts.front().ev_done[s]) {
                if (!switch_stage(s, err)) return false;
                M5_CUDA_CHECK(cudaEventSynchronize(pending_ckpts.front().ev_done[s]));
                M5_CUDA_CHECK(cudaEventDestroy(pending_ckpts.front().ev_done[s]));
                pending_ckpts.front().ev_done[s] = nullptr;
            }
            if (pending_ckpts.front().ev_ready[s]) {
                if (!switch_stage(s, err)) return false;
                M5_CUDA_CHECK(cudaEventDestroy(pending_ckpts.front().ev_ready[s]));
                pending_ckpts.front().ev_ready[s] = nullptr;
            }
        }
        PrefixCheckpoint cp = std::move(pending_ckpts.front());
        pending_ckpts.erase(pending_ckpts.begin());
        if (active_stage != prev_stage) {
            if (!switch_stage(prev_stage, err)) return false;
        }
        store_prefix_checkpoint(std::move(cp));
        return true;
    }

    bool flush_pending_checkpoint(bool materialize, std::string& err) {
        if (pending_ckpts.empty() && gdp_pinned_pool.empty()) return true;
        if (tp2) {
            int prev_dev = 0;
            M5_CUDA_CHECK(cudaGetDevice(&prev_dev));
            for (auto& cp : pending_ckpts) {
                for (int rk = 0; rk < 2; ++rk) {
                    if (cp.ev_done[rk]) {
                        M5_CUDA_CHECK(cudaSetDevice(tp2->r[rk].gpu_id));
                        M5_CUDA_CHECK(cudaEventSynchronize(cp.ev_done[rk]));
                        M5_CUDA_CHECK(cudaEventDestroy(cp.ev_done[rk]));
                        cp.ev_done[rk] = nullptr;
                    }
                    if (cp.ev_ready[rk]) {
                        M5_CUDA_CHECK(cudaSetDevice(tp2->r[rk].gpu_id));
                        M5_CUDA_CHECK(cudaEventDestroy(cp.ev_ready[rk]));
                        cp.ev_ready[rk] = nullptr;
                    }
                }
                if (materialize) store_prefix_checkpoint(std::move(cp));
            }
            pending_ckpts.clear();
            gdp_pinned_pool.clear();
            M5_CUDA_CHECK(cudaSetDevice(prev_dev));
            return true;
        }
        const int prev_stage = active_stage;
        for (auto& cp : pending_ckpts) {
            for (int s = 0; s < n_stages; ++s) {
                if (cp.ev_done[s]) {
                    if (!switch_stage(s, err)) return false;
                    M5_CUDA_CHECK(cudaEventSynchronize(cp.ev_done[s]));
                    M5_CUDA_CHECK(cudaEventDestroy(cp.ev_done[s]));
                    cp.ev_done[s] = nullptr;
                }
                if (cp.ev_ready[s]) {
                    if (!switch_stage(s, err)) return false;
                    M5_CUDA_CHECK(cudaEventDestroy(cp.ev_ready[s]));
                    cp.ev_ready[s] = nullptr;
                }
            }
            if (materialize) store_prefix_checkpoint(std::move(cp));
        }
        pending_ckpts.clear();
        gdp_pinned_pool.clear();
        if (active_stage != prev_stage) {
            if (!switch_stage(prev_stage, err)) return false;
        }
        return true;
    }

    bool append_prefix_checkpoint(std::string& err) {
        // Issue #130: bound deferred pinned checkpoints during long prefills by materializing the
        // oldest completed one into the prefix cache (its event is normally already done).
        while (pending_ckpts.size() >= kMaxPendingCkpts) {
            if (!materialize_pending_front(err)) return false;
        }
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        const size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t qh_el = (size_t)ht * QK_DIM;
        const size_t kh_el = (size_t)ht * NH * QK_DIM;
        const size_t vh_el = (size_t)ht * NH * V_DIM;
        const size_t per_layer = s_el + qh_el + kh_el + vh_el;
        const size_t total_gdp_floats = (size_t)cfg.n_gdp_layers * per_layer;
        const int prev_stage = active_stage;
        PrefixCheckpoint cp;
        cp.pos = pos;
        cp.mtp_pos = mtp_pos;
        cp.gdp_blob.set_live_counter(&prefix_pinned_bytes);
        cp.mtp_h.set_live_counter(&prefix_pinned_bytes);
        if (!gdp_pinned_pool.empty() && gdp_pinned_pool.back().size() == total_gdp_floats) {
            cp.gdp_blob = std::move(gdp_pinned_pool.back());
            gdp_pinned_pool.pop_back();
            cp.gdp_blob.set_live_counter(&prefix_pinned_bytes);
        } else if (!cp.gdp_blob.alloc(total_gdp_floats, err)) {
            return false;
        }
        if (mtp.loaded && !cp.mtp_h.alloc((size_t)cfg.dim, err)) return false;
        if (tp2) {
            if (!tp2->save_prefix_checkpoint(cp.gdp_blob.data(), mtp.loaded ? cp.mtp_h.data() : nullptr,
                                             cp.ev_ready, cp.ev_done, err)) return false;
            pending_ckpts.push_back(std::move(cp));
            last_ckpt_pos = pos;
            // Keep the async pinned checkpoint ring bounded during long prompts (matches kMaxPrefixCkpts).
            if (pending_ckpts.size() >= 8) {
                if (!flush_pending_checkpoint(true, err)) return false;
            }
            return true;
        }
        // Issue #130: gdp_live_base[s] is packed contiguously per stage, so save each stage with one
        // D2H copy (1-2 copies total) instead of 4 per-layer field copies. Host layout is stage-packed:
        // [all GDP layers of stage 0][all GDP layers of stage 1], with identical byte contents.
        size_t stage_host_off = 0;
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&cp.ev_ready[s], cudaEventDisableTiming));
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&cp.ev_done[s], cudaEventDisableTiming));
            M5_CUDA_CHECK(cudaEventRecord(cp.ev_ready[s], stream));
            M5_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, cp.ev_ready[s], 0));
            if (gdp_live_total[s] > 0) {
                M5_CUDA_CHECK(cudaMemcpyAsync(cp.gdp_blob.data() + stage_host_off, gdp_live_base[s],
                                              gdp_live_total[s] * sizeof(float),
                                              cudaMemcpyDeviceToHost, copy_stream));
            }
            stage_host_off += gdp_live_total[s];
            if (s == n_stages - 1 && mtp.loaded) {
                M5_CUDA_CHECK(cudaMemcpyAsync(cp.mtp_h.data(), d_mtp_h, (size_t)cfg.dim * sizeof(float),
                                              cudaMemcpyDeviceToHost, copy_stream));
            }
            M5_CUDA_CHECK(cudaEventRecord(cp.ev_done[s], copy_stream));
            // Only the next GPU work on this stage must wait for the copy to vacate live state buffers;
            // the host thread never blocks: the checkpoint lands directly in its own pinned host buffer.
            M5_CUDA_CHECK(cudaStreamWaitEvent(stream, cp.ev_done[s], 0));
        }
        pending_ckpts.push_back(std::move(cp));
        last_ckpt_pos = pos;
        if (active_stage != prev_stage) {
            if (!switch_stage(prev_stage, err)) return false;
        }
        return true;
    }


    bool restore_prefix_checkpoint(const PrefixCheckpoint& cp, std::string& err) {
        if (tp2) {
            const float* mh = (mtp.loaded && cp.mtp_h.size() == (size_t)cfg.dim) ? cp.mtp_h.data() : nullptr;
            if (!tp2->restore_prefix_checkpoint(cp.gdp_blob.data(), mh, err)) return false;
            pos = cp.pos;
            pos_pub.store(pos, std::memory_order_relaxed);
            mtp_pos = cp.mtp_pos;
            return true;
        }
        // Issue #130: stage-packed layout -> one H2D copy per stage instead of 4 copies per layer.
        size_t stage_host_off = 0;
        for (int s = 0; s < n_stages; ++s) {
            if (gdp_live_total[s] > 0) {
                if (!switch_stage(s, err)) return false;
                M5_CUDA_CHECK(cudaMemcpyAsync(gdp_live_base[s], cp.gdp_blob.data() + stage_host_off,
                                              gdp_live_total[s] * sizeof(float),
                                              cudaMemcpyHostToDevice, stream));
            }
            stage_host_off += gdp_live_total[s];
        }
        if (mtp.loaded && cp.mtp_h.size() == (size_t)cfg.dim) {
            if (!switch_stage(n_stages - 1, err)) return false;
            M5_CUDA_CHECK(cudaMemcpyAsync(d_mtp_h, cp.mtp_h.data(), (size_t)cfg.dim * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        stage1_r_busy = false;
        for (int i = 0; i < kMainEmbRing; ++i) emb_buf_busy[i] = false;
        for (int i = 0; i < kMtpEmbRing; ++i) mtp_emb_busy[i] = false;
        emb_host_busy = false;
        mtp_host_busy = false;
        pos = cp.pos;
        pos_pub.store(pos, std::memory_order_relaxed);
        mtp_pos = cp.mtp_pos;
        return true;
    }

    // Shared MoE Prefill fast path (T >= 16): 3-Buffer PCIe Streaming + V100 Fused MXFP4 WMMA Grouped GEMM.
    // Slice variant handles one token sub-batch [t0, t0+T) whose router/latent inputs are already computed.
    // Runs `overlapped_work()` (when run_overlap) while experts are processed; writes routed_out [T, LD].
    bool run_moe_prefill_tc_slice(int mi, int T,
                                  const int32_t* top_idx_in, const float* top_w_in,
                                  const float* latent_in, float* routed_out, bool run_overlap,
                                  const std::function<bool()>& overlapped_work, std::string& err) {
        const int NE = cfg.n_experts;
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        const int FE = cfg.expert_hidden_dim;
        const int n_pairs = T * K;
        const int sms = std::max(1, stages[active_stage].sm_count);
        const uint32_t grid_m32 = (uint32_t)(sms * 4);
        const uint32_t grid_m16 = (uint32_t)(sms * 7);
        const int grid_gen = sms * 3;
        // Issue #142: fused W2 epilogue writes weighted atomicAdd straight into routed_out,
        // eliminating the d_moe_y_f32 staging buffer and the separate scatter kernel.
        const bool w2_fused = moe_w2_fused;
        float* const w2_out = w2_fused ? routed_out : d_moe_y_f32;
        const int32_t* const w2_tok_idx = w2_fused ? d_moe_tok_idx : nullptr;
        const float* const w2_tok_w = w2_fused ? d_moe_tok_w : nullptr;
        if (w2_fused) {
            M5_CUDA_CHECK(cudaMemsetAsync(routed_out, 0, (size_t)T * LD * sizeof(float), stream));
        }

        // Fast path (#52): 100% GPU-resident MoE tile building (ZERO D2H, ZERO host sync, ZERO H2D!)
        // Active whenever all experts in layer `mi` are VRAM-resident and SOA m8n8k4 path is enabled.
        const bool qref_fast = opts.use_qgemm4_tc_ref;
        const bool scaled_fast = (opts.use_scaled_f16 && d_moe_x_exp != nullptr);
        if (!qref_fast && mxfp4_soa_enabled && !scaled_fast && n_pairs <= moe_h_cap_rows && NE <= 512) {
            bool all_vram = true;
            for (int e = 0; e < NE; ++e) {
                if (h_slot_of[(size_t)mi][(size_t)e] < 0) { all_vram = false; break; }
            }
            // This path builds every tile on the GPU with no host sync, so a tile list
            // that could exceed a fixed d_moe_tiles array cannot be split mid-plan. Bound
            // the worst-case tile counts from (n_pairs, NE, n_tiles) and fall back to the
            // host-staged batcher below when the bound does not fit.
            const int n_tiles_w1_chk = (FE + 127) / 128;
            const int n_tiles_w2_chk = (LD + 127) / 128;
            const int n_tiles_w1_64 = (moe_ntile256 && FE % 256 == 0) ? (FE / 256) : n_tiles_w1_chk;
            const int n_tiles_w2_64 = (moe_ntile256 && LD % 256 == 0) ? (LD / 256) : n_tiles_w2_chk;
            const int64_t m16_w1_ub = (int64_t)NE * n_tiles_w1_chk;
            const int64_t m16_w2_ub = (int64_t)NE * n_tiles_w2_chk;
            const int64_t m32_ub = (int64_t)(n_pairs / 32) + NE; // sum_e floor(c_e/32)+[rem>16] <= n_pairs/32+NE
            const int64_t m64_ub = (int64_t)(n_pairs / 64) + NE; // sum_e floor(c_e/64)+[rem>32] <= n_pairs/64+NE
            bool use_m64 = opts.moe_m64 && (T >= 1024); // Issue #166: opt-in A/B toggle, default enabled
            if (use_m64) {
                const bool m64_fits = m16_w1_ub <= kMaxMoETiles && m16_w2_ub <= kMaxMoETiles &&
                    (int64_t)NE * n_tiles_w1_chk <= kMaxMoETiles / 2 &&
                    (int64_t)NE * n_tiles_w2_chk <= kMaxMoETiles / 2 &&
                    m64_ub * n_tiles_w1_64 <= kMaxMoETiles / 2 &&
                    m64_ub * n_tiles_w2_64 <= kMaxMoETiles / 2;
                if (!m64_fits) use_m64 = false;
            }
            const bool use_8w_w1 = moe_ntile256 && use_m64 && (FE % 256 == 0);
            const bool use_8w_w2 = moe_ntile256 && use_m64 && (LD % 256 == 0);
            const bool tile_capacity_ok = use_m64 ||
                (m16_w1_ub <= kMaxMoETiles && m16_w2_ub <= kMaxMoETiles &&
                 m32_ub * n_tiles_w1_chk <= kMaxMoETiles &&
                 m32_ub * n_tiles_w2_chk <= kMaxMoETiles);
            if (all_vram && tile_capacity_ok) {
                NvtxScope _nv_gpu_moe("MoE_GPU_ZeroSync");
                add_hits((uint64_t)n_pairs, 0ull);
                const int n_tiles_w1 = n_tiles_w1_chk;
                const int n_tiles_w2 = n_tiles_w2_chk;
                kernels::MoETile* tl_w1_64 = d_moe_tiles[1] + (kMaxMoETiles / 2);
                kernels::MoETile* tl_w2_64 = d_moe_tiles[3] + (kMaxMoETiles / 2);
                if (use_m64) {
                    kernels::moe_gpu_hist_and_plan_m64_kernel<<<1, 512, 0, stream>>>(
                        top_idx_in, d_slot_of + (size_t)mi * (size_t)NE,
                        d_gpu_moe_cursors, d_gpu_moe_tile_cnts,
                        d_moe_tiles[0], d_moe_tiles[1], tl_w1_64,
                        d_moe_tiles[2], d_moe_tiles[3], tl_w2_64,
                        n_pairs, NE, n_tiles_w1, n_tiles_w2,
                        n_tiles_w1_64, n_tiles_w2_64, (uint64_t)expert_bytes);
                } else {
                    kernels::moe_gpu_hist_and_plan_kernel<<<1, 512, 0, stream>>>(
                        top_idx_in, d_slot_of + (size_t)mi * (size_t)NE,
                        d_gpu_moe_cursors, d_gpu_moe_tile_cnts,
                        d_moe_tiles[0], d_moe_tiles[1], d_moe_tiles[2], d_moe_tiles[3],
                        n_pairs, NE, n_tiles_w1, n_tiles_w2, (uint64_t)expert_bytes);
                }
                kernels::moe_gpu_scatter_pairs_kernel<<<(uint32_t)((n_pairs + 255) / 256), 256, 0, stream>>>(
                    top_idx_in, top_w_in, d_gpu_moe_cursors, d_moe_tok_idx, d_moe_tok_w,
                    n_pairs, NE, K);
                kernels::launch_moe_gather_f32_to_f16(
                    d_moe_x_f16, latent_in, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD, stream);
                if (run_overlap && overlapped_work) {
                    if (!overlapped_work()) return false;
                }
                // Hybrid exact MoE dispatch: M16 + M32 + M64 (MG=8 reuses decoded MXFP4 weights across 64 rows!)
                const uint32_t grid_m64 = std::max(1u, grid_m32 / 2u);
                const uint32_t grid_8w = (uint32_t)(sms * 2);
                kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true><<<grid_m16, 128u, 0, stream>>>(
                    d_moe_h_f16, d_moe_x_f16, d_expert_cache, d_moe_tiles[0], 0,
                    FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 0);
                kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true><<<grid_m32, 128u, 0, stream>>>(
                    d_moe_h_f16, d_moe_x_f16, d_expert_cache, d_moe_tiles[1], 0,
                    FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 1);
                if (use_m64) {
                    if (use_8w_w1) {
                        kernels::mxfp4_moe_grouped_m8n8k4_8w8b_kernel<true, 8><<<grid_8w, 256u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, d_expert_cache, tl_w1_64, 0,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 4);
                    } else {
                        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true, 8><<<grid_m64, 128u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, d_expert_cache, tl_w1_64, 0,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 4);
                    }
                }
                kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false><<<grid_m16, 128u, 0, stream>>>(
                    w2_out, d_moe_h_f16, d_expert_cache, d_moe_tiles[2], 0,
                    LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 2,
                    w2_tok_idx, w2_tok_w);
                kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false><<<grid_m32, 128u, 0, stream>>>(
                    w2_out, d_moe_h_f16, d_expert_cache, d_moe_tiles[3], 0,
                    LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 3,
                    w2_tok_idx, w2_tok_w);
                if (use_m64) {
                    if (use_8w_w2) {
                        kernels::mxfp4_moe_grouped_m8n8k4_8w8b_kernel<false, 8><<<grid_8w, 256u, 0, stream>>>(
                            w2_out, d_moe_h_f16, d_expert_cache, tl_w2_64, 0,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 5,
                            w2_tok_idx, w2_tok_w);
                    } else {
                        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false, 8><<<grid_m64, 128u, 0, stream>>>(
                            w2_out, d_moe_h_f16, d_expert_cache, tl_w2_64, 0,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 5,
                            w2_tok_idx, w2_tok_w);
                    }
                }
                if (!w2_fused) {
                    M5_CUDA_CHECK(cudaMemsetAsync(routed_out, 0, (size_t)T * LD * sizeof(float), stream));
                    dim3 sg((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs);
                    kernels::moe_scatter_accum_kernel<<<sg, 256, 0, stream>>>(
                        routed_out, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w, (uint32_t)n_pairs, (uint32_t)LD);
                }
                return true;
            }
        }

        {
            NvtxScope _nv_d2h("MoE_Router_D2H");
            M5_CUDA_CHECK(cudaMemcpyAsync(h_top_idx_pin, top_idx_in, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaMemcpyAsync(h_top_w_pin, top_w_in, (size_t)n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        if (phase_backup_cap > 0) {
            bool restored_any = false;
            for (int tk = 0; tk < n_pairs; ++tk) {
                int e = h_top_idx_pin[tk];
                if (e < 0 || e >= NE) continue;
                if (h_slot_of[(size_t)mi][(size_t)e] >= 0) continue;
                bool did = false;
                if (!try_restore_phase_expert(mi, e, did, err)) return false;
                if (did) restored_any = true;
            }
            if (restored_any && !sync_slot_table(err)) return false;
        }

        {
            NvtxScope _nv_grp("MoE_Host_GroupSort");
            std::fill(h_moe_counts.begin(), h_moe_counts.end(), 0);
            uint64_t hit_inc = 0, miss_inc = 0;
            for (int tk = 0; tk < n_pairs; ++tk) {
                int e = h_top_idx_pin[tk];
                if (e < 0 || e >= NE) e = 0;
                ++h_moe_counts[(size_t)e];
                if (h_slot_of[(size_t)mi][(size_t)e] >= 0) ++hit_inc;
                else ++miss_inc;
            }
            add_hits(hit_inc, miss_inc);
            h_vram_grps.clear();
            h_ram_grps.clear();
            int cursor = 0;
            for (int e = 0; e < NE; ++e) {
                int c = h_moe_counts[(size_t)e];
                if (c == 0) continue;
                h_moe_write_pos[(size_t)e] = cursor;
                int vs = h_slot_of[(size_t)mi][(size_t)e];
                if (vs >= 0) h_vram_grps.push_back({e, vs, cursor, c});
                else h_ram_grps.push_back({e, h_ram_slot_of[(size_t)mi][(size_t)e], cursor, c});
                cursor += c;
            }
            for (int tk = 0; tk < n_pairs; ++tk) {
                int e = h_top_idx_pin[tk];
                if (e < 0 || e >= NE) e = 0;
                int dst_i = h_moe_write_pos[(size_t)e]++;
                h_moe_tok_idx_pin[dst_i] = tk / K;
                h_moe_tok_w_pin[dst_i] = h_top_w_pin[tk];
            }
        }

        const int n_pp_bufs = (n_stages == 2) ? 1 : kPpStageBufs;
        auto kick_ram_wave = [&](int w_idx) -> bool {
            int start = w_idx * kPpStageSlots;
            if (start >= (int)h_ram_grps.size()) return true;
            int end = std::min((int)h_ram_grps.size(), start + kPpStageSlots);
            int b = w_idx % n_pp_bufs;
            if (pp_slot_used[b]) {
                NvtxScope _nv_ws("MoE_Wait_StageSlot");
                M5_CUDA_CHECK(cudaEventSynchronize(ev_pp_used[b]));
                pp_slot_used[b] = false;
            }
            const int wcnt = end - start;
            // Fast path: if all experts in this wave are in the cudaHostRegister'd prefix, DMA directly!
            bool any_pinned = false;
            int unpinned_cnt = 0;
            for (int k = 0; k < wcnt; ++k) {
                if (h_ram_grps[(size_t)(start + k)].slot < pinned_ram_slots) any_pinned = true;
                else ++unpinned_cnt;
            }
            if (!any_pinned) {
                {
                    NvtxScope _nv_mc("MoE_H2Pin_Memcpy");
                    for (int k = 0; k < wcnt; ++k) h_wave_slots[(size_t)k] = h_ram_grps[(size_t)(start + k)].slot;
                    wave_copy_pool->copy_wave(h_ram_experts.data(), h_pp_stage_pin[b], h_wave_slots.data(), wcnt, expert_bytes);
                }
                {
                    NvtxScope _nv_kd("MoE_H2D_Kick");
                    M5_CUDA_CHECK(cudaMemcpyAsync(d_pp_stage[b], h_pp_stage_pin[b],
                                                  (size_t)wcnt * expert_bytes,
                                                  cudaMemcpyHostToDevice, copy_stream));
                    M5_CUDA_CHECK(cudaEventRecord(ev_pp_copy[b], copy_stream));
                }
            } else {
                // Mixed or all-pinned wave: DMA pinned experts directly, copy only unpinned experts via staging
                if (unpinned_cnt > 0) {
                    NvtxScope _nv_mc("MoE_H2Pin_Memcpy");
                    int ui = 0;
                    for (int k = 0; k < wcnt; ++k) {
                        int sl = h_ram_grps[(size_t)(start + k)].slot;
                        if (sl >= pinned_ram_slots) h_wave_slots[(size_t)ui++] = sl;
                    }
                    wave_copy_pool->copy_wave(h_ram_experts.data(), h_pp_stage_pin[b], h_wave_slots.data(), unpinned_cnt, expert_bytes);
                }
                {
                    NvtxScope _nv_kd("MoE_H2D_Kick");
                    int ui = 0;
                    for (int k = 0; k < wcnt; ++k) {
                        int sl = h_ram_grps[(size_t)(start + k)].slot;
                        const uint8_t* src = (sl < pinned_ram_slots)
                            ? (h_ram_experts.data() + (size_t)sl * expert_bytes)
                            : (h_pp_stage_pin[b] + (size_t)(ui++) * expert_bytes);
                        M5_CUDA_CHECK(cudaMemcpyAsync(d_pp_stage[b] + (size_t)k * expert_bytes, src,
                                                      expert_bytes, cudaMemcpyHostToDevice, copy_stream));
                    }
                    M5_CUDA_CHECK(cudaEventRecord(ev_pp_copy[b], copy_stream));
                }
            }
            return true;
        };

        if (!h_ram_grps.empty()) {
            if (!kick_ram_wave(0)) return false;
        }

        M5_CUDA_CHECK(cudaMemcpyAsync(d_moe_tok_idx, h_moe_tok_idx_pin, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        M5_CUDA_CHECK(cudaMemcpyAsync(d_moe_tok_w, h_moe_tok_w_pin, (size_t)n_pairs * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (opts.use_scaled_f16 && d_moe_x_exp != nullptr) {
            kernels::moe_gather_scaled_f16_kernel<<<(uint32_t)n_pairs, 256, 0, stream>>>(
                d_moe_x_f16, d_moe_x_exp, latent_in, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD,
                opts.enable_gpu_verify ? d_verify_state : nullptr);
        } else {
            kernels::launch_moe_gather_f32_to_f16(
                d_moe_x_f16, latent_in, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD, stream);
        }

        if (run_overlap && overlapped_work) {
            if (!overlapped_work()) return false;
        }

        // V100 Fused MXFP4 -> FP16 WMMA Grouped GEMM (M=32, N=128, K=256 coalesced + PTX prmt.b32; or --moe-qgemm-ref 64x64x32)
        const bool qref = opts.use_qgemm4_tc_ref;
        const int m_step = qref ? 64 : 32;
        const int n_tiles_w1 = qref ? ((FE + 63) / 64) : ((FE + 127) / 128);
        const int n_tiles_w2 = qref ? ((LD + 63) / 64) : ((LD + 127) / 128);
        const int16_t* exp_x_ptr = (opts.use_scaled_f16 && d_moe_x_exp != nullptr) ? d_moe_x_exp : nullptr;
        auto run_expert_batch_wmma = [&](const uint8_t* blob_base, const ExpGrp* grps, int n_grps, bool is_staged, int tile_slot) -> bool {
            kernels::MoETile* h_tl = h_moe_tiles_pin[tile_slot];
            kernels::MoETile* d_tl = d_moe_tiles[tile_slot];
            int gi = 0;
            while (gi < n_grps) {
                int h_cur = 0;
                int t1_cnt = 0;
                int t2_cnt = 0;
                int g_start = gi;
                while (gi < n_grps) {
                    int c = grps[gi].cnt;
                    int m_tiles = (c + m_step - 1) / m_step;
                    int need_t1 = m_tiles * n_tiles_w1;
                    int need_t2 = m_tiles * n_tiles_w2;
                    if (gi > g_start && (h_cur + c > moe_h_cap_rows || t1_cnt + need_t1 + t2_cnt + need_t2 > kMaxMoETiles)) break;
                    h_cur += c;
                    t1_cnt += need_t1;
                    t2_cnt += need_t2;
                    ++gi;
                }
                const bool use_soa_now = (mxfp4_soa_enabled && !is_staged);
                const bool use_m8n8k4 = (!qref && use_soa_now && exp_x_ptr == nullptr);
                int t1_16 = 0, t2_16 = 0;
                if (use_m8n8k4) {
                    for (int j = g_start; j < gi; ++j) {
                        const int c = grps[j].cnt;
                        for (int ml = 0; ml < c; ml += m_step) {
                            if (c - ml <= 16) {
                                t1_16 += n_tiles_w1;
                                t2_16 += n_tiles_w2;
                            }
                        }
                    }
                }
                int h_off = 0;
                int idx1_16 = 0;
                int idx1_32 = t1_16;
                int idx2_16 = t1_cnt;
                int idx2_32 = t1_cnt + t2_16;
                for (int j = g_start; j < gi; ++j) {
                    const ExpGrp& g = grps[j];
                    uint64_t boff = (uint64_t)(is_staged ? (size_t)j : (size_t)g.slot) * expert_bytes;
                    for (int ml = 0; ml < g.cnt; ml += m_step) {
                        const bool is16 = use_m8n8k4 && (g.cnt - ml <= 16);
                        int& i1 = is16 ? idx1_16 : idx1_32;
                        int& i2 = is16 ? idx2_16 : idx2_32;
                        for (int nt = 0; nt < n_tiles_w1; ++nt) {
                            h_tl[i1++] = {boff, g.off, h_off, g.cnt, ml, nt};
                        }
                        for (int nt = 0; nt < n_tiles_w2; ++nt) {
                            h_tl[i2++] = {boff, g.off, h_off, g.cnt, ml, nt};
                        }
                    }
                    h_off += g.cnt;
                }
                int tot_tiles = t1_cnt + t2_cnt;
                M5_CUDA_CHECK(cudaMemcpyAsync(d_tl, h_tl, (size_t)tot_tiles * sizeof(kernels::MoETile),
                                              cudaMemcpyHostToDevice, stream));
                auto repair_corrupt_w1 = [&](int tile_cols, int m_cap) {
                    if (exp_x_ptr == nullptr || t1_cnt <= 0) return;
                    kernels::repair_corrupted_moe_w1_f64_kernel<<<(uint32_t)t1_cnt, 128u, 0, stream>>>(
                        d_moe_h_f16, blob_base, d_tl, t1_cnt, exp_x_ptr, d_moe_tok_idx, latent_in,
                        (uint32_t)FE, (uint32_t)LD, (uint64_t)w1_row_bytes, cfg.sqrelu_clamp_scale,
                        use_soa_now, opts.mxfp4_split_half, tile_cols, m_cap, d_verify_state);
                };
                if (qref) {
                    int grid1 = std::min((int)grid_m32, t1_cnt);
                    int grid2 = std::min((int)grid_m32, t2_cnt);
                    kernels::mxfp4_qgemm4_tc_ref_kernel<true><<<(uint32_t)grid1, 128u, 0, stream>>>(
                        d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_cnt,
                        FE, LD, (uint32_t)w1_row_bytes, 0ull, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, exp_x_ptr);
                    repair_corrupt_w1(64, 64);
                    kernels::mxfp4_qgemm4_tc_ref_kernel<false><<<(uint32_t)grid2, 128u, 0, stream>>>(
                        w2_out, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_cnt,
                        LD, FE, (uint32_t)w2_row_bytes, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half,
                        nullptr, w2_tok_idx, w2_tok_w);
                } else if (use_m8n8k4) {
                    auto grid8b = [](int max_res, int tiles) -> uint32_t {
                        if (tiles <= 0) return 0u;
                        if (tiles <= max_res) return (uint32_t)tiles;
                        int q = (tiles + max_res - 1) / max_res;
                        int g = (tiles + q - 1) / q;
                        return (uint32_t)g;
                    };
                    const int t1_32 = t1_cnt - t1_16;
                    const int t2_32 = t2_cnt - t2_16;
                    if (t1_16 > 0) {
                        uint32_t g1 = grid8b((int)grid_m16, t1_16);
                        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true><<<g1, 128u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_16,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale);
                    }
                    if (t1_32 > 0) {
                        uint32_t g1 = grid8b((int)grid_m32, t1_32);
                        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true><<<g1, 128u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, blob_base, d_tl + t1_16, t1_32,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale);
                    }
                    if (t2_16 > 0) {
                        uint32_t g2 = grid8b((int)grid_m16, t2_16);
                        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false><<<g2, 128u, 0, stream>>>(
                            w2_out, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_16,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale,
                            nullptr, w2_tok_idx, w2_tok_w);
                    }
                    if (t2_32 > 0) {
                        uint32_t g2 = grid8b((int)grid_m32, t2_32);
                        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false><<<g2, 128u, 0, stream>>>(
                            w2_out, d_moe_h_f16, blob_base, d_tl + t1_cnt + t2_16, t2_32,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale,
                            nullptr, w2_tok_idx, w2_tok_w);
                    }
                } else {
                    int grid1 = std::min(grid_gen, t1_cnt);
                    int grid2 = std::min(grid_gen, t2_cnt);
                    kernels::mxfp4_moe_grouped_wmma_kernel<true><<<(uint32_t)grid1, 256u, 0, stream>>>(
                        d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_cnt,
                        FE, LD, (uint32_t)w1_row_bytes, 0ull, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, use_soa_now, exp_x_ptr);
                    repair_corrupt_w1(128, 32);
                    kernels::mxfp4_moe_grouped_wmma_kernel<false><<<(uint32_t)grid2, 256u, 0, stream>>>(
                        w2_out, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_cnt,
                        LD, FE, (uint32_t)w2_row_bytes, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, use_soa_now, nullptr,
                        w2_tok_idx, w2_tok_w);
                }
                if (gi < n_grps) M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            return true;
        };

        if (!h_vram_grps.empty()) {
            NvtxScope _nv_vr("MoE_VRAM_Experts");
            if (!run_expert_batch_wmma(d_expert_cache, h_vram_grps.data(), (int)h_vram_grps.size(), false, kPpStageBufs)) return false;
        }

        // Multi-buffer PCIe wave loop (1 buf on 2-GPU to save VRAM, 3-buf ring on 1-GPU).
        const int n_waves = ((int)h_ram_grps.size() + kPpStageSlots - 1) / kPpStageSlots;
        for (int w0 = 1; w0 < std::min(n_waves, n_pp_bufs); ++w0) {
            if (!kick_ram_wave(w0)) return false;
        }
        for (int w = 0; w < n_waves; ++w) {
            int b = w % n_pp_bufs;
            int start = w * kPpStageSlots;
            int end = std::min((int)h_ram_grps.size(), start + kPpStageSlots);
            {
                NvtxScope _nv_wd("MoE_Wait_H2D_DMA");
                M5_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_pp_copy[b], 0));
            }
            {
                NvtxScope _nv_re("MoE_RAM_Experts");
                if (!run_expert_batch_wmma(d_pp_stage[b], h_ram_grps.data() + start, end - start, true, b)) return false;
            }
            M5_CUDA_CHECK(cudaEventRecord(ev_pp_used[b], stream));
            pp_slot_used[b] = true;
            if (w + n_pp_bufs < n_waves) {
                if (!kick_ram_wave(w + n_pp_bufs)) return false;
            }
        }

        if (!w2_fused) {
            NvtxScope _nv_sc("MoE_Scatter");
            M5_CUDA_CHECK(cudaMemsetAsync(routed_out, 0, (size_t)T * LD * sizeof(float), stream));
            dim3 sg((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs);
            kernels::moe_scatter_accum_kernel<<<sg, 256, 0, stream>>>(
                routed_out, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w, (uint32_t)n_pairs, (uint32_t)LD);
        }
        return true;
    }

    // #143: opt-in token sub-batching keeps the all-VRAM zero-sync path with a smaller d_moe_h_f16.
    // Default (moe_h_batch_tokens == 0) executes the original single-batch path unchanged.
    bool run_moe_prefill_tc(int mi, int T, const std::function<bool()>& overlapped_work, std::string& err) {
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        if (moe_h_batch_tokens <= 0 || T <= moe_h_batch_tokens) {
            return run_moe_prefill_tc_slice(mi, T, d_top_idx, d_top_w, d_latent, d_routed_lat,
                                            true, overlapped_work, err);
        }
        for (int t0 = 0; t0 < T; t0 += moe_h_batch_tokens) {
            const int ts = std::min(moe_h_batch_tokens, T - t0);
            if (!run_moe_prefill_tc_slice(mi, ts,
                                          d_top_idx + (size_t)t0 * (size_t)K,
                                          d_top_w + (size_t)t0 * (size_t)K,
                                          d_latent + (size_t)t0 * (size_t)LD,
                                          d_routed_lat + (size_t)t0 * (size_t)LD,
                                          t0 == 0, overlapped_work, err)) {
                return false;
            }
        }
        return true;
    }

    struct GpuSampleReq {
        bool active = false;
        float temp = 0.0f;
        float min_p = 0.0f;
        float top_p = 1.0f;
        int top_k = 0;
        uint64_t seed = 0;
        int32_t tok = 0;
        float prob = 0.0f;
    };

    // Run forward pass for a chunk of T tokens (1 <= T <= max_batch_T) starting at current `pos`.
    bool forward_chunk(const int32_t* toks, int T, bool compute_logits, std::vector<float>* logits_out,
                       std::string& err,
                       const float* img_embeds = nullptr, int img_embed_count = 0, int* img_cursor = nullptr,
                       bool save_gdp_snap = false, bool all_logits_argmax = false, int32_t* out_argmax_toks = nullptr,
                       bool save_mtp_h = false, std::vector<float>* all_logits_out = nullptr,
                       kernels::MtpVerifyResult* out_gpu_verify = nullptr,
                       const int32_t* gpu_verify_draft_toks = nullptr,
                       const float* gpu_verify_draft_probs = nullptr,
                       bool gpu_verify_stochastic = false,
                       float gpu_verify_temp = 0.0f, float gpu_verify_min_p = 0.0f,
                       uint64_t gpu_verify_seed = 0,
                       GpuSampleReq* gpu_sample = nullptr) {
        if (T <= 0 || T > max_batch_T) {
            err = "forward_chunk invalid T=" + std::to_string(T) + " (max_batch_T=" + std::to_string(max_batch_T) + ")";
            return false;
        }
        if ((all_logits_out || all_logits_argmax) && T > mtp_max_verify) {
            err = "forward_chunk all_logits requires T <= mtp_max_verify (" + std::to_string(mtp_max_verify) + "), got " + std::to_string(T);
            return false;
        }
        if (pos + T > opts.max_ctx) {
            err = "context overflow: pos=" + std::to_string(pos) + " + T=" + std::to_string(T) + " > " + std::to_string(opts.max_ctx);
            return false;
        }
        if (tp2) {
            if (!tp2->forward_chunk(pos, toks, T, compute_logits, logits_out, err,
                                    save_gdp_snap, all_logits_argmax, out_argmax_toks,
                                    save_mtp_h, all_logits_out, out_gpu_verify, gpu_verify_draft_toks)) {
                return false;
            }
            pos += T;
            pos_pub.store(pos, std::memory_order_relaxed);
            return true;
        }
        const bool async_handoff_chunk = (n_stages == 2 && p2p_ok && dR_double && T >= 16);
        dR_async_chunk = async_handoff_chunk;
        if (async_handoff_chunk) {
            dR_cur_buf = prefill_pipe_chunk & 1;
            ++prefill_pipe_chunk;
        } else {
            dR_cur_buf = 0;
        }
        if (!switch_stage(0, err)) return false;
        if (save_gdp_snap && !prewarm_mode && !gdp_snap_ready) {
            if (!ensure_gdp_snapshots(err)) return false;
        }
        if (n_stages == 2 && p2p_ok && dR_double) {
            if (async_handoff_chunk) {
                if (hbuf_stage0_used[dR_cur_buf]) {
                    M5_CUDA_CHECK(cudaStreamWaitEvent(stages[0].stream, ev_hbuf_done[dR_cur_buf], 0));
                }
            } else if (hbuf_stage0_used[0]) {
                M5_CUDA_CHECK(cudaStreamWaitEvent(stages[0].stream, ev_hbuf_done[0], 0));
            }
        }
        const int E = cfg.dim;
        const int WR = cfg.wr_count;
        const int NE = cfg.n_experts;
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        const int FE = cfg.expert_hidden_dim;
        const int FD = cfg.hidden_dim;
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int Q_DIM = cfg.n_heads * cfg.head_dim;
        const int KV_DIM = cfg.n_kv_heads * cfg.head_dim;
        const int IH = cfg.dsa_n_heads;
        const int ID = cfg.dsa_head_dim;
        // One float4 per thread covers E <= 4096; round to a full warp so block_sum keeps the
        // same warp reduction tree (extra lanes contribute +0) and avoid idle warps at E=3072.
        const uint32_t wr_tpb = std::min<uint32_t>(1024u, std::max<uint32_t>(32u, (((uint32_t)(E >> 2) + 31u) & ~31u)));
        const uint32_t router_tpb = (NE == 512 && K <= 16) ? 32u : 256u;
        // Issue #126: norm kernels can write the FP16 staging consumed by the next linear_fp16
        // directly, skipping the f32_to_f16 re-read. Disabled for opt-in scaled-FP16 packing paths.
        const bool norm_f16_ready = (T >= 5) && !(opts.use_scaled_f16 && d_row_exp != nullptr);
        auto norm_f16_out = [&](__half* dst) -> __half* {
            return (norm_f16_ready && dst != nullptr) ? dst : nullptr;
        };
        auto norm_f16_next = [&](__half* dst, const float* next_out) -> __half* {
            __half* h = norm_f16_out(dst);
            if (!h || next_out == nullptr) return nullptr;
            if (reinterpret_cast<const void*>(h) == reinterpret_cast<const void*>(next_out)) return nullptr;
            return h;
        };
        auto norm_f16_pad = [&](__half* dst, uint32_t dim, bool logits_rows) -> bool {
            if (dst == nullptr) return true;
            const uint32_t tg = (T <= max_batch_T && !logits_rows) ? (uint32_t)((T + 7) & ~7) : (uint32_t)T;
            if (tg > (uint32_t)T) {
                M5_CUDA_CHECK(cudaMemsetAsync(dst + (size_t)T * (size_t)dim, 0,
                    (size_t)(tg - (uint32_t)T) * (size_t)dim * sizeof(__half), stream));
            }
            return true;
        };

        const bool use_graph = (T == 1 && opts.use_cuda_graph && phase_borrowed == 0 && !save_gdp_snap && img_embeds == nullptr);
        const bool need_dsa = (pos + T > cfg.dsa_top_k);
        const bool chunked_vocab = (logits_alloc_V > 0 && logits_alloc_V < cfg.vocab_size);
        const int v_mode = (out_gpu_verify != nullptr) ? (gpu_verify_stochastic ? 2 : 1)
                         : ((all_logits_argmax && out_argmax_toks) ? 1
                         : ((all_logits_out != nullptr && !chunked_vocab) ? 3 : 0));
        const bool split_lm_graph_unsafe = (lm_split_V > 0 &&
            (opts.target_lmhead_mx || !(out_gpu_verify != nullptr && !gpu_verify_stochastic)));
        const bool use_verify_graph = (T >= 2 && T <= DecodeGraphs::kMaxVerifyT && T <= mtp_max_verify &&
                                       opts.use_cuda_graph && ram_slots == 0 && phase_borrowed == 0 && save_gdp_snap &&
                                       img_embeds == nullptr && v_mode != 0 && !split_lm_graph_unsafe);
        if (use_graph) {
            if (decode_graphs.initialized && decode_graphs.for_dsa != need_dsa) {
                decode_graphs.destroy();
            }
            if (!decode_graphs.initialized) {
                size_t nb = cfg.blocks.size();
                decode_graphs.block_exec.assign(nb, nullptr);
                decode_graphs.moe_route_exec.assign(nb, nullptr);
                decode_graphs.moe_body_exec.assign(nb, nullptr);
                decode_graphs.moe_fin_cpu_exec.assign(nb, nullptr);
                decode_graphs.moe_fin_nocpu_exec.assign(nb, nullptr);
                decode_graphs.for_dsa = need_dsa;
                decode_graphs.initialized = true;
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else if (use_verify_graph) {
            if (decode_graphs.verify_mode[T] != v_mode || decode_graphs.verify_for_dsa[T] != need_dsa ||
                (v_mode == 2 && (decode_graphs.verify_temp[T] != gpu_verify_temp || decode_graphs.verify_min_p[T] != gpu_verify_min_p))) {
                decode_graphs.destroy_verify_slot(T);
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        const int32_t* pos_dev = (use_graph || use_verify_graph) ? d_pos : nullptr;

        // 1. Lookup embeddings from Host RAM (or inject Pixtral Vision embeddings) -> upload [T, E] -> replicate across WR=3 streams.
        const bool use_emb_pipe = (n_stages == 2 && p2p_ok && T <= kBaseBatchT && ev_emb_done[0] != nullptr);
        const int emb_slot = use_emb_pipe ? emb_buf_idx : 0;
        if (use_emb_pipe) {
            if (emb_buf_busy[emb_slot]) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_emb_done[emb_slot]));
                emb_buf_busy[emb_slot] = false;
            }
            emb_buf_idx = (emb_buf_idx + 1) % kMainEmbRing;
        } else {
            // h_emb_pin is shared between the main T=1/slab path and the MTP single-buffer fallback.
            if (emb_host_busy) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_emb_host_done));
                emb_host_busy = false;
            }
            if (mtp_host_busy) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_mtp_host_done));
                mtp_host_busy = false;
            }
        }
        uint8_t* emb_host_buf = use_emb_pipe ? (h_emb_pin + (size_t)emb_slot * h_emb_slot_bytes) : h_emb_pin;
        const bool raw_u16_emb = (img_embeds == nullptr);
        if (raw_u16_emb) {
            // Issue #57: Copy raw FP16/BF16 rows (halves H2D bandwidth 600 -> 300 MiB, skips CPU conversion!)
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(emb_host_buf);
            for (int t = 0; t < T; ++t) {
                int32_t id = toks[t];
                if (id < 0 || id >= cfg.vocab_size) id = 0;
                std::memcpy(dst_u16 + (size_t)t * E, h_tok_embd + (size_t)id * E, (size_t)E * sizeof(uint16_t));
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_x, dst_u16, (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        } else {
            float* emb_host_f32 = reinterpret_cast<float*>(emb_host_buf);
            for (int t = 0; t < T; ++t) {
                int32_t id = toks[t];
                float* dst = emb_host_f32 + (size_t)t * E;
                if (img_embeds && img_cursor && id == cfg.image_token_id && *img_cursor < img_embed_count) {
                    std::memcpy(dst, img_embeds + (size_t)(*img_cursor) * E, (size_t)E * sizeof(float));
                    ++(*img_cursor);
                } else {
                    if (id < 0 || id >= cfg.vocab_size) id = 0;
                    const uint16_t* row = h_tok_embd + (size_t)id * E;
                    if (tok_embd_is_f16) {
                        for (int d = 0; d < E; ++d) dst[d] = f16_bits_to_f32(row[d]);
                    } else {
                        for (int d = 0; d < E; ++d) dst[d] = bf16_to_f32(row[d]);
                    }
                }
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_x, emb_host_f32, (size_t)T * E * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (use_emb_pipe) {
            M5_CUDA_CHECK(cudaEventRecord(ev_emb_done[emb_slot], stream));
            emb_buf_busy[emb_slot] = true;
        } else {
            M5_CUDA_CHECK(cudaEventRecord(ev_emb_host_done, stream));
            emb_host_busy = true;
        }
        if (!use_verify_graph) {
            dim3 grid((uint32_t)((E + 255) / 256), (uint32_t)T);
            if (raw_u16_emb) {
                if (tok_embd_is_f16) {
                    kernels::embed_replicate_u16_kernel<true><<<grid, 256, 0, stream>>>(
                        d_R, reinterpret_cast<const uint16_t*>(d_x), (uint32_t)T, (uint32_t)E, (uint32_t)WR);
                } else {
                    kernels::embed_replicate_u16_kernel<false><<<grid, 256, 0, stream>>>(
                        d_R, reinterpret_cast<const uint16_t*>(d_x), (uint32_t)T, (uint32_t)E, (uint32_t)WR);
                }
            } else {
                kernels::embed_replicate_f32_kernel<<<grid, 256, 0, stream>>>(d_R, d_x, (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            }
        }

        // Helper lambdas to emit mixer + FFN ops (used both directly and inside CUDA Graph capture).
        // When next_read_out != nullptr, fuses mixer WR write + immediate next-sublayer WR read + RMSNorm
        // into a single wr_write_and_read_rms_kernel pass (matching official wide_residual.py).
        auto emit_mixer = [&](const Mistral5BlockSpec& spec, const BlockWeights& bw,
                              float* next_read_out = nullptr,
                              const float* next_read_logit = nullptr,
                              const float* next_norm_w = nullptr,
                              __half* next_read_f16 = nullptr) -> bool {
            if (spec.mixer == 'M') {
                const auto& g = bw.gdp;
                const int gi = spec.gdp_idx;
                __half* const norm_f16 = norm_f16_out(d_x_f16);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_x, d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, norm_f16);
                if (!norm_f16_pad(norm_f16, (uint32_t)E, false)) return false;
                const int qgdb_dim = QK_DIM + V_DIM + cfg.gdp_v_heads + NH * cfg.gdp_v_heads;
                const bool use_fused_qkvg = (!save_gdp_snap && T >= 16 && g.w_qkvg != nullptr &&
                                             (n_stages == 2 || alias_1gpu_active) &&
                                             qgdb_dim <= (NH * QK_DIM - QK_DIM));
                if (T <= 4 && (E & 7) == 0) {
                    kernels::FusedGemvSpec<6> sp{};
                    const uint32_t d0 = (uint32_t)QK_DIM, d1 = (uint32_t)(NH * QK_DIM), d2 = (uint32_t)(NH * V_DIM);
                    const uint32_t d3 = (uint32_t)cfg.gdp_v_heads, d4 = (uint32_t)(NH * cfg.gdp_v_heads), d5 = (uint32_t)V_DIM;
                    sp.W[0] = g.wq; sp.out[0] = d_q; sp.out_dim[0] = d0; sp.blk_end[0] = (d0 + 7u) / 8u;
                    sp.W[1] = g.wk; sp.out[1] = d_k; sp.out_dim[1] = d1; sp.blk_end[1] = sp.blk_end[0] + (d1 + 7u) / 8u;
                    sp.W[2] = g.wv; sp.out[2] = d_v; sp.out_dim[2] = d2; sp.blk_end[2] = sp.blk_end[1] + (d2 + 7u) / 8u;
                    sp.W[3] = g.w_decay; sp.out[3] = d_dec; sp.out_dim[3] = d3; sp.blk_end[3] = sp.blk_end[2] + (d3 + 7u) / 8u;
                    sp.W[4] = g.w_beta; sp.out[4] = d_beta; sp.out_dim[4] = d4; sp.blk_end[4] = sp.blk_end[3] + (d4 + 7u) / 8u;
                    sp.W[5] = g.wo_gate; sp.out[5] = d_gate; sp.out_dim[5] = d5; sp.blk_end[5] = sp.blk_end[4] + (d5 + 7u) / 8u;
                    linear_fp16_fused(sp, d_x, T, E);
                } else if (use_fused_qkvg) {
                    // 3-GEMM aux-stream-safe fused GDP in private d_k (72 MiB): wk (9216) + wv (4608) + fused qgdb (4704).
                    // Never touches d_moe_h_f16 / d_moe_y_f32 / d_q, so aux_stream overlaps routed MoE with zero races!
                    const uint32_t ty = (uint32_t)((T + 63) / 64);
                    if (!linear_fp16(d_k, g.wk, d_x, T, NH * QK_DIM, E, err, /*reuse_f16_in=*/norm_f16 != nullptr)) return false;
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * QK_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_kc, gdp_k_hist[(size_t)gi], d_k, g.k_conv, (uint32_t)T, (uint32_t)(NH * QK_DIM), (uint32_t)cfg.gdp_conv_kernel);
                    if (!linear_fp16(d_k, g.wv, d_x, T, NH * V_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * V_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_vc, gdp_v_hist[(size_t)gi], d_k, g.v_conv, (uint32_t)T, (uint32_t)(NH * V_DIM), (uint32_t)cfg.gdp_conv_kernel);
                    if (!linear_fp16(d_k, g.wq, d_x, T, qgdb_dim, E, err, /*reuse_f16_in=*/true)) return false;
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((QK_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_qc, gdp_q_hist[(size_t)gi], d_k, g.q_conv, (uint32_t)T, (uint32_t)QK_DIM, (uint32_t)cfg.gdp_conv_kernel, (uint32_t)qgdb_dim, 0u);
                    const uint32_t gdb_tot = (uint32_t)(V_DIM + cfg.gdp_v_heads + NH * cfg.gdp_v_heads);
                    kernels::gdp_unpack_gdb_kernel<<<dim3((gdb_tot + 255u) / 256u, (uint32_t)T), 256, 0, stream>>>(
                        d_gate, d_dec, d_beta, d_k, (uint32_t)T, (uint32_t)qgdb_dim, (uint32_t)QK_DIM,
                        (uint32_t)V_DIM, (uint32_t)cfg.gdp_v_heads, (uint32_t)(NH * cfg.gdp_v_heads));
                } else {
                    if (!linear_fp16(d_q, g.wq, d_x, T, QK_DIM, E, err, /*reuse_f16_in=*/norm_f16 != nullptr)) return false;
                    if (!linear_fp16(d_k, g.wk, d_x, T, NH * QK_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_v, g.wv, d_x, T, NH * V_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_dec, g.w_decay, d_x, T, cfg.gdp_v_heads, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_beta, g.w_beta, d_x, T, NH * cfg.gdp_v_heads, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_gate, g.wo_gate, d_x, T, V_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                }

                float* qh_snap = save_gdp_snap ? gdp_q_hist_snap[(size_t)gi] : nullptr;
                float* kh_snap = save_gdp_snap ? gdp_k_hist_snap[(size_t)gi] : nullptr;
                float* vh_snap = save_gdp_snap ? gdp_v_hist_snap[(size_t)gi] : nullptr;
                float* s_snap  = save_gdp_snap ? gdp_S_snap[(size_t)gi] : nullptr;

                if (use_fused_qkvg) {
                    // conv1d + gdb unpack already launched inline above!
                } else if (!save_gdp_snap && T >= 64) {
                    uint32_t ty = (uint32_t)((T + 63) / 64);
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((QK_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_qc, gdp_q_hist[(size_t)gi], d_q, g.q_conv, (uint32_t)T, (uint32_t)QK_DIM, (uint32_t)cfg.gdp_conv_kernel);
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * QK_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_kc, gdp_k_hist[(size_t)gi], d_k, g.k_conv, (uint32_t)T, (uint32_t)(NH * QK_DIM), (uint32_t)cfg.gdp_conv_kernel);
                    kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * V_DIM + 255) / 256), ty), 256, 0, stream>>>(
                        d_vc, gdp_v_hist[(size_t)gi], d_v, g.v_conv, (uint32_t)T, (uint32_t)(NH * V_DIM), (uint32_t)cfg.gdp_conv_kernel);
                } else {
                    const uint32_t c_tot = (uint32_t)(QK_DIM + NH * QK_DIM + NH * V_DIM);
                kernels::conv1d_silu_qkv_kernel<<<(c_tot + 255u) / 256u, 256u, 0, stream>>>(
                    d_qc, gdp_q_hist[(size_t)gi], d_q, g.q_conv, qh_snap, (uint32_t)QK_DIM,
                    d_kc, gdp_k_hist[(size_t)gi], d_k, g.k_conv, kh_snap, (uint32_t)(NH * QK_DIM),
                    d_vc, gdp_v_hist[(size_t)gi], d_v, g.v_conv, vh_snap, (uint32_t)(NH * V_DIM),
                    (uint32_t)T, (uint32_t)cfg.gdp_conv_kernel,
                    (uint64_t)(save_gdp_snap ? gdp_live_total[gdp_stage[(size_t)gi]] : 0));
                }

                if (!save_gdp_snap && T >= 64 && cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 && NH == 3) {
                    dim3 gdp_g((uint32_t)cfg.gdp_v_heads, 2u);
                    kernels::gdp_chunkwise_wmma_kernel<<<gdp_g, 256u, sizeof(kernels::GdpChunkSmem), stream>>>(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        cfg.gdp_decay_lower_bound);
                } else if (cfg.gdp_v_head_dim == 64 && cfg.gdp_qk_head_dim == 128) {
                    kernels::launch_gdp_scan_cols(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                        cfg.gdp_decay_lower_bound, s_snap,
                        (uint64_t)(save_gdp_snap ? gdp_live_total[gdp_stage[(size_t)gi]] : 0), stream);
                } else {
                    kernels::gdp_scan_kernel<<<(uint32_t)cfg.gdp_v_heads, (uint32_t)cfg.gdp_v_head_dim, 0, stream>>>(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                        cfg.gdp_decay_lower_bound, s_snap,
                        (uint64_t)(save_gdp_snap ? gdp_live_total[gdp_stage[(size_t)gi]] : 0));
                }

                const uint32_t grp_sz = (uint32_t)(V_DIM / cfg.gdp_qk_heads);
                dim3 ggrid((uint32_t)cfg.gdp_qk_heads, (uint32_t)T);
                kernels::gdp_gated_rms_kernel<<<ggrid, 256, 0, stream>>>(
                    d_gdp_on, d_gdp_o, d_gate, g.o_norm, (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, grp_sz, cfg.norm_eps);

                if (!linear_fp16(d_u, g.wo, d_gdp_on, T, E, V_DIM, err)) return false;
                if (next_read_out) {
                    __half* const next_f16 = norm_f16_next(next_read_f16, next_read_out);
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        next_read_out, d_R, d_u, nullptr, bw.attn_write, bw.attn_retain,
                        next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR,
                        cfg.wr_max_forget, cfg.norm_eps, next_f16);
                    if (!norm_f16_pad(next_f16, (uint32_t)E, false)) return false;
                } else {
                    dim3 wgrid((uint32_t)((E + 255) / 256), (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            } else if (spec.mixer == '*') {
                const auto& a = bw.mqa;
                const int ai = spec.attn_idx;
                __half* const norm_f16 = norm_f16_out(d_x_f16);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_x, d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, norm_f16);
                if (!norm_f16_pad(norm_f16, (uint32_t)E, false)) return false;
                if (T <= 4 && (E & 7) == 0) {
                    kernels::FusedGemvSpec<4> sp{};
                    sp.W[0] = a.wq; sp.out[0] = d_q; sp.out_dim[0] = (uint32_t)Q_DIM; sp.blk_end[0] = ((uint32_t)Q_DIM + 7u) / 8u;
                    sp.W[1] = a.wk; sp.out[1] = d_k; sp.out_dim[1] = (uint32_t)KV_DIM; sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)KV_DIM + 7u) / 8u;
                    sp.W[2] = a.wv; sp.out[2] = d_v; sp.out_dim[2] = (uint32_t)KV_DIM; sp.blk_end[2] = sp.blk_end[1] + ((uint32_t)KV_DIM + 7u) / 8u;
                    sp.W[3] = a.idx_wk; sp.out[3] = d_idx_k_tmp; sp.out_dim[3] = (uint32_t)ID; sp.blk_end[3] = sp.blk_end[2] + ((uint32_t)ID + 7u) / 8u;
                    linear_fp16_fused(sp, d_x, T, E);
                } else {
                    if (!linear_fp16(d_q, a.wq, d_x, T, Q_DIM, E, err, /*reuse_f16_in=*/norm_f16 != nullptr)) return false;
                    if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_v, a.wv, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_idx_k_tmp, a.idx_wk, d_x, T, ID, E, err, /*reuse_f16_in=*/true)) return false;
                }
                if (opts.kv_q8) {
                    dim3 kvg((uint32_t)(KV_DIM / 32), (uint32_t)T);
                    kernels::kv_store_q8_kernel<<<kvg, 32u, 0, stream>>>(
                        kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                        d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)pos, pos_dev);
                    kernels::layernorm_to_q8_cache_kernel<<<(uint32_t)T, 128u, 0, stream>>>(
                        idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai], d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                        (uint32_t)T, (uint32_t)ID, (uint32_t)pos, pos_dev, cfg.dsa_norm_eps);
                } else {
                    dim3 kvg((uint32_t)((KV_DIM + 255) / 256), (uint32_t)T);
                    kernels::kv_store_fp16_kernel<<<kvg, 256, 0, stream>>>(
                        kv_k[(size_t)ai], kv_v[(size_t)ai], d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)pos, pos_dev);
                    kernels::layernorm_to_fp16_cache_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                        idx_k[(size_t)ai], d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                        (uint32_t)T, (uint32_t)ID, (uint32_t)pos, pos_dev, cfg.dsa_norm_eps);
                }

                const uint32_t seq_max = (uint32_t)(pos + T);
                const size_t scratch_tokens = ((size_t)dsa_batch * (size_t)opts.max_ctx) / 256u;
                const bool prefill_16h = (T >= 16 && cfg.head_dim == 256 && cfg.n_heads == 16 &&
                                          cfg.n_kv_heads == 1 && pos_dev == nullptr);
                // Issue #125: attention consumes the DSA selection for one sub-batch immediately, so
                // d_dsa_sel only needs dsa_sel_cap token rows instead of the full T rows. Kernel choice
                // stays keyed on the full chunk T; per-token kernels are offset by (dt0, pos+dt0).
                auto run_mqa_attn = [&](int dt0, int dT, const int32_t* sel_slice) {
                    const float* q_slice = d_q + (size_t)dt0 * (size_t)Q_DIM;
                    float* out_slice = d_k + (size_t)dt0 * (size_t)Q_DIM;
                    const uint32_t pos_slice = (uint32_t)(pos + dt0);
                    if (opts.kv_q8) {
                        if (prefill_16h && (size_t)seq_max <= scratch_tokens) {
                            // Issue #145: sparse prefill dequantizes only the selected rows inside the attention kernel
                            // (bit-identical __hmul2 dequant), skipping the full-prefix pre-dequant pass.
                            if (sel_slice != nullptr) {
                                if (mqa_rego) {
                                    kernels::attn_nope_mqa_f16_sparse_wmma256_kernel<true, true><<<(uint32_t)dT, 256u, 0, stream>>>(
                                        out_slice, q_slice, nullptr, nullptr,
                                        kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai],
                                        kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                                        sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                                } else {
                                    kernels::attn_nope_mqa_f16_sparse_wmma256_kernel<true><<<(uint32_t)dT, 256u, 0, stream>>>(
                                        out_slice, q_slice, nullptr, nullptr,
                                        kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai],
                                        kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                                        sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                                }
                            } else {
                                // Pre-dequantize KV prefix once into the free d_dsa_scores scratch (FP16 K + V) and run
                                // attention directly on FP16 with coalesced uint4 copies (no per-tile Q8 dequant).
                                __half* k16 = reinterpret_cast<__half*>(d_dsa_scores);
                                __half* v16 = k16 + (size_t)seq_max * 256u;
                                kernels::kv_dequant_q8_to_f16_kernel<<<(seq_max + 7u) / 8u, 256u, 0, stream>>>(
                                    k16, v16, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai],
                                    kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai], seq_max);
                                if (mqa_rego) {
                                    kernels::attn_nope_mqa_f16_sparse_wmma256_kernel<false, true><<<(uint32_t)dT, 256u, 0, stream>>>(
                                        out_slice, q_slice, k16, v16, nullptr, nullptr, nullptr, nullptr,
                                        sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                                } else {
                                    kernels::attn_nope_mqa_f16_sparse_wmma256_kernel<false><<<(uint32_t)dT, 256u, 0, stream>>>(
                                        out_slice, q_slice, k16, v16, nullptr, nullptr, nullptr, nullptr,
                                        sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                                }
                            }
                        } else if (T >= 64 && cfg.head_dim == 256 && sel_slice == nullptr && pos_dev == nullptr) {
                            dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((dT + 15) / 16));
                            kernels::attn_nope_mqa_q8_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                                out_slice, q_slice, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                                (uint32_t)dT, pos_slice, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                        } else if (T >= 16 && cfg.head_dim == 256 && cfg.n_heads == 16 && cfg.n_kv_heads == 1 && pos_dev == nullptr) {
                            kernels::attn_nope_mqa_q8_sparse_wmma_kernel<<<(uint32_t)dT, 128u, 0, stream>>>(
                                out_slice, q_slice, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                                sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                        } else if (cfg.head_dim == 256 && T <= 4) {
                            kernels::launch_attn_q8_decode_splitkv(
                                out_slice, d_dsa_scores, q_slice, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai],
                                kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai], sel_slice,
                                (uint32_t)dT, pos_slice, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                                (uint32_t)cfg.dsa_top_k, stream, (uint32_t)opts.decode_mqa_splitkv_s);
                        } else {
                            dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                            kernels::attn_nope_mqa_q8_d256_kernel<<<ag, 256u, 0, stream>>>(
                                out_slice, q_slice, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai], sel_slice,
                                (uint32_t)dT, pos_slice, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                                (uint32_t)cfg.dsa_top_k);
                        }
                    } else if (T >= 64 && cfg.head_dim == 256 && sel_slice == nullptr && pos_dev == nullptr) {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((dT + 15) / 16));
                        kernels::attn_nope_mqa_fp16_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                            out_slice, q_slice, kv_k[(size_t)ai], kv_v[(size_t)ai],
                            (uint32_t)dT, pos_slice, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                    } else if (cfg.head_dim == 256 && T <= 4) {
                        const uint32_t S = (T == 1) ? 16u : 8u;
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT, S);
                        kernels::attn_nope_mqa_fp16_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                            d_dsa_scores, q_slice, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_slice,
                            (uint32_t)dT, pos_slice, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k, S);
                        dim3 rg((uint32_t)cfg.n_heads, (uint32_t)dT);
                        kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                            out_slice, d_dsa_scores, (uint32_t)dT, (uint32_t)cfg.n_heads, S);
                    } else if (cfg.head_dim == 256) {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                        kernels::attn_nope_mqa_fp16_d256_kernel<<<ag, 256u, 0, stream>>>(
                            out_slice, q_slice, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_slice,
                            (uint32_t)dT, pos_slice, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k);
                    } else {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                        kernels::attn_nope_mqa_fp16_kernel<<<ag, (uint32_t)cfg.head_dim, 0, stream>>>(
                            out_slice, q_slice, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_slice,
                            (uint32_t)dT, pos_slice, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.head_dim, (uint32_t)cfg.dsa_top_k);
                    }
                };
                if (need_dsa) {
                    kernels::layernorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                        d_idx_qn, d_x, a.idx_q_norm_w, a.idx_q_norm_b, (uint32_t)T, (uint32_t)E, cfg.dsa_norm_eps);
                    if (!linear_fp16(d_idx_qi, a.idx_wq_b, d_idx_qn, T, IH * ID, E, err)) return false;
                    if (!linear_fp16(d_idx_wi, a.idx_weights, d_x, T, IH, E, err)) return false;

                    const uint32_t dsa_stride = (pos_dev != nullptr)
                        ? (uint32_t)opts.max_ctx
                        : (uint32_t)std::min<size_t>((size_t)opts.max_ctx, (size_t)(((size_t)pos + (size_t)T + 255u) & ~255u));
                    const int dsa_step_raw = (pos_dev != nullptr)
                        ? dsa_batch
                        : std::min(T, std::max(1, (int)(((size_t)dsa_batch * (size_t)opts.max_ctx) / (size_t)dsa_stride)));
                    const int dsa_step = std::max(1, std::min(dsa_step_raw, std::max(1, dsa_sel_cap)));
                    for (int dt0 = 0; dt0 < T; dt0 += dsa_step) {
                        int dT = std::min(dsa_step, T - dt0);
                        if (opts.kv_q8 && pos_dev == nullptr && ID == 128 && dT >= 16) {
                            const uint32_t max_seq = (uint32_t)(pos + dt0 + dT);
                            if (dsa_use_legacy_prefill() || IH > 4) {
                                dim3 sg((max_seq + 63u) / 64u, (uint32_t)((dT + 31) / 32));
                                kernels::dsa_scores_q8_wmma_prefill_kernel<<<sg, 128u, 0, stream>>>(
                                    d_dsa_scores,
                                    d_idx_qi + (size_t)dt0 * IH * ID,
                                    d_idx_wi + (size_t)dt0 * IH,
                                    idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                    (uint32_t)dT, (uint32_t)(pos + dt0), (uint32_t)IH,
                                    (uint32_t)cfg.dsa_top_k, dsa_stride);
                            } else {
                                launch_dsa_scores_prefill_persist(
                                    d_dsa_scores,
                                    d_idx_qi + (size_t)dt0 * IH * ID,
                                    d_idx_wi + (size_t)dt0 * IH,
                                    idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                    (uint32_t)dT, (uint32_t)(pos + dt0), (uint32_t)IH,
                                    (uint32_t)cfg.dsa_top_k, dsa_stride, max_seq, stream);
                            }
                        } else if (opts.kv_q8) {
                            if (!dsa_use_legacy_small() && IH == 4 && ID == 128 && dT >= 1 && dT <= 4) {
                                launch_dsa_scores_small_warp(
                                    d_dsa_scores,
                                    d_idx_qi + (size_t)dt0 * IH * ID,
                                    d_idx_wi + (size_t)dt0 * IH,
                                    idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                    (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                    (uint32_t)IH, (uint32_t)ID, (uint32_t)cfg.dsa_top_k, dsa_stride, stream);
                            } else {
                                uint32_t bx = (use_graph || use_verify_graph) ? 64u : std::min<uint32_t>(64u, (uint32_t)((pos + dt0 + dT + 255) / 256));
                                dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                                kernels::dsa_scores_q8_kernel<<<sg, 256, 0, stream>>>(
                                    d_dsa_scores,
                                    d_idx_qi + (size_t)dt0 * IH * ID,
                                    d_idx_wi + (size_t)dt0 * IH,
                                    idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                    (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev, (uint32_t)IH, (uint32_t)ID,
                                    (uint32_t)cfg.dsa_top_k, dsa_stride);
                            }
                        } else {
                            uint32_t bx = (use_graph || use_verify_graph) ? 64u : std::min<uint32_t>(64u, (uint32_t)((pos + dt0 + dT + 255) / 256));
                            dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                            kernels::dsa_scores_fp16_kernel<<<sg, 256, 0, stream>>>(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                idx_k[(size_t)ai],
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev, (uint32_t)IH, (uint32_t)ID,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        }
                        if (dsa_use_legacy_topk()) {
                            kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                                d_dsa_sel, d_dsa_scores,
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        } else {
                            uint32_t cap = kDsaTopkSmemCap;
                            if (pos_dev == nullptr) {
                                const uint32_t max_seq_tok = (uint32_t)(pos + dt0 + dT);
                                if (max_seq_tok < cap) cap = max_seq_tok;
                            }
                            const uint32_t smem_bytes = kDsaTopkSmemHeaderBytes + cap * 4u;
                            kernels::dsa_topk_smem_v2_kernel<<<(uint32_t)dT, 256, smem_bytes, stream>>>(
                                d_dsa_sel, d_dsa_scores,
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                (uint32_t)cfg.dsa_top_k, dsa_stride, cap);
                        }
                        run_mqa_attn(dt0, dT, d_dsa_sel);
                    }
                } else {
                    run_mqa_attn(0, T, nullptr);
                }

                if (!linear_fp16(d_u, a.wo, d_k, T, E, Q_DIM, err)) return false;
                if (next_read_out) {
                    __half* const next_f16 = norm_f16_next(next_read_f16, next_read_out);
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        next_read_out, d_R, d_u, nullptr, bw.attn_write, bw.attn_retain,
                        next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR,
                        cfg.wr_max_forget, cfg.norm_eps, next_f16);
                    if (!norm_f16_pad(next_f16, (uint32_t)E, false)) return false;
                } else {
                    dim3 wgrid((uint32_t)((E + 255) / 256), (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            } else if (next_read_out) {
                // FFN-only block (spec.mixer == 0): no mixer write, so read next_read_out directly from d_R!
                __half* const next_f16 = norm_f16_next(next_read_f16, next_read_out);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    next_read_out, d_R, next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, next_f16);
                if (!norm_f16_pad(next_f16, (uint32_t)E, false)) return false;
            }
            return true;
        };

        auto emit_dense_ffn = [&](const DenseFfnWeights& f, bool already_read = false, __half* pre_f16 = nullptr) -> bool {
            __half* norm_f16 = nullptr;
            if (!already_read) {
                norm_f16 = norm_f16_out(d_x_f16);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_sx, d_R, f.ffn_read, f.ffn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, norm_f16);
                if (!norm_f16_pad(norm_f16, (uint32_t)E, false)) return false;
            } else {
                norm_f16 = norm_f16_out(pre_f16);
            }
            if (!linear_fp16(d_ffn_h, f.w1, d_sx, T, FD, E, err, /*reuse_f16_in=*/norm_f16 != nullptr)) return false;
            if (!sqrelu_and_linear_fp16(d_u, f.w2, d_ffn_h, T, E, FD, err)) return false;
            dim3 wgrid((uint32_t)((E + 255) / 256), (uint32_t)T);
            kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                d_R, d_u, nullptr, f.ffn_write, f.ffn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
            return true;
        };

        // Helper to upload tiny GPU-resident verify inputs on Stage n_stages-1 before graph replay/capture
        auto upload_gpu_verify_inputs = [&]() -> bool {
            if (!out_gpu_verify || !gpu_verify_draft_toks) return true;
            const int D_v = T - 1;
            M5_CUDA_CHECK(cudaMemcpyAsync(d_verify_draft_toks, gpu_verify_draft_toks,
                                          (size_t)D_v * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (gpu_verify_stochastic) {
                M5_CUDA_CHECK(cudaMemcpyAsync(d_draft_q_probs, gpu_verify_draft_probs,
                                              (size_t)D_v * sizeof(float), cudaMemcpyHostToDevice, stream));
                M5_CUDA_CHECK(cudaMemcpyAsync(d_rng_seed, &gpu_verify_seed,
                                              sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            }
            return true;
        };

        // Fast replay path for per-T full-stage MTP Verify CUDA Graphs (1 launch per GPU stage!)
        if (use_verify_graph && decode_graphs.verify_stage_exec[T][0] != nullptr) {
            if (n_stages == 1 && !upload_gpu_verify_inputs()) return false;
            M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][0], stream));
            if (n_stages == 2) {
                if (!handoff_R_0_to_1(T, err)) return false;
                M5_CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (!upload_gpu_verify_inputs()) return false;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][1], stream));
            }
            add_hits((uint64_t)T * (uint64_t)K * (uint64_t)cfg.n_moe_layers, 0);
            pos += T;
            pos_pub.store(pos, std::memory_order_relaxed);
            if (out_gpu_verify) {
                const bool split_replay = decode_graphs.verify_split[T];
                if (split_replay) {
                    if (!run_split_lm_greedy_verify(T, err)) return false;
                }
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                *out_gpu_verify = *h_mtp_verify_res_pin;
            } else if (all_logits_out) {
                all_logits_out->resize((size_t)T * (size_t)cfg.vocab_size);
                M5_CUDA_CHECK(cudaMemcpyAsync(all_logits_out->data(), d_logits,
                                              (size_t)T * (size_t)cfg.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int t = 0; t < T; ++t) out_argmax_toks[t] = h_argmax_pin[t];
            }
            return true;
        }

        const bool capturing_verify = (use_verify_graph && decode_graphs.verify_stage_exec[T][0] == nullptr);
        if (capturing_verify) {
            if (n_stages == 1 && !upload_gpu_verify_inputs()) return false;
            M5_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            dim3 grid((uint32_t)((E + 255) / 256), (uint32_t)T);
            if (tok_embd_is_f16) {
                kernels::embed_replicate_u16_kernel<true><<<grid, 256, 0, stream>>>(
                    d_R, reinterpret_cast<const uint16_t*>(d_x), (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            } else {
                kernels::embed_replicate_u16_kernel<false><<<grid, 256, 0, stream>>>(
                    d_R, reinterpret_cast<const uint16_t*>(d_x), (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            }
        }

        // 2. Execute all 44 physical blocks (with 1 single d_R handoff at split_block in 2-GPU mode!).
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            if (n_stages == 2 && (int)bi == split_block) {
                if (capturing_verify) {
                    cudaGraph_t g0 = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &g0));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][0], g0, nullptr, nullptr, 0));
                    cudaGraphDestroy(g0);
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][0], stream));
                }
                if (!handoff_R_0_to_1(T, err)) return false;
                if (use_graph || use_verify_graph) {
                    pos_dev = d_pos;
                    M5_CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
                if (capturing_verify) {
                    if (!upload_gpu_verify_inputs()) return false;
                    M5_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                }
            }
            const auto& spec = cfg.blocks[bi];
            const auto& bw = blocks[bi];

            if (spec.ffn != 'E') {
                NvtxScope _nv_nm("NonMoE_Block");
                // Non-MoE block: capture entire block in 1 CUDA Graph for T=1 decode!
                auto run_non_moe = [&]() -> bool {
                    if (spec.ffn == '-') {
                        __half* const next_f16 = norm_f16_next(d_x_f16, d_sx);
                        if (!emit_mixer(spec, bw, d_sx, bw.dense_ffn.ffn_read, bw.dense_ffn.ffn_norm, next_f16)) return false;
                        if (!emit_dense_ffn(bw.dense_ffn, /*already_read=*/true, next_f16)) return false;
                    } else {
                        if (!emit_mixer(spec, bw)) return false;
                    }
                    return true;
                };
                if (use_graph) {
                    if (decode_graphs.block_exec[bi]) {
                        M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.block_exec[bi], stream));
                    } else {
                        if (!capture_and_launch(decode_graphs.block_exec[bi], run_non_moe, err)) return false;
                    }
                } else {
                    if (!run_non_moe()) return false;
                }
                continue;
            }

            // === SHORTCUT MoE BLOCK ===
            const auto& m = bw.moe;
            const int mi = spec.moe_idx;

            // --- Prefill fast path (T >= 16): Inkling-2-Mini Double-Buffered PCIe Streaming + V100 FP16 TC Batched MoE ---
            if (T >= 16) {
                NvtxScope _nv_pp_moe("MoE_Prefill_TC_PCIe");
                __half* const rx_f16 = norm_f16_out(d_x_f16);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_rx, d_R, m.sc_read, m.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, rx_f16);
                if (!norm_f16_pad(rx_f16, (uint32_t)E, false)) return false;
                // MQA mixers use d_dsa_scores and d_q. The routed MoE branch writes d_moe_h_f16 on the
                // main stream, so the MQA mixer can overlap only when both buffers live outside it
                // (Issue #95: dedicated on 2-GPU when VRAM allows; otherwise aliased and overlap stays off).
                const uintptr_t mh_lo = reinterpret_cast<uintptr_t>(d_moe_h_f16);
                const uintptr_t mh_hi = mh_lo + (size_t)moe_h_cap_rows * (size_t)FE * sizeof(__half);
                auto scratch_in_moe_h = [&](const void* p, size_t bytes) -> bool {
                    if (p == nullptr || bytes == 0) return false;
                    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                    return a < mh_hi && a + bytes > mh_lo;
                };
                const size_t splitkv_floats_ov = (size_t)258 * (size_t)cfg.n_heads *
                    ((cfg.n_heads == 16 && cfg.n_kv_heads == 1) ? 64u : 32u);
                const size_t dsa_scores_elems_ov = std::max((size_t)dsa_batch * (size_t)opts.max_ctx, splitkv_floats_ov);
                const size_t dsa_scores_bytes_ov = dsa_scores_elems_ov * sizeof(float);
                const size_t q_bytes_ov = (size_t)T * (size_t)std::max(Q_DIM, QK_DIM) * sizeof(float);
                const bool mqa_scratch_safe = !scratch_in_moe_h(d_dsa_scores, dsa_scores_bytes_ov) &&
                                              !scratch_in_moe_h(d_q, q_bytes_ov);
                const bool mixer_kind_ok = (spec.mixer != '*') || mqa_scratch_safe;
                const bool mixer_overlap_ok = (moe_overlap_enabled && mixer_kind_ok &&
                                              aux_stream != nullptr && ev_aux_dep != nullptr &&
                                              ev_aux_done != nullptr && d_sx != nullptr && d_R != nullptr &&
                                              d_k != nullptr && (alias_2gpu_active || alias_1gpu_active || d_q != nullptr));
                if (!linear_fp16(d_router_logits, m.gate, d_rx, T, NE, E, err, /*reuse_f16_in=*/rx_f16 != nullptr)) return false;
                kernels::moe_router_split_kernel<<<(uint32_t)T, router_tpb, 0, stream>>>(
                    d_top_idx, d_top_slot, d_top_w,
                    d_hits + (size_t)mi * NE,
                    d_slot_of + (size_t)mi * NE,
                    d_router_logits, m.router_bias,
                    (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                    cfg.router_bias_logit, cfg.routed_scale);
                if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                    kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                        d_verify_state, d_rx, (uint32_t)(T * E), nullptr, 0u, d_top_slot, (uint32_t)(T * K));
                }
                if (!linear_fp16(d_latent, m.down_proj, d_rx, T, LD, E, err, /*reuse_f16_in=*/true)) return false;
                // Record after all main-stream cuBLAS GEMMs of this routing phase: the aux stream shares the
                // per-stage cuBLAS handle/workspace, so main/aux GEMMs must not execute concurrently.
                if (mixer_overlap_ok) M5_CUDA_CHECK(cudaEventRecord(ev_aux_dep, stream));

                bool mixer_overlap_launched = false;
                auto overlap_fn = [&]() -> bool {
                    if (mixer_overlap_ok) {
                        // Launch mixer (attention/GDP branch) on the auxiliary stream so it overlaps the
                        // routed-expert grouped GEMMs launched next on the main stream. Independent data:
                        // mixer reads/writes d_R + d_x/d_q/...; routed branch uses d_moe_* only. linear_fp16
                        // scratch is aliased onto d_sx (written only at the end of emit_mixer on this stream).
                        cudaError_t we = cudaStreamWaitEvent(aux_stream, ev_aux_dep, 0);
                        if (we != cudaSuccess) {
                            err = std::string("aux wait failed: ") + cudaGetErrorString(we);
                            return false;
                        }
                        const cudaStream_t saved_stream = stream;
                        __half* saved_x_f16 = d_x_f16;
                        cublasStatus_t cs = cublasSetStream(cublas, aux_stream);
                        if (cs != CUBLAS_STATUS_SUCCESS) {
                            err = "cublasSetStream(aux) failed";
                            return false;
                        }
                        stream = aux_stream;
                        d_x_f16 = reinterpret_cast<__half*>(d_sx);
                        __half* const mix_next_h = (alias_2gpu_active || alias_1gpu_active)
                            ? reinterpret_cast<__half*>(d_k + (size_t)T * FE)
                            : reinterpret_cast<__half*>(d_q);
                        __half* const mix_next_f16 = norm_f16_next(mix_next_h, d_sx);
                        bool ok_mix = emit_mixer(spec, bw, d_sx, m.ffn_read, m.ffn_norm, mix_next_f16);
                        if (ok_mix) {
                            // Shared expert also runs on the aux stream right after the mixer. d_k / d_q are
                            // dead once the mixer is enqueued (stream-ordered), so reuse them for the shared
                            // expert hidden buffer / FP16 input scratch instead of the aliased d_ffn_h/d_x_f16.
                            NvtxScope _nv_sh("MoE_Shared_Expert");
                            d_x_f16 = mix_next_h;
                            float* sh_h = reinterpret_cast<float*>(d_k);
                            ok_mix = linear_fp16(sh_h, m.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/mix_next_f16 != nullptr);
                            if (ok_mix) ok_mix = sqrelu_and_linear_fp16(d_u2, m.sh_w2, sh_h, T, E, FE, err);
                        }
                        stream = saved_stream;
                        d_x_f16 = saved_x_f16;
                        cublasStatus_t rs = cublasSetStream(cublas, saved_stream);
                        if (rs != CUBLAS_STATUS_SUCCESS) {
                            err = "cublasSetStream(main) failed";
                            return false;
                        }
                        cudaError_t re = cudaEventRecord(ev_aux_done, aux_stream);
                        if (re != cudaSuccess) {
                            err = std::string("aux event record failed: ") + cudaGetErrorString(re);
                            return false;
                        }
                        mixer_overlap_launched = ok_mix;
                        return ok_mix;
                    }
                    __half* const next_f16 = norm_f16_next(d_x_f16, d_sx);
                    if (!emit_mixer(spec, bw, d_sx, m.ffn_read, m.ffn_norm, next_f16)) return false;
                    NvtxScope _nv_sh("MoE_Shared_Expert");
                    if (!linear_fp16(d_ffn_h, m.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/next_f16 != nullptr)) return false;
                    if (!sqrelu_and_linear_fp16(d_u2, m.sh_w2, d_ffn_h, T, E, FE, err)) return false;
                    return true;
                };
                if (!run_moe_prefill_tc(mi, T, overlap_fn, err)) return false;
                if (mixer_overlap_launched) {
                    M5_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_aux_done, 0));
                }

                NvtxScope _nv_up("MoE_UpProj_WR");
                __half* const up_f16 = norm_f16_out(d_x_f16);
                kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_routed_lat_n, d_routed_lat, m.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps, up_f16);
                if (!norm_f16_pad(up_f16, (uint32_t)LD, false)) return false;
                if (!linear_fp16(d_u, m.up_proj, d_routed_lat_n, T, E, LD, err, /*reuse_f16_in=*/up_f16 != nullptr)) return false;
                dim3 wgrid((uint32_t)((E + 255) / 256), (uint32_t)T);
                kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                    d_R, d_u, d_u2, m.ffn_write, m.ffn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                continue;
            }

            bool cpu_dispatched = false;
            const bool need_cpu_moe = (ram_slots > 0);

            // Phase A: Shortcut MoE routing + latent down_proj (+ D2H sync only when Host RAM experts exist!)
            {
                NvtxScope _nv_rt("MoE_Route_Sync");
                auto run_moe_route = [&]() -> bool {
                    __half* const rx_f16 = norm_f16_out(d_x_f16);
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_R, m.sc_read, m.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, rx_f16);
                    if (!norm_f16_pad(rx_f16, (uint32_t)E, false)) return false;
                    if (T <= 4 && (E & 7) == 0) {
                        kernels::FusedGemvSpec<2> sp{};
                        sp.W[0] = m.gate; sp.out[0] = d_router_logits; sp.out_dim[0] = (uint32_t)NE; sp.blk_end[0] = ((uint32_t)NE + 7u) / 8u;
                        sp.W[1] = m.down_proj; sp.out[1] = d_latent; sp.out_dim[1] = (uint32_t)LD; sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)LD + 7u) / 8u;
                        linear_fp16_fused(sp, d_rx, T, E);
                        kernels::moe_router_split_kernel<<<(uint32_t)T, router_tpb, 0, stream>>>(
                            d_top_idx, d_top_slot, d_top_w,
                            d_hits + (size_t)mi * NE,
                            d_slot_of + (size_t)mi * NE,
                            d_router_logits, m.router_bias,
                            (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                            cfg.router_bias_logit, cfg.routed_scale);
                        if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                            kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                                d_verify_state, d_rx, (uint32_t)(T * E), nullptr, 0u, d_top_slot, (uint32_t)(T * K));
                        }
                    } else {
                        if (!linear_fp16(d_router_logits, m.gate, d_rx, T, NE, E, err, /*reuse_f16_in=*/rx_f16 != nullptr)) return false;
                        kernels::moe_router_split_kernel<<<(uint32_t)T, router_tpb, 0, stream>>>(
                            d_top_idx, d_top_slot, d_top_w,
                            d_hits + (size_t)mi * NE,
                            d_slot_of + (size_t)mi * NE,
                            d_router_logits, m.router_bias,
                            (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                            cfg.router_bias_logit, cfg.routed_scale);
                        if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                            kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                                d_verify_state, d_rx, (uint32_t)(T * E), nullptr, 0u, d_top_slot, (uint32_t)(T * K));
                        }
                        if (!linear_fp16(d_latent, m.down_proj, d_rx, T, LD, E, err, /*reuse_f16_in=*/true)) return false;
                    }
                    if (need_cpu_moe) {
                        M5_CUDA_CHECK(cudaMemcpyAsync(h_top_idx_pin, d_top_idx, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        M5_CUDA_CHECK(cudaMemcpyAsync(h_top_slot_pin, d_top_slot, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        M5_CUDA_CHECK(cudaMemcpyAsync(h_top_w_pin, d_top_w, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        M5_CUDA_CHECK(cudaMemcpyAsync(h_latent_pin, d_latent, (size_t)T * LD * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    return true;
                };
                if (use_graph) {
                    if (decode_graphs.moe_route_exec[bi]) {
                        M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.moe_route_exec[bi], stream));
                    } else {
                        if (!capture_and_launch(decode_graphs.moe_route_exec[bi], run_moe_route, err)) return false;
                    }
                } else {
                    if (!run_moe_route()) return false;
                }
                if (need_cpu_moe) {
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (phase_backup_cap > 0) {
                        bool restored_any = false;
                        for (int tk = 0; tk < T * K; ++tk) {
                            if (h_top_slot_pin[tk] >= 0) continue;
                            int e = h_top_idx_pin[tk];
                            if (e < 0 || e >= NE) continue;
                            bool did = false;
                            if (!try_restore_phase_expert(mi, e, did, err)) return false;
                            if (did) restored_any = true;
                            int vs = h_slot_of[(size_t)mi][(size_t)e];
                            if (vs >= 0) h_top_slot_pin[tk] = vs;
                        }
                        if (restored_any) {
                            if (!sync_slot_table(err)) return false;
                            M5_CUDA_CHECK(cudaMemcpyAsync(d_top_slot, h_top_slot_pin,
                                                          (size_t)T * K * sizeof(int32_t),
                                                          cudaMemcpyHostToDevice, stream));
                        }
                    }
                }
            }

            // Dispatch CPU miss experts asynchronously while V100 executes Phase B!
            if (need_cpu_moe) {
                cpu_jobs.clear();
                uint64_t hit_inc = 0, miss_inc = 0;
                for (int tk = 0; tk < T * K; ++tk) {
                    if (h_top_slot_pin[tk] >= 0) {
                        ++hit_inc;
                    } else {
                        ++miss_inc;
                        int e = h_top_idx_pin[tk];
                        if (e < 0 || e >= NE) { err = "router returned invalid expert index"; return false; }
                        int rslot = h_ram_slot_of[(size_t)mi][(size_t)e];
                        int t = tk / K;
                        Mxfp4CpuPool::Job job;
                        job.blob = h_ram_experts.data() + (size_t)rslot * expert_bytes;
                        job.latent = h_latent_pin + (size_t)t * LD;
                        job.out = h_cpu_job_outs.data() + (size_t)tk * LD;
                        job.weight = h_top_w_pin[tk];
                        cpu_jobs.push_back(job);
                    }
                }
                add_hits(hit_inc, miss_inc);
                if (!cpu_jobs.empty()) {
                    cpu_pool->submit_async(cpu_jobs.data(), (int)cpu_jobs.size(), LD, FE,
                                           cfg.sqrelu_clamp_scale, opts.mxfp4_split_half);
                    cpu_dispatched = true;
                }
            } else {
                add_hits((uint64_t)T * (uint64_t)K, 0);
            }

            // Phase B: Mixer (GDP/MQA, fused WR write + shared_experts read) + GPU VRAM MXFP4 experts + Shared Expert
            {
                NvtxScope _nv_body("MoE_Body_Launch");
                auto run_moe_body = [&]() -> bool {
                    __half* const next_f16 = norm_f16_next(d_x_f16, d_sx);
                    if (!emit_mixer(spec, bw, d_sx, m.ffn_read, m.ffn_norm, next_f16)) return false;
                    {
                        launch_moe_up(reinterpret_cast<__half*>(d_moe_h), d_latent, d_top_slot, T, K, FE, LD);
                        launch_moe_down(d_routed_lat, reinterpret_cast<const __half*>(d_moe_h),
                                        d_top_slot, d_top_w, T, K, FE, LD);
                    }
                    if (!linear_fp16(d_ffn_h, m.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/next_f16 != nullptr)) return false;
                    if (!sqrelu_and_linear_fp16(d_u2, m.sh_w2, d_ffn_h, T, E, FE, err)) return false;
                    return true;
                };
                if (use_graph) {
                    if (decode_graphs.moe_body_exec[bi]) {
                        M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.moe_body_exec[bi], stream));
                    } else {
                        if (!capture_and_launch(decode_graphs.moe_body_exec[bi], run_moe_body, err)) return false;
                    }
                } else {
                    if (!run_moe_body()) return false;
                }
            }

            // Join CPU miss experts
            if (cpu_dispatched) {
                NvtxScope _nv_cw("CPU_Wait_Sum");
                cpu_pool->wait();
                std::memset(h_cpu_lat_sum_pin, 0, (size_t)T * LD * sizeof(float));
                for (int tk = 0; tk < T * K; ++tk) {
                    if (h_top_slot_pin[tk] >= 0) continue;
                    int t = tk / K;
                    const float* src = h_cpu_job_outs.data() + (size_t)tk * LD;
                    float* dst = h_cpu_lat_sum_pin + (size_t)t * LD;
                    for (int d = 0; d < LD; ++d) dst[d] += src[d];
                }
            }

            // Phase C: (optional H2D + add_vec) -> Latent RMSNorm -> up_proj -> Wide Residual write
            {
                NvtxScope _nv_fin("MoE_Finish");
                auto run_moe_fin = [&](bool with_cpu) -> bool {
                    if (with_cpu) {
                        M5_CUDA_CHECK(cudaMemcpyAsync(d_cpu_lat_sum, h_cpu_lat_sum_pin,
                                                      (size_t)T * LD * sizeof(float), cudaMemcpyHostToDevice, stream));
                        kernels::add_vec_kernel<<<(uint32_t)(((size_t)T * LD + 255) / 256), 256, 0, stream>>>(
                            d_routed_lat, d_cpu_lat_sum, (size_t)T * LD);
                    }
                    __half* const up_f16 = norm_f16_out(d_x_f16);
                    kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                        d_routed_lat_n, d_routed_lat, m.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps, up_f16);
                    if (!norm_f16_pad(up_f16, (uint32_t)LD, false)) return false;
                    if (!linear_fp16(d_u, m.up_proj, d_routed_lat_n, T, E, LD, err, /*reuse_f16_in=*/up_f16 != nullptr)) return false;
                    dim3 wgrid((uint32_t)((E + 255) / 256), (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, d_u2, m.ffn_write, m.ffn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    return true;
                };
                if (use_graph) {
                    auto& gexec = cpu_dispatched ? decode_graphs.moe_fin_cpu_exec[bi] : decode_graphs.moe_fin_nocpu_exec[bi];
                    if (gexec) {
                        M5_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                    } else {
                        if (!capture_and_launch(gexec, [&]() { return run_moe_fin(cpu_dispatched); }, err)) return false;
                    }
                } else {
                    if (!run_moe_fin(cpu_dispatched)) return false;
                }
            }
        }

        pos += T;
        pos_pub.store(pos, std::memory_order_relaxed);

        // Official MistralLarge5Model.forward() feeds post-wide_residual_readout, post-out_norm hidden states into MTP!
        if (save_mtp_h && mtp.loaded) {
            kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                d_mtp_h, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
        }

        if (out_gpu_verify) {
            NvtxScope _nv_lm("LM_Head_GPU_Verify");
            if (!capturing_verify && !upload_gpu_verify_inputs()) return false;
            __half* const lm_f16 = norm_f16_out(d_x_f16);
            kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, lm_f16);
            const bool split_greedy = (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr &&
                                       !gpu_verify_stochastic && !opts.target_lmhead_mx);
            if (split_greedy) {
                if (capturing_verify) {
                    cudaGraph_t gf = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &gf));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][n_stages - 1], gf, nullptr, nullptr, 0));
                    cudaGraphDestroy(gf);
                    decode_graphs.verify_for_dsa[T] = need_dsa;
                    decode_graphs.verify_mode[T] = v_mode;
                    decode_graphs.verify_split[T] = true;
                    decode_graphs.verify_temp[T] = gpu_verify_temp;
                    decode_graphs.verify_min_p[T] = gpu_verify_min_p;
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
                }
                if (!run_split_lm_greedy_verify(T, err)) return false;
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                *out_gpu_verify = *h_mtp_verify_res_pin;
            } else {
                if (gpu_verify_stochastic) {
                    if (!emit_target_lm_head_logits(d_x, T, err, lm_f16 != nullptr)) return false;
                    kernels::mtp_verify_stochastic_minp_gpu_kernel<<<1u, 1024u, 0, stream>>>(
                        d_mtp_verify_res, d_mtp_h, d_logits, d_draft_logits_save,
                        d_verify_draft_toks, d_draft_q_probs, d_rng_seed,
                        gpu_verify_temp, gpu_verify_min_p,
                        (uint32_t)(T - 1), (uint32_t)cfg.vocab_size, (uint32_t)E);
                } else {
                    if (!emit_lm_head_argmax_gpu(d_x, T, err, lm_f16 != nullptr)) return false;
                    if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                        kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                            d_verify_state, d_x, (uint32_t)(T * E), nullptr, 0u, nullptr, 0u);
                    }
                    kernels::mtp_verify_greedy_gpu_kernel<<<1u, 256u, 0, stream>>>(
                        d_mtp_verify_res, d_mtp_h, d_verify_draft_toks, d_argmax,
                        (opts.enable_gpu_verify ? d_verify_state : nullptr),
                        (uint32_t)(T - 1), (uint32_t)E);
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(h_mtp_verify_res_pin, d_mtp_verify_res,
                                              sizeof(kernels::MtpVerifyResult), cudaMemcpyDeviceToHost, stream));
                if (capturing_verify) {
                    cudaGraph_t gf = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &gf));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][n_stages - 1], gf, nullptr, nullptr, 0));
                    cudaGraphDestroy(gf);
                    decode_graphs.verify_for_dsa[T] = need_dsa;
                    decode_graphs.verify_mode[T] = v_mode;
                    decode_graphs.verify_split[T] = false;
                    decode_graphs.verify_temp[T] = gpu_verify_temp;
                    decode_graphs.verify_min_p[T] = gpu_verify_min_p;
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
                }
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                *out_gpu_verify = *h_mtp_verify_res_pin;
            }
        } else if (all_logits_out) {
            NvtxScope _nv_lm("LM_Head_AllLogits");
            __half* const lm_f16 = norm_f16_out(d_x_f16);
            kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, lm_f16);
            if (chunked_vocab) {
                if (!compute_lm_head_host(d_x, T, *all_logits_out, false, err, lm_f16 != nullptr)) return false;
            } else {
                if (!emit_target_lm_head_logits(d_x, T, err, lm_f16 != nullptr)) return false;
                if (capturing_verify) {
                    cudaGraph_t gf = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &gf));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][n_stages - 1], gf, nullptr, nullptr, 0));
                    cudaGraphDestroy(gf);
                    decode_graphs.verify_for_dsa[T] = need_dsa;
                    decode_graphs.verify_mode[T] = v_mode;
                    decode_graphs.verify_split[T] = false;
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
                }
                all_logits_out->resize((size_t)T * (size_t)cfg.vocab_size);
                M5_CUDA_CHECK(cudaMemcpyAsync(all_logits_out->data(), d_logits,
                                              (size_t)T * (size_t)cfg.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else if (all_logits_argmax && out_argmax_toks) {
            NvtxScope _nv_lm("LM_Head_Argmax");
            auto run_lm_greedy = [&]() -> bool {
                __half* const lm_f16 = norm_f16_out(d_x_f16);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, lm_f16);
                if (!emit_lm_head_argmax_gpu(d_x, T, err, lm_f16 != nullptr)) return false;
                if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                    // For T == 1 greedy decode graph, hash d_argmax[0] directly inside the graph!
                    // For T >= 2 MTP verify, inspect d_x inside graph and hash accepted prefix after acceptance check.
                    kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                        d_verify_state, d_x, (uint32_t)(T * E), (T == 1) ? d_argmax : nullptr, (T == 1) ? 1u : 0u, nullptr, 0u);
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin, d_argmax, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                return true;
            };
            if (capturing_verify) {
                if (!run_lm_greedy()) return false;
                cudaGraph_t gf = nullptr;
                M5_CUDA_CHECK(cudaStreamEndCapture(stream, &gf));
                M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][n_stages - 1], gf, nullptr, nullptr, 0));
                cudaGraphDestroy(gf);
                decode_graphs.verify_for_dsa[T] = need_dsa;
                decode_graphs.verify_mode[T] = v_mode;
                decode_graphs.verify_split[T] = false;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
            } else if (use_graph && lm_split_V == 0) {
                if (decode_graphs.lm_head_greedy_exec) {
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.lm_head_greedy_exec, stream));
                } else {
                    if (!capture_and_launch(decode_graphs.lm_head_greedy_exec, run_lm_greedy, err)) return false;
                }
            } else {
                if (!run_lm_greedy()) return false;
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int t = 0; t < T; ++t) out_argmax_toks[t] = h_argmax_pin[t];
        } else if (compute_logits && logits_out) {
            NvtxScope _nv_lm("LM_Head");
            const float* R_last = d_R + (size_t)(T - 1) * WR * E;
            if (chunked_vocab) {
                kernels::wr_read_rms_kernel<<<1u, wr_tpb, 0, stream>>>(
                    d_x, R_last, d_wr_readout, d_out_norm, 1u, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                    kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                        d_verify_state, d_x, (uint32_t)E, nullptr, 0u, nullptr, 0u);
                }
                if (!compute_lm_head_host(d_x, 1, *logits_out, false, err)) return false;
            } else {
                auto run_lm = [&]() -> bool {
                    kernels::wr_read_rms_kernel<<<1u, wr_tpb, 0, stream>>>(
                        d_x, R_last, d_wr_readout, d_out_norm, 1u, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                        kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                            d_verify_state, d_x, (uint32_t)E, nullptr, 0u, nullptr, 0u);
                    }
                    if (!emit_target_lm_head_logits(d_x, 1, err)) return false;
                    return true;
                };
                if (use_graph && lm_split_V == 0) {
                    if (decode_graphs.lm_head_exec) {
                        M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.lm_head_exec, stream));
                    } else {
                        if (!capture_and_launch(decode_graphs.lm_head_exec, run_lm, err)) return false;
                    }
                } else {
                    if (!run_lm()) return false;
                }
                logits_out->resize((size_t)cfg.vocab_size);
                M5_CUDA_CHECK(cudaMemcpyAsync(logits_out->data(), d_logits,
                                              (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            stage1_r_busy = false;
        } else if (gpu_sample != nullptr && gpu_sample->active) {
            NvtxScope _nv_lm("LM_Head_GPU_Sample");
            const float* R_last = d_R + (size_t)(T - 1) * WR * E;
            kernels::wr_read_rms_kernel<<<1u, wr_tpb, 0, stream>>>(
                d_x, R_last, d_wr_readout, d_out_norm, 1u, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                    d_verify_state, d_x, (uint32_t)E, nullptr, 0u, nullptr, 0u);
            }
            if (!emit_target_lm_head_logits(d_x, 1, err)) return false;
            const uint64_t s = gpu_sample->seed;
            M5_CUDA_CHECK(cudaMemcpyAsync(d_rng_seed, &s, sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            if (gpu_sample->top_p >= 1.0f && gpu_sample->top_k <= 0) {
                kernels::sample_minp_f32_kernel<<<1u, 1024u, 0, stream>>>(
                    d_draft_sample, nullptr, d_logits, d_rng_seed,
                    gpu_sample->temp, gpu_sample->min_p, (uint32_t)cfg.vocab_size);
            } else {
                kernels::sample_general_f32_kernel<<<1u, 1024u, 0, stream>>>(
                    d_draft_sample, d_logits, d_rng_seed,
                    gpu_sample->temp, gpu_sample->min_p, gpu_sample->top_p,
                    gpu_sample->top_k, (uint32_t)cfg.vocab_size);
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(h_draft_sample_pin, d_draft_sample,
                                          sizeof(kernels::MtpDraftSample), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            gpu_sample->tok = h_draft_sample_pin->tok;
            gpu_sample->prob = h_draft_sample_pin->prob;
            stage1_r_busy = false;
        } else if (n_stages == 2 && p2p_ok && ev_stage1_done != nullptr) {
            M5_CUDA_CHECK(cudaEventRecord(ev_stage1_done, stages[1].stream));
            stage1_r_busy = true;
        }
        if (dR_async_chunk) {
            M5_CUDA_CHECK(cudaEventRecord(ev_s1buf_done[dR_cur_buf], stages[1].stream));
        }
        return true;
    }

    // MTP forward pass for T tokens (T=1 for autoregressive drafting; T>=1 for MTP KV prefill sync).
    bool mtp_forward(const int32_t* toks, const float* d_h_in, int T, int start_mtp_pos,
                     bool compute_next_tok, float* d_h_out, int32_t* next_tok_out, std::string& err,
                     std::vector<float>* draft_logits_out = nullptr,
                     float* out_conf_prob = nullptr,
                     int gpu_stoch_slot = -1,
                     float stoch_temp = 0.0f, float stoch_min_p = 0.0f, uint64_t stoch_seed = 0) {
        if (!mtp.loaded) { err = "MTP not loaded"; return false; }
        if (start_mtp_pos + T > opts.max_ctx) { err = "MTP context overflow"; return false; }
        if (tp2) {
            return tp2->mtp_forward(toks, T, start_mtp_pos, compute_next_tok,
                                    (compute_next_tok || draft_logits_out != nullptr),
                                    next_tok_out, draft_logits_out, out_conf_prob, err);
        }
        if (!switch_stage(n_stages - 1, err)) return false;

        const int E = cfg.dim;
        const int NE = cfg.n_experts;
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        const int FE = cfg.expert_hidden_dim;
        const int Q_DIM = cfg.n_heads * cfg.head_dim;
        const int KV_DIM = cfg.n_kv_heads * cfg.head_dim;
        const int IH = cfg.dsa_n_heads;
        const int ID = cfg.dsa_head_dim;
        const int mi = mtp.moe_idx;
        const uint32_t router_tpb = (NE == 512 && K <= 16) ? 32u : 256u;
        const bool norm_f16_ready = (T >= 5) && !(opts.use_scaled_f16 && d_row_exp != nullptr);
        auto norm_f16_out = [&](__half* dst) -> __half* {
            return (norm_f16_ready && dst != nullptr) ? dst : nullptr;
        };
        auto norm_f16_pad = [&](__half* dst, uint32_t dim, bool logits_rows) -> bool {
            if (dst == nullptr) return true;
            const uint32_t tg = (T <= max_batch_T && !logits_rows) ? (uint32_t)((T + 7) & ~7) : (uint32_t)T;
            if (tg > (uint32_t)T) {
                M5_CUDA_CHECK(cudaMemsetAsync(dst + (size_t)T * (size_t)dim, 0,
                    (size_t)(tg - (uint32_t)T) * (size_t)dim * sizeof(__half), stream));
            }
            return true;
        };

        // 1. Upload token embeddings [T, E] -> concat(RMSNorm(e), RMSNorm(h)) -> mtp_linear -> d_mtp_res [T, E]
        const bool use_mtp_buf = (T <= kBaseBatchT && h_mtp_emb_ring[0] != nullptr && ev_mtp_emb_done[0] != nullptr);
        int mtp_emb_slot = 0;
        uint16_t* mtp_emb_u16 = nullptr;
        if (use_mtp_buf) {
            mtp_emb_slot = mtp_emb_idx;
            mtp_emb_idx = (mtp_emb_idx + 1) % kMtpEmbRing;
            if (mtp_emb_busy[mtp_emb_slot]) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_mtp_emb_done[mtp_emb_slot]));
                mtp_emb_busy[mtp_emb_slot] = false;
            }
            mtp_emb_u16 = reinterpret_cast<uint16_t*>(h_mtp_emb_ring[mtp_emb_slot]);
        } else {
            if (emb_host_busy) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_emb_host_done));
                emb_host_busy = false;
            }
            if (mtp_host_busy) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_mtp_host_done));
                mtp_host_busy = false;
            }
            mtp_emb_u16 = reinterpret_cast<uint16_t*>(h_emb_pin);
        }
        for (int t = 0; t < T; ++t) {
            int32_t id = toks[t];
            if (id < 0 || id >= cfg.vocab_size) id = 0;
            std::memcpy(mtp_emb_u16 + (size_t)t * E, h_tok_embd + (size_t)id * E, (size_t)E * sizeof(uint16_t));
        }
        M5_CUDA_CHECK(cudaMemcpyAsync(d_mtp_emb, mtp_emb_u16, (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (use_mtp_buf) {
            M5_CUDA_CHECK(cudaEventRecord(ev_mtp_emb_done[mtp_emb_slot], stream));
            mtp_emb_busy[mtp_emb_slot] = true;
        } else {
            M5_CUDA_CHECK(cudaEventRecord(ev_mtp_host_done, stream));
            mtp_host_busy = true;
        }

        // Issue #65: Prefill KV-only fast path! When MTP only needs to populate its KV + DSA indexer caches
        // (no next token, no hidden output, no logits), skip wq, DSA scoring/Top-K, attention, wo, router,
        // shared expert, and all 512 routed experts (100% lossless because MTP attention is causal).
        const bool kv_only_prefill = (!compute_next_tok && d_h_out == nullptr && draft_logits_out == nullptr && gpu_stoch_slot < 0);
        if (kv_only_prefill) {
            NvtxScope _nv_mkv("MTP_Prefill_KV_Only");
            const uint16_t* emb_u16 = reinterpret_cast<const uint16_t*>(d_mtp_emb);
            const bool fp16_cat = (T >= 5);
            if (fp16_cat) {
                const int T_pad = (T <= max_batch_T) ? ((T + 7) & ~7) : T;
                if (tok_embd_is_f16) {
                    kernels::mtp_concat_norm_u16_f16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x_f16, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                } else {
                    kernels::mtp_concat_norm_u16_f16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x_f16, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                }
                if (T_pad > T) {
                    M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + (size_t)T * 2u * E, 0,
                        (size_t)(T_pad - T) * 2u * E * sizeof(__half), stream));
                }
                if (!linear_fp16(d_mtp_res, mtp.linear, nullptr, T, E, 2 * E, err, /*reuse_f16_in=*/true)) return false;
            } else {
                if (tok_embd_is_f16) {
                    kernels::mtp_concat_norm_u16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                } else {
                    kernels::mtp_concat_norm_u16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                }
                if (!linear_fp16(d_mtp_res, mtp.linear, d_x, T, E, 2 * E, err)) return false;
            }
            const auto& a = mtp.mqa;
            __half* const nc_f16 = norm_f16_out(d_x_f16);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_x, d_mtp_res, mtp.attn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps, nc_f16);
            if (!norm_f16_pad(nc_f16, (uint32_t)E, false)) return false;
            if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/nc_f16 != nullptr)) return false;
            if (!linear_fp16(d_v, a.wv, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
            if (!linear_fp16(d_idx_k_tmp, a.idx_wk, d_x, T, ID, E, err, /*reuse_f16_in=*/true)) return false;
            if (opts.kv_q8) {
                dim3 kvg((uint32_t)(KV_DIM / 32), (uint32_t)T);
                kernels::kv_store_q8_kernel<<<kvg, 32u, 0, stream>>>(
                    mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                    d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)start_mtp_pos, nullptr);
                kernels::layernorm_to_q8_cache_kernel<<<(uint32_t)T, 128u, 0, stream>>>(
                    mtp_idx_k_q8, mtp_idx_k_s, d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                    (uint32_t)T, (uint32_t)ID, (uint32_t)start_mtp_pos, nullptr, cfg.dsa_norm_eps);
            } else {
                dim3 kvg((uint32_t)((KV_DIM + 255) / 256), (uint32_t)T);
                kernels::kv_store_fp16_kernel<<<kvg, 256, 0, stream>>>(
                    mtp_kv_k, mtp_kv_v, d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)start_mtp_pos, nullptr);
                kernels::layernorm_to_fp16_cache_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    mtp_idx_k, d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                    (uint32_t)T, (uint32_t)ID, (uint32_t)start_mtp_pos, nullptr, cfg.dsa_norm_eps);
            }
            return true;
        }

        const bool mtp_need_dsa = (start_mtp_pos + T > cfg.dsa_top_k);
        const bool chunked_vocab = (logits_alloc_V > 0 && logits_alloc_V < cfg.vocab_size);
        const bool use_gpu_stoch = (gpu_stoch_slot >= 0 && gpu_stoch_slot < 3 && !chunked_vocab &&
                                    d_draft_logits_save != nullptr && next_tok_out != nullptr);
        const bool mtp_is_stoch_cpu = (!use_gpu_stoch && draft_logits_out != nullptr);
        const int m_mode = use_gpu_stoch ? 2
                         : (mtp_is_stoch_cpu ? 3
                         : ((compute_next_tok && next_tok_out != nullptr) ? 1 : 0));
        const bool use_mtp_graph = (T == 1 && opts.use_cuda_graph && ram_slots == 0 && phase_borrowed == 0 &&
                                    d_h_in == d_mtp_h && d_h_out == d_mtp_h_next &&
                                    ((m_mode == 1) || (m_mode == 2) || (m_mode == 3 && !chunked_vocab)) &&
                                    (lm_split_V == 0 || m_mode == 1 || d_lm_head_mx != nullptr || d_lm_head_i8 != nullptr));
        int32_t mpos_val = start_mtp_pos;
        const int32_t* mpos_dev = nullptr;
        if (use_gpu_stoch) {
            M5_CUDA_CHECK(cudaMemcpyAsync(d_rng_seed, &stoch_seed, sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        }
        if (use_mtp_graph) {
            if (decode_graphs.mtp_mode != 0 &&
                (decode_graphs.mtp_for_dsa != mtp_need_dsa || decode_graphs.mtp_mode != m_mode ||
                 (m_mode == 2 && (decode_graphs.mtp_temp != stoch_temp || decode_graphs.mtp_min_p != stoch_min_p)))) {
                decode_graphs.destroy_mtp();
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_pos, &mpos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            mpos_dev = d_pos;
            cudaGraphExec_t& gexec = (m_mode == 2) ? decode_graphs.mtp_draft_stoch_exec[gpu_stoch_slot]
                                                   : decode_graphs.mtp_draft_exec;
            if (gexec) {
                M5_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
                stats.expert_hits += (uint64_t)K;
                if (decode_graphs.mtp_split) {
                    if (!run_split_lm_greedy_draft(err)) return false;
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    *next_tok_out = h_draft_sample_pin->tok;
                    if (out_conf_prob) *out_conf_prob = h_draft_sample_pin->prob;
                } else if (m_mode == 3) {
                    draft_logits_out->resize((size_t)cfg.vocab_size);
                    M5_CUDA_CHECK(cudaMemcpyAsync(draft_logits_out->data(), d_logits,
                                                  (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else if (m_mode == 2 || (m_mode == 1 && !chunked_vocab)) {
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    *next_tok_out = h_draft_sample_pin->tok;
                    if (out_conf_prob) *out_conf_prob = h_draft_sample_pin->prob;
                } else {
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                    *next_tok_out = h_argmax_pin[0];
                    if (out_conf_prob) *out_conf_prob = 1.0f;
                }
                return true;
            }
            M5_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        }

        {
            const uint16_t* emb_u16 = reinterpret_cast<const uint16_t*>(d_mtp_emb);
            if (T <= 4) {
                if (tok_embd_is_f16) {
                    kernels::mtp_concat_norm_u16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                } else {
                    kernels::mtp_concat_norm_u16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                }
                if (!linear_fp16(d_mtp_res, mtp.linear, d_x, T, E, 2 * E, err)) return false;
            } else {
                const int T_pad = (T <= max_batch_T) ? ((T + 7) & ~7) : T;
                if (tok_embd_is_f16) {
                    kernels::mtp_concat_norm_u16_f16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x_f16, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                } else {
                    kernels::mtp_concat_norm_u16_f16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                        d_x_f16, emb_u16, d_h_in, mtp.norm_e, mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                }
                if (T_pad > T) {
                    M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + (size_t)T * 2u * E, 0,
                        (size_t)(T_pad - T) * 2u * E * sizeof(__half), stream));
                }
                if (!linear_fp16(d_mtp_res, mtp.linear, nullptr, T, E, 2 * E, err, /*reuse_f16_in=*/true)) return false;
            }
        }

        // 2. Shortcut MoE early routing (reads d_mtp_res BEFORE attention!)
        {
            __half* const sc_f16 = norm_f16_out(d_x_f16);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_rx, d_mtp_res, mtp.sc_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps, sc_f16);
            if (!norm_f16_pad(sc_f16, (uint32_t)E, false)) return false;
            if (T <= 4 && (E & 7) == 0) {
                kernels::FusedGemvSpec<2> sp{};
                sp.W[0] = mtp.gate; sp.out[0] = d_router_logits; sp.out_dim[0] = (uint32_t)NE;
                sp.blk_end[0] = ((uint32_t)NE + 7u) / 8u;
                sp.W[1] = mtp.down_proj; sp.out[1] = d_latent; sp.out_dim[1] = (uint32_t)LD;
                sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)LD + 7u) / 8u;
                linear_fp16_fused(sp, d_rx, T, E);
                kernels::moe_router_split_kernel<<<(uint32_t)T, router_tpb, 0, stream>>>(
                    d_top_idx, d_top_slot, d_top_w,
                    d_hits + (size_t)mi * NE,
                    d_slot_of + (size_t)mi * NE,
                    d_router_logits, mtp.router_bias,
                    (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                    cfg.router_bias_logit, cfg.routed_scale);
            } else {
                if (!linear_fp16(d_router_logits, mtp.gate, d_rx, T, NE, E, err, /*reuse_f16_in=*/sc_f16 != nullptr)) return false;
                kernels::moe_router_split_kernel<<<(uint32_t)T, router_tpb, 0, stream>>>(
                    d_top_idx, d_top_slot, d_top_w,
                    d_hits + (size_t)mi * NE,
                    d_slot_of + (size_t)mi * NE,
                    d_router_logits, mtp.router_bias,
                    (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                    cfg.router_bias_logit, cfg.routed_scale);
                if (!linear_fp16(d_latent, mtp.down_proj, d_rx, T, LD, E, err, /*reuse_f16_in=*/true)) return false;
            }
        }

        auto run_mtp_mqa = [&]() -> bool {
            NvtxScope _nv_mmqa("MTP_MQA_DSA");
            const auto& a = mtp.mqa;
            __half* const amq_f16 = norm_f16_out(d_x_f16);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_x, d_mtp_res, mtp.attn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps, amq_f16);
            if (!norm_f16_pad(amq_f16, (uint32_t)E, false)) return false;
            if (T <= 4 && (E & 7) == 0) {
                kernels::FusedGemvSpec<4> sp{};
                sp.W[0] = a.wq; sp.out[0] = d_q; sp.out_dim[0] = (uint32_t)Q_DIM;
                sp.blk_end[0] = ((uint32_t)Q_DIM + 7u) / 8u;
                sp.W[1] = a.wk; sp.out[1] = d_k; sp.out_dim[1] = (uint32_t)KV_DIM;
                sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)KV_DIM + 7u) / 8u;
                sp.W[2] = a.wv; sp.out[2] = d_v; sp.out_dim[2] = (uint32_t)KV_DIM;
                sp.blk_end[2] = sp.blk_end[1] + ((uint32_t)KV_DIM + 7u) / 8u;
                sp.W[3] = a.idx_wk; sp.out[3] = d_idx_k_tmp; sp.out_dim[3] = (uint32_t)ID;
                sp.blk_end[3] = sp.blk_end[2] + ((uint32_t)ID + 7u) / 8u;
                linear_fp16_fused(sp, d_x, T, E);
            } else {
                if (!linear_fp16(d_q, a.wq, d_x, T, Q_DIM, E, err, /*reuse_f16_in=*/amq_f16 != nullptr)) return false;
                if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                if (!linear_fp16(d_v, a.wv, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                if (!linear_fp16(d_idx_k_tmp, a.idx_wk, d_x, T, ID, E, err, /*reuse_f16_in=*/true)) return false;
            }
            if (opts.kv_q8) {
                dim3 kvg((uint32_t)(KV_DIM / 32), (uint32_t)T);
                kernels::kv_store_q8_kernel<<<kvg, 32u, 0, stream>>>(
                    mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                    d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)start_mtp_pos, mpos_dev);
                kernels::layernorm_to_q8_cache_kernel<<<(uint32_t)T, 128u, 0, stream>>>(
                    mtp_idx_k_q8, mtp_idx_k_s, d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                    (uint32_t)T, (uint32_t)ID, (uint32_t)start_mtp_pos, mpos_dev, cfg.dsa_norm_eps);
            } else {
                dim3 kvg((uint32_t)((KV_DIM + 255) / 256), (uint32_t)T);
                kernels::kv_store_fp16_kernel<<<kvg, 256, 0, stream>>>(
                    mtp_kv_k, mtp_kv_v, d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)start_mtp_pos, mpos_dev);
                kernels::layernorm_to_fp16_cache_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    mtp_idx_k, d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                    (uint32_t)T, (uint32_t)ID, (uint32_t)start_mtp_pos, mpos_dev, cfg.dsa_norm_eps);
            }

            // Issue #125: attention consumes each sub-batch DSA selection immediately; d_dsa_sel is
            // capped to dsa_sel_cap rows and reused, while kernel choice stays keyed on full T.
            auto run_mtp_attn = [&](int dt0, int dT, const int32_t* sel_slice) {
                const float* q_slice = d_q + (size_t)dt0 * (size_t)Q_DIM;
                float* out_slice = d_k + (size_t)dt0 * (size_t)Q_DIM;
                const uint32_t pos_slice = (uint32_t)(start_mtp_pos + dt0);
                if (opts.kv_q8) {
                    if (T >= 64 && cfg.head_dim == 256 && sel_slice == nullptr && mpos_dev == nullptr) {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((dT + 15) / 16));
                        kernels::attn_nope_mqa_q8_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                            out_slice, q_slice, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                            (uint32_t)dT, pos_slice, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                    } else if (T >= 16 && cfg.head_dim == 256 && cfg.n_heads == 16 && cfg.n_kv_heads == 1 && mpos_dev == nullptr) {
                        kernels::attn_nope_mqa_q8_sparse_wmma_kernel<<<(uint32_t)dT, 128u, 0, stream>>>(
                            out_slice, q_slice, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                            sel_slice, (uint32_t)dT, pos_slice, (uint32_t)cfg.dsa_top_k);
                    } else if (cfg.head_dim == 256 && T <= 4) {
                        kernels::launch_attn_q8_decode_splitkv(
                            out_slice, d_dsa_scores, q_slice, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s, sel_slice,
                            (uint32_t)dT, pos_slice, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k, stream, (uint32_t)opts.decode_mqa_splitkv_s);
                    } else {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                        kernels::attn_nope_mqa_q8_d256_kernel<<<ag, 256u, 0, stream>>>(
                            out_slice, q_slice, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s, sel_slice,
                            (uint32_t)dT, pos_slice, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k);
                    }
                } else if (T >= 64 && cfg.head_dim == 256 && sel_slice == nullptr && mpos_dev == nullptr) {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((dT + 15) / 16));
                    kernels::attn_nope_mqa_fp16_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                        out_slice, q_slice, mtp_kv_k, mtp_kv_v,
                        (uint32_t)dT, pos_slice, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                } else if (cfg.head_dim == 256 && T <= 4) {
                    const uint32_t S = (T == 1) ? 16u : 8u;
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT, S);
                    kernels::attn_nope_mqa_fp16_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                        d_dsa_scores, q_slice, mtp_kv_k, mtp_kv_v, sel_slice,
                        (uint32_t)dT, pos_slice, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k, S);
                    dim3 rg((uint32_t)cfg.n_heads, (uint32_t)dT);
                    kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                        out_slice, d_dsa_scores, (uint32_t)dT, (uint32_t)cfg.n_heads, S);
                } else if (cfg.head_dim == 256) {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                    kernels::attn_nope_mqa_fp16_d256_kernel<<<ag, 256u, 0, stream>>>(
                        out_slice, q_slice, mtp_kv_k, mtp_kv_v, sel_slice,
                        (uint32_t)dT, pos_slice, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k);
                } else {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)dT);
                    kernels::attn_nope_mqa_fp16_kernel<<<ag, (uint32_t)cfg.head_dim, 0, stream>>>(
                        out_slice, q_slice, mtp_kv_k, mtp_kv_v, sel_slice,
                        (uint32_t)dT, pos_slice, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.head_dim, (uint32_t)cfg.dsa_top_k);
                }
            };
            if (mtp_need_dsa) {
                kernels::layernorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_idx_qn, d_x, a.idx_q_norm_w, a.idx_q_norm_b, (uint32_t)T, (uint32_t)E, cfg.dsa_norm_eps);
                if (!linear_fp16(d_idx_qi, a.idx_wq_b, d_idx_qn, T, IH * ID, E, err)) return false;
                if (!linear_fp16(d_idx_wi, a.idx_weights, d_x, T, IH, E, err)) return false;
                const uint32_t dsa_stride = (mpos_dev != nullptr)
                    ? (uint32_t)opts.max_ctx
                    : (uint32_t)std::min<size_t>((size_t)opts.max_ctx, (size_t)(((size_t)start_mtp_pos + (size_t)T + 255u) & ~255u));
                const int dsa_step_raw = (mpos_dev != nullptr)
                    ? dsa_batch
                    : std::min(T, std::max(1, (int)(((size_t)dsa_batch * (size_t)opts.max_ctx) / (size_t)dsa_stride)));
                const int dsa_step = std::max(1, std::min(dsa_step_raw, std::max(1, dsa_sel_cap)));
                for (int dt0 = 0; dt0 < T; dt0 += dsa_step) {
                    int dT = std::min(dsa_step, T - dt0);
                    if (opts.kv_q8 && mpos_dev == nullptr && ID == 128 && dT >= 16) {
                        const uint32_t max_seq = (uint32_t)(start_mtp_pos + dt0 + dT);
                        if (dsa_use_legacy_prefill() || IH > 4) {
                            dim3 sg((max_seq + 63u) / 64u, (uint32_t)((dT + 31) / 32));
                            kernels::dsa_scores_q8_wmma_prefill_kernel<<<sg, 128u, 0, stream>>>(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                mtp_idx_k_q8, mtp_idx_k_s,
                                (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), (uint32_t)IH,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        } else {
                            launch_dsa_scores_prefill_persist(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                mtp_idx_k_q8, mtp_idx_k_s,
                                (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), (uint32_t)IH,
                                (uint32_t)cfg.dsa_top_k, dsa_stride, max_seq, stream);
                        }
                    } else if (opts.kv_q8) {
                        if (!dsa_use_legacy_small() && IH == 4 && ID == 128 && dT >= 1 && dT <= 4) {
                            launch_dsa_scores_small_warp(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                mtp_idx_k_q8, mtp_idx_k_s,
                                (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev,
                                (uint32_t)IH, (uint32_t)ID, (uint32_t)cfg.dsa_top_k, dsa_stride, stream);
                        } else {
                            uint32_t bx = use_mtp_graph ? 64u : std::min<uint32_t>(64u, (uint32_t)((start_mtp_pos + dt0 + dT + 255) / 256));
                            dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                            kernels::dsa_scores_q8_kernel<<<sg, 256, 0, stream>>>(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                mtp_idx_k_q8, mtp_idx_k_s,
                                (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev, (uint32_t)IH, (uint32_t)ID,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        }
                    } else {
                        uint32_t bx = use_mtp_graph ? 64u : std::min<uint32_t>(64u, (uint32_t)((start_mtp_pos + dt0 + dT + 255) / 256));
                        dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                        kernels::dsa_scores_fp16_kernel<<<sg, 256, 0, stream>>>(
                            d_dsa_scores,
                            d_idx_qi + (size_t)dt0 * IH * ID,
                            d_idx_wi + (size_t)dt0 * IH,
                            mtp_idx_k,
                            (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev, (uint32_t)IH, (uint32_t)ID,
                            (uint32_t)cfg.dsa_top_k, dsa_stride);
                    }
                    if (dsa_use_legacy_topk()) {
                        kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                            d_dsa_sel, d_dsa_scores,
                            (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev,
                            (uint32_t)cfg.dsa_top_k, dsa_stride);
                    } else {
                        uint32_t cap = kDsaTopkSmemCap;
                        if (mpos_dev == nullptr) {
                            const uint32_t max_seq_tok = (uint32_t)(start_mtp_pos + dt0 + dT);
                            if (max_seq_tok < cap) cap = max_seq_tok;
                        }
                        const uint32_t smem_bytes = kDsaTopkSmemHeaderBytes + cap * 4u;
                        kernels::dsa_topk_smem_v2_kernel<<<(uint32_t)dT, 256, smem_bytes, stream>>>(
                            d_dsa_sel, d_dsa_scores,
                            (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev,
                            (uint32_t)cfg.dsa_top_k, dsa_stride, cap);
                    }
                    run_mtp_attn(dt0, dT, d_dsa_sel);
                }
            } else {
                run_mtp_attn(0, T, nullptr);
            }
            if (!linear_fp16(d_u, a.wo, d_k, T, E, Q_DIM, err)) return false;
            kernels::add_vec_kernel<<<(uint32_t)(((size_t)T * E + 255) / 256), 256, 0, stream>>>(
                d_mtp_res, d_u, (size_t)T * E);
            return true;
        };

        // 3 & 4. Prefill fast path (T >= 16) avoids d_moe_h 10x OOB and 4-core CPU bottleneck!
        if (T >= 16) {
            NvtxScope _nv_mmoe("MTP_MoE_Prefill_TC_PCIe");
            auto overlap_fn = [&]() -> bool {
                if (!run_mtp_mqa()) return false;
                __half* const ff_f16 = norm_f16_out(d_x_f16);
                kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_sx, d_mtp_res, mtp.ffn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps, ff_f16);
                if (!norm_f16_pad(ff_f16, (uint32_t)E, false)) return false;
                if (!linear_fp16(d_ffn_h, mtp.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/ff_f16 != nullptr)) return false;
                if (!sqrelu_and_linear_fp16(d_u2, mtp.sh_w2, d_ffn_h, T, E, FE, err)) return false;
                return true;
            };
            if (!run_moe_prefill_tc(mi, T, overlap_fn, err)) return false;
        } else {
            bool cpu_dispatched = false;
            if (ram_slots > 0) {
                M5_CUDA_CHECK(cudaMemcpyAsync(h_top_idx_pin, d_top_idx, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaMemcpyAsync(h_top_slot_pin, d_top_slot, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaMemcpyAsync(h_top_w_pin, d_top_w, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaMemcpyAsync(h_latent_pin, d_latent, (size_t)T * LD * sizeof(float), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (phase_backup_cap > 0) {
                    bool restored_any = false;
                    for (int tk = 0; tk < T * K; ++tk) {
                        if (h_top_slot_pin[tk] >= 0) continue;
                        int e = h_top_idx_pin[tk];
                        if (e < 0 || e >= NE) continue;
                        bool did = false;
                        if (!try_restore_phase_expert(mi, e, did, err)) return false;
                        if (did) restored_any = true;
                        int vs = h_slot_of[(size_t)mi][(size_t)e];
                        if (vs >= 0) h_top_slot_pin[tk] = vs;
                    }
                    if (restored_any) {
                        if (!sync_slot_table(err)) return false;
                        M5_CUDA_CHECK(cudaMemcpyAsync(d_top_slot, h_top_slot_pin,
                                                      (size_t)T * K * sizeof(int32_t),
                                                      cudaMemcpyHostToDevice, stream));
                    }
                }

                cpu_jobs.clear();
                uint64_t hit_inc = 0, miss_inc = 0;
                for (int tk = 0; tk < T * K; ++tk) {
                    if (h_top_slot_pin[tk] >= 0) {
                        ++hit_inc;
                    } else {
                        ++miss_inc;
                        int e = h_top_idx_pin[tk];
                        if (e < 0 || e >= NE) { err = "MTP router returned invalid expert index"; return false; }
                        int rslot = h_ram_slot_of[(size_t)mi][(size_t)e];
                        int t = tk / K;
                        Mxfp4CpuPool::Job job;
                        job.blob = h_ram_experts.data() + (size_t)rslot * expert_bytes;
                        job.latent = h_latent_pin + (size_t)t * LD;
                        job.out = h_cpu_job_outs.data() + (size_t)tk * LD;
                        job.weight = h_top_w_pin[tk];
                        cpu_jobs.push_back(job);
                    }
                }
                add_hits(hit_inc, miss_inc);
                if (!cpu_jobs.empty()) {
                    cpu_pool->submit_async(cpu_jobs.data(), (int)cpu_jobs.size(), LD, FE,
                                           cfg.sqrelu_clamp_scale, opts.mxfp4_split_half);
                    cpu_dispatched = true;
                }
            } else {
                add_hits((uint64_t)T * (uint64_t)K, 0);
            }

            if (!run_mtp_mqa()) return false;

            {
                launch_moe_up(reinterpret_cast<__half*>(d_moe_h), d_latent, d_top_slot, T, K, FE, LD);
                launch_moe_down(d_routed_lat, reinterpret_cast<const __half*>(d_moe_h),
                                d_top_slot, d_top_w, T, K, FE, LD);
            }
            __half* const fin_f16 = norm_f16_out(d_x_f16);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_sx, d_mtp_res, mtp.ffn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps, fin_f16);
            if (!norm_f16_pad(fin_f16, (uint32_t)E, false)) return false;
            if (!linear_fp16(d_ffn_h, mtp.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/fin_f16 != nullptr)) return false;
            kernels::sqrelu_kernel<<<(uint32_t)(((size_t)T * FE + 255) / 256), 256, 0, stream>>>(
                d_ffn_h, (uint32_t)(T * FE), cfg.sqrelu_clamp_scale);
            if (!linear_fp16(d_u2, mtp.sh_w2, d_ffn_h, T, E, FE, err)) return false;

            if (cpu_dispatched) {
                cpu_pool->wait();
                std::memset(h_cpu_lat_sum_pin, 0, (size_t)T * LD * sizeof(float));
                for (int tk = 0; tk < T * K; ++tk) {
                    if (h_top_slot_pin[tk] >= 0) continue;
                    int t = tk / K;
                    const float* src = h_cpu_job_outs.data() + (size_t)tk * LD;
                    float* dst = h_cpu_lat_sum_pin + (size_t)t * LD;
                    for (int d = 0; d < LD; ++d) dst[d] += src[d];
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(d_cpu_lat_sum, h_cpu_lat_sum_pin,
                                              (size_t)T * LD * sizeof(float), cudaMemcpyHostToDevice, stream));
                kernels::add_vec_kernel<<<(uint32_t)(((size_t)T * LD + 255) / 256), 256, 0, stream>>>(
                    d_routed_lat, d_cpu_lat_sum, (size_t)T * LD);
            }
        }

        {
            __half* const up_f16 = norm_f16_out(d_x_f16);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_routed_lat_n, d_routed_lat, mtp.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps, up_f16);
            if (!norm_f16_pad(up_f16, (uint32_t)LD, false)) return false;
            if (!linear_fp16(d_u, mtp.up_proj, d_routed_lat_n, T, E, LD, err, /*reuse_f16_in=*/up_f16 != nullptr)) return false;
        }
        kernels::add_vec2_kernel<<<(uint32_t)(((size_t)T * E + 255) / 256), 256, 0, stream>>>(
            d_mtp_res, d_u, d_u2, (size_t)T * E);

        // Official MistralLarge5MTPModel.forward() applies mtp.norm_out to the output BEFORE both lm_head and chaining to next step!
        const bool need_lm = use_gpu_stoch || (draft_logits_out != nullptr) || (compute_next_tok && next_tok_out != nullptr);
        if (d_h_out || need_lm) {
            kernels::rmsnorm_kernel<<<1u, 256, 0, stream>>>(
                d_x, d_mtp_res + (size_t)(T - 1) * E, mtp.norm_out, 1u, (uint32_t)E, cfg.norm_eps);
        }
        if (d_h_out) {
            M5_CUDA_CHECK(cudaMemcpyAsync(d_h_out, d_x, (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }

        if (use_gpu_stoch) {
            if (!emit_draft_lm_head(d_x, err)) return false;
            float* save_dst = d_draft_logits_save + (size_t)gpu_stoch_slot * (size_t)cfg.vocab_size;
            kernels::sample_minp_f32_kernel<<<1u, 1024u, 0, stream>>>(
                d_draft_sample, save_dst, d_logits, d_rng_seed, stoch_temp, stoch_min_p, (uint32_t)cfg.vocab_size);
            M5_CUDA_CHECK(cudaMemcpyAsync(h_draft_sample_pin, d_draft_sample,
                                          sizeof(kernels::MtpDraftSample), cudaMemcpyDeviceToHost, stream));
            if (use_mtp_graph) {
                cudaGraph_t mg = nullptr;
                M5_CUDA_CHECK(cudaStreamEndCapture(stream, &mg));
                M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.mtp_draft_stoch_exec[gpu_stoch_slot], mg, nullptr, nullptr, 0));
                cudaGraphDestroy(mg);
                decode_graphs.mtp_for_dsa = mtp_need_dsa;
                decode_graphs.mtp_mode = 2;
                decode_graphs.mtp_temp = stoch_temp;
                decode_graphs.mtp_min_p = stoch_min_p;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.mtp_draft_stoch_exec[gpu_stoch_slot], stream));
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            *next_tok_out = h_draft_sample_pin->tok;
            if (out_conf_prob) *out_conf_prob = h_draft_sample_pin->prob;
        } else if (draft_logits_out) {
            if (chunked_vocab) {
                if (!compute_lm_head_host(d_x, 1, *draft_logits_out, false, err)) return false;
            } else {
                if (!emit_draft_lm_head(d_x, err)) return false;
                if (use_mtp_graph) {
                    cudaGraph_t mg = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &mg));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.mtp_draft_exec, mg, nullptr, nullptr, 0));
                    cudaGraphDestroy(mg);
                    decode_graphs.mtp_for_dsa = mtp_need_dsa;
                    decode_graphs.mtp_mode = 3;
                    M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.mtp_draft_exec, stream));
                }
                draft_logits_out->resize((size_t)cfg.vocab_size);
                M5_CUDA_CHECK(cudaMemcpyAsync(draft_logits_out->data(), d_logits,
                                              (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else if (compute_next_tok && next_tok_out) {
            const bool split_draft = (lm_split_V > 0 && n_stages == 2 && d_lm_head_hi != nullptr &&
                                      !chunked_vocab && use_mtp_graph);
            if (split_draft) {
                cudaGraph_t mg = nullptr;
                M5_CUDA_CHECK(cudaStreamEndCapture(stream, &mg));
                M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.mtp_draft_exec, mg, nullptr, nullptr, 0));
                cudaGraphDestroy(mg);
                decode_graphs.mtp_for_dsa = mtp_need_dsa;
                decode_graphs.mtp_mode = 1;
                decode_graphs.mtp_split = true;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.mtp_draft_exec, stream));
                if (!run_split_lm_greedy_draft(err)) return false;
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                *next_tok_out = h_draft_sample_pin->tok;
                if (out_conf_prob) *out_conf_prob = h_draft_sample_pin->prob;
                return true;
            }
            if (!chunked_vocab) {
                if (!emit_draft_lm_head(d_x, err)) return false;
                {
                    constexpr uint32_t kConfParts = 8u;
                    kernels::argmax_conf_part_f32_kernel<<<kConfParts, 256u, 0, stream>>>(
                        d_argmax_conf_parts, d_logits, (uint32_t)cfg.vocab_size);
                    kernels::argmax_conf_merge_kernel<<<1u, 32u, 0, stream>>>(
                        d_draft_sample, d_argmax_conf_parts, kConfParts);
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(h_draft_sample_pin, d_draft_sample,
                                              sizeof(kernels::MtpDraftSample), cudaMemcpyDeviceToHost, stream));
            } else {
                if (!emit_lm_head_argmax_gpu(d_x, 1, err)) return false;
                M5_CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            }
            if (use_mtp_graph) {
                cudaGraph_t mg = nullptr;
                M5_CUDA_CHECK(cudaStreamEndCapture(stream, &mg));
                M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.mtp_draft_exec, mg, nullptr, nullptr, 0));
                cudaGraphDestroy(mg);
                decode_graphs.mtp_for_dsa = mtp_need_dsa;
                decode_graphs.mtp_mode = 1;
                decode_graphs.mtp_split = false;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.mtp_draft_exec, stream));
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!chunked_vocab) {
                *next_tok_out = h_draft_sample_pin->tok;
                if (out_conf_prob) *out_conf_prob = h_draft_sample_pin->prob;
            } else {
                *next_tok_out = h_argmax_pin[0];
                if (out_conf_prob) *out_conf_prob = 1.0f;
            }
        }
        return true;
    }

    // Pixtral Vision FP16 forward pass on V100 Tensor Cores -> host FP32 embeddings [hm * wm, E]
    bool encode_image(const std::string& image_path, std::vector<float>& out_embeds,
                      int& out_hm, int& out_wm, std::string& err) {
        if (!ensure_vision_in_vram(err)) return false;
        if (!switch_stage(0, err)) return false;
        PixtralPatchesF16 patches;
        if (!pixtral_preprocess_image_f16(image_path, cfg, patches, err, opts.cpu_threads)) return false;
        return encode_image_patches(patches, out_embeds, out_hm, out_wm, err);
    }

    bool encode_image_memory(std::string_view image_bytes, std::vector<float>& out_embeds,
                             int& out_hm, int& out_wm, std::string& err) {
        if (!ensure_vision_in_vram(err)) return false;
        if (!switch_stage(0, err)) return false;
        PixtralPatchesF16 patches;
        if (!pixtral_preprocess_image_memory_f16(reinterpret_cast<const unsigned char*>(image_bytes.data()),
                                                 image_bytes.size(), cfg, patches, err, opts.cpu_threads)) return false;
        return encode_image_patches(patches, out_embeds, out_hm, out_wm, err);
    }

    bool encode_image_patches(const PixtralPatchesF16& patches,
                              std::vector<float>& out_embeds, int& out_hm, int& out_wm,
                              std::string& err) {
        const int gh = patches.gh;
        const int gw = patches.gw;
        const int N = gh * gw;
        const int hm = gh / cfg.vis_spatial_merge;
        const int wm = gw / cfg.vis_spatial_merge;
        const int Nm = hm * wm;
        const int VD = cfg.vis_dim;   // 2048
        const int VF = cfg.vis_ff;    // 6144
        const int VH = cfg.vis_heads; // 16
        const int VHD = VD / VH;      // 128
        const int PD = 3 * cfg.vis_patch * cfg.vis_patch; // 588
        const int E = cfg.dim;        // 3072

        // Issue #87/#102: Reusable, capacity-variable lifetime-aliased temporary GPU workspace.
        // The workspace is cached across images and released on idle timeout, vision eviction or teardown.
        // Lifetimes (all work is stream-ordered on `stream`):
        //   Region A:
        //     - q/k/v [N, VD] x3: written by q/k/v GEMMs, read by RoPE + attention; dead after attention.
        //     - w1 [N, VF]: written by w1 GEMM, read by swiglu + w2 GEMM (after q/k/v are dead).
        //     - post [vcat|vm|va|vout]: written/read only after all layers, disjoint slices.
        //   Region B:
        //     - vo [N, VD]: attention output -> wo GEMM input; dead after wo GEMM.
        //     - w3 [N, VF]: written by w3 GEMM, read by swiglu; dead before w2 GEMM.
        //     - w2 FP16 input scratch [N, VF] halves: used only when region B is dead (after swiglu).
        //   Separate: vx [N, VD], vh [N, VD], small FP16 conversion scratch (largest non-w2 GEMM input),
        //     plus streaming weight/norm staging when vision weights are streamed from pinned RAM.
        const bool vis_stream = (opts.vision_ondemand && !vision_in_vram);
        const size_t max_w_elems = std::max({(size_t)VF * VD, (size_t)VD * (4 * VD), (size_t)E * E});
        auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
        const size_t u_bytes = (size_t)N * VD * sizeof(float);
        const size_t vf_bytes = (size_t)N * VF * sizeof(float);
        const size_t qkv_bytes = 3ull * u_bytes;
        const size_t vcat_bytes = (size_t)Nm * (4 * VD) * sizeof(float);
        const size_t vm_bytes = (size_t)Nm * VD * sizeof(float);
        const size_t va_bytes = (size_t)Nm * E * sizeof(float);
        const size_t vout_bytes = (size_t)Nm * E * sizeof(float);
        const size_t off_vcat = 0;
        const size_t off_vm = align256(off_vcat + vcat_bytes);
        const size_t off_va = align256(off_vm + vm_bytes);
        const size_t off_vout = align256(off_va + va_bytes);
        const size_t post_bytes = align256(off_vout + vout_bytes);
        const size_t A_bytes = std::max({qkv_bytes, vf_bytes, post_bytes});
        const size_t B_bytes = std::max({u_bytes, vf_bytes});
        const size_t conv_small_elems = std::max({(size_t)N * PD, (size_t)N * VD, (size_t)Nm * (4 * VD),
                                                  (size_t)Nm * VD, (size_t)Nm * E});
        const size_t conv_small_bytes = align256(conv_small_elems * sizeof(__half));
        size_t ws_off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            const size_t off = align256(ws_off);
            ws_off = off + bytes;
            return off;
        };
        const size_t off_A = reserve(A_bytes);
        const size_t off_B = reserve(B_bytes);
        const size_t off_vx = reserve(u_bytes);
        const size_t off_vh = reserve(u_bytes);
        const size_t off_conv = reserve(conv_small_bytes);
        const size_t off_wstage = vis_stream ? reserve(align256(max_w_elems * sizeof(__half))) : 0;
        const size_t off_nstage = vis_stream ? reserve(align256((size_t)VD * sizeof(float))) : 0;
        const size_t ws_need = align256(ws_off);
        if (!acquire_vision_workspace(ws_need, err)) return false;
        uint8_t* ws = static_cast<uint8_t*>(vision_ws);

        float* d_vq = reinterpret_cast<float*>(ws + off_A);
        float* d_vk = d_vq + (size_t)N * VD;
        float* d_vv = d_vk + (size_t)N * VD;
        float* d_vw1 = reinterpret_cast<float*>(ws + off_A);
        float* d_vcat = reinterpret_cast<float*>(ws + off_A + off_vcat);
        float* d_vm = reinterpret_cast<float*>(ws + off_A + off_vm);
        float* d_va = reinterpret_cast<float*>(ws + off_A + off_va);
        float* d_vout = reinterpret_cast<float*>(ws + off_A + off_vout);
        float* d_vo = reinterpret_cast<float*>(ws + off_B);
        float* d_vw3 = reinterpret_cast<float*>(ws + off_B);
        __half* d_vf16_large = reinterpret_cast<__half*>(ws + off_B);
        float* d_vx = reinterpret_cast<float*>(ws + off_vx);
        float* d_vh = reinterpret_cast<float*>(ws + off_vh);
        __half* d_vf16 = reinterpret_cast<__half*>(ws + off_conv);
        __half* d_v_wstage = vis_stream ? reinterpret_cast<__half*>(ws + off_wstage) : nullptr;
        float* d_v_nstage = vis_stream ? reinterpret_cast<float*>(ws + off_nstage) : nullptr;

        auto vis_norm = [&](const float* p, const float*& dev_ptr) -> bool {
            if (!vis_stream) { dev_ptr = p; return true; }
            cudaError_t ce = cudaMemcpyAsync(d_v_nstage, p, (size_t)VD * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("vision norm H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
            dev_ptr = d_v_nstage;
            return true;
        };

        auto vis_convert_f16_to = [&](__half* dst_f16, const float* src, size_t n_in) {
            kernels::f32_to_f16_kernel<<<(uint32_t)((((n_in >> 2) + 255) / 256) ? (((n_in >> 2) + 255) / 256) : 1), 256, 0, stream>>>(dst_f16, src, n_in);
        };
        auto vis_convert_f16 = [&](const float* src, size_t n_in) {
            vis_convert_f16_to(d_vf16, src, n_in);
        };
        auto vis_gemm_f16 = [&](float* dst, const __half* W, const __half* src_f16, int rows, int out_d, int in_d) -> bool {
            const __half* W_dev = W;
            if (vis_stream) {
                M5_CUDA_CHECK(cudaMemcpyAsync(d_v_wstage, W, (size_t)out_d * (size_t)in_d * sizeof(__half),
                                              cudaMemcpyHostToDevice, stream));
                W_dev = d_v_wstage;
            }
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t s = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                out_d, rows, in_d,
                &alpha,
                W_dev, CUDA_R_16F, in_d,
                src_f16, CUDA_R_16F, in_d,
                &beta,
                dst, CUDA_R_32F, out_d,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "vision cublasGemmEx failed"; return false; }
            return true;
        };
        auto vis_gemm = [&](float* dst, const __half* W, const float* src, int rows, int out_d, int in_d) -> bool {
            vis_convert_f16(src, (size_t)rows * (size_t)in_d);
            return vis_gemm_f16(dst, W, d_vf16, rows, out_d, in_d);
        };

        auto run_vis = [&]() -> bool {
            M5_CUDA_CHECK(cudaMemcpyAsync(d_vf16, patches.data.get(), (size_t)N * PD * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            if (!vis_gemm_f16(d_vx, vision.patch_conv, d_vf16, N, VD, PD)) return false;
            const float* vn_ptr = nullptr;
            if (!vis_norm(vision.ln_pre, vn_ptr)) return false;
            kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vx, d_vx, vn_ptr, (uint32_t)N, (uint32_t)VD, cfg.norm_eps);

            for (int vl = 0; vl < cfg.vis_layers; ++vl) {
                const auto& lw = vision.layers[(size_t)vl];
                const float* van_ptr = nullptr;
                if (!vis_norm(lw.attn_norm, van_ptr)) return false;
                kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vh, d_vx, van_ptr, (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
                vis_convert_f16(d_vh, (size_t)N * VD);
                if (!vis_gemm_f16(d_vq, lw.wq, d_vf16, N, VD, VD)) return false;
                if (!vis_gemm_f16(d_vk, lw.wk, d_vf16, N, VD, VD)) return false;
                if (!vis_gemm_f16(d_vv, lw.wv, d_vf16, N, VD, VD)) return false;

                uint32_t total_pairs = (uint32_t)(VH * (VHD / 2));
                dim3 rg((total_pairs + 255) / 256, (uint32_t)N);
                kernels::vis_rope_2d_kernel<<<rg, 256, 0, stream>>>(
                    d_vq, d_vk, (uint32_t)N, (uint32_t)gh, (uint32_t)gw, (uint32_t)VH, (uint32_t)VHD, cfg.vis_rope_theta);

                constexpr uint32_t kVisQ = kernels::kVisAttnQueriesPerBlock;
                dim3 ag((uint32_t)(((uint64_t)N + kVisQ - 1u) / kVisQ), (uint32_t)VH);
                kernels::vis_attn_fp32_kernel<kVisQ><<<ag, (uint32_t)VHD, 0, stream>>>(
                    d_vo, d_vq, d_vk, d_vv, (uint32_t)N, (uint32_t)VH, (uint32_t)VHD);

                if (!vis_gemm(d_vh, lw.wo, d_vo, N, VD, VD)) return false;
                kernels::add_vec_kernel<<<(uint32_t)(((size_t)N * VD + 255) / 256), 256, 0, stream>>>(d_vx, d_vh, (size_t)N * VD);

                const float* vfn_ptr = nullptr;
                if (!vis_norm(lw.ffn_norm, vfn_ptr)) return false;
                kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vh, d_vx, vfn_ptr, (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
                vis_convert_f16(d_vh, (size_t)N * VD);
                if (!vis_gemm_f16(d_vw1, lw.w1, d_vf16, N, VF, VD)) return false;
                if (!vis_gemm_f16(d_vw3, lw.w3, d_vf16, N, VF, VD)) return false;
                kernels::swiglu_kernel<<<(uint32_t)(((size_t)N * VF + 255) / 256), 256, 0, stream>>>(d_vw1, d_vw1, d_vw3, (size_t)N * VF);
                vis_convert_f16_to(d_vf16_large, d_vw1, (size_t)N * VF);
                if (!vis_gemm_f16(d_vh, lw.w2, d_vf16_large, N, VD, VF)) return false;
                kernels::add_vec_kernel<<<(uint32_t)(((size_t)N * VD + 255) / 256), 256, 0, stream>>>(d_vx, d_vh, (size_t)N * VD);
            }

            const float* vpp_ptr = nullptr;
            if (!vis_norm(vision.pre_proj_norm, vpp_ptr)) return false;
            kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vx, d_vx, vpp_ptr, (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
            dim3 mg((uint32_t)((VD + 255) / 256), (uint32_t)Nm);
            kernels::vis_patch_merge_concat_kernel<<<mg, 256, 0, stream>>>(d_vcat, d_vx, (uint32_t)gh, (uint32_t)gw, (uint32_t)VD);
            if (!vis_gemm(d_vm, vision.patch_merge, d_vcat, Nm, VD, 4 * VD)) return false;
            if (!vis_gemm(d_va, vision.adapter_in, d_vm, Nm, E, VD)) return false;
            if (cfg.vis_gelu_tanh) {
                kernels::gelu_tanh_kernel<<<(uint32_t)(((size_t)Nm * E + 255) / 256), 256, 0, stream>>>(d_va, (size_t)Nm * E);
            } else {
                kernels::gelu_exact_kernel<<<(uint32_t)(((size_t)Nm * E + 255) / 256), 256, 0, stream>>>(d_va, (size_t)Nm * E);
            }
            if (!vis_gemm(d_vout, vision.adapter_out, d_va, Nm, E, E)) return false;

            out_embeds.resize((size_t)Nm * E);
            M5_CUDA_CHECK(cudaMemcpyAsync(out_embeds.data(), d_vout, (size_t)Nm * E * sizeof(float), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            return true;
        };

        bool res = run_vis();
        if (res) { out_hm = hm; out_wm = wm; }
        return res;
    }

    int rebalance_expert_cache() {
        if (n_stages > 1 || vram_slots <= 0 || ram_slots <= 0) return 0;
        {
            std::string rerr;
            if (!restore_all_free_phase_slots(rerr)) return 0;
        }
        const int NE = cfg.n_experts;
        const int total = n_moe_total * NE;
        std::vector<uint32_t> hits((size_t)total);
        if (cudaMemcpy(hits.data(), d_hits, (size_t)total * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return 0;
        }
        // Rank all (m, e) by descending routing frequency.
        std::vector<int> order((size_t)total);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hits[(size_t)a] > hits[(size_t)b]; });

        std::vector<uint8_t> want_vram((size_t)total, 0);
        for (int i = 0; i < vram_slots; ++i) want_vram[(size_t)order[(size_t)i]] = 1;

        std::vector<int> to_promote;
        std::vector<int> to_evict;
        const int tail_reserved_start = (phase_backup_cap > 0) ? (vram_slots - phase_backup_cap) : vram_slots;
        for (int idx = 0; idx < total; ++idx) {
            int m = idx / NE, e = idx % NE;
            bool in_vram = h_slot_of[(size_t)m][(size_t)e] >= 0;
            if (want_vram[(size_t)idx] && !in_vram) to_promote.push_back(idx);
            else if (!want_vram[(size_t)idx] && in_vram) {
                // Reserve tail slab-backup slots for their phase_tail_owner experts so a later
                // Phase-Split slab can always borrow/restore them from their immutable host backup.
                if (h_slot_of[(size_t)m][(size_t)e] >= tail_reserved_start) continue;
                to_evict.push_back(idx);
            }
        }
        int swaps = (int)std::min(to_promote.size(), to_evict.size());
        if (swaps == 0) return 0;

        std::vector<uint8_t> tmp(expert_bytes);
        for (int i = 0; i < swaps; ++i) {
            int p = to_promote[(size_t)i], pm = p / NE, pe = p % NE;
            int ev = to_evict[(size_t)i], em = ev / NE, ee = ev % NE;
            int vslot = h_slot_of[(size_t)em][(size_t)ee];
            int rslot = h_ram_slot_of[(size_t)pm][(size_t)pe];
            uint8_t* vptr = d_expert_cache + (size_t)vslot * expert_bytes;
            uint8_t* rptr = h_ram_experts.data() + (size_t)rslot * expert_bytes;

            if (cudaMemcpy(tmp.data(), vptr, expert_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
            if (cudaMemcpy(vptr, rptr, expert_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 0;
            std::memcpy(rptr, tmp.data(), expert_bytes);

            h_slot_of[(size_t)pm][(size_t)pe] = vslot;
            h_ram_slot_of[(size_t)pm][(size_t)pe] = -1;
            h_slot_of[(size_t)em][(size_t)ee] = -1;
            h_ram_slot_of[(size_t)em][(size_t)ee] = rslot;
        }

        std::vector<int32_t> flat((size_t)total);
        for (int m = 0; m < n_moe_total; ++m) {
            std::memcpy(flat.data() + (size_t)m * NE, h_slot_of[(size_t)m].data(), (size_t)NE * sizeof(int32_t));
        }
        if (cudaMemcpy(d_slot_of, flat.data(), (size_t)total * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return 0;
        }
        return swaps;
    }
};

Mistral5Engine::Mistral5Engine() : impl_(std::make_unique<Impl>()) {}
Mistral5Engine::~Mistral5Engine() = default;

bool Mistral5Engine::load(const std::string& model_dir, const Mistral5Options& opts, std::string& err) {
    return impl_->load(model_dir, opts, err);
}

void Mistral5Engine::reset() { impl_->reset(); }

bool Mistral5Engine::prefill(const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err, bool sync_mtp) {
    impl_->maybe_evict_vision_if_idle();
    const bool nsys_prof = (std::getenv("STRATA_NSYS_PROFILE_PREFILL") != nullptr &&
                            std::getenv("STRATA_NSYS_PROFILE_PREFILL")[0] == '1');
    if (nsys_prof) cudaProfilerStart();
    NvtxScope _nv_pf("Prefill");
    if (tokens.empty()) { if (nsys_prof) cudaProfilerStop(); err = "empty token list"; return false; }
    auto t0 = std::chrono::steady_clock::now();

    bool do_mtp = sync_mtp && impl_->mtp.loaded;
    if (impl_->mtp.loaded) {
        if (do_mtp) {
            if (impl_->pos == 0) {
                impl_->mtp_pos = 0;
            } else if (impl_->mtp_pos == impl_->pos - 1) {
                // Continuation prefill: feed this call's first token with the previous context's
                // last hidden state before forward_chunk overwrites d_mtp_h.
                if (!impl_->mtp_forward(tokens.data(), impl_->d_mtp_h, 1, impl_->mtp_pos,
                                        false, nullptr, nullptr, err)) {
                    if (nsys_prof) cudaProfilerStop();
                    return false;
                }
                impl_->mtp_pos += 1;
            } else if (impl_->mtp_pos == impl_->pos) {
                // Caller already fed the first suffix token pair (prefix-cache reuse path).
            } else {
                if (impl_->opts.verbose) {
                    std::fprintf(stderr, "[mistral5] MTP state not synchronized with context; drafting disabled for this prefill\n");
                }
                do_mtp = false;
                impl_->mtp_pos = -1;
            }
        } else {
            impl_->mtp_pos = -1;
        }
    }

    // Prompt-adaptive large prefill slab (Issue #18, non-2-GPU only): {1024, 4096, 8192} via Phase-Split
    // VRAM elasticity. 2-GPU P2P Layer-Split (#53) instead runs fixed GPipe micro-batches (default 2048 tokens,
    // opt-in --gpipe-chunk / STRATA_GPIPE_CHUNK, Issue #111) so GPU 0 and GPU 1 execute concurrently!
    const bool use_2gpu_gpipe = (impl_->n_stages == 2 && impl_->p2p_ok);
    if (!use_2gpu_gpipe && tokens.size() > (size_t)Impl::kBaseBatchT) {
        int want_T = (tokens.size() <= 4096) ? (int)tokens.size() : std::min<int>(Impl::kMaxSlabT, (int)tokens.size());
        if (!impl_->enter_prefill_slab(want_T, err)) {
            if (nsys_prof) cudaProfilerStop();
            return false;
        }
    }

    size_t off = 0;
    const int E = impl_->cfg.dim;
    bool ok = true;
    while (off < tokens.size()) {
        if (impl_->stop_requested.load(std::memory_order_relaxed)) {
            err = "stopped";
            ok = false;
            break;
        }
        const int chunk_cap = use_2gpu_gpipe
            ? std::min(impl_->max_batch_T, impl_->prefill_gpipe_chunk)
            : impl_->max_batch_T;
        int chunk = (int)std::min<size_t>((size_t)chunk_cap, tokens.size() - off);
        bool last = (off + (size_t)chunk == tokens.size());
        if (!impl_->forward_chunk(tokens.data() + off, chunk, last, last ? &logits_out : nullptr, err,
                                  nullptr, 0, nullptr, false, false, nullptr, do_mtp)) {
            ok = false;
            break;
        }
        // Adaptive checkpoint spacing: fine-grained early (1024/2048/4096) for short shared system prompts,
        // then the standard 4096-token interval for long contexts.
        const int L = impl_->last_ckpt_pos;
        const bool ckpt_due = (L < 1024) ? (impl_->pos >= 1024)
                            : (L < 2048) ? (impl_->pos >= 2048)
                            : (L < 4096) ? (impl_->pos >= 4096)
                            : (impl_->pos - L >= Impl::kPrefixCkptInterval);
        const bool want_ckpt = (!last && ckpt_due);
        if (do_mtp) {
            if (want_ckpt) {
                int mtp_n = chunk - 1;
                if (mtp_n > 0) {
                    if (!impl_->mtp_forward(tokens.data() + off + 1, impl_->d_mtp_h, mtp_n, impl_->mtp_pos,
                                            false, nullptr, nullptr, err)) {
                        ok = false;
                        break;
                    }
                    impl_->mtp_pos += mtp_n;
                }
                if (chunk > 1) {
                    if (impl_->tp2) {
                        if (!impl_->tp2->copy_mtp_h_slice(chunk - 1, err)) { ok = false; break; }
                    } else {
                        cudaError_t copy_err = cudaMemcpyAsync(impl_->d_mtp_h, impl_->d_mtp_h + (size_t)(chunk - 1) * E,
                                                               (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                        if (copy_err != cudaSuccess) {
                            err = std::string("MTP hidden copy failed: ") + cudaGetErrorString(copy_err);
                            ok = false;
                            break;
                        }
                    }
                }
                std::string snap_err;
                impl_->append_prefix_checkpoint(snap_err);
                if (!impl_->mtp_forward(tokens.data() + off + chunk, impl_->d_mtp_h, 1, impl_->mtp_pos,
                                        false, nullptr, nullptr, err)) {
                    ok = false;
                    break;
                }
                impl_->mtp_pos += 1;
            } else {
                int mtp_n = last ? (chunk - 1) : chunk;
                if (mtp_n > 0) {
                    if (!impl_->mtp_forward(tokens.data() + off + 1, impl_->d_mtp_h, mtp_n, impl_->mtp_pos,
                                            false, nullptr, nullptr, err)) {
                        ok = false;
                        break;
                    }
                    impl_->mtp_pos += mtp_n;
                }
                if (last && chunk > 1) {
                    if (impl_->tp2) {
                        if (!impl_->tp2->copy_mtp_h_slice(chunk - 1, err)) { ok = false; break; }
                    } else {
                        cudaError_t copy_err = cudaMemcpyAsync(impl_->d_mtp_h, impl_->d_mtp_h + (size_t)(chunk - 1) * E,
                                                               (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                        if (copy_err != cudaSuccess) {
                            err = std::string("MTP hidden copy failed: ") + cudaGetErrorString(copy_err);
                            ok = false;
                            break;
                        }
                    }
                }
            }
        } else if (want_ckpt) {
            std::string snap_err;
            impl_->append_prefix_checkpoint(snap_err);
        }
        off += (size_t)chunk;
    }

    if (impl_->phase_borrowed > 0) {
        std::string ex_err;
        if (!impl_->exit_prefill_slab(ex_err) && ok) { err = ex_err; ok = false; }
    }
    if (nsys_prof) {
        cudaStreamSynchronize(impl_->stream);
        cudaProfilerStop();
    }
    if (!ok) {
        if (impl_->mtp.loaded) impl_->mtp_pos = -1;
        return false;
    }
    auto t1 = std::chrono::steady_clock::now();
    impl_->add_prefill_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), (int)tokens.size());
    return ok;
}

bool Mistral5Engine::decode_one(int32_t token_id, std::vector<float>& logits_out, std::string& err) {
    NvtxScope _nv_dc("Decode_T1");
    auto t0 = std::chrono::steady_clock::now();
    bool ok = impl_->forward_chunk(&token_id, 1, true, &logits_out, err);
    auto t1 = std::chrono::steady_clock::now();
    if (ok) {
        impl_->add_decode_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), 1);
        // A plain decode step advances the main context without updating MTP KV.
        if (impl_->mtp.loaded) impl_->mtp_pos = -1;
    }
    return ok;
}

struct SparseDist {
    std::vector<std::pair<int32_t, float>> items; // (token_id, probability), sums to 1.0
    float prob_of(int32_t tok) const {
        for (const auto& kv : items) {
            if (kv.first == tok) return kv.second;
        }
        return 0.0f;
    }
};

static SparseDist build_sampling_dist(const float* logits, int V, const GenerateParams& p) {
    SparseDist out;
    int32_t best = 0;
    float maxv = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[(size_t)i] > maxv) { maxv = logits[(size_t)i]; best = i; }
    }
    if (p.temperature <= 0.0f) {
        out.items.push_back({best, 1.0f});
        return out;
    }

    const float inv_t = 1.0f / p.temperature;
    const bool use_min_p = (p.min_p > 0.0f && p.min_p < 1.0f);
    const float logit_thresh = use_min_p ? (maxv + p.temperature * std::log(p.min_p)) : -1e30f;

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(use_min_p ? 256u : (size_t)V);
    for (int i = 0; i < V; ++i) {
        float lv = logits[(size_t)i];
        if (!use_min_p || lv >= logit_thresh) {
            cand.emplace_back(lv, (int32_t)i);
        }
    }
    if (cand.empty()) {
        out.items.push_back({best, 1.0f});
        return out;
    }

    if (p.top_k > 0 && (int)cand.size() > p.top_k) {
        std::partial_sort(cand.begin(), cand.begin() + p.top_k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize((size_t)p.top_k);
    } else if (p.top_p > 0.0f && p.top_p < 1.0f) {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const size_t n = cand.size();
    std::vector<float> probs(n);
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        probs[i] = std::exp((cand[i].first - maxv) * inv_t);
        sum += probs[i];
    }
    for (float& pr : probs) pr /= sum;

    size_t cut = n;
    float norm = 1.0f;
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            cum += probs[i];
            if (cum >= p.top_p) { cut = i + 1; norm = cum; break; }
        }
    }
    out.items.reserve(cut);
    for (size_t i = 0; i < cut; ++i) {
        out.items.emplace_back(cand[i].second, probs[i] / norm);
    }
    return out;
}

static int32_t sample_dist(const SparseDist& dist, std::mt19937_64& rng) {
    if (dist.items.size() <= 1) return dist.items.empty() ? 0 : dist.items[0].first;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng);
    float acc = 0.0f;
    for (const auto& kv : dist.items) {
        acc += kv.second;
        if (r <= acc) return kv.first;
    }
    return dist.items.back().first;
}

// Sample from residual distribution norm(max(0, p(x) - q(x))) for lossless speculative rejection sampling.
static int32_t sample_residual_dist(const SparseDist& p_dist, const SparseDist& q_dist, std::mt19937_64& rng) {
    std::vector<std::pair<int32_t, float>> res;
    res.reserve(p_dist.items.size());
    float sum = 0.0f;
    for (const auto& kv : p_dist.items) {
        float diff = kv.second - q_dist.prob_of(kv.first);
        if (diff > 0.0f) {
            res.emplace_back(kv.first, diff);
            sum += diff;
        }
    }
    if (sum <= 1e-12f || res.empty()) return sample_dist(p_dist, rng);
    std::uniform_real_distribution<float> u(0.0f, sum);
    float r = u(rng);
    float acc = 0.0f;
    for (const auto& kv : res) {
        acc += kv.second;
        if (r <= acc) return kv.first;
    }
    return res.back().first;
}

static int32_t sample_logits(const std::vector<float>& logits, const GenerateParams& p, std::mt19937_64& rng) {
    return sample_dist(build_sampling_dist(logits.data(), (int)logits.size(), p), rng);
}

bool Mistral5Engine::run_decode_loop(std::vector<float>& logits,
                                     const GenerateParams& params,
                                     const std::function<void(int32_t, const std::string&)>& on_token,
                                     std::string& err) {
    Impl* impl = impl_.get();
    Mistral5Engine& engine = *this;
    std::mt19937_64 rng(params.seed);
    const int32_t eos = impl->tokenizer.eos_id();
    const bool gpu_sampling = (impl->opts.gpu_sampling && params.temperature > 0.0f);
    const bool use_mtp = (params.use_mtp && impl->mtp.loaded && params.max_tokens > 1 &&
                          impl->mtp_pos == impl->pos - 1);
    const bool mtp_stochastic = (params.temperature > 0.0f);

    if (!use_mtp) {
        if (impl->mtp.loaded) impl->mtp_pos = -1;
        if (params.temperature <= 0.0f) {
            // Fast greedy T=1 path: GPU argmax + 4-byte D2H inside CUDA Graph (avoids 1.05 MB logits copy!)
            int32_t next_tok = sample_logits(logits, params, rng);
            if (impl->opts.enable_gpu_verify) {
                std::string se;
                impl->switch_stage(impl->n_stages - 1, se);
                impl->h_argmax_pin[0] = next_tok;
                M5_CUDA_CHECK(cudaMemcpyAsync(impl->d_argmax, impl->h_argmax_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream));
                kernels::verify_inspect_and_hash_kernel<<<1, 32, 0, impl->stream>>>(
                    impl->d_verify_state, nullptr, 0u, impl->d_argmax, 1u, nullptr, 0u);
            }
            for (int step = 0; step < params.max_tokens; ++step) {
                if (impl->stop_requested.load(std::memory_order_relaxed)) break;
                if (params.stop_on_eos && next_tok == eos) break;
                if (on_token) on_token(next_tok, impl->tokenizer.decode_token(next_tok));
                if (step + 1 < params.max_tokens) {
                    NvtxScope _nv_dc("Decode_T1");
                    auto t0 = std::chrono::steady_clock::now();
                    int32_t out_tok = 0;
                    if (!impl->forward_chunk(&next_tok, 1, false, nullptr, err,
                                             nullptr, 0, nullptr, false,
                                             /*all_logits_argmax=*/true, &out_tok, false)) {
                        return false;
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    impl->add_decode_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), 1);
                    next_tok = out_tok;
                }
            }
            return true;
        }
        if (gpu_sampling) {
            // Opt-in GPU sampling path (Issue #149): token LM logits stay on-device; only the
            // 8-byte sampled result crosses PCIe instead of V*4 bytes of full logits.
            int32_t next_tok = sample_logits(logits, params, rng);
            for (int step = 0; step < params.max_tokens; ++step) {
                if (impl->stop_requested.load(std::memory_order_relaxed)) break;
                if (params.stop_on_eos && next_tok == eos) break;
                if (on_token) on_token(next_tok, impl->tokenizer.decode_token(next_tok));
                if (step + 1 < params.max_tokens) {
                    NvtxScope _nv_dc("Decode_T1_GPUSample");
                    Impl::GpuSampleReq req;
                    req.active = true;
                    req.temp = params.temperature;
                    req.min_p = params.min_p;
                    req.top_p = params.top_p;
                    req.top_k = params.top_k;
                    req.seed = rng();
                    auto t0 = std::chrono::steady_clock::now();
                    if (!impl->forward_chunk(&next_tok, 1, false, nullptr, err,
                                             nullptr, 0, nullptr, false, false, nullptr, false,
                                             nullptr, nullptr, nullptr, nullptr, false, 0.0f, 0.0f, 0ull, &req)) {
                        return false;
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    impl->add_decode_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), 1);
                    next_tok = req.tok;
                }
            }
            return true;
        }
        for (int step = 0; step < params.max_tokens; ++step) {
            if (impl->stop_requested.load(std::memory_order_relaxed)) break;
            int32_t next_tok = sample_logits(logits, params, rng);
            if (params.stop_on_eos && next_tok == eos) break;
            if (on_token) on_token(next_tok, impl->tokenizer.decode_token(next_tok));
            if (step + 1 < params.max_tokens) {
                if (!engine.decode_one(next_tok, logits, err)) return false;
            }
        }
        return true;
    }

    // MTP (depth 3) lossless speculative decoding loop (greedy when temp<=0, rejection sampling when temp>0)
    int emitted = 0;
    int32_t cur_tok = sample_logits(logits, params, rng);
    if (impl->opts.enable_gpu_verify && !mtp_stochastic) {
        std::string se;
        impl->switch_stage(impl->n_stages - 1, se);
        impl->h_argmax_pin[0] = cur_tok;
        M5_CUDA_CHECK(cudaMemcpyAsync(impl->d_argmax, impl->h_argmax_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream));
        kernels::verify_inspect_and_hash_kernel<<<1, 32, 0, impl->stream>>>(
            impl->d_verify_state, nullptr, 0u, impl->d_argmax, 1u, nullptr, 0u);
    }
    if (params.stop_on_eos && cur_tok == eos) return true;
    if (on_token) on_token(cur_tok, impl->tokenizer.decode_token(cur_tok));
    ++emitted;

    const int E = impl->cfg.dim;
    const int V = impl->cfg.vocab_size;
    const int max_D = std::max(1, std::min(impl->cfg.mtp_depth, params.mtp_depth > 0 ? params.mtp_depth : impl->cfg.mtp_depth));
    std::vector<int32_t> draft_toks((size_t)max_D);
    std::vector<int32_t> verify_in((size_t)(1 + max_D));
    std::vector<int32_t> verify_out((size_t)(1 + max_D));
    std::vector<float> draft_logits_tmp;
    std::vector<SparseDist> draft_dists((size_t)max_D);
    std::vector<float> verify_all_logits;
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    const bool prof_on = (std::getenv("STRATA_PROF") != nullptr && std::getenv("STRATA_PROF")[0] == '1');
    if (prof_on) impl->prof = Impl::DecodeProf{};
    // Adaptive greedy draft depth: pick the depth that maximizes emitted tokens per ms from
    // measured per-depth conditional acceptance and measured verify/draft costs (exactness preserved).
    const bool adaptive_depth = !mtp_stochastic && (std::getenv("STRATA_ADAPTIVE_DEPTH") != nullptr &&
                                                    std::getenv("STRATA_ADAPTIVE_DEPTH")[0] == '1');
    double acc_try[9], acc_ok[9];
    for (int d = 0; d < 9; ++d) { acc_try[d] = 1.25; acc_ok[d] = 1.0; }
    double draft_step_ms_total = 0.0;
    uint64_t draft_step_total = 0;
    double verify_ms_by_T[10] = {};
    uint64_t verify_cnt_T[10] = {};
    auto choose_depth = [&]() -> int {
        if (!adaptive_depth || max_D <= 1) return max_D;
        double best_score = -1.0;
        int best = 1;
        double prod = 1.0;
        double tokens = 1.0;
        const double dstep = (draft_step_total > 0) ? (draft_step_ms_total / (double)draft_step_total) : 1.2;
        for (int d = 0; d < max_D && d < 9; ++d) {
            const double p = acc_ok[d] / acc_try[d];
            prod *= p;
            tokens += prod;
            const int D = d + 1;
            const int T = 1 + D;
            double vcost;
            if (verify_cnt_T[T] > 0) {
                vcost = verify_ms_by_T[T] / (double)verify_cnt_T[T];
            } else {
                double base = 13.3 + 2.5 * (double)T;
                for (int tt = 2; tt <= 4; ++tt) {
                    if (verify_cnt_T[tt] > 0) {
                        base = verify_ms_by_T[tt] / (double)verify_cnt_T[tt] + 2.5 * (double)(T - tt);
                        break;
                    }
                }
                vcost = base;
            }
            const double cost = vcost + (double)D * dstep;
            const double score = tokens / cost;
            if (score > best_score) { best_score = score; best = D; }
        }
        return best;
    };

    while (emitted < params.max_tokens) {
        if (impl->stop_requested.load(std::memory_order_relaxed)) break;
        if (impl->pos + 1 > impl->opts.max_ctx) break;
        int rem = params.max_tokens - emitted;
        int D = std::min(choose_depth(), rem - 1);
        if (D <= 0 || impl->pos + 1 + D > impl->opts.max_ctx) {
            if (!engine.decode_one(cur_tok, logits, err)) return false;
            int32_t nt = sample_logits(logits, params, rng);
            if (params.stop_on_eos && nt == eos) break;
            if (on_token) on_token(nt, impl->tokenizer.decode_token(nt));
            cur_tok = nt;
            ++emitted;
            continue;
        }

        auto t0 = std::chrono::steady_clock::now();

        // 1. Autoregressively draft up to D tokens using MTP layer (with optional confidence early-exit!)
        auto td0 = std::chrono::steady_clock::now();
        const bool use_gpu_stoch = (mtp_stochastic && params.top_p >= 1.0f && params.top_k <= 0 &&
                                    impl->d_draft_logits_save != nullptr);
        const float conf_thresh = params.mtp_conf_threshold;
        std::vector<float> draft_probs((size_t)D, 1.0f);
        int32_t d_in_tok = cur_tok;
        int D_actual = 0;
        for (int d = 0; d < D; ++d) {
            float d_prob = 1.0f;
            if (use_gpu_stoch) {
                uint64_t d_seed = rng();
                if (!impl->mtp_forward(&d_in_tok, impl->d_mtp_h, 1, impl->mtp_pos + d,
                                       false, impl->d_mtp_h_next, &draft_toks[(size_t)d], err,
                                       nullptr, &d_prob, d, params.temperature, params.min_p, d_seed)) {
                    return false;
                }
            } else if (mtp_stochastic) {
                if (!impl->mtp_forward(&d_in_tok, impl->d_mtp_h, 1, impl->mtp_pos + d,
                                       false, impl->d_mtp_h_next, nullptr, err, &draft_logits_tmp)) {
                    return false;
                }
                draft_dists[(size_t)d] = build_sampling_dist(draft_logits_tmp.data(), V, params);
                draft_toks[(size_t)d] = sample_dist(draft_dists[(size_t)d], rng);
                d_prob = draft_dists[(size_t)d].prob_of(draft_toks[(size_t)d]);
            } else {
                if (!impl->mtp_forward(&d_in_tok, impl->d_mtp_h, 1, impl->mtp_pos + d,
                                       true, impl->d_mtp_h_next, &draft_toks[(size_t)d], err,
                                       nullptr, &d_prob)) {
                    return false;
                }
            }
            draft_probs[(size_t)d] = d_prob;
            D_actual = d + 1;
            if (d + 1 < D) {
                if (conf_thresh > 0.0f && d_prob < conf_thresh) {
                    ++impl->stats.mtp_early_exits;
                    break;
                }
                if (impl->tp2) {
                    if (!impl->tp2->copy_mtp_h_next_to_h(err)) return false;
                } else {
                    M5_CUDA_CHECK(cudaMemcpyAsync(impl->d_mtp_h, impl->d_mtp_h_next, (size_t)E * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, impl->stream));
                }
                d_in_tok = draft_toks[(size_t)d];
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        if (D_actual > 0) {
            draft_step_ms_total += std::chrono::duration<double, std::milli>(td1 - td0).count();
            draft_step_total += (uint64_t)D_actual;
        }
        if (prof_on) {
            impl->prof.draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
            impl->prof.draft_steps += (uint64_t)D_actual;
        }

        // 2. Verify [cur_tok, draft_0 .. draft_{D_actual-1}] in 1 batched main-model pass with GDP snapshots
        auto tv0 = std::chrono::steady_clock::now();
        const int T = 1 + D_actual;
        verify_in[0] = cur_tok;
        for (int d = 0; d < D_actual; ++d) verify_in[(size_t)(1 + d)] = draft_toks[(size_t)d];
        const int pos_before = impl->pos;

        int n_accept = 0;
        int32_t bonus = 0;
        bool used_gpu_verify = false;

        if (!mtp_stochastic) {
            // GPU-resident Greedy Verify (comparison + bonus + d_mtp_h shift inside Verify CUDA Graph!)
            kernels::MtpVerifyResult vres{};
            if (!impl->forward_chunk(verify_in.data(), T, false, nullptr, err,
                                     nullptr, 0, nullptr,
                                     /*save_gdp_snap=*/true,
                                     /*all_logits_argmax=*/false, nullptr,
                                     /*save_mtp_h=*/true,
                                     /*all_logits_out=*/nullptr,
                                     &vres, draft_toks.data(), nullptr, false)) {
                return false;
            }
            n_accept = vres.n_accept;
            bonus = vres.bonus;
            used_gpu_verify = true;
        } else if (use_gpu_stoch) {
            // GPU-resident Stochastic Verify (exact min_p rejection + exact residual sampling + d_mtp_h shift on GPU!)
            kernels::MtpVerifyResult vres{};
            uint64_t v_seed = rng();
            if (!impl->forward_chunk(verify_in.data(), T, false, nullptr, err,
                                     nullptr, 0, nullptr,
                                     /*save_gdp_snap=*/true,
                                     /*all_logits_argmax=*/false, nullptr,
                                     /*save_mtp_h=*/true,
                                     /*all_logits_out=*/nullptr,
                                     &vres, draft_toks.data(), draft_probs.data(), true,
                                     params.temperature, params.min_p, v_seed)) {
                return false;
            }
            n_accept = vres.n_accept;
            bonus = vres.bonus;
            used_gpu_verify = true;
        } else {
            // Exact CPU fallback for top_p < 1.0 or top_k > 0 or chunked vocab
            if (!impl->forward_chunk(verify_in.data(), T, false, nullptr, err,
                                     nullptr, 0, nullptr,
                                     /*save_gdp_snap=*/true,
                                     /*all_logits_argmax=*/false, nullptr,
                                     /*save_mtp_h=*/true,
                                     /*all_logits_out=*/&verify_all_logits)) {
                return false;
            }
            bool rejected = false;
            for (int d = 0; d < D_actual; ++d) {
                SparseDist p_dist = build_sampling_dist(verify_all_logits.data() + (size_t)d * V, V, params);
                int32_t x = draft_toks[(size_t)d];
                float px = p_dist.prob_of(x);
                float qx = draft_dists[(size_t)d].prob_of(x);
                if (qx > 0.0f && uni01(rng) * qx <= px) {
                    ++n_accept;
                } else {
                    bonus = sample_residual_dist(p_dist, draft_dists[(size_t)d], rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                SparseDist p_bonus = build_sampling_dist(verify_all_logits.data() + (size_t)D_actual * V, V, params);
                bonus = sample_dist(p_bonus, rng);
            }
        }
        impl->add_mtp_stats((uint64_t)D_actual, (uint64_t)n_accept);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms_by_T[std::min(T, 9)] += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        verify_cnt_T[std::min(T, 9)] += 1;
        for (int d = 0; d < D_actual && d < 9; ++d) {
            if (d < n_accept) { acc_try[d] += 1.0; acc_ok[d] += 1.0; }
            else if (d == n_accept) { acc_try[d] += 1.0; }
            else break;
        }
        // Decay untested deeper-depth stats toward a prior derived from the observed first-draft
        // acceptance (p0^4): a single rejection must not permanently lock the adaptive policy into a
        // shallower depth on prompts with very high acceptance.
        if (adaptive_depth && max_D > 1) {
            const double p0 = acc_ok[0] / acc_try[0];
            const double prior_deep = std::min(0.95, std::max(0.20, p0 * p0 * p0 * p0));
            for (int d = 1; d < max_D && d < 9; ++d) {
                acc_try[d] = 1.0 + (acc_try[d] - 1.0) * 0.75;
                acc_ok[d] = prior_deep + (acc_ok[d] - prior_deep) * 0.75;
            }
        }
        if (prof_on) {
            impl->prof.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            impl->prof.t_hist[std::min(T, 9)]++;
            impl->prof.nacc_hist[std::min(n_accept, 9)]++;
        }

        // 4. Rollback pos + GDP state if partial rejection, and set d_mtp_h to h_main[n_accept] (already done on GPU if used_gpu_verify!)
        impl->pos = pos_before + n_accept + 1;
        impl->pos_pub.store(impl->pos, std::memory_order_relaxed);
        impl->mtp_pos = impl->pos - 1;
        if (n_accept < D_actual) {
            auto tr0 = std::chrono::steady_clock::now();
            if (!impl->restore_gdp_snapshot(n_accept, err)) return false;
            if (prof_on) impl->prof.restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
        if (!used_gpu_verify && n_accept > 0) {
            if (impl->tp2) {
                if (!impl->tp2->copy_mtp_h_slice(n_accept, err)) return false;
            } else {
                M5_CUDA_CHECK(cudaMemcpyAsync(impl->d_mtp_h, impl->d_mtp_h + (size_t)n_accept * E,
                                              (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl->stream));
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        impl->add_decode_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), n_accept + 1);
        if (prof_on) {
            impl->prof.round_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl->prof.rounds++;
        }

        // 5. Emit accepted draft tokens + bonus token
        bool hit_eos = false;
        for (int i = 0; i < n_accept && emitted < params.max_tokens; ++i) {
            int32_t tk = draft_toks[(size_t)i];
            if (params.stop_on_eos && tk == eos) { hit_eos = true; break; }
            if (on_token) on_token(tk, impl->tokenizer.decode_token(tk));
            ++emitted;
        }
        if (hit_eos || emitted >= params.max_tokens) break;

        if (params.stop_on_eos && bonus == eos) break;
        if (on_token) on_token(bonus, impl->tokenizer.decode_token(bonus));
        ++emitted;
        cur_tok = bonus;
    }
    return true;
}

bool Mistral5Engine::generate(const std::string& prompt,
                              const GenerateParams& params,
                              const std::function<void(int32_t, const std::string&)>& on_token,
                              std::string& err) {
    return generate_ids(impl_->tokenizer.encode(prompt, true), params, on_token, err);
}

bool Mistral5Engine::generate_ids(const std::vector<int32_t>& ids,
                                  const GenerateParams& params,
                                  const std::function<void(int32_t, const std::string&)>& on_token,
                                  std::string& err) {
    std::vector<float> logits;
    const bool sync_mtp = (params.use_mtp && impl_->mtp.loaded && params.max_tokens > 1);
    if (!impl_->flush_pending_checkpoint(true, err)) return false;

    // Multi-checkpoint Prefix Cache Reuse: find the longest common prefix with cached tokens
    // and restore the highest GDP+MTP checkpoint <= lcp (so even branched/identical/partial-match prompts hit!).
    size_t reuse = 0;
    size_t lcp = 0;
    const bool no_prefix_cache = (std::getenv("STRATA_NO_PREFIX_CACHE") != nullptr &&
                                  std::getenv("STRATA_NO_PREFIX_CACHE")[0] == '1');
    bool full_reuse = false;
    if (!no_prefix_cache && impl_->prefix_valid && !impl_->prefix_ckpts.empty() && ids.size() > 1) {
        if (ids.size() == impl_->prefix_tokens.size() &&
            impl_->last_prompt_len == (int)ids.size() &&
            impl_->last_prompt_logits.size() == (size_t)impl_->cfg.vocab_size) {
            bool eq = true;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] != impl_->prefix_tokens[i]) { eq = false; break; }
            }
            if (eq) {
                for (size_t ci = impl_->prefix_ckpts.size(); ci > 0; --ci) {
                    const auto& cp = impl_->prefix_ckpts[ci - 1];
                    if ((size_t)cp.pos == ids.size() && (!sync_mtp || cp.mtp_pos == cp.pos - 1)) {
                        if (impl_->restore_prefix_checkpoint(cp, err)) {
                            full_reuse = true;
                            reuse = ids.size();
                            lcp = ids.size();
                            logits = impl_->last_prompt_logits;
                            impl_->prefix_ckpts.resize(ci);
                            impl_->last_ckpt_pos = cp.pos;
                        }
                        break;
                    }
                }
            }
        }
        if (!full_reuse) {
            const size_t max_cmp = std::min(impl_->prefix_tokens.size(), ids.size() - 1);
            while (lcp < max_cmp && impl_->prefix_tokens[lcp] == ids[lcp]) ++lcp;
            for (size_t ci = impl_->prefix_ckpts.size(); ci > 0; --ci) {
                const auto& cp = impl_->prefix_ckpts[ci - 1];
                if (cp.pos >= 16 && (size_t)cp.pos <= lcp && (!sync_mtp || cp.mtp_pos == cp.pos - 1)) {
                    if (impl_->restore_prefix_checkpoint(cp, err)) {
                        reuse = (size_t)cp.pos;
                        impl_->prefix_ckpts.resize(ci);
                        impl_->last_ckpt_pos = cp.pos;
                    }
                    break;
                }
            }
        }
    }
    if (impl_->opts.verbose) {
        if (reuse > 0) {
            std::fprintf(stderr, "[mistral5] PREFIX_CACHE hit=%zu/%zu (%.1f%%) suffix=%zu lcp=%zu ckpts=%zu\n",
                         reuse, ids.size(), 100.0 * (double)reuse / (double)ids.size(),
                         ids.size() - reuse, lcp, impl_->prefix_ckpts.size());
        } else {
            std::fprintf(stderr, "[mistral5] PREFIX_CACHE miss (prompt=%zu lcp=%zu ckpts=%zu)\n",
                         ids.size(), lcp, impl_->prefix_ckpts.size());
        }
    }
    if (reuse == 0) {
        reset();
        if (!prefill(ids, logits, err, sync_mtp)) return false;
    } else if (!full_reuse) {
        std::vector<int32_t> suffix(ids.begin() + (ptrdiff_t)reuse, ids.end());
        if (sync_mtp && !suffix.empty()) {
            if (!impl_->mtp_forward(&suffix[0], impl_->d_mtp_h, 1, impl_->mtp_pos, false, nullptr, nullptr, err)) {
                return false;
            }
            impl_->mtp_pos += 1;
        }
        if (!prefill(suffix, logits, err, sync_mtp)) return false;
    }
    // Snapshot state at end of prompt (before generation) for next-turn prefix reuse
    if (!full_reuse) {
        if (logits.size() == (size_t)impl_->cfg.vocab_size) {
            impl_->last_prompt_logits = logits;
            impl_->last_prompt_len = (int)ids.size();
        } else {
            impl_->last_prompt_logits.clear();
            impl_->last_prompt_len = -1;
        }
        if (!no_prefix_cache && ids.size() >= 16) {
            impl_->prefix_tokens = ids;
            impl_->prefix_valid = true;
            std::string snap_err;
            impl_->append_prefix_checkpoint(snap_err);
            impl_->flush_pending_checkpoint(true, snap_err);
        }
    }
    bool ok = run_decode_loop(logits, params, on_token, err);
    if (ok && std::getenv("STRATA_PROF") != nullptr && std::getenv("STRATA_PROF")[0] == '1' && impl_->prof.rounds > 0) {
        const auto& p = impl_->prof;
        std::fprintf(stderr,
            "[prof] rounds=%llu draft=%.1fms (%llu steps, %.2f ms/step) verify=%.1fms restore=%.1fms round_total=%.1fms\n",
            (unsigned long long)p.rounds, p.draft_ms, (unsigned long long)p.draft_steps,
            p.draft_steps ? p.draft_ms / (double)p.draft_steps : 0.0,
            p.verify_ms, p.restore_ms, p.round_ms);
        std::fprintf(stderr, "[prof] T_hist:");
        for (int i = 0; i < 10; ++i) if (p.t_hist[i]) std::fprintf(stderr, " T%d=%llu", i, (unsigned long long)p.t_hist[i]);
        std::fprintf(stderr, "\n[prof] nacc_hist:");
        for (int i = 0; i < 10; ++i) if (p.nacc_hist[i]) std::fprintf(stderr, " a%d=%llu", i, (unsigned long long)p.nacc_hist[i]);
        std::fprintf(stderr, "\n");
    }
    return ok;
}

bool Mistral5Engine::encode_image(const std::string& image_path,
                                  std::vector<float>& out_embeds,
                                  int& out_hm, int& out_wm,
                                  std::string& err) {
    return impl_->encode_image(image_path, out_embeds, out_hm, out_wm, err);
}

bool Mistral5Engine::generate_with_image(const std::string& prompt,
                                         const std::string& image_path,
                                         const GenerateParams& params,
                                         const std::function<void(int32_t, const std::string&)>& on_token,
                                         std::string& err) {
    auto tv0 = std::chrono::steady_clock::now();
    std::vector<float> img_embeds;
    int hm = 0, wm = 0;
    if (!impl_->encode_image(image_path, img_embeds, hm, wm, err)) return false;
    auto tv1 = std::chrono::steady_clock::now();
    if (impl_->opts.verbose) {
        std::fprintf(stderr, "[mistral5] Pixtral Vision encoded '%s' -> %dx%d (%d image tokens) in %.1f ms\n",
                     image_path.c_str(), hm, wm, hm * wm,
                     std::chrono::duration<double, std::milli>(tv1 - tv0).count());
    }

    // Build multimodal token sequence: [BOS] + image grid ([IMG]*wm + [IMG_BREAK] / [IMG_END]) + prompt tokens
    std::vector<int32_t> ids;
    ids.push_back(impl_->tokenizer.bos_id());
    for (int r = 0; r < hm; ++r) {
        for (int c = 0; c < wm; ++c) ids.push_back(impl_->cfg.image_token_id);
        ids.push_back((r + 1 < hm) ? impl_->cfg.image_break_token_id : impl_->cfg.image_end_token_id);
    }
    auto text_ids = impl_->tokenizer.encode(prompt, false);
    ids.insert(ids.end(), text_ids.begin(), text_ids.end());

    return generate_with_prepared_image(ids, img_embeds, hm, wm, params, on_token, err);
}

bool Mistral5Engine::generate_with_image_ids(const std::vector<int32_t>& prompt_ids,
                                             std::string_view image_bytes,
                                             const GenerateParams& params,
                                             const std::function<void(int32_t, const std::string&)>& on_token,
                                             std::string& err) {
    auto tv0 = std::chrono::steady_clock::now();
    std::vector<float> img_embeds;
    int hm = 0, wm = 0;
    if (!impl_->encode_image_memory(image_bytes, img_embeds, hm, wm, err)) return false;
    auto tv1 = std::chrono::steady_clock::now();
    if (impl_->opts.verbose) {
        std::fprintf(stderr, "[mistral5] Pixtral Vision encoded '<in-memory image>' -> %dx%d (%d image tokens) in %.1f ms\n",
                     hm, wm, hm * wm,
                     std::chrono::duration<double, std::milli>(tv1 - tv0).count());
    }

    // prompt_ids comes from encode(prompt, true) = [BOS] + text tokens. Rebuild the
    // same sequence as generate_with_image() without re-tokenizing the prompt:
    // [BOS] + image grid + text tokens.
    std::vector<int32_t> ids;
    ids.reserve(prompt_ids.size() + (size_t)hm * (size_t)(wm + 1));
    ids.push_back(prompt_ids.empty() ? impl_->tokenizer.bos_id() : prompt_ids[0]);
    for (int r = 0; r < hm; ++r) {
        for (int c = 0; c < wm; ++c) ids.push_back(impl_->cfg.image_token_id);
        ids.push_back((r + 1 < hm) ? impl_->cfg.image_break_token_id : impl_->cfg.image_end_token_id);
    }
    if (prompt_ids.size() > 1) {
        ids.insert(ids.end(), prompt_ids.begin() + 1, prompt_ids.end());
    }

    return generate_with_prepared_image(ids, img_embeds, hm, wm, params, on_token, err);
}

bool Mistral5Engine::generate_with_prepared_image(const std::vector<int32_t>& ids,
                                                  const std::vector<float>& img_embeds,
                                                  int hm, int wm,
                                                  const GenerateParams& params,
                                                  const std::function<void(int32_t, const std::string&)>& on_token,
                                                  std::string& err) {
    // Prefill with vision embedding injection
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    int img_cursor = 0;
    const int E = impl_->cfg.dim;
    size_t off = 0;
    bool do_mtp = (params.use_mtp && impl_->mtp.loaded && params.max_tokens > 1);
    if (impl_->mtp.loaded) {
        if (do_mtp) {
            if (impl_->pos == 0) {
                impl_->mtp_pos = 0;
            } else if (impl_->mtp_pos == impl_->pos - 1) {
                if (!impl_->mtp_forward(ids.data(), impl_->d_mtp_h, 1, impl_->mtp_pos,
                                        false, nullptr, nullptr, err)) {
                    return false;
                }
                impl_->mtp_pos += 1;
            } else if (impl_->mtp_pos == impl_->pos) {
                // Caller already fed the first token pair.
            } else {
                if (impl_->opts.verbose) {
                    std::fprintf(stderr, "[mistral5] MTP state not synchronized with context; drafting disabled for this image prefill\n");
                }
                do_mtp = false;
                impl_->mtp_pos = -1;
            }
        } else {
            impl_->mtp_pos = -1;
        }
    }
    while (off < ids.size()) {
        if (impl_->stop_requested.load(std::memory_order_relaxed)) {
            err = "stopped";
            if (impl_->mtp.loaded) impl_->mtp_pos = -1;
            return false;
        }
        int chunk = (int)std::min<size_t>((size_t)impl_->max_batch_T, ids.size() - off);
        bool last = (off + (size_t)chunk == ids.size());
        if (!impl_->forward_chunk(ids.data() + off, chunk, last, last ? &logits : nullptr, err,
                                  img_embeds.data(), hm * wm, &img_cursor,
                                  false, false, nullptr, do_mtp)) {
            if (impl_->mtp.loaded) impl_->mtp_pos = -1;
            return false;
        }
        if (do_mtp) {
            int mtp_n = last ? (chunk - 1) : chunk;
            if (mtp_n > 0) {
                if (!impl_->mtp_forward(ids.data() + off + 1, impl_->d_mtp_h, mtp_n, impl_->mtp_pos,
                                        false, nullptr, nullptr, err)) {
                    impl_->mtp_pos = -1;
                    return false;
                }
                impl_->mtp_pos += mtp_n;
            }
            if (last && chunk > 1) {
                M5_CUDA_CHECK(cudaMemcpyAsync(impl_->d_mtp_h, impl_->d_mtp_h + (size_t)(chunk - 1) * E,
                                              (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream));
            }
        }
        off += (size_t)chunk;
    }
    auto t1 = std::chrono::steady_clock::now();
    impl_->add_prefill_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), (int)ids.size());

    return run_decode_loop(logits, params, on_token, err);
}

int Mistral5Engine::rebalance_expert_cache() { return impl_->rebalance_expert_cache(); }
void Mistral5Engine::request_stop() { impl_->stop_requested.store(true, std::memory_order_relaxed); }
void Mistral5Engine::clear_stop() { impl_->stop_requested.store(false, std::memory_order_relaxed); }
std::vector<int32_t> Mistral5Engine::encode(const std::string& text, bool add_bos) const {
    return impl_->tokenizer.encode(text, add_bos);
}
std::string Mistral5Engine::decode(const std::vector<int32_t>& ids) const { return impl_->tokenizer.decode(ids); }
std::string Mistral5Engine::decode_token(int32_t id) const { return impl_->tokenizer.decode_token(id); }
const Mistral5Config& Mistral5Engine::config() const { return impl_->cfg; }
Mistral5Stats Mistral5Engine::stats(bool include_gpu_verify) const {
    Mistral5Stats out;
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        out = impl_->stats;
        impl_->fill_derived_stats(out);
    }
    if (include_gpu_verify && (impl_->opts.enable_gpu_verify || impl_->opts.use_scaled_f16)) {
        Mistral5VerifyState merged{};
        uint32_t max_bits = 0u;
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        for (int s = 0; s < impl_->n_stages; ++s) {
            const auto& stg = impl_->stages[s];
            if (!stg.d_verify_state) continue;
            cudaSetDevice(stg.gpu_id);
            Mistral5VerifyState cur{};
            if (cudaMemcpy(&cur, stg.d_verify_state, sizeof(Mistral5VerifyState), cudaMemcpyDeviceToHost) == cudaSuccess) {
                if (s == impl_->n_stages - 1) {
                    merged.token_fnv1a = cur.token_fnv1a;
                    merged.step_count = cur.step_count;
                }
                merged.nonfinite_count += cur.nonfinite_count;
                merged.overflow_rows += cur.overflow_rows;
                merged.expert_vram_hits += cur.expert_vram_hits;
                merged.expert_ram_misses += cur.expert_ram_misses;
                merged.repair_rows += cur.repair_rows;
                if (cur.max_abs_bits > max_bits) max_bits = cur.max_abs_bits;
            }
        }
        cudaSetDevice(prev_dev);
        merged.max_abs_bits = max_bits;
        out.verify_state = merged;
        float mx = 0.0f;
        std::memcpy(&mx, &max_bits, sizeof(float));
        out.verify_max_abs = mx;
    }
    return out;
}
int Mistral5Engine::current_pos() const { return impl_->pos_pub.load(std::memory_order_relaxed); }

} // namespace strata::mistral5

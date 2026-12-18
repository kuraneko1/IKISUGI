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
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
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
    float verify_temp[kMaxVerifyT + 1] = {};
    float verify_min_p[kMaxVerifyT + 1] = {};
    cudaGraphExec_t verify_stage_exec[kMaxVerifyT + 1][2] = {};
    // Full CUDA Graph for T=1 MTP Draft when ram_slots == 0 (Issue #22 + confidence early-exit + GPU stochastic draft)
    bool mtp_for_dsa = false;
    int mtp_mode = 0; // 0=none, 1=greedy_conf, 2=stoch_gpu, 3=stoch_cpu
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
    }

    void destroy_verify() {
        for (int t = 0; t <= kMaxVerifyT; ++t) destroy_verify_slot(t);
    }

    void destroy_mtp() {
        auto kill = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        kill(mtp_draft_exec);
        for (int d = 0; d < 3; ++d) kill(mtp_draft_stoch_exec[d]);
        mtp_mode = 0;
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

struct Mistral5Engine::Impl {
    Mistral5Config cfg;
    Mistral5Options opts;
    TekkenTokenizer tokenizer;
    Mistral5Stats stats;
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
    cublasHandle_t cublas = nullptr;
    std::unique_ptr<Mxfp4CpuPool> cpu_pool;

    // Track all GPU allocations for clean teardown
    std::vector<void*> gpu_allocs;
    std::vector<void*> pinned_allocs;

    // Host-resident tok_embeddings [vocab_size, dim] in BF16 (safetensors) or FP16 (GGUF)
    std::vector<uint16_t> h_tok_embd_bf16;
    bool tok_embd_is_f16 = false;
    GgufReader gguf_reader;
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
    bool mxfp4_soa_enabled = false; // Load-time 16B-aligned SOA MXFP4 layout (Issue #45, +0B VRAM!)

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

    // Strata 2-Tier MXFP4 Expert Storage
    size_t w1_row_bytes = 0;
    size_t w2_row_bytes = 0;
    size_t w1_bytes = 0;
    size_t expert_bytes = 0; // 3,342,336 bytes (3.1875 MiB)
    int n_moe_total = 0;     // 28 (or 29 with MTP)
    int vram_slots = 0;
    uint8_t* d_expert_cache = nullptr;      // [vram_slots * expert_bytes] on V100 VRAM
    std::vector<uint8_t> h_ram_experts;     // contiguous Host RAM arena for non-VRAM experts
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

    // Pre-allocated host scratch for MoE prefill grouping (zero per-layer heap allocs)
    struct ExpGrp { int exp; int slot; int off; int cnt; };
    std::vector<int> h_moe_counts;
    std::vector<int> h_moe_write_pos;
    std::vector<ExpGrp> h_vram_grps;
    std::vector<ExpGrp> h_ram_grps;
    std::vector<int> h_wave_slots;

    // Activation & prefill workspaces (base = 1024, prompt-adaptive up to 8192 via Phase-Split VRAM elasticity)
    int max_batch_T = 1024;
    static constexpr int kBaseBatchT = 1024;
    static constexpr int kMaxSlabT = 8192;
    static constexpr int kDsaBatch = 64;     // Sub-batch DSA scoring to keep d_dsa_scores at 16 MiB
    static constexpr int kPpStageBufs = 3;   // 3-buffer ring eliminates MoE_Wait_StageSlot bubbles!
    static constexpr int kPpStageSlots = 32; // 32 experts/wave = 102 MiB per staging buffer
    static constexpr int kMaxHBatchRows = 12288; // 96 MiB d_moe_h_f16 -> 1 single launch/layer at 1K prefill (0 sync drains!)
    static constexpr int kMaxMoETiles = 65536;   // 2 MiB tile table for fused WMMA grouped GEMM
    uint8_t* d_pp_stage[kPpStageBufs] = {nullptr, nullptr, nullptr};
    uint8_t* h_pp_stage_pin[kPpStageBufs] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_pp_copy[kPpStageBufs] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_pp_used[kPpStageBufs] = {nullptr, nullptr, nullptr};
    bool pp_slot_used[kPpStageBufs] = {false, false, false};
    int pinned_ram_slots = 0;                // prefix of h_ram_experts registered via cudaHostRegister
    bool ram_registered = false;
    int phase_backup_cap = 0;                // tail VRAM slots backed up in h_ram_experts for Phase-Split slab
    int phase_borrowed = 0;                  // currently borrowed tail VRAM slots during large-slab prefill
    std::vector<std::pair<int, int>> phase_tail_owner; // [phase_backup_cap] -> (mi, e)
    kernels::MoETile* d_moe_tiles[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
    kernels::MoETile* h_moe_tiles_pin[kPpStageBufs + 1] = {nullptr, nullptr, nullptr, nullptr};
    __half* d_moe_x_f16 = nullptr;          // [T * K, LD] gathered FP16 latent inputs
    __half* d_moe_h_f16 = nullptr;          // [kMaxHBatchRows, FE] FP16 intermediate after fused W1+SqReLU
    float* d_moe_y_f32 = nullptr;           // [T * K, LD] FP32 W2 outputs before weighted scatter
    int32_t* d_moe_tok_idx = nullptr;       // [T * K]
    float* d_moe_tok_w = nullptr;           // [T * K]
    int32_t* d_moe_pair_dst = nullptr;      // [T * K] inverse scatter map for zero-atomic gather-reduce (#61)
    int32_t* d_gpu_moe_cursors = nullptr;   // [3 * NE] GPU-resident tile builder plan [x_off, cnt, tile_off] (#52/#61)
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
        float *d_mtp_h, *d_mtp_emb, *d_mtp_cat, *d_mtp_res;
    };
    BatchPtrs base_ptrs{};

    // Multi-checkpoint Prefix Cache (GDP recurrent state 30.19 MiB + MTP h per checkpoint)
    static constexpr int kPrefixCkptInterval = 4096;
    static constexpr size_t kMaxPrefixCkpts = 24;
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<float> gdp_blob;
        std::vector<float> mtp_h;
    };
    bool prefix_valid = false;
    std::vector<int32_t> prefix_tokens;
    std::vector<PrefixCheckpoint> prefix_ckpts;
    int last_ckpt_pos = 0;
    float* h_ckpt_pin = nullptr;            // Pinned staging buffer for async copy_stream prefix checkpoint D2H (#56)
    cudaEvent_t ev_ckpt_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_ckpt_done[2] = {nullptr, nullptr};
    bool ckpt_pending = false;
    int ckpt_pending_pos = 0;
    int ckpt_pending_mtp_pos = 0;
    size_t ckpt_pending_gdp_floats = 0;

    // 2-GPU Layer-Split (Pipeline-Parallel) context: Stage 0 = blocks [0..split_block-1] + Vision,
    // Stage 1 = blocks [split_block..43] + LMHead + MTP. Only d_R [T, 3, 3072] crosses PCIe once!
    struct StageCtx {
        int gpu_id = 0;
        cudaStream_t stream = nullptr;
        cudaStream_t copy_stream = nullptr;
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
        int32_t* d_moe_u_cnt = nullptr;
        int32_t* d_moe_u_slots = nullptr;
        uint32_t* d_moe_u_tmask = nullptr;
        int32_t* d_moe_u_tk = nullptr;
        int32_t* d_gpu_moe_cursors = nullptr;
        int32_t* d_gpu_moe_tile_cnts = nullptr;
        int32_t* d_moe_pair_dst = nullptr;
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
    cudaEvent_t ev_handoff_0 = nullptr;
    cudaEvent_t ev_stage1_done = nullptr;      // GPipe (#53): GPU 1 finished reading stages[1].ptrs.d_R
    bool stage1_r_busy = false;
    cudaEvent_t ev_emb_done[2] = {nullptr, nullptr}; // GPipe (#53): GPU 0 finished H2D from h_emb_pin / h_emb_pin_alt
    bool emb_buf_busy[2] = {false, false};
    int emb_buf_idx = 0;
    cudaEvent_t ev_mtp_emb_done[2] = {nullptr, nullptr}; // GPipe (#53/#56): double-buffered h_mtp_emb_pin
    bool mtp_emb_busy[2] = {false, false};
    int mtp_emb_idx = 0;
    float* h_handoff_R_pin = nullptr;
    std::vector<int> moe_stage;   // [n_moe_total] -> 0 or 1
    std::vector<int> gdp_stage;   // [n_gdp_layers] -> 0 or 1
    std::vector<int> attn_stage;  // [n_attn_layers] -> 0 or 1

    void save_stage_state(int s) {
        auto& st = stages[s];
        st.stream = stream; st.copy_stream = copy_stream; st.cublas = cublas;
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
        st.d_moe_u_cnt = d_moe_u_cnt; st.d_moe_u_slots = d_moe_u_slots;
        st.d_moe_u_tmask = d_moe_u_tmask; st.d_moe_u_tk = d_moe_u_tk;
        st.d_gpu_moe_cursors = d_gpu_moe_cursors; st.d_gpu_moe_tile_cnts = d_gpu_moe_tile_cnts;
        st.d_moe_pair_dst = d_moe_pair_dst;
        st.d_row_exp = d_row_exp; st.d_moe_x_exp = d_moe_x_exp;
        st.d_verify_state = d_verify_state;
        st.ptrs = {
            d_R, d_x, d_rx, d_sx, d_u, d_u2,
            d_q, d_k, d_v, d_qc, d_kc, d_vc,
            d_dec, d_beta, d_gate, d_gdp_o, d_gdp_on,
            d_idx_qn, d_idx_qi, d_idx_k_tmp, d_idx_wi,
            d_dsa_sel, d_ffn_h, d_router_logits,
            d_top_idx, d_top_slot, d_top_w, d_latent, d_routed_lat, d_routed_lat_n, d_cpu_lat_sum,
            d_x_f16, d_moe_x_f16, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w,
            d_mtp_h, d_mtp_emb, d_mtp_cat, d_mtp_res
        };
    }

    void bind_stage_state(int s) {
        const auto& st = stages[s];
        stream = st.stream; copy_stream = st.copy_stream; cublas = st.cublas;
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
        d_moe_u_cnt = st.d_moe_u_cnt; d_moe_u_slots = st.d_moe_u_slots;
        d_moe_u_tmask = st.d_moe_u_tmask; d_moe_u_tk = st.d_moe_u_tk;
        d_gpu_moe_cursors = st.d_gpu_moe_cursors; d_gpu_moe_tile_cnts = st.d_gpu_moe_tile_cnts;
        d_moe_pair_dst = st.d_moe_pair_dst;
        d_row_exp = st.d_row_exp; d_moe_x_exp = st.d_moe_x_exp;
        d_verify_state = st.d_verify_state;
        const auto& p = st.ptrs;
        d_R = p.d_R; d_x = p.d_x; d_rx = p.d_rx; d_sx = p.d_sx; d_u = p.d_u; d_u2 = p.d_u2;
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
            d_mtp_h = p.d_mtp_h; d_mtp_emb = p.d_mtp_emb; d_mtp_cat = p.d_mtp_cat; d_mtp_res = p.d_mtp_res;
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
    int32_t* d_dsa_sel = nullptr;           // [T, dsa_top_k]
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
    int32_t* d_moe_u_cnt = nullptr;         // [1] unique expert count for T<=4 dedup MoE
    int32_t* d_moe_u_slots = nullptr;       // [64] unique VRAM slots
    uint32_t* d_moe_u_tmask = nullptr;      // [64] 4-bit token mask per unique expert
    int32_t* d_moe_u_tk = nullptr;          // [256] (u*4 + t) -> original tk index
    int32_t* d_argmax = nullptr;            // [mtp_max_verify] GPU greedy argmax output
    float* d_argmax_best_v = nullptr;       // [mtp_max_verify] running max logit for chunked argmax (#32)
    int logits_alloc_V = 0;                 // Allocated vocab rows in d_logits (full vocab or chunked #32)
    int16_t* d_row_exp = nullptr;           // [kMaxSlabT + 8] row power-of-2 exponent + corrupt flag (#32)
    int16_t* d_moe_x_exp = nullptr;         // [kMaxSlabT * K + 8] routed MoE input row exponent (#32)
    Mistral5VerifyState* d_verify_state = nullptr; // [1] 32-byte GPU-resident verify state (#32)

    // MTP activation buffers
    float* d_mtp_h = nullptr;               // [max_batch_T, E]
    float* d_mtp_h_next = nullptr;          // [E]
    float* d_mtp_emb = nullptr;             // [max_batch_T, E]
    float* d_mtp_cat = nullptr;             // [max_batch_T, 2 * E]
    float* d_mtp_res = nullptr;             // [max_batch_T, E]
    // GPU-resident MTP Draft/Verify state buffers (Stage n_stages-1)
    kernels::MtpDraftSample* d_draft_sample = nullptr;   // [1] {tok, prob}
    kernels::MtpVerifyResult* d_mtp_verify_res = nullptr; // [1] {n_accept, bonus}
    int32_t* d_verify_draft_toks = nullptr; // [mtp_max_verify]
    float* d_draft_q_probs = nullptr;       // [mtp_max_verify]
    float* d_draft_logits_save = nullptr;   // [max_D * vocab_size] for exact GPU residual sampling
    uint64_t* d_rng_seed = nullptr;         // [1] per-step RNG seed for CUDA Graph safe GPU sampling

    // Pinned host staging buffers for sub-microsecond Shortcut MoE CPU/GPU handoff
    float* h_emb_pin = nullptr;             // [T, E]
    float* h_emb_pin_alt = nullptr;         // [kBaseBatchT, E] GPipe double-buffer (#53)
    float* h_mtp_emb_pin = nullptr;         // [kBaseBatchT, E] dedicated MTP H2D buffer (#53)
    int32_t* h_top_idx_pin = nullptr;       // [T, 10]
    int32_t* h_top_slot_pin = nullptr;      // [T, 10]
    float* h_top_w_pin = nullptr;           // [T, 10]
    float* h_latent_pin = nullptr;          // [T, 768]
    float* h_cpu_lat_sum_pin = nullptr;     // [T, 768]
    int32_t* h_argmax_pin = nullptr;        // [mtp_max_verify]
    kernels::MtpDraftSample* h_draft_sample_pin = nullptr;   // [1]
    kernels::MtpVerifyResult* h_mtp_verify_res_pin = nullptr; // [1]
    std::vector<float> h_cpu_job_outs;      // [T * 10 * 768]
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
        auto t0 = std::chrono::steady_clock::now();
        void* raw = nullptr;
        cudaError_t ce = cudaMalloc(&raw, vision_slab_bytes);
        if (ce != cudaSuccess) {
            // Clear sticky OOM error and fall back to zero-VRAM-pressure pinned-RAM streaming (~67 MiB temp buffer)!
            cudaGetLastError();
            for (const auto& sl : vision_slab_slots) {
                *sl.ptr_field = static_cast<void*>(h_vision_blob_pin + sl.offset);
            }
            vision_in_vram = false;
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] On-demand Vision: GPU 0 VRAM full -> streaming %.2f GiB from pinned RAM (~67 MiB temp buf)\n",
                             (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0));
            }
            return true;
        }
        d_vision_blob = static_cast<uint8_t*>(raw);
        M5_CUDA_CHECK(cudaMemcpyAsync(d_vision_blob, h_vision_blob_pin, vision_slab_bytes,
                                      cudaMemcpyHostToDevice, stream));
        M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const auto& sl : vision_slab_slots) {
            *sl.ptr_field = static_cast<void*>(d_vision_blob + sl.offset);
        }
        vision_in_vram = true;
        vision_last_used = std::chrono::steady_clock::now();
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
        if (!opts.vision_ondemand || !vision_in_vram || !d_vision_blob) return;
        if (!force && opts.vision_idle_evict_sec > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - vision_last_used).count();
            if (elapsed < opts.vision_idle_evict_sec) return;
        }
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(stages[0].gpu_id);
        cudaFree(d_vision_blob);
        d_vision_blob = nullptr;
        vision_in_vram = false;
        for (const auto& sl : vision_slab_slots) *sl.ptr_field = nullptr;
        cudaSetDevice(prev_dev);
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5] On-demand Vision evicted from GPU 0 (freed %.2f GiB VRAM)\n",
                         (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    ~Impl() {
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
        for (int i = 0; i < 2; ++i) {
            if (ev_emb_done[i]) {
                cudaSetDevice(stages[0].gpu_id);
                cudaEventDestroy(ev_emb_done[i]);
            }
        }
        if (ev_stage1_done) {
            cudaSetDevice(stages[n_stages - 1].gpu_id);
            cudaEventDestroy(ev_stage1_done);
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_mtp_emb_done[i]) {
                cudaSetDevice(stages[n_stages - 1].gpu_id);
                cudaEventDestroy(ev_mtp_emb_done[i]);
            }
        }
        for (int s = 0; s < n_stages; ++s) {
            cudaSetDevice(stages[s].gpu_id);
            auto& st = stages[s];
            for (int b = 0; b < kPpStageBufs; ++b) {
                if (st.ev_pp_copy[b]) cudaEventDestroy(st.ev_pp_copy[b]);
                if (st.ev_pp_used[b]) cudaEventDestroy(st.ev_pp_used[b]);
            }
            if (st.cublas) cublasDestroy(st.cublas);
            if (st.copy_stream) cudaStreamDestroy(st.copy_stream);
            if (st.stream) cudaStreamDestroy(st.stream);
            for (void* p : st.gpu_allocs) cudaFree(p);
        }
        for (void* p : pinned_allocs) cudaFreeHost(p);
    }

    template <typename T>
    bool gpu_alloc(T*& ptr, size_t count, std::string& err, bool zero = false) {
        size_t bytes = count * sizeof(T);
        void* raw = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&raw, bytes));
        if (zero) M5_CUDA_CHECK(cudaMemset(raw, 0, bytes));
        stages[active_stage].gpu_allocs.push_back(raw);
        ptr = static_cast<T*>(raw);
        return true;
    }

    template <typename T>
    bool pin_alloc(T*& ptr, size_t count, std::string& err) {
        void* raw = nullptr;
        M5_CUDA_CHECK(cudaHostAlloc(&raw, count * sizeof(T), cudaHostAllocDefault));
        pinned_allocs.push_back(raw);
        ptr = static_cast<T*>(raw);
        return true;
    }

    bool upload_f32_tensor(const SafetensorsStore& st, const std::string& key,
                           float*& d_ptr, size_t expected_elems, std::string& err) {
        std::vector<float> tmp(expected_elems);
        if (use_gguf) {
            const GgufTensorEntry* ge = gguf_reader.find(key);
            if (!ge) { err = "missing GGUF tensor: " + key; return false; }
            if (ge->ggml_type == 0) {
                if (ge->nbytes != expected_elems * 4) {
                    err = "GGUF tensor size mismatch for " + key;
                    return false;
                }
                if (!gguf_reader.read_tensor(*ge, tmp.data())) { err = "failed reading GGUF tensor: " + key; return false; }
            } else if (ge->ggml_type == 1) {
                if (ge->nbytes != expected_elems * 2) {
                    err = "GGUF tensor size mismatch for " + key;
                    return false;
                }
                std::vector<uint16_t> h16(expected_elems);
                if (!gguf_reader.read_tensor(*ge, h16.data())) { err = "failed reading GGUF tensor: " + key; return false; }
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] = f16_bits_to_f32(h16[i]);
            } else {
                err = "unsupported GGUF type for f32 tensor " + key; return false;
            }
        } else {
            const TensorEntry* te = st.find(key);
            if (!te) { err = "missing tensor: " + key; return false; }
            if (!tensor_shape_elems(*te, expected_elems)) {
                err = "tensor shape mismatch for " + key;
                return false;
            }
            const uint8_t* src = st.ptr(*te);
            if (te->dtype == "F32") {
                if (te->nbytes != expected_elems * 4) { err = "tensor size mismatch for " + key; return false; }
                std::memcpy(tmp.data(), src, expected_elems * 4);
            } else if (te->dtype == "BF16") {
                if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32(s16[i]);
            } else {
                err = "unsupported dtype " + te->dtype + " for f32 tensor " + key;
                return false;
            }
        }
        if (!gpu_alloc(d_ptr, expected_elems, err)) return false;
        M5_CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
        stats.vram_dense_bytes += expected_elems * sizeof(float);
        return true;
    }

    bool upload_f16_matrix(const SafetensorsStore& st, const std::string& key,
                           __half*& d_ptr, size_t expected_elems,
                           std::vector<uint16_t>& host_scratch, std::string& err) {
        if (host_scratch.size() < expected_elems) host_scratch.resize(expected_elems);
        if (use_gguf) {
            const GgufTensorEntry* ge = gguf_reader.find(key);
            if (!ge) { err = "missing GGUF tensor: " + key; return false; }
            if (ge->ggml_type == 1) {
                if (ge->nbytes != expected_elems * 2) {
                    err = "GGUF tensor size mismatch for " + key;
                    return false;
                }
                if (!gguf_reader.read_tensor(*ge, host_scratch.data())) { err = "failed reading GGUF tensor: " + key; return false; }
            } else if (ge->ggml_type == 0) {
                if (ge->nbytes != expected_elems * 4) {
                    err = "GGUF tensor size mismatch for " + key;
                    return false;
                }
                std::vector<float> tmp(expected_elems);
                if (!gguf_reader.read_tensor(*ge, tmp.data())) { err = "failed reading GGUF tensor: " + key; return false; }
                for (size_t i = 0; i < expected_elems; ++i) host_scratch[i] = f32_to_f16(tmp[i]);
            } else {
                err = "unsupported GGUF type for f16 matrix " + key; return false;
            }
        } else {
            const TensorEntry* te = st.find(key);
            if (!te) { err = "missing tensor: " + key; return false; }
            if (!tensor_shape_elems(*te, expected_elems)) {
                err = "tensor shape mismatch for " + key;
                return false;
            }
            const uint8_t* src = st.ptr(*te);
            if (te->dtype == "BF16") {
                if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
                const int nth = (expected_elems >= 262144 && cpu_pool) ? std::max(1, cpu_pool->num_threads()) : 1;
                if (nth == 1) {
                    for (size_t i = 0; i < expected_elems; ++i) host_scratch[i] = f32_to_f16(bf16_to_f32(s16[i]));
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve((size_t)nth);
                    size_t chunk = (expected_elems + (size_t)nth - 1) / (size_t)nth;
                    for (int tid = 0; tid < nth; ++tid) {
                        size_t i0 = (size_t)tid * chunk;
                        size_t i1 = std::min(expected_elems, i0 + chunk);
                        ths.emplace_back([&, i0, i1]() {
                            for (size_t i = i0; i < i1; ++i) host_scratch[i] = f32_to_f16(bf16_to_f32(s16[i]));
                        });
                    }
                    for (auto& th : ths) th.join();
                }
            } else if (te->dtype == "F16") {
                if (te->nbytes != expected_elems * 2) { err = "tensor size mismatch for " + key; return false; }
                std::memcpy(host_scratch.data(), src, expected_elems * 2);
            } else if (te->dtype == "F32") {
                if (te->nbytes != expected_elems * 4) { err = "tensor size mismatch for " + key; return false; }
                const float* sf = reinterpret_cast<const float*>(src);
                for (size_t i = 0; i < expected_elems; ++i) host_scratch[i] = f32_to_f16(sf[i]);
            } else {
                err = "unsupported dtype " + te->dtype + " for f16 matrix " + key;
                return false;
            }
        }
        if (d_ptr == nullptr) {
            if (!gpu_alloc(d_ptr, expected_elems, err)) return false;
            stats.vram_dense_bytes += expected_elems * sizeof(__half);
        }
        M5_CUDA_CHECK(cudaMemcpy(d_ptr, host_scratch.data(), expected_elems * sizeof(__half), cudaMemcpyHostToDevice));
        return true;
    }

    bool linear_fp16(float* d_out, const __half* d_W, const float* d_in,
                     int T, int out_dim, int in_dim, std::string& err,
                     bool reuse_f16_in = false,
                     bool f16_in_from_sqrelu = false) {
        if (T == 1) {
            dim3 grid((uint32_t)((out_dim + 7) / 8), 1u);
            kernels::fp16_gemv_kernel<<<grid, 128, 0, stream>>>(
                d_out, d_W, d_in, (uint32_t)out_dim, (uint32_t)in_dim);
            return true;
        }
        if (T <= 4) {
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
                kernels::f32_to_f16_kernel<<<(uint32_t)((n_in + 255) / 256), 256, 0, stream>>>(d_x_f16, d_in, n_in);
                if (T_gemm > T) {
                    M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + n_in, 0,
                        (size_t)(T_gemm - T) * (size_t)in_dim * sizeof(__half), stream));
                }
            }
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t _gst = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, T_gemm, in_dim,
            &alpha,
            d_W, CUDA_R_16F, in_dim,
            d_x_f16, CUDA_R_16F, in_dim,
            &beta,
            d_out, CUDA_R_32F, out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (_gst == CUBLAS_STATUS_NOT_SUPPORTED) {
            static bool warned_fallback = false;
            if (!warned_fallback) {
                warned_fallback = true;
                fprintf(stderr, "[warn] cublasGemmEx TENSOR_OP NOT_SUPPORTED (M=%d N=%d K=%d stage=%d), falling back to DEFAULT\n",
                        out_dim, T_gemm, in_dim, active_stage);
            }
            _gst = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                out_dim, T_gemm, in_dim,
                &alpha,
                d_W, CUDA_R_16F, in_dim,
                d_x_f16, CUDA_R_16F, in_dim,
                &beta,
                d_out, CUDA_R_32F, out_dim,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (_gst != CUBLAS_STATUS_SUCCESS) {
            cudaPointerAttributes paW{}, paX{}, paO{};
            cudaPointerGetAttributes(&paW, d_W);
            cudaPointerGetAttributes(&paX, d_x_f16);
            cudaPointerGetAttributes(&paO, d_out);
            int cur_dev = -1;
            cudaGetDevice(&cur_dev);
            err = "cublasGemmEx failed: status=" + std::to_string((int)_gst) +
                  " (M=" + std::to_string(out_dim) + " N=" + std::to_string(T_gemm) +
                  " K=" + std::to_string(in_dim) + " stage=" + std::to_string(active_stage) +
                  " cur_dev=" + std::to_string(cur_dev) +
                  " devW=" + std::to_string(paW.device) +
                  " devX=" + std::to_string(paX.device) +
                  " devO=" + std::to_string(paO.device) +
                  " lastErr=" + cudaGetErrorString(cudaGetLastError()) + ")";
            return false;
        }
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
        const uint32_t sq_n = ((n_h & 3u) == 0u) ? (uint32_t)(n_h >> 2) : (uint32_t)n_h;
        kernels::sqrelu_f32_to_f16_kernel<<<(sq_n + 255u) / 256u, 256u, 0, stream>>>(
            d_x_f16, d_h_io, (uint32_t)n_h, cfg.sqrelu_clamp_scale);
        if (T_pad > T) {
            M5_CUDA_CHECK(cudaMemsetAsync(d_x_f16 + n_h, 0,
                (size_t)(T_pad - T) * (size_t)h_dim * sizeof(__half), stream));
        }
        return linear_fp16(d_out, d_W2, d_h_io, T, out_dim, h_dim, err, /*reuse_f16_in=*/true);
    }

    // Issue #32: Full or chunked greedy LM Head + GPU argmax -> d_argmax[0..T-1] (CUDA Graph safe).
    bool emit_lm_head_argmax_gpu(const float* d_in_x, int T, std::string& err) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        if (logits_alloc_V <= 0 || logits_alloc_V >= V) {
            if (!linear_fp16(d_logits, d_lm_head, d_in_x, T, V, E, err)) return false;
            kernels::argmax_f32_kernel<<<(uint32_t)T, 1024, 0, stream>>>(
                d_argmax, d_logits, (uint32_t)T, (uint32_t)V);
            return true;
        }
        for (int v0 = 0; v0 < V; v0 += logits_alloc_V) {
            const int vc = std::min(logits_alloc_V, V - v0);
            const __half* w_chunk = d_lm_head + (size_t)v0 * (size_t)E;
            if (!linear_fp16(d_logits, w_chunk, d_in_x, T, vc, E, err, /*reuse_f16_in=*/(v0 > 0))) return false;
            kernels::argmax_f32_chunk_kernel<<<(uint32_t)T, 1024, 0, stream>>>(
                d_argmax, d_argmax_best_v, d_logits, (uint32_t)T, (uint32_t)vc, (uint32_t)v0);
        }
        return true;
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
                              bool can_use_t1_graph, std::string& err) {
        const int E = cfg.dim;
        const int V = cfg.vocab_size;
        host_out.resize((size_t)T * (size_t)V);
        if (logits_alloc_V <= 0 || logits_alloc_V >= V) {
            auto run_lm = [&]() -> bool {
                return linear_fp16(d_logits, d_lm_head, d_in_x, T, V, E, err);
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
            if (!linear_fp16(d_logits, w_chunk, d_in_x, T, vc, E, err, /*reuse_f16_in=*/(v0 > 0))) return false;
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

    template <int NM>
    void linear_fp16_fused(const kernels::FusedGemvSpec<NM>& spec, const float* d_in, int T, int in_dim) {
        const uint32_t total_blks = spec.blk_end[NM - 1];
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

    bool load(const std::string& model_dir, const Mistral5Options& opt, std::string& err) {
        opts = opt;
        auto t0 = std::chrono::steady_clock::now();

        const bool allow_any_gpu = (std::getenv("STRATA_ALLOW_ANY_GPU") != nullptr &&
                                    std::getenv("STRATA_ALLOW_ANY_GPU")[0] == '1');
        n_stages = (opts.gpu2_id >= 0 && opts.gpu2_id != opts.gpu_id) ? 2 : 1;
        stages[0].gpu_id = opts.gpu_id;
        stages[1].gpu_id = (n_stages == 2) ? opts.gpu2_id : opts.gpu_id;
        active_stage = 0;

        for (int s = 0; s < n_stages; ++s) {
            M5_CUDA_CHECK(cudaSetDevice(stages[s].gpu_id));
            cudaDeviceProp prop{};
            M5_CUDA_CHECK(cudaGetDeviceProperties(&prop, stages[s].gpu_id));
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
            if (opts.verbose) {
                std::fprintf(stderr, "[mistral5] 2-GPU Layer-Split: GPU %d -> GPU %d (P2P=%s)\n",
                             stages[0].gpu_id, stages[1].gpu_id, p2p_ok ? "ON (cudaMemcpyPeerAsync)" : "OFF (pinned-host bounce)");
            }
        }
        M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));

        use_gguf = (model_dir.size() >= 5 && model_dir.compare(model_dir.size() - 5, 5, ".gguf") == 0);
        SafetensorsStore st;
        if (use_gguf) {
            if (!gguf_reader.open(model_dir, err)) return false;
            const std::string* pj = gguf_reader.kv_str("mistral5.params_json");
            const std::string* tj = gguf_reader.kv_str("mistral5.tekken_json");
            if (!pj || !tj) { err = "GGUF missing mistral5.params_json or mistral5.tekken_json"; return false; }
            if (!parse_mistral5_config_str(*pj, cfg, err)) return false;
            if (!tokenizer.load_from_string(*tj, err)) return false;
            if (opts.verbose) std::fprintf(stderr, "[mistral5] Loading native GGUF v3 (FP16 dense + pre-packed MXFP4): %s\n", model_dir.c_str());
        } else {
            if (!parse_mistral5_config(model_dir, cfg, err)) return false;
            if (!tokenizer.load(model_dir + "/tekken.json", err)) return false;
            if (!st.open_dir(model_dir, err)) return false;
        }
        if (!validate_config(err)) return false;

        // Create streams & cuBLAS handle on each stage
        for (int s = 0; s < n_stages; ++s) {
            M5_CUDA_CHECK(cudaSetDevice(stages[s].gpu_id));
            M5_CUDA_CHECK(cudaStreamCreate(&stages[s].stream));
            M5_CUDA_CHECK(cudaStreamCreate(&stages[s].copy_stream));
            M5_CUBLAS_CHECK(cublasCreate(&stages[s].cublas));
            M5_CUBLAS_CHECK(cublasSetStream(stages[s].cublas, stages[s].stream));
            M5_CUBLAS_CHECK(cublasSetMathMode(stages[s].cublas, CUBLAS_TENSOR_OP_MATH));
        }
        M5_CUDA_CHECK(cudaSetDevice(stages[0].gpu_id));
        stream = stages[0].stream;
        copy_stream = stages[0].copy_stream;
        cublas = stages[0].cublas;

        // Compute VRAM-balanced split_block for 2-GPU Layer-Split
        if (n_stages == 1) {
            split_block = (int)cfg.blocks.size();
        } else if (opts.split_block > 0 && opts.split_block < (int)cfg.blocks.size()) {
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

        // 1. Copy tok_embeddings to Host RAM (1.5 GiB BF16 or FP16) so VRAM stays free for experts.
        {
            size_t elems = (size_t)cfg.vocab_size * (size_t)E;
            h_tok_embd_bf16.resize(elems);
            if (use_gguf) {
                const GgufTensorEntry* ge = gguf_reader.find("tok_embeddings.weight");
                if (!ge) { err = "tok_embeddings.weight missing in GGUF"; return false; }
                if ((ge->ggml_type != 1 && ge->ggml_type != 30) || ge->nbytes != elems * 2) {
                    err = "tok_embeddings.weight GGUF type/size mismatch (type=" + std::to_string(ge->ggml_type) +
                          " nbytes=" + std::to_string(ge->nbytes) + " expected=" + std::to_string(elems * 2) + ")";
                    return false;
                }
                if (!gguf_reader.read_tensor(*ge, h_tok_embd_bf16.data())) { err = "failed reading tok_embeddings.weight"; return false; }
                tok_embd_is_f16 = (ge->ggml_type == 1);
            } else {
                const TensorEntry* te = st.find("tok_embeddings.weight");
                if (!te || te->dtype != "BF16") { err = "tok_embeddings.weight missing or not BF16"; return false; }
                if (!tensor_shape_elems(*te, elems) || te->nbytes != elems * 2) {
                    err = "tok_embeddings.weight shape/size mismatch";
                    return false;
                }
                std::memcpy(h_tok_embd_bf16.data(), st.ptr(*te), elems * 2);
                tok_embd_is_f16 = false;
            }
        }

        // 2. Upload top-level + per-block Dense weights to Stage 0 / Stage 1 in FP16/FP32.
        std::vector<uint16_t> f16_scratch;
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
                // Issue #59: Pack MoE gate [NE, E] + down_proj [LD, E] contiguously -> 1 wide GEMM [1280, E] (0 extra VRAM!)
                if (!gpu_alloc(m.gate, (size_t)(NE + LD) * E, err)) return false;
                stats.vram_dense_bytes += (size_t)(NE + LD) * E * sizeof(__half);
                m.down_proj = m.gate + (size_t)NE * E;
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
            if (!upload_f16_matrix(st, "vision_encoder.patch_conv.weight", vision.patch_conv, (size_t)VD * 3 * VP * VP, f16_scratch, err)) return false;
            if (!upload_f32_tensor(st, "vision_encoder.ln_pre.weight", vision.ln_pre, (size_t)VD, err)) return false;
            vision.layers.resize((size_t)cfg.vis_layers);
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
            if (opts.vision_ondemand) {
                // Issue #37: Pack all Vision weights into a single contiguous pinned Host RAM slab and free VRAM!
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
                for (const auto& sl : vision_slab_slots) {
                    void* dptr = *sl.ptr_field;
                    M5_CUDA_CHECK(cudaMemcpy(h_vision_blob_pin + sl.offset, dptr, sl.nbytes, cudaMemcpyDeviceToHost));
                    // Free individual GPU allocation & remove from stage alloc list
                    auto& allocs = stages[0].gpu_allocs;
                    auto it = std::find(allocs.begin(), allocs.end(), dptr);
                    if (it != allocs.end()) allocs.erase(it);
                    cudaFree(dptr);
                    *sl.ptr_field = nullptr;
                    if (stats.vram_dense_bytes >= sl.nbytes) stats.vram_dense_bytes -= sl.nbytes;
                }
                vision_in_vram = false;
                if (opts.verbose) {
                    std::fprintf(stderr, "[mistral5] On-demand Vision staged in pinned RAM: %.2f GiB (0.00 GiB VRAM resident, evict=%ds)\n",
                                 (double)vision_slab_bytes / (1024.0 * 1024.0 * 1024.0), opts.vision_idle_evict_sec);
                }
            } else {
                vision_in_vram = true;
            }
        }
        f16_scratch.clear();
        f16_scratch.shrink_to_fit();

        // 3. Allocate FP16 or Q8_0 KV Cache + DSA Indexer K Cache + GDP states on their owning stage.
        dsa_batch = (opts.max_ctx > 262144) ? 8 : kDsaBatch;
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
                if (!gpu_alloc(kv_k_q8[i], (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(kv_k_s[i],  (size_t)opts.max_ctx * kv_nb,  err, true)) return false;
                if (!gpu_alloc(kv_v_q8[i], (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(kv_v_s[i],  (size_t)opts.max_ctx * kv_nb,  err, true)) return false;
                if (!gpu_alloc(idx_k_q8[i], (size_t)opts.max_ctx * ID,    err, true)) return false;
                if (!gpu_alloc(idx_k_s[i],  (size_t)opts.max_ctx * id_nb, err, true)) return false;
                stats.vram_kv_state_bytes += (size_t)opts.max_ctx * ((2u * KV_DIM + ID) + (2u * kv_nb + id_nb) * sizeof(__half));
            }
        } else {
            kv_k.resize((size_t)cfg.n_attn_layers);
            kv_v.resize((size_t)cfg.n_attn_layers);
            idx_k.resize((size_t)cfg.n_attn_layers);
            for (int i = 0; i < cfg.n_attn_layers; ++i) {
                if (!switch_stage(attn_stage[(size_t)i], err)) return false;
                if (!gpu_alloc(kv_k[i], (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(kv_v[i], (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(idx_k[i], (size_t)opts.max_ctx * ID, err, true)) return false;
                stats.vram_kv_state_bytes += (size_t)opts.max_ctx * (2 * KV_DIM + ID) * sizeof(__half);
            }
        }
        gdp_S.resize((size_t)cfg.n_gdp_layers);
        gdp_q_hist.resize((size_t)cfg.n_gdp_layers);
        gdp_k_hist.resize((size_t)cfg.n_gdp_layers);
        gdp_v_hist.resize((size_t)cfg.n_gdp_layers);
        const int ht = std::max(1, CK - 1);
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            if (!switch_stage(gdp_stage[(size_t)i], err)) return false;
            size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
            if (!gpu_alloc(gdp_S[i], s_el, err, true)) return false;
            if (!gpu_alloc(gdp_q_hist[i], (size_t)ht * QK_DIM, err, true)) return false;
            if (!gpu_alloc(gdp_k_hist[i], (size_t)ht * NH * QK_DIM, err, true)) return false;
            if (!gpu_alloc(gdp_v_hist[i], (size_t)ht * NH * V_DIM, err, true)) return false;
            stats.vram_kv_state_bytes += (s_el + (size_t)ht * (QK_DIM + NH * QK_DIM + NH * V_DIM)) * sizeof(float);
        }
        if (mtp.loaded) {
            if (!switch_stage(n_stages - 1, err)) return false;
            if (opts.kv_q8) {
                const size_t kv_nb = (size_t)KV_DIM / 32u;
                const size_t id_nb = (size_t)ID / 32u;
                if (!gpu_alloc(mtp_kv_k_q8, (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(mtp_kv_k_s,  (size_t)opts.max_ctx * kv_nb,  err, true)) return false;
                if (!gpu_alloc(mtp_kv_v_q8, (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(mtp_kv_v_s,  (size_t)opts.max_ctx * kv_nb,  err, true)) return false;
                if (!gpu_alloc(mtp_idx_k_q8, (size_t)opts.max_ctx * ID,    err, true)) return false;
                if (!gpu_alloc(mtp_idx_k_s,  (size_t)opts.max_ctx * id_nb, err, true)) return false;
                stats.vram_kv_state_bytes += (size_t)opts.max_ctx * ((2u * KV_DIM + ID) + (2u * kv_nb + id_nb) * sizeof(__half));
            } else {
                if (!gpu_alloc(mtp_kv_k, (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(mtp_kv_v, (size_t)opts.max_ctx * KV_DIM, err, true)) return false;
                if (!gpu_alloc(mtp_idx_k, (size_t)opts.max_ctx * ID, err, true)) return false;
                stats.vram_kv_state_bytes += (size_t)opts.max_ctx * (2 * KV_DIM + ID) * sizeof(__half);
            }

            gdp_S_snap.resize((size_t)cfg.n_gdp_layers);
            gdp_q_hist_snap.resize((size_t)cfg.n_gdp_layers);
            gdp_k_hist_snap.resize((size_t)cfg.n_gdp_layers);
            gdp_v_hist_snap.resize((size_t)cfg.n_gdp_layers);
            for (int i = 0; i < cfg.n_gdp_layers; ++i) {
                if (!switch_stage(gdp_stage[(size_t)i], err)) return false;
                size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
                if (!gpu_alloc(gdp_S_snap[i], (size_t)mtp_max_verify * s_el, err, false)) return false;
                if (!gpu_alloc(gdp_q_hist_snap[i], (size_t)mtp_max_verify * ht * QK_DIM, err, false)) return false;
                if (!gpu_alloc(gdp_k_hist_snap[i], (size_t)mtp_max_verify * ht * NH * QK_DIM, err, false)) return false;
                if (!gpu_alloc(gdp_v_hist_snap[i], (size_t)mtp_max_verify * ht * NH * V_DIM, err, false)) return false;
                stats.vram_kv_state_bytes += (size_t)mtp_max_verify * (s_el + (size_t)ht * (QK_DIM + NH * QK_DIM + NH * V_DIM)) * sizeof(float);
            }
        }

        // 4. Allocate activation + prefill workspaces on EACH stage (Stage 0 and Stage 1).
        const int T = max_batch_T;
        const size_t moe_h_rows = std::max<size_t>((size_t)16 * cfg.top_k, (size_t)T);
        w1_row_bytes = (size_t)(LD / 32) * 17;
        w2_row_bytes = (size_t)(FE / 32) * 17;
        w1_bytes = (size_t)FE * w1_row_bytes;
        expert_bytes = w1_bytes + (size_t)LD * w2_row_bytes; // 3,342,336 B (3.1875 MiB)

        // Pinned host buffers (shared across stages; per-stage MoE pinned buffers are allocated below
        // to avoid concurrent Stage 0 / Stage 1 GPipe races on h_moe_tiles_pin / h_top_*_pin / h_moe_tok_*_pin!)
        if (!pin_alloc(h_emb_pin, (size_t)kMaxSlabT * E, err)) return false;
        if (!pin_alloc(h_emb_pin_alt, (size_t)kBaseBatchT * E, err)) return false;
        if (!pin_alloc(h_mtp_emb_pin, (size_t)kBaseBatchT * E, err)) return false;
        if (!pin_alloc(h_latent_pin, (size_t)T * LD, err)) return false;
        if (!pin_alloc(h_cpu_lat_sum_pin, (size_t)T * LD, err)) return false;
        if (!pin_alloc(h_argmax_pin, (size_t)mtp_max_verify, err)) return false;
        if (!pin_alloc(h_draft_sample_pin, 1, err)) return false;
        if (!pin_alloc(h_mtp_verify_res_pin, 1, err)) return false;
        if (n_stages == 2 && !p2p_ok) {
            if (!pin_alloc(h_handoff_R_pin, (size_t)kMaxSlabT * WR * E, err)) return false;
        }
        h_cpu_job_outs.resize((size_t)T * cfg.top_k * LD);
        cpu_jobs.reserve((size_t)T * cfg.top_k);

        const int n_pp_bufs_stage = (n_stages == 2) ? 2 : kPpStageBufs;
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
            cudaFuncSetAttribute(kernels::dsa_scores_q8_wmma_prefill_f16_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::attn_nope_mqa_q8_sparse_wmma_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::attn_nope_mqa_q8_wmma_prefill_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            if (!gpu_alloc(d_R, (size_t)T * WR * E, err)) return false;
            if (!gpu_alloc(d_x, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_rx, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_sx, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_u, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_u2, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_q, (size_t)T * std::max(Q_DIM, QK_DIM), err)) return false;
            if (!gpu_alloc(d_k, (size_t)T * (NH * QK_DIM), err)) return false;
            if (!gpu_alloc(d_v, (size_t)T * (NH * V_DIM), err)) return false;
            if (!gpu_alloc(d_qc, (size_t)T * QK_DIM, err)) return false;
            if (!gpu_alloc(d_kc, (size_t)T * (NH * QK_DIM), err)) return false;
            if (!gpu_alloc(d_vc, (size_t)T * (NH * V_DIM), err)) return false;
            if (!gpu_alloc(d_dec, (size_t)T * cfg.gdp_v_heads, err)) return false;
            if (!gpu_alloc(d_beta, (size_t)T * (NH * cfg.gdp_v_heads), err)) return false;
            if (!gpu_alloc(d_gate, (size_t)T * V_DIM, err)) return false;
            if (!gpu_alloc(d_gdp_o, (size_t)T * V_DIM, err)) return false;
            if (!gpu_alloc(d_gdp_on, (size_t)T * V_DIM, err)) return false;
            if (!gpu_alloc(d_idx_qn, (size_t)T * E, err)) return false;
            if (!gpu_alloc(d_idx_qi, (size_t)T * IH * ID, err)) return false;
            if (!gpu_alloc(d_idx_k_tmp, (size_t)T * ID, err)) return false;
            if (!gpu_alloc(d_idx_wi, (size_t)T * IH, err)) return false;
            if (!gpu_alloc(d_dsa_sel, (size_t)T * cfg.dsa_top_k, err)) return false;
            if (!gpu_alloc(d_router_logits, (size_t)T * NE, err)) return false;
            if (!gpu_alloc(d_top_idx, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_top_slot, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_top_w, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_latent, (size_t)T * LD, err)) return false;
            if (!gpu_alloc(d_routed_lat, (size_t)T * LD, err)) return false;
            if (!gpu_alloc(d_routed_lat_n, (size_t)T * LD, err)) return false;
            if (!gpu_alloc(d_cpu_lat_sum, (size_t)T * LD, err)) return false;
            // Issue #55: Allocate 96 MiB d_moe_h_f16 first; on 2-GPU (fixed T <= 1024, no Phase-Split slab),
            // alias strictly disjoint buffers (d_ffn_h [0..48 MiB], d_dsa_scores [0..48 MiB], d_moe_h [0..16 MiB],
            // d_x_f16 [48..72 MiB]) onto d_moe_h_f16 to reclaim 120 MiB/GPU!
            if (!gpu_alloc(d_moe_h_f16, (size_t)kMaxHBatchRows * FE, err)) return false;
            const size_t dsa_scores_bytes = (size_t)dsa_batch * (size_t)opts.max_ctx * sizeof(float);
            const size_t ffn_h_bytes = (size_t)T * (size_t)FD * sizeof(float);
            const size_t x_f16_bytes = (size_t)T * (size_t)FD * sizeof(__half);
            const size_t moe_h_f16_bytes = (size_t)kMaxHBatchRows * (size_t)FE * sizeof(__half);
            if (n_stages == 2 && ffn_h_bytes + x_f16_bytes <= moe_h_f16_bytes &&
                moe_h_rows * (size_t)FE * sizeof(float) <= moe_h_f16_bytes) {
                d_ffn_h = reinterpret_cast<float*>(d_moe_h_f16);
                d_moe_h = reinterpret_cast<float*>(d_moe_h_f16);
                d_x_f16 = d_moe_h_f16 + (ffn_h_bytes / sizeof(__half));
                if (dsa_scores_bytes <= ffn_h_bytes) {
                    d_dsa_scores = reinterpret_cast<float*>(d_moe_h_f16);
                } else {
                    if (!gpu_alloc(d_dsa_scores, (size_t)dsa_batch * opts.max_ctx, err)) return false;
                }
            } else {
                if (!gpu_alloc(d_dsa_scores, (size_t)dsa_batch * opts.max_ctx, err)) return false;
                if (!gpu_alloc(d_ffn_h, (size_t)T * FD, err)) return false;
                if (!gpu_alloc(d_moe_h, moe_h_rows * FE, err)) return false;
                if (!gpu_alloc(d_x_f16, (size_t)T * FD, err)) return false;
            }
            if (!gpu_alloc(d_pos, 1, err, true)) return false;
            if (!gpu_alloc(d_moe_u_cnt, 1, err, true)) return false;
            if (!gpu_alloc(d_moe_u_slots, 64, err, true)) return false;
            if (!gpu_alloc(d_moe_u_tmask, 64, err, true)) return false;
            if (!gpu_alloc(d_moe_u_tk, 256, err, true)) return false;
            for (int b = 0; b < kPpStageBufs; ++b) {
                d_pp_stage[b] = nullptr; // Deferred until after Step 5 d_expert_cache (#55)
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pp_copy[b], cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pp_used[b], cudaEventDisableTiming));
                pp_slot_used[b] = false;
            }
            for (int ts = 0; ts < kPpStageBufs + 1; ++ts) {
                if (!gpu_alloc(d_moe_tiles[ts], (size_t)kMaxMoETiles, err)) return false;
            }
            if (!gpu_alloc(d_moe_x_f16, (size_t)T * cfg.top_k * LD, err)) return false;
            if (!gpu_alloc(d_moe_y_f32, (size_t)T * cfg.top_k * LD, err)) return false;
            if (!gpu_alloc(d_moe_tok_idx, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_moe_tok_w, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_moe_pair_dst, (size_t)T * cfg.top_k, err)) return false;
            if (!gpu_alloc(d_gpu_moe_cursors, (size_t)cfg.n_experts * 4, err, true)) return false;
            if (!gpu_alloc(d_gpu_moe_tile_cnts, 4, err, true)) return false;
            if (opts.use_scaled_f16) {
                if (!gpu_alloc(d_row_exp, (size_t)kMaxSlabT + 8, err, true)) return false;
                if (!gpu_alloc(d_moe_x_exp, (size_t)kMaxSlabT * cfg.top_k + 8, err, true)) return false;
            } else {
                d_row_exp = nullptr;
                d_moe_x_exp = nullptr;
            }
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ckpt_ready[s], cudaEventDisableTiming));
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ckpt_done[s], cudaEventDisableTiming));
            if (!gpu_alloc(d_verify_state, 1, err, true)) return false;
            kernels::verify_init_kernel<<<1, 1, 0, stream>>>(d_verify_state);
            if (s == 0 && n_stages == 2) {
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_handoff_0, cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_emb_done[0], cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_emb_done[1], cudaEventDisableTiming));
            }
            if (s == n_stages - 1) {
                if (n_stages == 2) {
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage1_done, cudaEventDisableTiming));
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_mtp_emb_done[0], cudaEventDisableTiming));
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_mtp_emb_done[1], cudaEventDisableTiming));
                }
                logits_alloc_V = (opts.logits_chunk_vocab > 0 && opts.logits_chunk_vocab < cfg.vocab_size)
                    ? std::max(512, (opts.logits_chunk_vocab + 7) & ~7)
                    : cfg.vocab_size;
                if (!gpu_alloc(d_logits, (size_t)mtp_max_verify * (size_t)logits_alloc_V, err)) return false;
                if (!gpu_alloc(d_argmax, (size_t)mtp_max_verify, err, true)) return false;
                if (!gpu_alloc(d_argmax_best_v, (size_t)mtp_max_verify, err, true)) return false;
                if (mtp.loaded) {
                    if (!gpu_alloc(d_mtp_h, (size_t)T * E, err)) return false;
                    if (!gpu_alloc(d_mtp_h_next, (size_t)E, err)) return false;
                    if (!gpu_alloc(d_mtp_emb, (size_t)T * E, err)) return false;
                    if (!gpu_alloc(d_mtp_cat, (size_t)T * 2 * E, err)) return false;
                    if (!gpu_alloc(d_mtp_res, (size_t)T * E, err)) return false;
                    if (!gpu_alloc(d_draft_sample, 1, err, true)) return false;
                    if (!gpu_alloc(d_mtp_verify_res, 1, err, true)) return false;
                    if (!gpu_alloc(d_verify_draft_toks, (size_t)mtp_max_verify, err, true)) return false;
                    if (!gpu_alloc(d_draft_q_probs, (size_t)mtp_max_verify, err, true)) return false;
                    if (!gpu_alloc(d_rng_seed, 1, err, true)) return false;
                    if (logits_alloc_V == cfg.vocab_size) {
                        if (!gpu_alloc(d_draft_logits_save, (size_t)std::max(1, cfg.mtp_depth) * (size_t)cfg.vocab_size, err)) return false;
                    }
                }
            }
            save_stage_state(s);
        }
        if (!switch_stage(0, err)) return false;
        base_ptrs = stages[0].ptrs;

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

        vram_slots = 0;
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            size_t free_vram = 0, total_vram = 0;
            M5_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
            size_t headroom = (size_t)(opts.vram_headroom_gb * (1024.0 * 1024.0 * 1024.0));
            // In 2-GPU mode, allow tighter headroom (512 MiB) if needed to reach 100% VRAM residency!
            if (n_stages == 2 && headroom > (512ull << 20)) headroom = (512ull << 20);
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
            }
            if (!gpu_alloc(d_slot_of, (size_t)total_experts, err)) return false;
            if (!gpu_alloc(d_hits, (size_t)total_experts, err, true)) return false;
            save_stage_state(s);
            vram_slots += s_slots;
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
        // Issue #55: Deferred INT8 Draft LMHead (769 MiB) on Stage (n_stages - 1) ONLY if 100% experts fit in VRAM with headroom!
        if (ram_slots == 0 && d_lm_head != nullptr) {
            if (!switch_stage(n_stages - 1, err)) return false;
            size_t lm_i8_bytes = (size_t)cfg.vocab_size * (size_t)E * sizeof(int8_t);
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            if (free_b > lm_i8_bytes + (512ull << 20)) {
                if (gpu_alloc(d_lm_head_i8, (size_t)cfg.vocab_size * E, err) &&
                    gpu_alloc(d_lm_head_scale, (size_t)cfg.vocab_size, err)) {
                    kernels::fp16_to_int8_rowwise_kernel<<<(uint32_t)cfg.vocab_size, 256, 0, stream>>>(
                        d_lm_head_i8, d_lm_head_scale, d_lm_head, (uint32_t)cfg.vocab_size, (uint32_t)E);
                    M5_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
        }
        // Note: leave cuBLAS default workspace (explicit cublasSetWorkspace caused NOT_SUPPORTED on stage 1 V100)
        // Issue #56: Pinned staging buffer for async copy_stream Prefix Checkpoint D2H (~30.2 MiB)
        {
            const int ht_ck = std::max(1, cfg.gdp_conv_kernel - 1);
            const size_t per_l = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim
                               + (size_t)ht_ck * QK_DIM
                               + (size_t)ht_ck * NH * QK_DIM
                               + (size_t)ht_ck * NH * V_DIM;
            const size_t ck_floats = (size_t)cfg.n_gdp_layers * per_l + (size_t)E;
            if (!pin_alloc(h_ckpt_pin, ck_floats, err)) return false;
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
        st.advise_dontneed();
        // Phase-Split tail backup only needed in single-GPU mode when experts overflow to Host RAM
        phase_backup_cap = (n_stages == 1 && ram_slots > 0) ? std::min(vram_slots / 3, 1200) : 0;
        phase_tail_owner.assign((size_t)phase_backup_cap, {-1, -1});
        h_ram_experts.resize((size_t)(ram_slots + phase_backup_cap) * expert_bytes);
        h_slot_of.assign((size_t)n_moe_total, std::vector<int32_t>((size_t)NE, -1));
        h_ram_slot_of.assign((size_t)n_moe_total, std::vector<int32_t>((size_t)NE, -1));

        if (opts.verbose) {
            std::fprintf(stderr,
                "[mistral5] Memory plan: Dense+LMHead=%.2f GiB | FP16 KV+State=%.2f GiB | "
                "V100 Expert Cache=%.2f GiB (%d/%d = %.1f%%) | Host RAM Experts=%.2f GiB (%d)\n",
                (double)stats.vram_dense_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)stats.vram_kv_state_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)stats.vram_expert_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                vram_slots, total_experts, 100.0 * vram_slots / std::max(1, total_experts),
                (double)stats.ram_expert_bytes / (1024.0 * 1024.0 * 1024.0), ram_slots);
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
                int b = w & 1;
                if (w >= 2) {
                    M5_CUDA_CHECK(cudaEventSynchronize(ev_pp_copy[b]));
                }
                uint8_t* h_dst = h_pp_stage_pin[b];
                std::atomic<bool> io_ok{true};
                std::vector<std::thread> ths;
                ths.reserve((size_t)load_threads);
                for (int tid = 0; tid < load_threads; ++tid) {
                    ths.emplace_back([&, tid]() {
                        for (int i = tid; i < cnt; i += load_threads) {
                            int e = e0 + i;
                            uint8_t* dst = h_dst + (size_t)i * expert_bytes;
                            if (use_gguf) {
                                if (!gguf_reader.read_tensor(*ptrs[(size_t)e].gguf_packed, dst)) io_ok.store(false);
                            } else {
                                pack_mxfp4_matrix(dst, ptrs[(size_t)e].w1, ptrs[(size_t)e].s1, FE, LD);
                                pack_mxfp4_matrix(dst + w1_bytes, ptrs[(size_t)e].w2, ptrs[(size_t)e].s2, LD, FE);
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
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
            }

            // 2. Parallel pack/pread RAM experts directly into h_ram_experts (overlaps with last VRAM PCIe wave!)
            int ram_cnt = NE - layer_vram;
            if (ram_cnt > 0) {
                int rslot0 = next_ram_slot;
                for (int i = 0; i < ram_cnt; ++i) h_ram_slot_of[(size_t)m][(size_t)(layer_vram + i)] = next_ram_slot++;
                std::atomic<bool> io_ok{true};
                std::vector<std::thread> ths;
                ths.reserve((size_t)load_threads);
                for (int tid = 0; tid < load_threads; ++tid) {
                    ths.emplace_back([&, tid]() {
                        for (int i = tid; i < ram_cnt; i += load_threads) {
                            int e = layer_vram + i;
                            uint8_t* dst = h_ram_experts.data() + (size_t)(rslot0 + i) * expert_bytes;
                            if (use_gguf) {
                                if (!gguf_reader.read_tensor(*ptrs[(size_t)e].gguf_packed, dst)) io_ok.store(false);
                            } else {
                                pack_mxfp4_matrix(dst, ptrs[(size_t)e].w1, ptrs[(size_t)e].s1, FE, LD);
                                pack_mxfp4_matrix(dst + w1_bytes, ptrs[(size_t)e].w2, ptrs[(size_t)e].s2, LD, FE);
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
                if (!io_ok.load()) { err = "GGUF read_tensor failed for RAM experts layer " + std::to_string(m); return false; }
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
            if (use_gguf) gguf_reader.advise_dontneed();
            else st.advise_dontneed();
            return true;
        };

        for (const auto& spec : cfg.blocks) {
            if (spec.ffn != 'E') continue;
            if (!load_moe_layer_experts(spec.moe_idx, "layers." + std::to_string(spec.safetensors_layer))) return false;
        }
        if (mtp.loaded) {
            if (!load_moe_layer_experts(mtp.moe_idx, "mtp_layers.0")) return false;
        }
        st.advise_dontneed();

        // Load-time GPU SOA repack (Issue #45): converts 17B AOS -> 16B-aligned uint4 quants + uint8_t scales (+0B VRAM, ~55ms!)
        // Safe on 2-GPU even when ram_slots > 0 (e.g. 1M ctx where only MTP mi=28 spills to RAM):
        // VRAM experts in d_expert_cache are repacked to SOA (enabling #51 m8n8k4 + #52 GPU Zero-Sync on all 28 main layers),
        // while staged RAM experts (!is_staged == false) and CPU decode keep AOS format, and 2-GPU never rebalances or borrows tail slots.
        mxfp4_soa_enabled = ((ram_slots == 0 || (n_stages == 2 && phase_backup_cap == 0)) && !opts.mxfp4_split_half);
        if (mxfp4_soa_enabled) {
            const uint64_t w1_blks = (uint64_t)FE * (uint64_t)(LD >> 5);
            const uint64_t w2_blks = (uint64_t)LD * (uint64_t)(FE >> 5);
            for (int s = 0; s < n_stages; ++s) {
                if (!switch_stage(s, err)) return false;
                const int n_slots = stages[s].vram_slots;
                uint8_t* repack_buf = (d_pp_stage[0] != nullptr)
                    ? d_pp_stage[0]
                    : reinterpret_cast<uint8_t*>(d_moe_h_f16);
                const int repack_batch = (d_pp_stage[0] != nullptr)
                    ? kPpStageSlots
                    : std::max(1, (int)(((size_t)kMaxHBatchRows * (size_t)FE * sizeof(__half)) / expert_bytes));
                for (int sl = 0; sl < n_slots; sl += repack_batch) {
                    const int cnt = std::min(repack_batch, n_slots - sl);
                    for (int i = 0; i < cnt; ++i) {
                        const uint8_t* src_e = d_expert_cache + (size_t)(sl + i) * expert_bytes;
                        uint8_t* dst_e = repack_buf + (size_t)i * expert_bytes;
                        kernels::mxfp4_aos_to_soa_kernel<<<(uint32_t)((w1_blks + 255ull) / 256ull), 256u, 0, stream>>>(
                            dst_e, src_e, w1_blks);
                        kernels::mxfp4_aos_to_soa_kernel<<<(uint32_t)((w2_blks + 255ull) / 256ull), 256u, 0, stream>>>(
                            dst_e + w1_bytes, src_e + w1_bytes, w2_blks);
                    }
                    M5_CUDA_CHECK(cudaMemcpyAsync(
                        d_expert_cache + (size_t)sl * expert_bytes, repack_buf,
                        (size_t)cnt * expert_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if (!switch_stage(0, err)) return false;
        }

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

        // Warmup cuBLAS Tensor Core GEMM on each stage so first prefill doesn't pay lazy JIT latency.
        if (!blocks.empty() && blocks[0].gdp.wq) {
            if (!switch_stage(0, err)) return false;
            M5_CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)4 * E * sizeof(float), stream));
            if (!linear_fp16(d_q, blocks[0].gdp.wq, d_x, 4, QK_DIM, E, err)) return false;
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (n_stages > 1 && d_lm_head) {
            if (!switch_stage(1, err)) return false;
            M5_CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)4 * E * sizeof(float), stream));
            if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) return false;
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!switch_stage(0, err)) return false;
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
        pos = 0;
        pos_pub.store(0, std::memory_order_relaxed);
        mtp_pos = 0;
        prefix_valid = false;
        prefix_tokens.clear();
        prefix_ckpts.clear();
        last_ckpt_pos = 0;
        ckpt_pending = false;
        stage1_r_busy = false;
        emb_buf_busy[0] = false;
        emb_buf_busy[1] = false;
        mtp_emb_busy[0] = false;
        mtp_emb_busy[1] = false;
        mtp_emb_idx = 0;
        std::string dummy_err;
        const int KV_DIM = cfg.n_kv_heads * cfg.head_dim;
        const int ID = cfg.dsa_head_dim;
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        for (int i = 0; i < cfg.n_attn_layers; ++i) {
            switch_stage(attn_stage[(size_t)i], dummy_err);
            if (opts.kv_q8) {
                cudaMemsetAsync(kv_k_q8[i], 0, (size_t)opts.max_ctx * KV_DIM, stream);
                cudaMemsetAsync(kv_k_s[i],  0, (size_t)opts.max_ctx * (KV_DIM / 32) * sizeof(__half), stream);
                cudaMemsetAsync(kv_v_q8[i], 0, (size_t)opts.max_ctx * KV_DIM, stream);
                cudaMemsetAsync(kv_v_s[i],  0, (size_t)opts.max_ctx * (KV_DIM / 32) * sizeof(__half), stream);
                cudaMemsetAsync(idx_k_q8[i], 0, (size_t)opts.max_ctx * ID, stream);
                cudaMemsetAsync(idx_k_s[i],  0, (size_t)opts.max_ctx * (ID / 32) * sizeof(__half), stream);
            } else {
                cudaMemsetAsync(kv_k[i], 0, (size_t)opts.max_ctx * KV_DIM * sizeof(__half), stream);
                cudaMemsetAsync(kv_v[i], 0, (size_t)opts.max_ctx * KV_DIM * sizeof(__half), stream);
                cudaMemsetAsync(idx_k[i], 0, (size_t)opts.max_ctx * ID * sizeof(__half), stream);
            }
        }
        if (mtp.loaded) {
            switch_stage(n_stages - 1, dummy_err);
            if (opts.kv_q8) {
                cudaMemsetAsync(mtp_kv_k_q8, 0, (size_t)opts.max_ctx * KV_DIM, stream);
                cudaMemsetAsync(mtp_kv_k_s,  0, (size_t)opts.max_ctx * (KV_DIM / 32) * sizeof(__half), stream);
                cudaMemsetAsync(mtp_kv_v_q8, 0, (size_t)opts.max_ctx * KV_DIM, stream);
                cudaMemsetAsync(mtp_kv_v_s,  0, (size_t)opts.max_ctx * (KV_DIM / 32) * sizeof(__half), stream);
                cudaMemsetAsync(mtp_idx_k_q8, 0, (size_t)opts.max_ctx * ID, stream);
                cudaMemsetAsync(mtp_idx_k_s,  0, (size_t)opts.max_ctx * (ID / 32) * sizeof(__half), stream);
            } else {
                cudaMemsetAsync(mtp_kv_k, 0, (size_t)opts.max_ctx * KV_DIM * sizeof(__half), stream);
                cudaMemsetAsync(mtp_kv_v, 0, (size_t)opts.max_ctx * KV_DIM * sizeof(__half), stream);
                cudaMemsetAsync(mtp_idx_k, 0, (size_t)opts.max_ctx * ID * sizeof(__half), stream);
            }
        }
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            switch_stage(gdp_stage[(size_t)i], dummy_err);
            size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
            cudaMemsetAsync(gdp_S[i], 0, s_el * sizeof(float), stream);
            cudaMemsetAsync(gdp_q_hist[i], 0, (size_t)ht * QK_DIM * sizeof(float), stream);
            cudaMemsetAsync(gdp_k_hist[i], 0, (size_t)ht * NH * QK_DIM * sizeof(float), stream);
            cudaMemsetAsync(gdp_v_hist[i], 0, (size_t)ht * NH * V_DIM * sizeof(float), stream);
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

    bool restore_gdp_snapshot(int snap_idx, std::string& err) {
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        const size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t qh_el = (size_t)ht * QK_DIM;
        const size_t kh_el = (size_t)ht * NH * QK_DIM;
        const size_t vh_el = (size_t)ht * NH * V_DIM;
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            if (!switch_stage(gdp_stage[(size_t)i], err)) return false;
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_S[i], gdp_S_snap[i] + (size_t)snap_idx * s_el, s_el * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_q_hist[i], gdp_q_hist_snap[i] + (size_t)snap_idx * qh_el, qh_el * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_k_hist[i], gdp_k_hist_snap[i] + (size_t)snap_idx * kh_el, kh_el * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_v_hist[i], gdp_v_hist_snap[i] + (size_t)snap_idx * vh_el, vh_el * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        if (!switch_stage(n_stages - 1, err)) return false;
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
            add((size_t)T * cfg.dsa_top_k * 4);
            add((size_t)T * FD * 4);
            add((size_t)T * NE * 4);
            add((size_t)T * K * 4 * 3);     // top_idx, top_slot, top_w
            add((size_t)T * LD * 4 * 4);    // latent, routed_lat, routed_lat_n, cpu_lat_sum
            add((size_t)T * FD * 2);        // x_f16
            add((size_t)T * K * LD * 2);    // moe_x_f16
            add((size_t)T * K * LD * 4);    // moe_y_f32
            add((size_t)T * K * 4 * 2);     // moe_tok_idx, moe_tok_w
            if (mtp.loaded) add((size_t)T * E * 4 * 5); // mtp_h, emb, cat(2E), res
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

        // Borrow [vram_slots - need_slots .. vram_slots) from d_expert_cache
        phase_borrowed = need_slots;
        const int tail_start = vram_slots - phase_backup_cap;
        const int borrow_start = vram_slots - need_slots;
        for (int s = borrow_start; s < vram_slots; ++s) {
            int ti = s - tail_start;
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
        bump(d_dsa_sel, (size_t)T * cfg.dsa_top_k);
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
        bump(d_moe_y_f32, (size_t)T * K * LD);
        bump(d_moe_tok_idx, (size_t)T * K);
        bump(d_moe_tok_w, (size_t)T * K);
        if (mtp.loaded) {
            bump(d_mtp_h, (size_t)T * E);
            bump(d_mtp_emb, (size_t)T * E);
            bump(d_mtp_cat, (size_t)T * 2 * E);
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

        // Restore base 1024-tok pointers
        d_R = base_ptrs.d_R; d_x = base_ptrs.d_x; d_rx = base_ptrs.d_rx;
        d_sx = base_ptrs.d_sx; d_u = base_ptrs.d_u; d_u2 = base_ptrs.d_u2;
        d_q = base_ptrs.d_q; d_k = base_ptrs.d_k; d_v = base_ptrs.d_v;
        d_qc = base_ptrs.d_qc; d_kc = base_ptrs.d_kc; d_vc = base_ptrs.d_vc;
        d_dec = base_ptrs.d_dec; d_beta = base_ptrs.d_beta; d_gate = base_ptrs.d_gate;
        d_gdp_o = base_ptrs.d_gdp_o; d_gdp_on = base_ptrs.d_gdp_on;
        d_idx_qn = base_ptrs.d_idx_qn; d_idx_qi = base_ptrs.d_idx_qi;
        d_idx_k_tmp = base_ptrs.d_idx_k_tmp; d_idx_wi = base_ptrs.d_idx_wi;
        d_dsa_sel = base_ptrs.d_dsa_sel; d_ffn_h = base_ptrs.d_ffn_h;
        d_router_logits = base_ptrs.d_router_logits;
        d_top_idx = base_ptrs.d_top_idx; d_top_slot = base_ptrs.d_top_slot;
        d_top_w = base_ptrs.d_top_w; d_latent = base_ptrs.d_latent;
        d_routed_lat = base_ptrs.d_routed_lat; d_routed_lat_n = base_ptrs.d_routed_lat_n;
        d_cpu_lat_sum = base_ptrs.d_cpu_lat_sum;
        d_x_f16 = base_ptrs.d_x_f16; d_moe_x_f16 = base_ptrs.d_moe_x_f16;
        d_moe_y_f32 = base_ptrs.d_moe_y_f32; d_moe_tok_idx = base_ptrs.d_moe_tok_idx;
        d_moe_tok_w = base_ptrs.d_moe_tok_w;
        d_mtp_h = base_ptrs.d_mtp_h; d_mtp_emb = base_ptrs.d_mtp_emb;
        d_mtp_cat = base_ptrs.d_mtp_cat; d_mtp_res = base_ptrs.d_mtp_res;
        max_batch_T = kBaseBatchT;

        // Restore borrowed experts back into d_expert_cache tail via 3-buffer staging ring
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
            auto [mi, e] = phase_tail_owner[(size_t)ti];
            if (mi >= 0 && e >= 0) {
                h_slot_of[(size_t)mi][(size_t)e] = s;
                h_ram_slot_of[(size_t)mi][(size_t)e] = -1;
            }
        }
        phase_borrowed = 0;
        std::vector<int32_t> flat((size_t)n_moe_total * cfg.n_experts);
        for (int m = 0; m < n_moe_total; ++m) {
            std::memcpy(flat.data() + (size_t)m * cfg.n_experts, h_slot_of[(size_t)m].data(), (size_t)cfg.n_experts * sizeof(int32_t));
        }
        M5_CUDA_CHECK(cudaMemcpy(d_slot_of, flat.data(), flat.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        return true;
    }

    // Multi-checkpoint Prefix Cache: flush deferred async D2H into prefix_ckpts (#56)
    bool flush_pending_checkpoint(std::string& err) {
        if (!ckpt_pending) return true;
        for (int s = 0; s < n_stages; ++s) {
            M5_CUDA_CHECK(cudaEventSynchronize(ev_ckpt_done[s]));
        }
        PrefixCheckpoint cp;
        cp.pos = ckpt_pending_pos;
        cp.mtp_pos = ckpt_pending_mtp_pos;
        cp.gdp_blob.resize(ckpt_pending_gdp_floats);
        std::memcpy(cp.gdp_blob.data(), h_ckpt_pin, ckpt_pending_gdp_floats * sizeof(float));
        if (mtp.loaded) {
            cp.mtp_h.resize((size_t)cfg.dim);
            std::memcpy(cp.mtp_h.data(), h_ckpt_pin + ckpt_pending_gdp_floats, (size_t)cfg.dim * sizeof(float));
        }
        ckpt_pending = false;
        if (!prefix_ckpts.empty() && prefix_ckpts.back().pos == cp.pos) {
            prefix_ckpts.back() = std::move(cp);
        } else {
            while (!prefix_ckpts.empty() && prefix_ckpts.back().pos > cp.pos) {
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
                }
            }
            prefix_ckpts = std::move(kept);
        }
        return true;
    }

    // Multi-checkpoint Prefix Cache: snapshot/restore 30.19 MiB GDP recurrent state + MTP h
    // When defer_host_sync=true, avoids draining the 2-GPU GPipe pipeline mid-prefill (#56)!
    bool append_prefix_checkpoint(std::string& err, bool defer_host_sync = false) {
        if (ckpt_pending && !flush_pending_checkpoint(err)) return false;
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

        // Issue #56: Async pinned D2H on copy_stream (overlaps PCIe D2H without draining 2-GPU pipeline)
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaEventRecord(ev_ckpt_ready[s], stream));
            M5_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_ckpt_ready[s], 0));
        }
        float* pin_base = h_ckpt_pin;
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            if (!switch_stage(gdp_stage[(size_t)i], err)) return false;
            float* dst = pin_base + (size_t)i * per_layer;
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, gdp_S[(size_t)i], s_el * sizeof(float), cudaMemcpyDeviceToHost, copy_stream)); dst += s_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, gdp_q_hist[(size_t)i], qh_el * sizeof(float), cudaMemcpyDeviceToHost, copy_stream)); dst += qh_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, gdp_k_hist[(size_t)i], kh_el * sizeof(float), cudaMemcpyDeviceToHost, copy_stream)); dst += kh_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, gdp_v_hist[(size_t)i], vh_el * sizeof(float), cudaMemcpyDeviceToHost, copy_stream));
        }
        if (mtp.loaded) {
            if (!switch_stage(n_stages - 1, err)) return false;
            M5_CUDA_CHECK(cudaMemcpyAsync(pin_base + total_gdp_floats, d_mtp_h, (size_t)cfg.dim * sizeof(float), cudaMemcpyDeviceToHost, copy_stream));
        }
        for (int s = 0; s < n_stages; ++s) {
            if (!switch_stage(s, err)) return false;
            M5_CUDA_CHECK(cudaEventRecord(ev_ckpt_done[s], copy_stream));
            // Ensure compute stream on stage s does not overwrite gdp_S before copy_stream finishes D2H (~1.5 ms GPU-only)
            M5_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_ckpt_done[s], 0));
        }
        ckpt_pending = true;
        ckpt_pending_pos = pos;
        ckpt_pending_mtp_pos = mtp_pos;
        ckpt_pending_gdp_floats = total_gdp_floats;
        last_ckpt_pos = pos;
        if (!defer_host_sync) {
            return flush_pending_checkpoint(err);
        }
        return true;
    }

    bool restore_prefix_checkpoint(const PrefixCheckpoint& cp, std::string& err) {
        if (ckpt_pending && !flush_pending_checkpoint(err)) return false;
        const int QK_DIM = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
        const int V_DIM = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
        const int NH = cfg.gdp_num_householder;
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        const size_t s_el = (size_t)cfg.gdp_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t qh_el = (size_t)ht * QK_DIM;
        const size_t kh_el = (size_t)ht * NH * QK_DIM;
        const size_t vh_el = (size_t)ht * NH * V_DIM;
        const size_t per_layer = s_el + qh_el + kh_el + vh_el;
        for (int i = 0; i < cfg.n_gdp_layers; ++i) {
            if (!switch_stage(gdp_stage[(size_t)i], err)) return false;
            const float* src = cp.gdp_blob.data() + (size_t)i * per_layer;
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_S[(size_t)i], src, s_el * sizeof(float), cudaMemcpyHostToDevice, stream)); src += s_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_q_hist[(size_t)i], src, qh_el * sizeof(float), cudaMemcpyHostToDevice, stream)); src += qh_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_k_hist[(size_t)i], src, kh_el * sizeof(float), cudaMemcpyHostToDevice, stream)); src += kh_el;
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_v_hist[(size_t)i], src, vh_el * sizeof(float), cudaMemcpyHostToDevice, stream));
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
        emb_buf_busy[0] = false;
        emb_buf_busy[1] = false;
        mtp_emb_busy[0] = false;
        mtp_emb_busy[1] = false;
        mtp_emb_idx = 0;
        pos = cp.pos;
        pos_pub.store(pos, std::memory_order_relaxed);
        mtp_pos = cp.mtp_pos;
        return true;
    }

    // Shared MoE Prefill fast path (T >= 16): 3-Buffer PCIe Streaming + V100 Fused MXFP4 WMMA Grouped GEMM.
    // Assumes router (`d_top_idx`, `d_top_slot`, `d_top_w`) and `d_latent` have already been computed on `stream`.
    // Runs `overlapped_work()` (e.g. Mixer + Shared Expert) while Wave 0 H2D DMA transfers in background.
    // Outputs weighted routed latent into `d_routed_lat` [T, LD].
    bool run_moe_prefill_tc(int mi, int T, const std::function<bool()>& overlapped_work, std::string& err,
                            const float* latent_override = nullptr, uint32_t latent_stride = 0u) {
        const int NE = cfg.n_experts;
        const int K = cfg.top_k;
        const int LD = cfg.expert_latent_dim;
        const int FE = cfg.expert_hidden_dim;
        const int n_pairs = T * K;
        const float* lat_src = latent_override ? latent_override : d_latent;

        // Fast path (#52 + #58 + #61): 100% GPU-resident MoE tile building, 512-warp parallel tile emission,
        // unified 2-launch double-buffered m8n8k4 GEMM, and zero-atomic float4 token gather-reduce!
        const bool qref_fast = opts.use_qgemm4_tc_ref;
        const bool scaled_fast = (opts.use_scaled_f16 && d_moe_x_exp != nullptr);
        if (!qref_fast && mxfp4_soa_enabled && !scaled_fast && n_pairs <= kMaxHBatchRows && NE <= 512) {
            bool all_vram = true;
            for (int e = 0; e < NE; ++e) {
                if (h_slot_of[(size_t)mi][(size_t)e] < 0) { all_vram = false; break; }
            }
            if (all_vram) {
                NvtxScope _nv_gpu_moe("MoE_GPU_ZeroSync");
                add_hits((uint64_t)n_pairs, 0ull);
                const int n_tiles_w1 = FE / 128;
                const int n_tiles_w2 = LD / 128;
                kernels::moe_gpu_hist_and_plan_unified_kernel<<<1, 512, 0, stream>>>(
                    d_top_idx, d_gpu_moe_cursors, d_gpu_moe_tile_cnts,
                    n_pairs, NE, n_tiles_w1, n_tiles_w2);
                kernels::moe_gpu_emit_tiles_kernel<<<(uint32_t)NE, 32u, 0, stream>>>(
                    d_gpu_moe_cursors, d_slot_of + (size_t)mi * (size_t)NE,
                    d_moe_tiles[0], d_moe_tiles[1], d_moe_tiles[2], d_moe_tiles[3],
                    NE, n_tiles_w1, n_tiles_w2, (uint64_t)expert_bytes);
                kernels::moe_gpu_scatter_pairs_kernel<<<(uint32_t)((n_pairs + 255) / 256), 256, 0, stream>>>(
                    d_top_idx, d_top_w, d_gpu_moe_cursors, d_moe_tok_idx, d_moe_tok_w, d_moe_pair_dst,
                    n_pairs, NE, K);
                {
                    const uint32_t g_thr = ((LD & 3) == 0 && (latent_stride & 3u) == 0u) ? 192u : 256u;
                    const uint32_t g_bx = ((LD & 3) == 0 && (latent_stride & 3u) == 0u)
                        ? (uint32_t)(((LD >> 2) + g_thr - 1u) / g_thr)
                        : (uint32_t)((LD + g_thr - 1u) / g_thr);
                    dim3 gg(g_bx, (uint32_t)n_pairs);
                    kernels::moe_gather_f32_to_f16_kernel<<<gg, g_thr, 0, stream>>>(
                        d_moe_x_f16, lat_src, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD, latent_stride);
                }
                if (overlapped_work) {
                    if (!overlapped_work()) return false;
                }
                kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true><<<560u, 128u, 0, stream>>>(
                    d_moe_h_f16, d_moe_x_f16, d_expert_cache, d_moe_tiles[0], 0,
                    FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 0);
                kernels::mxfp4_moe_grouped_m8n8k4_kernel<true><<<320u, 256u, 0, stream>>>(
                    d_moe_h_f16, d_moe_x_f16, d_expert_cache, d_moe_tiles[1], 0,
                    FE, LD, 0ull, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 1);
                kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false><<<560u, 128u, 0, stream>>>(
                    d_moe_y_f32, d_moe_h_f16, d_expert_cache, d_moe_tiles[2], 0,
                    LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 2);
                kernels::mxfp4_moe_grouped_m8n8k4_kernel<false><<<320u, 256u, 0, stream>>>(
                    d_moe_y_f32, d_moe_h_f16, d_expert_cache, d_moe_tiles[3], 0,
                    LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, d_gpu_moe_tile_cnts + 3);
                if ((LD & 3) == 0 && (LD >> 2) <= 256) {
                    kernels::moe_token_gather_reduce_kernel<<<(uint32_t)T, (uint32_t)(LD >> 2), 0, stream>>>(
                        d_routed_lat, d_moe_y_f32, d_moe_pair_dst, d_top_w, (uint32_t)T, (uint32_t)K, (uint32_t)LD);
                } else {
                    M5_CUDA_CHECK(cudaMemsetAsync(d_routed_lat, 0, (size_t)T * LD * sizeof(float), stream));
                    dim3 sg((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs);
                    kernels::moe_scatter_accum_kernel<<<sg, 256, 0, stream>>>(
                        d_routed_lat, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w, (uint32_t)n_pairs, (uint32_t)LD);
                }
                return true;
            }
        }

        {
            NvtxScope _nv_d2h("MoE_Router_D2H");
            M5_CUDA_CHECK(cudaMemcpyAsync(h_top_idx_pin, d_top_idx, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaMemcpyAsync(h_top_w_pin, d_top_w, (size_t)n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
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
                d_moe_x_f16, d_moe_x_exp, d_latent, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD,
                opts.enable_gpu_verify ? d_verify_state : nullptr);
        } else {
            dim3 gg((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs);
            kernels::moe_gather_f32_to_f16_kernel<<<gg, 256, 0, stream>>>(
                d_moe_x_f16, d_latent, d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD);
        }

        if (overlapped_work) {
            if (!overlapped_work()) return false;
        }

        // V100 Fused MXFP4 -> FP16 WMMA Grouped GEMM (M=32, N=128, K=256 coalesced + PTX prmt.b32; or --moe-qgemm-ref 64x64x32)
        const bool qref = opts.use_qgemm4_tc_ref;
        const int m_step = qref ? 64 : 32;
        const int n_tiles_w1 = qref ? ((FE + 63) / 64) : (FE / 128);
        const int n_tiles_w2 = qref ? ((LD + 63) / 64) : (LD / 128);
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
                    if (gi > g_start && (h_cur + c > kMaxHBatchRows || t1_cnt + need_t1 + t2_cnt + need_t2 > kMaxMoETiles)) break;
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
                if (qref) {
                    int grid1 = std::min(320, t1_cnt);
                    int grid2 = std::min(320, t2_cnt);
                    kernels::mxfp4_qgemm4_tc_ref_kernel<true><<<(uint32_t)grid1, 128u, 0, stream>>>(
                        d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_cnt,
                        FE, LD, (uint32_t)w1_row_bytes, 0ull, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, exp_x_ptr);
                    kernels::mxfp4_qgemm4_tc_ref_kernel<false><<<(uint32_t)grid2, 128u, 0, stream>>>(
                        d_moe_y_f32, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_cnt,
                        LD, FE, (uint32_t)w2_row_bytes, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half);
                } else if (use_m8n8k4) {
                    const int t1_32 = t1_cnt - t1_16;
                    const int t2_32 = t2_cnt - t2_16;
                    if (t1_16 > 0) {
                        int g1 = std::min(560, t1_16);
                        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true><<<(uint32_t)g1, 128u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_16,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale);
                    }
                    if (t1_32 > 0) {
                        int g1 = std::min(320, t1_32);
                        kernels::mxfp4_moe_grouped_m8n8k4_kernel<true><<<(uint32_t)g1, 256u, 0, stream>>>(
                            d_moe_h_f16, d_moe_x_f16, blob_base, d_tl + t1_16, t1_32,
                            FE, LD, 0ull, cfg.sqrelu_clamp_scale);
                    }
                    if (t2_16 > 0) {
                        int g2 = std::min(560, t2_16);
                        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false><<<(uint32_t)g2, 128u, 0, stream>>>(
                            d_moe_y_f32, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_16,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale);
                    }
                    if (t2_32 > 0) {
                        int g2 = std::min(320, t2_32);
                        kernels::mxfp4_moe_grouped_m8n8k4_kernel<false><<<(uint32_t)g2, 256u, 0, stream>>>(
                            d_moe_y_f32, d_moe_h_f16, blob_base, d_tl + t1_cnt + t2_16, t2_32,
                            LD, FE, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale);
                    }
                } else {
                    int grid1 = std::min(240, t1_cnt);
                    int grid2 = std::min(240, t2_cnt);
                    kernels::mxfp4_moe_grouped_wmma_kernel<true><<<(uint32_t)grid1, 256u, 0, stream>>>(
                        d_moe_h_f16, d_moe_x_f16, blob_base, d_tl, t1_cnt,
                        FE, LD, (uint32_t)w1_row_bytes, 0ull, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, use_soa_now, exp_x_ptr);
                    kernels::mxfp4_moe_grouped_wmma_kernel<false><<<(uint32_t)grid2, 256u, 0, stream>>>(
                        d_moe_y_f32, d_moe_h_f16, blob_base, d_tl + t1_cnt, t2_cnt,
                        LD, FE, (uint32_t)w2_row_bytes, (uint64_t)w1_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, use_soa_now, nullptr);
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

        {
            NvtxScope _nv_sc("MoE_Scatter");
            M5_CUDA_CHECK(cudaMemsetAsync(d_routed_lat, 0, (size_t)T * LD * sizeof(float), stream));
            dim3 sg((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs);
            kernels::moe_scatter_accum_kernel<<<sg, 256, 0, stream>>>(
                d_routed_lat, d_moe_y_f32, d_moe_tok_idx, d_moe_tok_w, (uint32_t)n_pairs, (uint32_t)LD);
        }
        return true;
    }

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
                       uint64_t gpu_verify_seed = 0) {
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
        if (!switch_stage(0, err)) return false;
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
        const uint32_t wr_tpb = 256u; // #60: 256 threads x 3 float4 = 3072 -> 4x better Volta SM occupancy!

        const bool use_graph = (T == 1 && opts.use_cuda_graph && !save_gdp_snap && img_embeds == nullptr);
        const bool need_dsa = (pos + T > cfg.dsa_top_k);
        const bool chunked_vocab = (logits_alloc_V > 0 && logits_alloc_V < cfg.vocab_size);
        const int v_mode = (out_gpu_verify != nullptr) ? (gpu_verify_stochastic ? 2 : 1)
                         : ((all_logits_argmax && out_argmax_toks) ? 1
                         : ((all_logits_out != nullptr && !chunked_vocab) ? 3 : 0));
        const bool use_verify_graph = (T >= 2 && T <= DecodeGraphs::kMaxVerifyT && T <= mtp_max_verify &&
                                       opts.use_cuda_graph && ram_slots == 0 && save_gdp_snap &&
                                       img_embeds == nullptr && v_mode != 0);
        const bool direct_f16 = (T >= 5 && !opts.use_scaled_f16 && (T & 7) == 0 && !use_graph && !use_verify_graph);
        auto f16_direct = [&]() -> __half* { return direct_f16 ? d_x_f16 : nullptr; };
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
            emb_buf_idx ^= 1;
        }
        float* emb_host_buf = (use_emb_pipe && emb_slot == 1) ? h_emb_pin_alt : h_emb_pin;
        const bool raw_u16_emb = (img_embeds == nullptr);
        if (raw_u16_emb) {
            // Issue #57: Copy raw FP16/BF16 rows (halves H2D bandwidth 600 -> 300 MiB, skips CPU conversion!)
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(emb_host_buf);
            for (int t = 0; t < T; ++t) {
                int32_t id = toks[t];
                if (id < 0 || id >= cfg.vocab_size) id = 0;
                std::memcpy(dst_u16 + (size_t)t * E, h_tok_embd_bf16.data() + (size_t)id * E, (size_t)E * sizeof(uint16_t));
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_x, dst_u16, (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        } else {
            for (int t = 0; t < T; ++t) {
                int32_t id = toks[t];
                float* dst = emb_host_buf + (size_t)t * E;
                if (img_embeds && img_cursor && id == cfg.image_token_id && *img_cursor < img_embed_count) {
                    std::memcpy(dst, img_embeds + (size_t)(*img_cursor) * E, (size_t)E * sizeof(float));
                    ++(*img_cursor);
                } else {
                    if (id < 0 || id >= cfg.vocab_size) id = 0;
                    const uint16_t* row = h_tok_embd_bf16.data() + (size_t)id * E;
                    if (tok_embd_is_f16) {
                        for (int d = 0; d < E; ++d) dst[d] = f16_bits_to_f32(row[d]);
                    } else {
                        for (int d = 0; d < E; ++d) dst[d] = bf16_to_f32(row[d]);
                    }
                }
            }
            M5_CUDA_CHECK(cudaMemcpyAsync(d_x, emb_host_buf, (size_t)T * E * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (use_emb_pipe) {
            M5_CUDA_CHECK(cudaEventRecord(ev_emb_done[emb_slot], stream));
            emb_buf_busy[emb_slot] = true;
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
                              bool mixer_pre_read = false,
                              bool mixer_f16_ready = false) -> bool {
            if (spec.mixer == 'M') {
                const auto& g = bw.gdp;
                const int gi = spec.gdp_idx;
                bool x_f16_ok = mixer_f16_ready;
                if (!mixer_pre_read) {
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_x, d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
                    x_f16_ok = direct_f16;
                }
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
                } else {
                    if (!linear_fp16(d_q, g.wq, d_x, T, QK_DIM, E, err, /*reuse_f16_in=*/x_f16_ok)) return false;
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

                if (!save_gdp_snap && T >= 64 && cfg.gdp_conv_kernel == 4 &&
                    (QK_DIM & 3) == 0 && ((NH * QK_DIM) & 3) == 0 && ((NH * V_DIM) & 3) == 0) {
                    const uint32_t ty = (uint32_t)((T + 63) / 64);
                    const uint32_t tot4 = (uint32_t)((QK_DIM + NH * QK_DIM + NH * V_DIM) >> 2);
                    kernels::conv1d_silu_qkv_2d_kernel<<<dim3((tot4 + 255u) / 256u, ty), 256u, 0, stream>>>(
                        d_qc, gdp_q_hist[(size_t)gi], d_q, g.q_conv, (uint32_t)QK_DIM,
                        d_kc, gdp_k_hist[(size_t)gi], d_k, g.k_conv, (uint32_t)(NH * QK_DIM),
                        d_vc, gdp_v_hist[(size_t)gi], d_v, g.v_conv, (uint32_t)(NH * V_DIM),
                        (uint32_t)T);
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
                        (uint32_t)T, (uint32_t)cfg.gdp_conv_kernel);
                }

                if (!save_gdp_snap && T >= 64 && cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 && NH == 3) {
                    dim3 gdp_g((uint32_t)cfg.gdp_v_heads, 2u);
                    kernels::gdp_chunkwise_wmma_kernel<<<gdp_g, 256u, sizeof(kernels::GdpChunkSmem), stream>>>(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        cfg.gdp_decay_lower_bound);
                } else if (cfg.gdp_v_head_dim == 64 && cfg.gdp_qk_head_dim == 128) {
                    dim3 gdp_g((uint32_t)cfg.gdp_v_heads, 4u);
                    kernels::gdp_scan_cols_kernel<<<gdp_g, 32u, 0, stream>>>(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                        cfg.gdp_decay_lower_bound, s_snap);
                } else {
                    kernels::gdp_scan_kernel<<<(uint32_t)cfg.gdp_v_heads, (uint32_t)cfg.gdp_v_head_dim, 0, stream>>>(
                        d_gdp_o, gdp_S[(size_t)gi], d_qc, d_kc, d_vc, d_dec, d_beta, g.a_log, g.dt_bias,
                        (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, (uint32_t)cfg.gdp_v_heads,
                        (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                        cfg.gdp_decay_lower_bound, s_snap);
                }

                const uint32_t grp_sz = (uint32_t)(V_DIM / cfg.gdp_qk_heads);
                dim3 ggrid((uint32_t)cfg.gdp_qk_heads, (uint32_t)T);
                kernels::gdp_gated_rms_kernel<<<ggrid, (grp_sz <= 64u ? 64u : 256u), 0, stream>>>(
                    d_gdp_on, d_gdp_o, d_gate, g.o_norm, (uint32_t)T, (uint32_t)cfg.gdp_qk_heads, grp_sz, cfg.norm_eps, f16_direct());

                if (!linear_fp16(d_u, g.wo, d_gdp_on, T, E, V_DIM, err, /*reuse_f16_in=*/direct_f16)) return false;
                if (next_read_out) {
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        next_read_out, d_R, d_u, nullptr, bw.attn_write, bw.attn_retain,
                        next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR,
                        cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                } else {
                    const uint32_t wbx = (uint32_t)(((E & 3) == 0 ? (E >> 2) : E) + 255) / 256u;
                    dim3 wgrid(wbx, (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            } else if (spec.mixer == '*') {
                const auto& a = bw.mqa;
                const int ai = spec.attn_idx;
                bool x_f16_ok = mixer_f16_ready;
                if (!mixer_pre_read) {
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_x, d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
                    x_f16_ok = direct_f16;
                }
                if (T <= 4 && (E & 7) == 0) {
                    kernels::FusedGemvSpec<4> sp{};
                    sp.W[0] = a.wq; sp.out[0] = d_q; sp.out_dim[0] = (uint32_t)Q_DIM; sp.blk_end[0] = ((uint32_t)Q_DIM + 7u) / 8u;
                    sp.W[1] = a.wk; sp.out[1] = d_k; sp.out_dim[1] = (uint32_t)KV_DIM; sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)KV_DIM + 7u) / 8u;
                    sp.W[2] = a.wv; sp.out[2] = d_v; sp.out_dim[2] = (uint32_t)KV_DIM; sp.blk_end[2] = sp.blk_end[1] + ((uint32_t)KV_DIM + 7u) / 8u;
                    sp.W[3] = a.idx_wk; sp.out[3] = d_idx_k_tmp; sp.out_dim[3] = (uint32_t)ID; sp.blk_end[3] = sp.blk_end[2] + ((uint32_t)ID + 7u) / 8u;
                    linear_fp16_fused(sp, d_x, T, E);
                } else {
                    if (!linear_fp16(d_q, a.wq, d_x, T, Q_DIM, E, err, /*reuse_f16_in=*/x_f16_ok)) return false;
                    if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_v, a.wv, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
                    if (!linear_fp16(d_idx_k_tmp, a.idx_wk, d_x, T, ID, E, err, /*reuse_f16_in=*/true)) return false;
                }
                if (opts.kv_q8) {
                    if (KV_DIM == 256) {
                        kernels::kv_store_q8_kernel<<<dim3(1u, (uint32_t)T), 256u, 0, stream>>>(
                            kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                            d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)pos, pos_dev);
                    } else {
                        dim3 kvg((uint32_t)(KV_DIM / 32), (uint32_t)T);
                        kernels::kv_store_q8_kernel<<<kvg, 32u, 0, stream>>>(
                            kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                            d_k, d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)pos, pos_dev);
                    }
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

                const int32_t* sel_ptr = nullptr;
                if (need_dsa) {
                    // Issue #60: Reorder d_idx_wi BEFORE d_idx_qi to reuse d_x_f16 from wq/wk/wv/idx_wk!
                    if (!linear_fp16(d_idx_wi, a.idx_weights, d_x, T, IH, E, err, /*reuse_f16_in=*/(T >= 5))) return false;
                    kernels::layernorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                        d_idx_qn, d_x, a.idx_q_norm_w, a.idx_q_norm_b, (uint32_t)T, (uint32_t)E, cfg.dsa_norm_eps, f16_direct());
                    if (!linear_fp16(d_idx_qi, a.idx_wq_b, d_idx_qn, T, IH * ID, E, err, /*reuse_f16_in=*/direct_f16)) return false;

                    // Issue #62: FP16 DSA score buffer doubles dsa_step, halves HBM2 traffic, and uses 2-pass uint4 Top-K!
                    const bool use_dsa_f16 = (opts.kv_q8 && pos_dev == nullptr && ID == 128 && IH <= 4 && T >= 16);
                    const uint32_t dsa_stride = (pos_dev != nullptr)
                        ? (uint32_t)opts.max_ctx
                        : (uint32_t)std::min<size_t>((size_t)opts.max_ctx, (size_t)(((size_t)pos + (size_t)T + 255u) & ~255u));
                    const size_t score_cap_elems = (size_t)dsa_batch * (size_t)opts.max_ctx * (use_dsa_f16 ? 2ull : 1ull);
                    int dsa_step = (pos_dev != nullptr)
                        ? dsa_batch
                        : std::min(T, std::max(1, (int)(score_cap_elems / (size_t)dsa_stride)));
                    if (use_dsa_f16 && dsa_step > 16) dsa_step &= ~15; // align to BM=16
                    for (int dt0 = 0; dt0 < T; dt0 += dsa_step) {
                        int dT = std::min(dsa_step, T - dt0);
                        if (use_dsa_f16 && dT >= 16) {
                            const uint32_t max_seq = (uint32_t)(pos + dt0 + dT);
                            const uint32_t j_tiles = (max_seq + 63u) / 64u;
                            const uint32_t gx = std::min<uint32_t>(32u, j_tiles ? j_tiles : 1u);
                            dim3 sg(gx, (uint32_t)((dT + 15) / 16));
                            __half* d_dsa_f16 = reinterpret_cast<__half*>(d_dsa_scores);
                            kernels::dsa_scores_q8_wmma_prefill_f16_kernel<<<sg, 128u, 0, stream>>>(
                                d_dsa_f16,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                (uint32_t)dT, (uint32_t)(pos + dt0), (uint32_t)IH,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                            kernels::dsa_topk_f16_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                                d_dsa_sel + (size_t)dt0 * cfg.dsa_top_k, d_dsa_f16,
                                (uint32_t)dT, (uint32_t)(pos + dt0), nullptr,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        } else if (opts.kv_q8 && pos_dev == nullptr && ID == 128 && dT >= 16) {
                            const uint32_t max_seq = (uint32_t)(pos + dt0 + dT);
                            dim3 sg((max_seq + 63u) / 64u, (uint32_t)((dT + 31) / 32));
                            kernels::dsa_scores_q8_wmma_prefill_kernel<<<sg, 128u, 0, stream>>>(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                (uint32_t)dT, (uint32_t)(pos + dt0), (uint32_t)IH,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                            kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                                d_dsa_sel + (size_t)dt0 * cfg.dsa_top_k, d_dsa_scores,
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        } else if (opts.kv_q8) {
                            uint32_t bx = (use_graph || use_verify_graph) ? 64u : std::min<uint32_t>(64u, (uint32_t)((pos + dt0 + dT + 255) / 256));
                            dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                            kernels::dsa_scores_q8_kernel<<<sg, 256, 0, stream>>>(
                                d_dsa_scores,
                                d_idx_qi + (size_t)dt0 * IH * ID,
                                d_idx_wi + (size_t)dt0 * IH,
                                idx_k_q8[(size_t)ai], idx_k_s[(size_t)ai],
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev, (uint32_t)IH, (uint32_t)ID,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                            kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                                d_dsa_sel + (size_t)dt0 * cfg.dsa_top_k, d_dsa_scores,
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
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
                            kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                                d_dsa_sel + (size_t)dt0 * cfg.dsa_top_k, d_dsa_scores,
                                (uint32_t)dT, (uint32_t)(pos + dt0), pos_dev,
                                (uint32_t)cfg.dsa_top_k, dsa_stride);
                        }
                    }
                    sel_ptr = d_dsa_sel;
                }

                if (opts.kv_q8) {
                    if (T >= 64 && cfg.head_dim == 256 && sel_ptr == nullptr && pos_dev == nullptr) {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((T + 15) / 16));
                        kernels::attn_nope_mqa_q8_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                            d_k, d_q, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                            (uint32_t)T, (uint32_t)pos, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                    } else if (T >= 16 && cfg.head_dim == 256 && cfg.n_heads == 16 && cfg.n_kv_heads == 1 && pos_dev == nullptr) {
                        kernels::attn_nope_mqa_q8_sparse_wmma_kernel<<<(uint32_t)T, 128u, 0, stream>>>(
                            d_k, d_q, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai],
                            sel_ptr, (uint32_t)T, (uint32_t)pos, (uint32_t)cfg.dsa_top_k);
                    } else if (cfg.head_dim == 256 && T <= 4) {
                        const uint32_t S = (T == 1) ? 16u : 8u;
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T, S);
                        kernels::attn_nope_mqa_q8_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                            d_dsa_scores, d_q, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai], sel_ptr,
                            (uint32_t)T, (uint32_t)pos, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k, S);
                        dim3 rg((uint32_t)cfg.n_heads, (uint32_t)T);
                        kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                            d_k, d_dsa_scores, (uint32_t)T, (uint32_t)cfg.n_heads, S);
                    } else {
                        dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                        kernels::attn_nope_mqa_q8_d256_kernel<<<ag, 256u, 0, stream>>>(
                            d_k, d_q, kv_k_q8[(size_t)ai], kv_k_s[(size_t)ai], kv_v_q8[(size_t)ai], kv_v_s[(size_t)ai], sel_ptr,
                            (uint32_t)T, (uint32_t)pos, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                            (uint32_t)cfg.dsa_top_k);
                    }
                } else if (T >= 64 && cfg.head_dim == 256 && sel_ptr == nullptr && pos_dev == nullptr) {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((T + 15) / 16));
                    kernels::attn_nope_mqa_fp16_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                        d_k, d_q, kv_k[(size_t)ai], kv_v[(size_t)ai],
                        (uint32_t)T, (uint32_t)pos, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                } else if (cfg.head_dim == 256 && T <= 4) {
                    const uint32_t S = (T == 1) ? 16u : 8u;
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T, S);
                    kernels::attn_nope_mqa_fp16_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                        d_dsa_scores, d_q, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_ptr,
                        (uint32_t)T, (uint32_t)pos, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k, S);
                    dim3 rg((uint32_t)cfg.n_heads, (uint32_t)T);
                    kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                        d_k, d_dsa_scores, (uint32_t)T, (uint32_t)cfg.n_heads, S);
                } else if (cfg.head_dim == 256) {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                    kernels::attn_nope_mqa_fp16_d256_kernel<<<ag, 256u, 0, stream>>>(
                        d_k, d_q, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_ptr,
                        (uint32_t)T, (uint32_t)pos, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k);
                } else {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                    kernels::attn_nope_mqa_fp16_kernel<<<ag, (uint32_t)cfg.head_dim, 0, stream>>>(
                        d_k, d_q, kv_k[(size_t)ai], kv_v[(size_t)ai], sel_ptr,
                        (uint32_t)T, (uint32_t)pos, pos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.head_dim, (uint32_t)cfg.dsa_top_k);
                }
                if (!linear_fp16(d_u, a.wo, d_k, T, E, Q_DIM, err)) return false;
                if (next_read_out) {
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        next_read_out, d_R, d_u, nullptr, bw.attn_write, bw.attn_retain,
                        next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR,
                        cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                } else {
                    const uint32_t wbx = (uint32_t)(((E & 3) == 0 ? (E >> 2) : E) + 255) / 256u;
                    dim3 wgrid(wbx, (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            } else if (next_read_out) {
                // FFN-only block (spec.mixer == 0): no mixer write, so read next_read_out directly from d_R!
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    next_read_out, d_R, next_read_logit, next_norm_w, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
            }
            return true;
        };

        auto emit_dense_ffn = [&](const DenseFfnWeights& f, bool already_read = false,
                                  const Mistral5BlockSpec* next_spec = nullptr,
                                  const BlockWeights* next_bw = nullptr,
                                  int* pre_read_out = nullptr) -> bool {
            if (!already_read) {
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_sx, d_R, f.ffn_read, f.ffn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
            }
            if (!linear_fp16(d_ffn_h, f.w1, d_sx, T, FD, E, err, /*reuse_f16_in=*/direct_f16)) return false;
            if (!sqrelu_and_linear_fp16(d_u, f.w2, d_ffn_h, T, E, FD, err)) return false;
            if (next_spec && next_bw && pre_read_out && T >= 16) {
                if (next_spec->ffn == 'E' && next_spec->mixer != 0) {
                    kernels::wr_write_and_dual_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_x, d_R, d_u, nullptr, f.ffn_write, f.ffn_retain,
                        next_bw->moe.sc_read, next_bw->moe.sc_norm, next_bw->attn_read, next_bw->attn_norm,
                        (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                    *pre_read_out = 2;
                    return true;
                } else if (next_spec->ffn == 'E' && next_spec->mixer == 0) {
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_R, d_u, nullptr, f.ffn_write, f.ffn_retain,
                        next_bw->moe.sc_read, next_bw->moe.sc_norm,
                        (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                    *pre_read_out = 1;
                    return true;
                } else if (next_spec->mixer != 0) {
                    kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_x, d_R, d_u, nullptr, f.ffn_write, f.ffn_retain,
                        next_bw->attn_read, next_bw->attn_norm,
                        (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                    *pre_read_out = 3;
                    return true;
                }
            }
            const uint32_t wbx = (uint32_t)(((E & 3) == 0 ? (E >> 2) : E) + 255) / 256u;
            dim3 wgrid(wbx, (uint32_t)T);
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
        // pre_read_state (#60 cross-block WR fusion): 0=none, 1=d_rx(+f16), 2=d_rx(+f16)+d_x, 3=d_x(+f16)
        int pre_read_state = 0;
        const uint32_t router_grid = (NE == 512) ? (uint32_t)((T + 7) / 8) : (uint32_t)T;
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            if (n_stages == 2 && (int)bi == split_block) {
                pre_read_state = 0;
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
            const bool can_fuse_next = (T >= 16 && bi + 1 < cfg.blocks.size() &&
                                        !(n_stages == 2 && (int)(bi + 1) == split_block));
            const Mistral5BlockSpec* next_spec = can_fuse_next ? &cfg.blocks[bi + 1] : nullptr;
            const BlockWeights* next_bw = can_fuse_next ? &blocks[bi + 1] : nullptr;

            if (spec.ffn != 'E') {
                NvtxScope _nv_nm("NonMoE_Block");
                const bool mix_pre = (pre_read_state == 3);
                const bool mix_f16 = (pre_read_state == 3 && direct_f16);
                pre_read_state = 0;
                // Non-MoE block: capture entire block in 1 CUDA Graph for T=1 decode!
                auto run_non_moe = [&]() -> bool {
                    if (spec.ffn == '-') {
                        if (!emit_mixer(spec, bw, d_sx, bw.dense_ffn.ffn_read, bw.dense_ffn.ffn_norm, mix_pre, mix_f16)) return false;
                        if (!emit_dense_ffn(bw.dense_ffn, /*already_read=*/true, next_spec, next_bw, &pre_read_state)) return false;
                    } else {
                        if (!emit_mixer(spec, bw, nullptr, nullptr, nullptr, mix_pre, mix_f16)) return false;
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
                bool mixer_already_read = false;
                if (pre_read_state == 2) {
                    mixer_already_read = (spec.mixer != 0);
                } else if (pre_read_state == 1) {
                    mixer_already_read = false;
                } else if (spec.mixer != 0) {
                    // Issue #60: Fuse MoE shortcut WR read + mixer WR read into 1 pass over d_R!
                    kernels::wr_dual_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_x, d_R, m.sc_read, m.sc_norm, bw.attn_read, bw.attn_norm,
                        (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
                    mixer_already_read = true;
                } else {
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_R, m.sc_read, m.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps, f16_direct());
                }
                pre_read_state = 0;

                // Issue #59: Packed 2->1 wide GEMM [NE+LD, E] = [1280, 3072] into d_k when all-VRAM GPU Zero-Sync path is active!
                const bool use_packed_gd = (ram_slots == 0 && !opts.use_qgemm4_tc_ref && !opts.use_scaled_f16 &&
                                            mxfp4_soa_enabled && (T * K) <= kMaxHBatchRows && NE <= 512 &&
                                            (NE + LD) <= NH * QK_DIM);
                const float* lat_override = nullptr;
                uint32_t lat_stride = 0u;
                if (use_packed_gd) {
                    if (!linear_fp16(d_k, m.gate, d_rx, T, NE + LD, E, err, /*reuse_f16_in=*/direct_f16)) return false;
                    kernels::moe_router_split_kernel<<<router_grid, 256, 0, stream>>>(
                        d_top_idx, d_top_slot, d_top_w,
                        d_hits + (size_t)mi * NE,
                        d_slot_of + (size_t)mi * NE,
                        d_k, m.router_bias,
                        (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                        cfg.router_bias_logit, cfg.routed_scale, (uint32_t)(NE + LD));
                    lat_override = d_k + NE;
                    lat_stride = (uint32_t)(NE + LD);
                } else {
                    if (!linear_fp16(d_router_logits, m.gate, d_rx, T, NE, E, err, /*reuse_f16_in=*/direct_f16)) return false;
                    kernels::moe_router_split_kernel<<<router_grid, 256, 0, stream>>>(
                        d_top_idx, d_top_slot, d_top_w,
                        d_hits + (size_t)mi * NE,
                        d_slot_of + (size_t)mi * NE,
                        d_router_logits, m.router_bias,
                        (uint32_t)T, (uint32_t)NE, (uint32_t)K,
                        cfg.router_bias_logit, cfg.routed_scale);
                    if (!linear_fp16(d_latent, m.down_proj, d_rx, T, LD, E, err, /*reuse_f16_in=*/true)) return false;
                }
                if (opts.enable_gpu_verify && d_verify_state != nullptr) {
                    kernels::verify_inspect_and_hash_kernel<<<1, 256, 0, stream>>>(
                        d_verify_state, d_rx, (uint32_t)(T * E), nullptr, 0u, d_top_slot, (uint32_t)(T * K));
                }

                auto overlap_fn = [&]() -> bool {
                    if (!emit_mixer(spec, bw, d_sx, m.ffn_read, m.ffn_norm, mixer_already_read, /*mixer_f16_ready=*/false)) return false;
                    NvtxScope _nv_sh("MoE_Shared_Expert");
                    if (!linear_fp16(d_ffn_h, m.sh_w1, d_sx, T, FE, E, err, /*reuse_f16_in=*/direct_f16)) return false;
                    if (!sqrelu_and_linear_fp16(d_u2, m.sh_w2, d_ffn_h, T, E, FE, err)) return false;
                    return true;
                };
                if (!run_moe_prefill_tc(mi, T, overlap_fn, err, lat_override, lat_stride)) return false;

                NvtxScope _nv_up("MoE_UpProj_WR");
                kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_routed_lat_n, d_routed_lat, m.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps, f16_direct());
                if (!linear_fp16(d_u, m.up_proj, d_routed_lat_n, T, E, LD, err, /*reuse_f16_in=*/direct_f16)) return false;
                if (next_spec && next_bw) {
                    if (next_spec->ffn == 'E' && next_spec->mixer != 0) {
                        kernels::wr_write_and_dual_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                            d_rx, d_x, d_R, d_u, d_u2, m.ffn_write, m.ffn_retain,
                            next_bw->moe.sc_read, next_bw->moe.sc_norm, next_bw->attn_read, next_bw->attn_norm,
                            (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                        pre_read_state = 2;
                    } else if (next_spec->ffn == 'E' && next_spec->mixer == 0) {
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                            d_rx, d_R, d_u, d_u2, m.ffn_write, m.ffn_retain,
                            next_bw->moe.sc_read, next_bw->moe.sc_norm,
                            (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                        pre_read_state = 1;
                    } else if (next_spec->mixer != 0) {
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                            d_x, d_R, d_u, d_u2, m.ffn_write, m.ffn_retain,
                            next_bw->attn_read, next_bw->attn_norm,
                            (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps, f16_direct());
                        pre_read_state = 3;
                    } else {
                        const uint32_t wbx = (uint32_t)(((E & 3) == 0 ? (E >> 2) : E) + 255) / 256u;
                        dim3 wgrid(wbx, (uint32_t)T);
                        kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                            d_R, d_u, d_u2, m.ffn_write, m.ffn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    }
                } else {
                    const uint32_t wbx = (uint32_t)(((E & 3) == 0 ? (E >> 2) : E) + 255) / 256u;
                    dim3 wgrid(wbx, (uint32_t)T);
                    kernels::wr_write_kernel<<<wgrid, 256, 0, stream>>>(
                        d_R, d_u, d_u2, m.ffn_write, m.ffn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
                continue;
            }

            bool cpu_dispatched = false;
            const bool need_cpu_moe = (ram_slots > 0);

            // Phase A: Shortcut MoE routing + latent down_proj (+ D2H sync only when Host RAM experts exist!)
            {
                NvtxScope _nv_rt("MoE_Route_Sync");
                auto run_moe_route = [&]() -> bool {
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                        d_rx, d_R, m.sc_read, m.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (T <= 4 && (E & 7) == 0) {
                        kernels::FusedGemvSpec<2> sp{};
                        sp.W[0] = m.gate; sp.out[0] = d_router_logits; sp.out_dim[0] = (uint32_t)NE; sp.blk_end[0] = ((uint32_t)NE + 7u) / 8u;
                        sp.W[1] = m.down_proj; sp.out[1] = d_latent; sp.out_dim[1] = (uint32_t)LD; sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)LD + 7u) / 8u;
                        linear_fp16_fused(sp, d_rx, T, E);
                        kernels::moe_router_split_kernel<<<router_grid, 256, 0, stream>>>(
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
                        if (!linear_fp16(d_router_logits, m.gate, d_rx, T, NE, E, err)) return false;
                        kernels::moe_router_split_kernel<<<router_grid, 256, 0, stream>>>(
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
                    if (!emit_mixer(spec, bw, d_sx, m.ffn_read, m.ffn_norm)) return false;
                    {
                        dim3 ug((uint32_t)((FE + 15) / 16), (uint32_t)(T * K));
                        kernels::mxfp4_moe_up_sqrelu_kernel<<<ug, 128, 0, stream>>>(
                            reinterpret_cast<__half*>(d_moe_h), d_latent, d_top_slot, d_expert_cache,
                            (uint32_t)T, (uint32_t)K, (uint32_t)LD, (uint32_t)FE,
                            w1_row_bytes, expert_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, mxfp4_soa_enabled);
                        dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
                        kernels::mxfp4_moe_down_accum_kernel<<<dg, 320, 0, stream>>>(
                            d_routed_lat, reinterpret_cast<const __half*>(d_moe_h), d_top_slot, d_top_w, d_expert_cache,
                            (uint32_t)T, (uint32_t)K, (uint32_t)FE, (uint32_t)LD,
                            w1_bytes, w2_row_bytes, expert_bytes, opts.mxfp4_split_half, mxfp4_soa_enabled);
                    }
                    if (!linear_fp16(d_ffn_h, m.sh_w1, d_sx, T, FE, E, err)) return false;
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
                    kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                        d_routed_lat_n, d_routed_lat, m.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps);
                    if (!linear_fp16(d_u, m.up_proj, d_routed_lat_n, T, E, LD, err)) return false;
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
            kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            if (gpu_verify_stochastic) {
                if (!linear_fp16(d_logits, d_lm_head, d_x, T, cfg.vocab_size, E, err)) return false;
                kernels::mtp_verify_stochastic_minp_gpu_kernel<<<1u, 1024u, 0, stream>>>(
                    d_mtp_verify_res, d_mtp_h, d_logits, d_draft_logits_save,
                    d_verify_draft_toks, d_draft_q_probs, d_rng_seed,
                    gpu_verify_temp, gpu_verify_min_p,
                    (uint32_t)(T - 1), (uint32_t)cfg.vocab_size, (uint32_t)E);
            } else {
                if (!emit_lm_head_argmax_gpu(d_x, T, err)) return false;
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
                decode_graphs.verify_temp[T] = gpu_verify_temp;
                decode_graphs.verify_min_p[T] = gpu_verify_min_p;
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(stream));
            *out_gpu_verify = *h_mtp_verify_res_pin;
        } else if (all_logits_out) {
            NvtxScope _nv_lm("LM_Head_AllLogits");
            kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            if (chunked_vocab) {
                if (!compute_lm_head_host(d_x, T, *all_logits_out, false, err)) return false;
            } else {
                if (!linear_fp16(d_logits, d_lm_head, d_x, T, cfg.vocab_size, E, err)) return false;
                if (capturing_verify) {
                    cudaGraph_t gf = nullptr;
                    M5_CUDA_CHECK(cudaStreamEndCapture(stream, &gf));
                    M5_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs.verify_stage_exec[T][n_stages - 1], gf, nullptr, nullptr, 0));
                    cudaGraphDestroy(gf);
                    decode_graphs.verify_for_dsa[T] = need_dsa;
                    decode_graphs.verify_mode[T] = v_mode;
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
                kernels::wr_read_rms_kernel<<<(uint32_t)T, wr_tpb, 0, stream>>>(
                    d_x, d_R, d_wr_readout, d_out_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                if (!emit_lm_head_argmax_gpu(d_x, T, err)) return false;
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
                M5_CUDA_CHECK(cudaGraphLaunch(decode_graphs.verify_stage_exec[T][n_stages - 1], stream));
            } else if (use_graph) {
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
                    if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) return false;
                    return true;
                };
                if (use_graph) {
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
        } else if (n_stages == 2 && p2p_ok && ev_stage1_done != nullptr) {
            M5_CUDA_CHECK(cudaEventRecord(ev_stage1_done, stages[1].stream));
            stage1_r_busy = true;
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

        // 1. Upload token embeddings [T, E] -> concat(RMSNorm(e), RMSNorm(h)) -> mtp_linear -> d_mtp_res [T, E]
        // Double-buffered inside h_mtp_emb_pin (float[kBaseBatchT*E] == uint16_t[2*kBaseBatchT*E]) so checkpoint
        // mtp_forward(chunk-1) + mtp_forward(1) never stalls the 2-GPU GPipe pipeline (#56)!
        const bool use_mtp_buf = (n_stages == 2 && p2p_ok && T <= kBaseBatchT && h_mtp_emb_pin != nullptr &&
                                  ev_mtp_emb_done[0] != nullptr && ev_mtp_emb_done[1] != nullptr);
        const int mb = mtp_emb_idx;
        if (use_mtp_buf) {
            if (mtp_emb_busy[mb]) {
                M5_CUDA_CHECK(cudaEventSynchronize(ev_mtp_emb_done[mb]));
                mtp_emb_busy[mb] = false;
            }
            mtp_emb_idx = mb ^ 1;
        }
        uint16_t* mtp_emb_u16 = use_mtp_buf
            ? (reinterpret_cast<uint16_t*>(h_mtp_emb_pin) + (size_t)mb * (size_t)kBaseBatchT * (size_t)E)
            : reinterpret_cast<uint16_t*>(h_emb_pin);
        for (int t = 0; t < T; ++t) {
            int32_t id = toks[t];
            if (id < 0 || id >= cfg.vocab_size) id = 0;
            std::memcpy(mtp_emb_u16 + (size_t)t * E, h_tok_embd_bf16.data() + (size_t)id * E, (size_t)E * sizeof(uint16_t));
        }
        M5_CUDA_CHECK(cudaMemcpyAsync(d_mtp_emb, mtp_emb_u16, (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (use_mtp_buf) {
            M5_CUDA_CHECK(cudaEventRecord(ev_mtp_emb_done[mb], stream));
            mtp_emb_busy[mb] = true;
        }

        // Issue #65: Prefill KV-only fast path! When MTP only needs to populate its KV + DSA indexer caches
        // (no next token, no hidden output, no logits), skip wq, DSA scoring/Top-K, attention, wo, router,
        // shared expert, and all 512 routed experts (100% lossless because MTP attention is causal).
        const bool kv_only_prefill = (!compute_next_tok && d_h_out == nullptr && draft_logits_out == nullptr && gpu_stoch_slot < 0);
        if (kv_only_prefill) {
            NvtxScope _nv_mkv("MTP_Prefill_KV_Only");
            if (tok_embd_is_f16) {
                kernels::mtp_concat_norm_u16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                    d_mtp_cat, reinterpret_cast<const uint16_t*>(d_mtp_emb), d_h_in, mtp.norm_e, mtp.norm_h,
                    (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            } else {
                kernels::mtp_concat_norm_u16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                    d_mtp_cat, reinterpret_cast<const uint16_t*>(d_mtp_emb), d_h_in, mtp.norm_e, mtp.norm_h,
                    (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            }
            if (!linear_fp16(d_mtp_res, mtp.linear, d_mtp_cat, T, E, 2 * E, err)) return false;
            const auto& a = mtp.mqa;
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_x, d_mtp_res, mtp.attn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err)) return false;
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
        const bool use_mtp_graph = (T == 1 && opts.use_cuda_graph && ram_slots == 0 &&
                                    d_h_in == d_mtp_h && d_h_out == d_mtp_h_next &&
                                    ((m_mode == 1) || (m_mode == 2) || (m_mode == 3 && !chunked_vocab)));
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
                if (m_mode == 3) {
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

        if (tok_embd_is_f16) {
            kernels::mtp_concat_norm_u16_kernel<true><<<(uint32_t)T, 256, 0, stream>>>(
                d_mtp_cat, reinterpret_cast<const uint16_t*>(d_mtp_emb), d_h_in, mtp.norm_e, mtp.norm_h,
                (uint32_t)T, (uint32_t)E, cfg.norm_eps);
        } else {
            kernels::mtp_concat_norm_u16_kernel<false><<<(uint32_t)T, 256, 0, stream>>>(
                d_mtp_cat, reinterpret_cast<const uint16_t*>(d_mtp_emb), d_h_in, mtp.norm_e, mtp.norm_h,
                (uint32_t)T, (uint32_t)E, cfg.norm_eps);
        }
        if (!linear_fp16(d_mtp_res, mtp.linear, d_mtp_cat, T, E, 2 * E, err)) return false;

        // 2. Shortcut MoE early routing (reads d_mtp_res BEFORE attention!)
        kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
            d_rx, d_mtp_res, mtp.sc_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
        if (!linear_fp16(d_router_logits, mtp.gate, d_rx, T, NE, E, err)) return false;
        kernels::moe_router_split_kernel<<<(uint32_t)T, 256, 0, stream>>>(
            d_top_idx, d_top_slot, d_top_w,
            d_hits + (size_t)mi * NE,
            d_slot_of + (size_t)mi * NE,
            d_router_logits, mtp.router_bias,
            (uint32_t)T, (uint32_t)NE, (uint32_t)K,
            cfg.router_bias_logit, cfg.routed_scale);
        if (!linear_fp16(d_latent, mtp.down_proj, d_rx, T, LD, E, err, /*reuse_f16_in=*/true)) return false;

        auto run_mtp_mqa = [&]() -> bool {
            NvtxScope _nv_mmqa("MTP_MQA_DSA");
            const auto& a = mtp.mqa;
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_x, d_mtp_res, mtp.attn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            if (!linear_fp16(d_q, a.wq, d_x, T, Q_DIM, E, err)) return false;
            if (!linear_fp16(d_k, a.wk, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;
            if (!linear_fp16(d_v, a.wv, d_x, T, KV_DIM, E, err, /*reuse_f16_in=*/true)) return false;

            if (!linear_fp16(d_idx_k_tmp, a.idx_wk, d_x, T, ID, E, err, /*reuse_f16_in=*/true)) return false;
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

            const int32_t* sel_ptr = nullptr;
            if (mtp_need_dsa) {
                kernels::layernorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_idx_qn, d_x, a.idx_q_norm_w, a.idx_q_norm_b, (uint32_t)T, (uint32_t)E, cfg.dsa_norm_eps);
                if (!linear_fp16(d_idx_qi, a.idx_wq_b, d_idx_qn, T, IH * ID, E, err)) return false;
                if (!linear_fp16(d_idx_wi, a.idx_weights, d_x, T, IH, E, err)) return false;
                const uint32_t dsa_stride = (mpos_dev != nullptr)
                    ? (uint32_t)opts.max_ctx
                    : (uint32_t)std::min<size_t>((size_t)opts.max_ctx, (size_t)(((size_t)start_mtp_pos + (size_t)T + 255u) & ~255u));
                const int dsa_step = (mpos_dev != nullptr)
                    ? dsa_batch
                    : std::min(T, std::max(1, (int)(((size_t)dsa_batch * (size_t)opts.max_ctx) / (size_t)dsa_stride)));
                for (int dt0 = 0; dt0 < T; dt0 += dsa_step) {
                    int dT = std::min(dsa_step, T - dt0);
                    if (opts.kv_q8 && mpos_dev == nullptr && ID == 128 && dT >= 16) {
                        const uint32_t max_seq = (uint32_t)(start_mtp_pos + dt0 + dT);
                        dim3 sg((max_seq + 63u) / 64u, (uint32_t)((dT + 31) / 32));
                        kernels::dsa_scores_q8_wmma_prefill_kernel<<<sg, 128u, 0, stream>>>(
                            d_dsa_scores,
                            d_idx_qi + (size_t)dt0 * IH * ID,
                            d_idx_wi + (size_t)dt0 * IH,
                            mtp_idx_k_q8, mtp_idx_k_s,
                            (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), (uint32_t)IH,
                            (uint32_t)cfg.dsa_top_k, dsa_stride);
                    } else if (opts.kv_q8) {
                        uint32_t bx = use_mtp_graph ? 64u : std::min<uint32_t>(64u, (uint32_t)((start_mtp_pos + dt0 + dT + 255) / 256));
                        dim3 sg(bx ? bx : 1u, (uint32_t)dT);
                        kernels::dsa_scores_q8_kernel<<<sg, 256, 0, stream>>>(
                            d_dsa_scores,
                            d_idx_qi + (size_t)dt0 * IH * ID,
                            d_idx_wi + (size_t)dt0 * IH,
                            mtp_idx_k_q8, mtp_idx_k_s,
                            (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev, (uint32_t)IH, (uint32_t)ID,
                            (uint32_t)cfg.dsa_top_k, dsa_stride);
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
                    kernels::dsa_topk_kernel<<<(uint32_t)dT, 256, 0, stream>>>(
                        d_dsa_sel + (size_t)dt0 * cfg.dsa_top_k, d_dsa_scores,
                        (uint32_t)dT, (uint32_t)(start_mtp_pos + dt0), mpos_dev,
                        (uint32_t)cfg.dsa_top_k, dsa_stride);
                }
                sel_ptr = d_dsa_sel;
            }
            if (opts.kv_q8) {
                if (T >= 64 && cfg.head_dim == 256 && sel_ptr == nullptr && mpos_dev == nullptr) {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((T + 15) / 16));
                    kernels::attn_nope_mqa_q8_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                        d_k, d_q, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                        (uint32_t)T, (uint32_t)start_mtp_pos, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
                } else if (T >= 16 && cfg.head_dim == 256 && cfg.n_heads == 16 && cfg.n_kv_heads == 1 && mpos_dev == nullptr) {
                    kernels::attn_nope_mqa_q8_sparse_wmma_kernel<<<(uint32_t)T, 128u, 0, stream>>>(
                        d_k, d_q, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s,
                        sel_ptr, (uint32_t)T, (uint32_t)start_mtp_pos, (uint32_t)cfg.dsa_top_k);
                } else if (cfg.head_dim == 256 && T <= 4) {
                    const uint32_t S = (T == 1) ? 16u : 8u;
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T, S);
                    kernels::attn_nope_mqa_q8_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                        d_dsa_scores, d_q, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s, sel_ptr,
                        (uint32_t)T, (uint32_t)start_mtp_pos, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k, S);
                    dim3 rg((uint32_t)cfg.n_heads, (uint32_t)T);
                    kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                        d_k, d_dsa_scores, (uint32_t)T, (uint32_t)cfg.n_heads, S);
                } else {
                    dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                    kernels::attn_nope_mqa_q8_d256_kernel<<<ag, 256u, 0, stream>>>(
                        d_k, d_q, mtp_kv_k_q8, mtp_kv_k_s, mtp_kv_v_q8, mtp_kv_v_s, sel_ptr,
                        (uint32_t)T, (uint32_t)start_mtp_pos, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                        (uint32_t)cfg.dsa_top_k);
                }
            } else if (T >= 64 && cfg.head_dim == 256 && sel_ptr == nullptr && mpos_dev == nullptr) {
                dim3 ag((uint32_t)cfg.n_heads, (uint32_t)((T + 15) / 16));
                kernels::attn_nope_mqa_fp16_wmma_prefill_kernel<<<ag, 128u, 0, stream>>>(
                    d_k, d_q, mtp_kv_k, mtp_kv_v,
                    (uint32_t)T, (uint32_t)start_mtp_pos, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads);
            } else if (cfg.head_dim == 256 && T <= 4) {
                const uint32_t S = (T == 1) ? 16u : 8u;
                dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T, S);
                kernels::attn_nope_mqa_fp16_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
                    d_dsa_scores, d_q, mtp_kv_k, mtp_kv_v, sel_ptr,
                    (uint32_t)T, (uint32_t)start_mtp_pos, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                    (uint32_t)cfg.dsa_top_k, S);
                dim3 rg((uint32_t)cfg.n_heads, (uint32_t)T);
                kernels::attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(
                    d_k, d_dsa_scores, (uint32_t)T, (uint32_t)cfg.n_heads, S);
            } else if (cfg.head_dim == 256) {
                dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                kernels::attn_nope_mqa_fp16_d256_kernel<<<ag, 256u, 0, stream>>>(
                    d_k, d_q, mtp_kv_k, mtp_kv_v, sel_ptr,
                    (uint32_t)T, (uint32_t)start_mtp_pos, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                    (uint32_t)cfg.dsa_top_k);
            } else {
                dim3 ag((uint32_t)cfg.n_heads, (uint32_t)T);
                kernels::attn_nope_mqa_fp16_kernel<<<ag, (uint32_t)cfg.head_dim, 0, stream>>>(
                    d_k, d_q, mtp_kv_k, mtp_kv_v, sel_ptr,
                    (uint32_t)T, (uint32_t)start_mtp_pos, mpos_dev, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads,
                    (uint32_t)cfg.head_dim, (uint32_t)cfg.dsa_top_k);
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
                kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                    d_sx, d_mtp_res, mtp.ffn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
                if (!linear_fp16(d_ffn_h, mtp.sh_w1, d_sx, T, FE, E, err)) return false;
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
                dim3 ug((uint32_t)((FE + 15) / 16), (uint32_t)(T * K));
                kernels::mxfp4_moe_up_sqrelu_kernel<<<ug, 128, 0, stream>>>(
                    reinterpret_cast<__half*>(d_moe_h), d_latent, d_top_slot, d_expert_cache,
                    (uint32_t)T, (uint32_t)K, (uint32_t)LD, (uint32_t)FE,
                    w1_row_bytes, expert_bytes, cfg.sqrelu_clamp_scale, opts.mxfp4_split_half, mxfp4_soa_enabled);
                dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_kernel<<<dg, 320, 0, stream>>>(
                    d_routed_lat, reinterpret_cast<const __half*>(d_moe_h), d_top_slot, d_top_w, d_expert_cache,
                    (uint32_t)T, (uint32_t)K, (uint32_t)FE, (uint32_t)LD,
                    w1_bytes, w2_row_bytes, expert_bytes, opts.mxfp4_split_half, mxfp4_soa_enabled);
            }
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
                d_sx, d_mtp_res, mtp.ffn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            if (!linear_fp16(d_ffn_h, mtp.sh_w1, d_sx, T, FE, E, err)) return false;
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

        kernels::rmsnorm_kernel<<<(uint32_t)T, 256, 0, stream>>>(
            d_routed_lat_n, d_routed_lat, mtp.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps);
        if (!linear_fp16(d_u, mtp.up_proj, d_routed_lat_n, T, E, LD, err)) return false;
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
            if (d_lm_head_i8 && (E & 15) == 0) {
                kernels::int8_gemv_kernel<<<(uint32_t)((cfg.vocab_size + 7) / 8), 128, 0, stream>>>(
                    d_logits, d_lm_head_i8, d_lm_head_scale, d_x, (uint32_t)cfg.vocab_size, (uint32_t)E);
            } else {
                if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) return false;
            }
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
                if (d_lm_head_i8 && (E & 15) == 0) {
                    kernels::int8_gemv_kernel<<<(uint32_t)((cfg.vocab_size + 7) / 8), 128, 0, stream>>>(
                        d_logits, d_lm_head_i8, d_lm_head_scale, d_x, (uint32_t)cfg.vocab_size, (uint32_t)E);
                } else {
                    if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) return false;
                }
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
            if (!chunked_vocab) {
                if (d_lm_head_i8 && (E & 15) == 0) {
                    kernels::int8_gemv_kernel<<<(uint32_t)((cfg.vocab_size + 7) / 8), 128, 0, stream>>>(
                        d_logits, d_lm_head_i8, d_lm_head_scale, d_x, (uint32_t)cfg.vocab_size, (uint32_t)E);
                } else {
                    if (!linear_fp16(d_logits, d_lm_head, d_x, 1, cfg.vocab_size, E, err)) return false;
                }
                kernels::argmax_conf_f32_kernel<<<1u, 1024u, 0, stream>>>(
                    d_draft_sample, d_logits, (uint32_t)cfg.vocab_size);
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
        std::vector<float> patches;
        int gh = 0, gw = 0;
        if (!pixtral_preprocess_image(image_path, cfg, patches, gh, gw, err)) return false;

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

        // Temporary GPU workspace (freed on exit so 0 persistent VRAM overhead)
        std::vector<void*> tmp_ptrs;
        auto tmp_alloc = [&](auto*& p, size_t cnt) -> bool {
            void* raw = nullptr;
            cudaError_t e = cudaMalloc(&raw, cnt * sizeof(*p));
            if (e != cudaSuccess) { err = std::string("vision cudaMalloc failed: ") + cudaGetErrorString(e); return false; }
            tmp_ptrs.push_back(raw);
            p = static_cast<std::remove_reference_t<decltype(p)>>(raw);
            return true;
        };
        auto cleanup = [&]() { for (void* p : tmp_ptrs) cudaFree(p); };

        float *d_patches = nullptr, *d_vx = nullptr, *d_vh = nullptr;
        float *d_vq = nullptr, *d_vk = nullptr, *d_vv = nullptr, *d_vo = nullptr;
        float *d_vw1 = nullptr, *d_vw3 = nullptr;
        float *d_vcat = nullptr, *d_vm = nullptr, *d_va = nullptr, *d_vout = nullptr;
        __half *d_vf16 = nullptr;
        __half *d_v_wstage = nullptr;
        float *d_v_nstage = nullptr;
        const bool vis_stream = (opts.vision_ondemand && !vision_in_vram);
        const size_t max_w_elems = std::max({(size_t)VF * VD, (size_t)VD * (4 * VD), (size_t)E * E});

        bool ok = tmp_alloc(d_patches, (size_t)N * PD) &&
                  tmp_alloc(d_vx, (size_t)N * VD) &&
                  tmp_alloc(d_vh, (size_t)N * VD) &&
                  tmp_alloc(d_vq, (size_t)N * VD) &&
                  tmp_alloc(d_vk, (size_t)N * VD) &&
                  tmp_alloc(d_vv, (size_t)N * VD) &&
                  tmp_alloc(d_vo, (size_t)N * VD) &&
                  tmp_alloc(d_vw1, (size_t)N * VF) &&
                  tmp_alloc(d_vw3, (size_t)N * VF) &&
                  tmp_alloc(d_vcat, (size_t)Nm * (4 * VD)) &&
                  tmp_alloc(d_vm, (size_t)Nm * VD) &&
                  tmp_alloc(d_va, (size_t)Nm * E) &&
                  tmp_alloc(d_vout, (size_t)Nm * E) &&
                  tmp_alloc(d_vf16, std::max((size_t)N * VF, (size_t)Nm * (4 * VD))) &&
                  (!vis_stream || (tmp_alloc(d_v_wstage, max_w_elems) && tmp_alloc(d_v_nstage, (size_t)VD)));
        if (!ok) { cleanup(); return false; }

        auto vis_norm_ptr = [&](const float* p) -> const float* {
            if (!vis_stream) return p;
            cudaMemcpyAsync(d_v_nstage, p, (size_t)VD * sizeof(float), cudaMemcpyHostToDevice, stream);
            return d_v_nstage;
        };

        auto vis_gemm = [&](float* dst, const __half* W, const float* src, int rows, int out_d, int in_d) -> bool {
            const __half* W_dev = W;
            if (vis_stream) {
                M5_CUDA_CHECK(cudaMemcpyAsync(d_v_wstage, W, (size_t)out_d * (size_t)in_d * sizeof(__half),
                                              cudaMemcpyHostToDevice, stream));
                W_dev = d_v_wstage;
            }
            size_t n_in = (size_t)rows * (size_t)in_d;
            kernels::f32_to_f16_kernel<<<(uint32_t)((n_in + 255) / 256), 256, 0, stream>>>(d_vf16, src, n_in);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t s = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                out_d, rows, in_d,
                &alpha,
                W_dev, CUDA_R_16F, in_d,
                d_vf16, CUDA_R_16F, in_d,
                &beta,
                dst, CUDA_R_32F, out_d,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "vision cublasGemmEx failed"; return false; }
            return true;
        };

        auto run_vis = [&]() -> bool {
            M5_CUDA_CHECK(cudaMemcpyAsync(d_patches, patches.data(), (size_t)N * PD * sizeof(float), cudaMemcpyHostToDevice, stream));
            if (!vis_gemm(d_vx, vision.patch_conv, d_patches, N, VD, PD)) return false;
            kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vx, d_vx, vis_norm_ptr(vision.ln_pre), (uint32_t)N, (uint32_t)VD, cfg.norm_eps);

            for (int vl = 0; vl < cfg.vis_layers; ++vl) {
                const auto& lw = vision.layers[(size_t)vl];
                kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vh, d_vx, vis_norm_ptr(lw.attn_norm), (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
                if (!vis_gemm(d_vq, lw.wq, d_vh, N, VD, VD)) return false;
                if (!vis_gemm(d_vk, lw.wk, d_vh, N, VD, VD)) return false;
                if (!vis_gemm(d_vv, lw.wv, d_vh, N, VD, VD)) return false;

                uint32_t total_pairs = (uint32_t)(VH * (VHD / 2));
                dim3 rg((total_pairs + 255) / 256, (uint32_t)N);
                kernels::vis_rope_2d_kernel<<<rg, 256, 0, stream>>>(
                    d_vq, d_vk, (uint32_t)N, (uint32_t)gh, (uint32_t)gw, (uint32_t)VH, (uint32_t)VHD, cfg.vis_rope_theta);

                dim3 ag((uint32_t)VH, (uint32_t)N);
                kernels::vis_attn_fp32_kernel<<<ag, (uint32_t)VHD, 0, stream>>>(
                    d_vo, d_vq, d_vk, d_vv, (uint32_t)N, (uint32_t)VH, (uint32_t)VHD);

                if (!vis_gemm(d_vh, lw.wo, d_vo, N, VD, VD)) return false;
                kernels::add_vec_kernel<<<(uint32_t)(((size_t)N * VD + 255) / 256), 256, 0, stream>>>(d_vx, d_vh, (size_t)N * VD);

                kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vh, d_vx, vis_norm_ptr(lw.ffn_norm), (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
                if (!vis_gemm(d_vw1, lw.w1, d_vh, N, VF, VD)) return false;
                if (!vis_gemm(d_vw3, lw.w3, d_vh, N, VF, VD)) return false;
                kernels::swiglu_kernel<<<(uint32_t)(((size_t)N * VF + 255) / 256), 256, 0, stream>>>(d_vw1, d_vw1, d_vw3, (size_t)N * VF);
                if (!vis_gemm(d_vh, lw.w2, d_vw1, N, VD, VF)) return false;
                kernels::add_vec_kernel<<<(uint32_t)(((size_t)N * VD + 255) / 256), 256, 0, stream>>>(d_vx, d_vh, (size_t)N * VD);
            }

            kernels::rmsnorm_kernel<<<(uint32_t)N, 256, 0, stream>>>(d_vx, d_vx, vis_norm_ptr(vision.pre_proj_norm), (uint32_t)N, (uint32_t)VD, cfg.norm_eps);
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
        cleanup();
        if (res) { out_hm = hm; out_wm = wm; }
        return res;
    }

    int rebalance_expert_cache() {
        if (n_stages > 1 || vram_slots <= 0 || ram_slots <= 0) return 0;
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
        for (int idx = 0; idx < total; ++idx) {
            int m = idx / NE, e = idx % NE;
            bool in_vram = h_slot_of[(size_t)m][(size_t)e] >= 0;
            if (want_vram[(size_t)idx] && !in_vram) to_promote.push_back(idx);
            else if (!want_vram[(size_t)idx] && in_vram) to_evict.push_back(idx);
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

    // Prompt-adaptive large prefill slab (Issue #18): {1024, 4096, 8192} via Phase-Split VRAM elasticity.
    // On 2-GPU P2P Layer-Split (#53), keep 1024-tok GPipe micro-batches so GPU 0 and GPU 1 execute concurrently!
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
        int chunk = (int)std::min<size_t>((size_t)impl_->max_batch_T, tokens.size() - off);
        bool last = (off + (size_t)chunk == tokens.size());
        if (!impl_->forward_chunk(tokens.data() + off, chunk, last, last ? &logits_out : nullptr, err,
                                  nullptr, 0, nullptr, false, false, nullptr, do_mtp)) {
            ok = false;
            break;
        }
        const bool want_ckpt = (!last && impl_->pos - impl_->last_ckpt_pos >= Impl::kPrefixCkptInterval);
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
                    cudaError_t copy_err = cudaMemcpyAsync(impl_->d_mtp_h, impl_->d_mtp_h + (size_t)(chunk - 1) * E,
                                                           (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    if (copy_err != cudaSuccess) {
                        err = std::string("MTP hidden copy failed: ") + cudaGetErrorString(copy_err);
                        ok = false;
                        break;
                    }
                }
                std::string snap_err;
                impl_->append_prefix_checkpoint(snap_err, true);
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
                    cudaError_t copy_err = cudaMemcpyAsync(impl_->d_mtp_h, impl_->d_mtp_h + (size_t)(chunk - 1) * E,
                                                           (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl_->stream);
                    if (copy_err != cudaSuccess) {
                        err = std::string("MTP hidden copy failed: ") + cudaGetErrorString(copy_err);
                        ok = false;
                        break;
                    }
                }
            }
        } else if (want_ckpt) {
            std::string snap_err;
            impl_->append_prefix_checkpoint(snap_err, true);
        }
        off += (size_t)chunk;
    }

    if (impl_->ckpt_pending) {
        std::string snap_err;
        impl_->flush_pending_checkpoint(snap_err);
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
    return true;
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
                cudaMemcpyAsync(impl->d_argmax, impl->h_argmax_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream);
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
        cudaMemcpyAsync(impl->d_argmax, impl->h_argmax_pin, sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream);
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

    while (emitted < params.max_tokens) {
        if (impl->stop_requested.load(std::memory_order_relaxed)) break;
        if (impl->pos + 1 > impl->opts.max_ctx) break;
        int rem = params.max_tokens - emitted;
        int D = std::min(max_D, rem - 1);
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
                cudaMemcpyAsync(impl->d_mtp_h, impl->d_mtp_h_next, (size_t)E * sizeof(float),
                                cudaMemcpyDeviceToDevice, impl->stream);
                d_in_tok = draft_toks[(size_t)d];
            }
        }

        // 2. Verify [cur_tok, draft_0 .. draft_{D_actual-1}] in 1 batched main-model pass with GDP snapshots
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

        // 4. Rollback pos + GDP state if partial rejection, and set d_mtp_h to h_main[n_accept] (already done on GPU if used_gpu_verify!)
        impl->pos = pos_before + n_accept + 1;
        impl->pos_pub.store(impl->pos, std::memory_order_relaxed);
        impl->mtp_pos = impl->pos - 1;
        if (n_accept < D_actual) {
            if (!impl->restore_gdp_snapshot(n_accept, err)) return false;
        }
        if (!used_gpu_verify && n_accept > 0) {
            M5_CUDA_CHECK(cudaMemcpyAsync(impl->d_mtp_h, impl->d_mtp_h + (size_t)n_accept * E,
                                          (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, impl->stream));
        }

        auto t1 = std::chrono::steady_clock::now();
        impl->add_decode_stats(std::chrono::duration<double, std::milli>(t1 - t0).count(), n_accept + 1);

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

    // Multi-checkpoint Prefix Cache Reuse: find the longest common prefix with cached tokens
    // and restore the highest GDP+MTP checkpoint <= lcp (so even branched/identical/partial-match prompts hit!).
    size_t reuse = 0;
    size_t lcp = 0;
    if (impl_->prefix_valid && !impl_->prefix_ckpts.empty() && ids.size() > 1) {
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
    } else {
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
    if (ids.size() >= 16) {
        impl_->prefix_tokens = ids;
        impl_->prefix_valid = true;
        std::string snap_err;
        impl_->append_prefix_checkpoint(snap_err);
    }
    return run_decode_loop(logits, params, on_token, err);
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
Mistral5Stats Mistral5Engine::stats() const {
    Mistral5Stats out;
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        out = impl_->stats;
    }
    if (impl_->opts.enable_gpu_verify || impl_->opts.use_scaled_f16) {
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

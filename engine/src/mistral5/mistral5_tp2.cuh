#pragma once
// Exact 2-GPU Tensor Parallel (TP=2) + Split-KV (pos % 2 == rank) Engine for Mistral 5 (NemoChonk 95B-A7B)
// Issues #67 (MoE FE=2048/2048 + LD=768 FP32 AllReduce + Dense FFN),
//        #68 (GDP 32L 12/12 v_heads + TP Prefix Cache),
//        #69 (MQA+DSA 8L & MTP 1L Split-KV + exact LSE merge + dual-GPU CUDA Graphs),
//        #70 (Prefill Dual-Microbatch Ping-Pong T=512 A/B communication overlap).
// Zero accuracy degradation: 100% exact FP32/FP16 AllReduce, exact global Top-2048 DSA, exact LSE merge, exact FP16 target LMHead.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::mistral5 {

struct Tp2Rank {
    int rank = 0;
    int gpu_id = 0;
    int sm_count = 80;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_mqa_ready = nullptr;
    cudaEvent_t ev_mqa_copied = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> gpu_allocs;
    size_t total_alloc_bytes = 0;

    // Weights (all 44 blocks + MTP + final norm + half LMHead)
    std::vector<BlockWeights> blocks;
    MtpWeights mtp{};
    float* d_wr_readout = nullptr;      // [WR]
    float* d_final_norm = nullptr;      // [E]
    __half* d_lm_head = nullptr;        // [V_loc, E] exact FP16
    int v_offset = 0;
    int v_loc = 0;

    // MXFP4 half-experts (FE_loc = FE/2 = 2048, all 14848 experts 100% VRAM resident = 23.11 GiB/GPU)
    uint8_t* d_expert_cache = nullptr;
    int32_t* d_slot_of = nullptr;       // [n_moe_total * NE]

    // GDP live state + 4-slot verify snapshots (half heads = 12 v_heads -> 15.10 MiB/GPU)
    float* gdp_live_base = nullptr;
    float* gdp_snap_base = nullptr;
    size_t gdp_live_total = 0;
    std::vector<float*> gdp_S, gdp_q_hist, gdp_k_hist, gdp_v_hist;

    // Split-KV Q8_0 caches (pos % 2 == rank -> max_ctx_loc = (max_ctx + 1) / 2 -> 3.05 GiB/GPU at 1M ctx!)
    // Indices 0..n_attn-1 = main MQA layers, index n_attn = MTP MQA layer
    std::vector<int8_t*> kv_k_q8, kv_v_q8, dsa_k_q8;
    std::vector<__half*> kv_k_s, kv_v_s, dsa_k_s;

    // Work buffers (sized for kTpBatchT = 1024; *_mb[0] aliases d_* for zero-overhead Decode/Graph, *_mb[1] enables Ping-Pong #70)
    float* d_R = nullptr;               // [T, WR, E]
    float* d_x = nullptr;               // [T, E]
    float* d_rx = nullptr;              // [T, E]
    float* d_sx = nullptr;              // [T, E]
    float* d_u = nullptr;               // [T, E]
    float* d_u2 = nullptr;              // [T, E]
    float* d_R_mb[2] = {nullptr, nullptr};
    float* d_x_mb[2] = {nullptr, nullptr};
    float* d_rx_mb[2] = {nullptr, nullptr};
    float* d_sx_mb[2] = {nullptr, nullptr};
    float* d_u_mb[2] = {nullptr, nullptr};
    float* d_u2_mb[2] = {nullptr, nullptr};
    float* d_routed_lat_mb[2] = {nullptr, nullptr};
    float* d_q = nullptr;               // [T, max(Q_DIM, QK_DIM_loc)]
    float* d_k = nullptr;               // [T, NH * QK_DIM_loc]
    float* d_v = nullptr;               // [T, NH * V_DIM_loc]
    float* d_qc = nullptr;              // [T, QK_DIM_loc]
    float* d_kc = nullptr;              // [T, NH * QK_DIM_loc]
    float* d_vc = nullptr;              // [T, NH * V_DIM_loc]
    float* d_dec = nullptr;             // [T, VH_loc]
    float* d_beta = nullptr;            // [T, NH * VH_loc]
    float* d_gate = nullptr;            // [T, V_DIM_loc]
    float* d_gdp_o = nullptr;           // [T, V_DIM_loc]
    float* d_gdp_on = nullptr;          // [T, V_DIM_loc]

    // Split-KV DSA + LSE buffers
    float* d_idx_qn = nullptr;          // [T, E]
    float* d_idx_qi = nullptr;          // [T, IH * ID]
    float* d_idx_k_tmp = nullptr;       // [T, ID]
    float* d_idx_wi = nullptr;          // [T, IH]
    __half* d_dsa_scores = nullptr;     // [dsa_batch, max_ctx_loc]
    int32_t* d_dsa_my_slots = nullptr;  // [T, K_top]
    __half* d_dsa_my_scores = nullptr;  // [T, K_top]
    __half* d_dsa_peer_scores = nullptr;// [T, K_top]
    int32_t* d_dsa_sel = nullptr;       // [T, K_top]
    int32_t* d_dsa_cnt = nullptr;       // [T]
    float* d_attn_o_loc = nullptr;      // [T, 16, 256]
    float* d_attn_m_loc = nullptr;      // [T, 16]
    float* d_attn_l_loc = nullptr;      // [T, 16]
    float* d_attn_peer = nullptr;       // contiguous peer pack [O: T*8*256][m: T*8][l: T*8]
    float* d_attn_o_merged = nullptr;   // [4, 8, 256] FP32 merge for T<=4 GEMV paths only

    // MoE + Dense FFN buffers
    float* d_ffn_h = nullptr;           // [T, max(FFN_H_loc, FE_loc)]
    float* d_router_logits = nullptr;   // [T, NE]
    int32_t* d_top_idx = nullptr;       // [T, K]
    int32_t* d_top_slot = nullptr;      // [T, K]
    float* d_top_w = nullptr;           // [T, K]
    float* d_latent = nullptr;          // [T, LD]
    float* d_routed_lat = nullptr;      // [T, LD]
    float* d_routed_lat_n = nullptr;    // [T, LD]
    __half* d_x_f16 = nullptr;          // [T, max(E, Q_DIM, FFN_H_loc, 2*E)]
    __half* d_moe_x_f16 = nullptr;      // [T * K, LD]
    __half* d_moe_h_f16 = nullptr;      // [T * K, FE_loc]
    float* d_moe_y_f32 = nullptr;       // [T * K, LD]
    int32_t* d_moe_tok_idx = nullptr;   // [T * K]
    float* d_moe_tok_w = nullptr;       // [T * K]
    int32_t* d_moe_pair_dst = nullptr;  // [T * K]
    int32_t* d_gpu_moe_cursors = nullptr;// [4 * NE]
    int32_t* d_gpu_moe_tile_cnts = nullptr; // [6]: w1_16, w1_32, w2_16, w2_32, w1_64, w2_64
    kernels::MoETile* d_moe_tiles[4] = {nullptr, nullptr, nullptr, nullptr};

    // MTP + LMHead + pos
    float* d_mtp_h = nullptr;           // [T, E]
    float* d_mtp_h_next = nullptr;      // [E]
    uint16_t* d_mtp_emb = nullptr;      // [T, E]
    float* d_mtp_cat = nullptr;         // [T, 2 * E]
    float* d_mtp_res = nullptr;         // [T, E]
    uint16_t* d_emb_u16 = nullptr;      // [T, E]
    float* d_logits = nullptr;          // [4, V_loc]
    int32_t* d_argmax = nullptr;        // [4]
    float* d_argmax_v = nullptr;        // [4]
    float* d_argmax_se = nullptr;       // [4] softmax sum_exp
    int32_t* d_pos = nullptr;           // [1]

    // CUDA Graph execs for T=1..4 Decode/Verify + T=1 MTP Draft
    cudaGraphExec_t dec_graph[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    bool dec_graph_dsa[5] = {};
    int dec_graph_flags[5] = {};
    cudaGraphExec_t mtp_graph = nullptr;
    bool mtp_graph_dsa = false;
    bool mtp_graph_hnext = false;
    int mtp_graph_h_off = -1;

    template <typename T>
    bool alloc(T*& ptr, size_t count, std::string& err, bool zero = false) {
        cudaError_t ce = cudaSetDevice(gpu_id);
        if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        void* p = nullptr;
        ce = cudaMalloc(&p, count * sizeof(T));
        if (ce != cudaSuccess) {
            err = "TP2 gpu " + std::to_string(gpu_id) + " cudaMalloc(" +
                  std::to_string(count * sizeof(T)) + ") failed: " + cudaGetErrorString(ce);
            return false;
        }
        if (zero) {
            ce = cudaMemset(p, 0, count * sizeof(T));
            if (ce != cudaSuccess) { cudaFree(p); err = cudaGetErrorString(ce); return false; }
        }
        gpu_allocs.push_back(p);
        total_alloc_bytes += count * sizeof(T);
        ptr = static_cast<T*>(p);
        return true;
    }

    void destroy() {
        cudaSetDevice(gpu_id);
        for (int i = 0; i < 5; ++i) {
            if (dec_graph[i]) { cudaGraphExecDestroy(dec_graph[i]); dec_graph[i] = nullptr; }
        }
        if (mtp_graph) { cudaGraphExecDestroy(mtp_graph); mtp_graph = nullptr; }
        for (void* p : gpu_allocs) if (p) cudaFree(p);
        gpu_allocs.clear();
        total_alloc_bytes = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (ev_mqa_ready) { cudaEventDestroy(ev_mqa_ready); ev_mqa_ready = nullptr; }
        if (ev_mqa_copied) { cudaEventDestroy(ev_mqa_copied); ev_mqa_copied = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct Tp2Runner {
    static constexpr int kTpBatchT = 1024;      // Micro-batch T=1024 (2x1024=2048 Ping-Pong Prefill #70)
    static constexpr int kMaxMoETiles = 32768;
    static constexpr int kMoeTileCntSlots = 6;  // w1_16,w1_32,w2_16,w2_32,w1_64,w2_64 (#112)
    static constexpr int kDsaBatch = 16;
    // Split-K=8 decode partials (part_o/part_m/part_l) are carved out of d_dsa_scores for T<=4.
    static constexpr size_t kSplitKPartFloats = (size_t)4 * 16 * 8 * (256 + 2);

    Mistral5Config cfg{};
    Mistral5Options opts{};
    Tp2Rank r[2];
    P2PAllReduceCtx p2p;

    // Shared host embedding table (owned by Impl, pointer borrowed)
    const uint16_t* h_tok_embd = nullptr;
    bool tok_embd_is_f16 = false;
    uint16_t* h_emb_pin[2] = {nullptr, nullptr}; // pinned [kTpBatchT * E]
    uint16_t* h_mtp_emb_pin = nullptr;           // pinned [kTpBatchT * E] dedicated to MTP H2D
    cudaEvent_t ev_emb_done[3][2] = {};          // [0/1=main micro-batches, 2=MTP][rank] H2D complete
    bool emb_buf_busy[3] = {false, false, false};
    // Issue #178: reusable pinned logits staging for stochastic MTP/verify D2H (T tokens per rank).
    float* h_logits_pin[2] = {nullptr, nullptr};
    size_t h_logits_pin_toks = 0;

    // Derived TP=2 local dimensions
    int E = 0, WR = 0, NE = 0, K = 0, LD = 0, FE = 0, FE_loc = 0, FD = 0, FD_loc = 0;
    int VH_loc = 0, QKH_loc = 0, NH = 0, QK_DIM_loc = 0, V_DIM_loc = 0;
    int Q_DIM = 0, KV_DIM = 0, IH = 0, ID = 0, max_ctx_loc = 0;
    int n_moe_total = 0;
    int moe_tile_cap = 0;                       // per-table MoETile capacity on each TP2 rank
    bool moe_m64_enabled = false;               // opt-in STRATA_TP2_MOE_M64=1 (#112; default M16/M32)
    size_t w1_bytes_loc = 0, w2_bytes_loc = 0, expert_bytes_loc = 0;
    size_t w1_bytes_full = 0, w2_row_bytes_full = 0, expert_bytes_full = 0;

    int pos = 0;
    int mtp_pos = 0;
    bool initialized = false;
    // Per-GPU memory accounting exposed to Mistral5Stats / verbose Memory plan (#177)
    size_t mem_expert_bytes_per_gpu = 0;
    size_t mem_kv_state_bytes_per_gpu = 0;
    size_t mem_dense_workspace_bytes_per_gpu = 0;
    size_t mem_total_bytes_per_gpu = 0;
    int total_experts_loaded = 0;

    ~Tp2Runner() { destroy(); }

    void destroy() {
        p2p.destroy();
        for (int rk = 0; rk < 2; ++rk) {
            for (int m = 0; m < 3; ++m) {
                if (ev_emb_done[m][rk]) {
                    cudaSetDevice(r[rk].gpu_id);
                    cudaEventDestroy(ev_emb_done[m][rk]);
                    ev_emb_done[m][rk] = nullptr;
                }
            }
        }
        for (int m = 0; m < 3; ++m) emb_buf_busy[m] = false;
        for (int i = 0; i < 2; ++i) {
            if (h_emb_pin[i]) { cudaFreeHost(h_emb_pin[i]); h_emb_pin[i] = nullptr; }
            if (h_logits_pin[i]) { cudaFreeHost(h_logits_pin[i]); h_logits_pin[i] = nullptr; }
            r[i].destroy();
        }
        h_logits_pin_toks = 0;
        if (h_mtp_emb_pin) { cudaFreeHost(h_mtp_emb_pin); h_mtp_emb_pin = nullptr; }
        moe_tile_cap = 0;
        moe_m64_enabled = false;
        initialized = false;
    }

    bool wait_emb_host_buf(int m, std::string& err) {
        if (!emb_buf_busy[m]) return true;
        for (int rk = 0; rk < 2; ++rk) {
            cudaSetDevice(r[rk].gpu_id);
            cudaError_t ce = cudaEventSynchronize(ev_emb_done[m][rk]);
            if (ce != cudaSuccess) {
                err = std::string("TP2 emb H2D wait failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        emb_buf_busy[m] = false;
        return true;
    }

    bool signal_emb_host_buf_rank(int m, int rk, std::string& err) {
        cudaSetDevice(r[rk].gpu_id);
        cudaError_t ce = cudaEventRecord(ev_emb_done[m][rk], r[rk].stream);
        if (ce != cudaSuccess) {
            err = std::string("TP2 emb H2D event record failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // ---- GGUF tensor sharding helpers (100% exact FP16/FP32) ----
    bool read_gguf_f16(GgufReader& gguf, const std::string& key, size_t elems,
                       std::vector<uint16_t>& scratch, std::string& err) {
        if (scratch.size() < elems) scratch.resize(elems);
        const GgufTensorEntry* ge = gguf.find(key);
        if (!ge) { err = "TP2 missing GGUF tensor: " + key; return false; }
        if (ge->ggml_type == 1) {
            if (ge->nbytes != elems * 2) { err = "TP2 size mismatch (F16): " + key; return false; }
            if (!gguf.read_tensor(*ge, scratch.data())) { err = "TP2 read failed: " + key; return false; }
        } else if (ge->ggml_type == 0) {
            if (ge->nbytes != elems * 4) { err = "TP2 size mismatch (F32): " + key; return false; }
            std::vector<float> tmp(elems);
            if (!gguf.read_tensor(*ge, tmp.data())) { err = "TP2 read failed: " + key; return false; }
            for (size_t i = 0; i < elems; ++i) scratch[i] = f32_to_f16(tmp[i]);
        } else if (ge->ggml_type == 30) {
            if (ge->nbytes != elems * 2) { err = "TP2 size mismatch (BF16): " + key; return false; }
            if (!gguf.read_tensor(*ge, scratch.data())) { err = "TP2 read failed: " + key; return false; }
            for (size_t i = 0; i < elems; ++i) scratch[i] = f32_to_f16(bf16_to_f32(scratch[i]));
        } else {
            err = "TP2 unsupported GGUF type for " + key; return false;
        }
        return true;
    }

    bool read_gguf_f32(GgufReader& gguf, const std::string& key, size_t elems,
                       std::vector<float>& scratch, std::string& err) {
        if (scratch.size() < elems) scratch.resize(elems);
        const GgufTensorEntry* ge = gguf.find(key);
        if (!ge) { err = "TP2 missing GGUF tensor: " + key; return false; }
        if (ge->ggml_type == 0) {
            if (ge->nbytes != elems * 4) { err = "TP2 size mismatch (F32): " + key; return false; }
            if (!gguf.read_tensor(*ge, scratch.data())) { err = "TP2 read failed: " + key; return false; }
        } else if (ge->ggml_type == 1) {
            if (ge->nbytes != elems * 2) { err = "TP2 size mismatch (F16): " + key; return false; }
            std::vector<uint16_t> tmp(elems);
            if (!gguf.read_tensor(*ge, tmp.data())) { err = "TP2 read failed: " + key; return false; }
            for (size_t i = 0; i < elems; ++i) scratch[i] = __half2float(*reinterpret_cast<const __half*>(&tmp[i]));
        } else if (ge->ggml_type == 30) {
            if (ge->nbytes != elems * 2) { err = "TP2 size mismatch (BF16): " + key; return false; }
            std::vector<uint16_t> tmp(elems);
            if (!gguf.read_tensor(*ge, tmp.data())) { err = "TP2 read failed: " + key; return false; }
            for (size_t i = 0; i < elems; ++i) scratch[i] = bf16_to_f32(tmp[i]);
        } else {
            err = "TP2 unsupported GGUF type for f32 " + key; return false;
        }
        return true;
    }

    bool upload_f16_rep(GgufReader& gguf, const std::string& key, __half*& p0, __half*& p1,
                        size_t elems, std::vector<uint16_t>& sc, std::string& err) {
        if (!read_gguf_f16(gguf, key, elems, sc, err)) return false;
        if (!r[0].alloc(p0, elems, err) || !r[1].alloc(p1, elems, err)) return false;
        cudaSetDevice(r[0].gpu_id);
        if (cudaMemcpy(p0, sc.data(), elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 rep0"; return false; }
        cudaSetDevice(r[1].gpu_id);
        if (cudaMemcpy(p1, sc.data(), elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 rep1"; return false; }
        return true;
    }

    bool upload_f16_rows(GgufReader& gguf, const std::string& key, __half*& p0, __half*& p1,
                         size_t rows, size_t cols, std::vector<uint16_t>& sc, std::string& err) {
        if (!read_gguf_f16(gguf, key, rows * cols, sc, err)) return false;
        const size_t half = (rows / 2) * cols;
        if (!r[0].alloc(p0, half, err) || !r[1].alloc(p1, half, err)) return false;
        cudaSetDevice(r[0].gpu_id);
        if (cudaMemcpy(p0, sc.data(), half * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 row0"; return false; }
        cudaSetDevice(r[1].gpu_id);
        if (cudaMemcpy(p1, sc.data() + half, half * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 row1"; return false; }
        return true;
    }

    bool upload_f16_cols(GgufReader& gguf, const std::string& key, __half*& p0, __half*& p1,
                         size_t rows, size_t cols, std::vector<uint16_t>& sc, std::string& err) {
        if (!read_gguf_f16(gguf, key, rows * cols, sc, err)) return false;
        const size_t c2 = cols / 2;
        std::vector<uint16_t> h0(rows * c2), h1(rows * c2);
        for (size_t i = 0; i < rows; ++i) {
            std::memcpy(h0.data() + i * c2, sc.data() + i * cols, c2 * 2);
            std::memcpy(h1.data() + i * c2, sc.data() + i * cols + c2, c2 * 2);
        }
        if (!r[0].alloc(p0, rows * c2, err) || !r[1].alloc(p1, rows * c2, err)) return false;
        cudaSetDevice(r[0].gpu_id);
        if (cudaMemcpy(p0, h0.data(), rows * c2 * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 col0"; return false; }
        cudaSetDevice(r[1].gpu_id);
        if (cudaMemcpy(p1, h1.data(), rows * c2 * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f16 col1"; return false; }
        return true;
    }

    bool upload_f32_rep(GgufReader& gguf, const std::string& key, float*& p0, float*& p1,
                        size_t elems, std::vector<float>& sc, std::string& err) {
        if (!read_gguf_f32(gguf, key, elems, sc, err)) return false;
        if (!r[0].alloc(p0, elems, err) || !r[1].alloc(p1, elems, err)) return false;
        cudaSetDevice(r[0].gpu_id);
        if (cudaMemcpy(p0, sc.data(), elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f32 rep0"; return false; }
        cudaSetDevice(r[1].gpu_id);
        if (cudaMemcpy(p1, sc.data(), elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f32 rep1"; return false; }
        return true;
    }

    bool upload_f32_rows(GgufReader& gguf, const std::string& key, float*& p0, float*& p1,
                         size_t rows, size_t cols, std::vector<float>& sc, std::string& err) {
        if (!read_gguf_f32(gguf, key, rows * cols, sc, err)) return false;
        const size_t half = (rows / 2) * cols;
        if (!r[0].alloc(p0, half, err) || !r[1].alloc(p1, half, err)) return false;
        cudaSetDevice(r[0].gpu_id);
        if (cudaMemcpy(p0, sc.data(), half * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f32 row0"; return false; }
        cudaSetDevice(r[1].gpu_id);
        if (cudaMemcpy(p1, sc.data() + half, half * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "H2D f32 row1"; return false; }
        return true;
    }

    bool validate_config(std::string& err) const {
        auto fail = [&](const std::string& msg) {
            err = "unsupported Mistral5 TP=2 config: " + msg;
            return false;
        };
        if (cfg.vocab_size <= 0 || (cfg.vocab_size % 2) != 0)
            return fail("vocab_size must be even (LMHead is row-sharded across 2 GPUs)");
        if ((cfg.gdp_qk_heads % 2) != 0 || (cfg.gdp_v_heads % 2) != 0)
            return fail("gdp_qk_heads and gdp_v_heads must be even (GDP heads are split 50:50)");
        if (cfg.gdp_qk_head_dim != 128 || cfg.gdp_v_head_dim != 64)
            return fail("gdp_qk_head_dim must be 128 and gdp_v_head_dim must be 64");
        if (cfg.gdp_num_householder != 3)
            return fail("gdp_num_householder must be 3");
        if (cfg.hidden_dim <= 0 || (cfg.hidden_dim % 2) != 0)
            return fail("hidden_dim must be even");
        if ((cfg.expert_hidden_dim % 256) != 0)
            return fail("expert_hidden_dim must be a multiple of 256 (TP2 splits FE in half and tiles 128 rows)");
        if (cfg.expert_latent_dim != 768)
            return fail("expert_latent_dim must be 768");
        if (cfg.n_heads != 16 || cfg.head_dim != 256 || cfg.n_kv_heads != 1)
            return fail("n_heads/head_dim/n_kv_heads must be 16/256/1");
        if (cfg.dsa_n_heads != 4 || cfg.dsa_head_dim != 128)
            return fail("dsa_n_heads/dsa_head_dim must be 4/128");
        return true;
    }

    bool load(GgufReader& gguf, const Mistral5Config& c, const Mistral5Options& o,
              const uint16_t* emb_table, bool emb_is_f16, std::string& err) {
        destroy();
        cfg = c;
        opts = o;
        if (opts.enable_gpu_verify) {
            err = "--gpu-verify is not supported with --tp 2";
            return false;
        }
        if (opts.mxfp4_split_half) {
            err = "--split-half is not supported with --tp 2 (TP2 requires OCP interleaved MXFP4 experts)";
            return false;
        }
        if (opts.vram_cache_gb > 0.0) {
            err = "--vram-cache-gb is not supported with --tp 2 (all MXFP4 experts are sharded and stay 100% VRAM-resident)";
            return false;
        }
        if (std::fabs(opts.vram_headroom_gb - 1.5) > 1e-9) {
            std::fprintf(stderr, "[mistral5-tp2] note: --vram-headroom-gb=%.3g is ignored with --tp 2 (all experts stay VRAM-resident; allocation checks free VRAM)\n", opts.vram_headroom_gb);
        }
        if (!validate_config(err)) return false;
        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5-tp2] KV cache: Q8_0%s (FP16 KV is not implemented for --tp 2)\n",
                         opts.kv_q8 ? "" : " [--kv-q8 implied]");
        }
        h_tok_embd = emb_table;
        tok_embd_is_f16 = emb_is_f16;

        E = cfg.dim;
        WR = cfg.wr_count;
        NE = cfg.n_experts;
        K = cfg.top_k;
        LD = cfg.expert_latent_dim;
        FE = cfg.expert_hidden_dim;
        FE_loc = FE / 2; // 2048
        FD = cfg.hidden_dim;
        FD_loc = FD / 2; // 6144
        VH_loc = cfg.gdp_v_heads / 2;   // 12
        QKH_loc = cfg.gdp_qk_heads / 2; // 12
        NH = cfg.gdp_num_householder;   // 3
        QK_DIM_loc = QKH_loc * cfg.gdp_qk_head_dim; // 1536
        V_DIM_loc = VH_loc * cfg.gdp_v_head_dim;    // 768
        Q_DIM = cfg.n_heads * cfg.head_dim;         // 4096
        KV_DIM = cfg.n_kv_heads * cfg.head_dim;     // 256
        IH = cfg.dsa_n_heads;                       // 4
        ID = cfg.dsa_head_dim;                      // 128
        max_ctx_loc = (opts.max_ctx + 1) / 2;

        w1_bytes_full = (size_t)FE * (size_t)(LD / 32) * 17ull;
        w2_row_bytes_full = (size_t)(FE / 32) * 17ull;
        expert_bytes_full = w1_bytes_full + (size_t)LD * w2_row_bytes_full;
        w1_bytes_loc = w1_bytes_full / 2;
        w2_bytes_loc = (size_t)LD * (w2_row_bytes_full / 2);
        expert_bytes_loc = w1_bytes_loc + w2_bytes_loc;

        // Enable P2P & create streams/cuBLAS on GPU 0 and GPU 1
        r[0].rank = 0; r[0].gpu_id = opts.gpu_id;
        r[1].rank = 1; r[1].gpu_id = opts.gpu2_id;
        for (int i = 0; i < 2; ++i) {
            cudaError_t ce = cudaSetDevice(r[i].gpu_id);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            int can = 0;
            cudaDeviceCanAccessPeer(&can, r[i].gpu_id, r[i ^ 1].gpu_id);
            if (!can) { err = "TP=2 requires P2P access between GPUs"; return false; }
            ce = cudaDeviceEnablePeerAccess(r[i ^ 1].gpu_id, 0);
            if (ce != cudaSuccess && ce != cudaErrorPeerAccessAlreadyEnabled) { err = cudaGetErrorString(ce); return false; }
            cudaGetLastError();
            if (cudaStreamCreate(&r[i].stream) != cudaSuccess ||
                cudaStreamCreate(&r[i].copy_stream) != cudaSuccess ||
                cudaEventCreateWithFlags(&r[i].ev_mqa_ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&r[i].ev_mqa_copied, cudaEventDisableTiming) != cudaSuccess ||
                cublasCreate(&r[i].cublas) != CUBLAS_STATUS_SUCCESS) {
                err = "TP2 stream/cublas init failed"; return false;
            }
            cublasSetStream(r[i].cublas, r[i].stream);
            cublasSetMathMode(r[i].cublas, CUBLAS_TENSOR_OP_MATH);
            for (int m = 0; m < 3; ++m) {
                if (cudaEventCreateWithFlags(&ev_emb_done[m][i], cudaEventDisableTiming) != cudaSuccess) {
                    err = "TP2 emb event init failed"; return false;
                }
            }
            cudaFuncSetAttribute(kernels::gdp_chunkwise_wmma_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sizeof(kernels::GdpChunkSmem));
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_kernel<true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }

        // Init P2P AllReduce context: largest payload is T*E (all-reduces), T*LD is smaller.
        // 1024 x 3072 floats = 12 MiB/slot x 2 slots = 24 MiB/GPU (issue #160).
        if (!p2p.init(r[0].gpu_id, r[1].gpu_id, (size_t)kTpBatchT * (size_t)std::max(E, LD), err)) return false;
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc(&h_emb_pin[i], (size_t)kTpBatchT * E * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess) {
                err = "TP2 pinned emb alloc failed"; return false;
            }
        }
        if (cudaHostAlloc(&h_mtp_emb_pin, (size_t)kTpBatchT * E * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess) {
            err = "TP2 pinned MTP emb alloc failed"; return false;
        }

        std::vector<uint16_t> f16_sc;
        std::vector<float> f32_sc;

        // 1. Wide residual readout + Final norm + Row-sharded exact FP16 LMHead (V/2 per GPU)
        if (!upload_f32_rep(gguf, "wide_residual_readout.read_logit", r[0].d_wr_readout, r[1].d_wr_readout, WR, f32_sc, err)) return false;
        if (!upload_f32_rep(gguf, "norm.weight", r[0].d_final_norm, r[1].d_final_norm, E, f32_sc, err)) return false;
        r[0].v_offset = 0; r[0].v_loc = cfg.vocab_size / 2;
        r[1].v_offset = cfg.vocab_size / 2; r[1].v_loc = cfg.vocab_size - r[0].v_loc;
        if (!upload_f16_rows(gguf, "output.weight", r[0].d_lm_head, r[1].d_lm_head, cfg.vocab_size, E, f16_sc, err)) return false;
        {
            const size_t logits_pin_toks = (size_t)std::max(4, 1 + cfg.mtp_depth);
            for (int rk = 0; rk < 2; ++rk) {
                void* raw = nullptr;
                cudaError_t ce = cudaHostAlloc(&raw, logits_pin_toks * (size_t)r[rk].v_loc * sizeof(float), cudaHostAllocDefault);
                if (ce != cudaSuccess) {
                    err = std::string("TP2 pinned logits alloc failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                h_logits_pin[rk] = static_cast<float*>(raw);
            }
            h_logits_pin_toks = logits_pin_toks;
        }

        // 2. All blocks sharded 50:50
        r[0].blocks.resize((int)cfg.blocks.size());
        r[1].blocks.resize((int)cfg.blocks.size());
        for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
            const auto& bs = cfg.blocks[(size_t)bi];
            const std::string lp = "layers." + std::to_string(bs.safetensors_layer);
            auto& b0 = r[0].blocks[(size_t)bi];
            auto& b1 = r[1].blocks[(size_t)bi];

            if (bs.mixer != 0) {
                if (!upload_f32_rep(gguf, lp + ".attention_connection.reader.read_logit", b0.attn_read, b1.attn_read, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention_norm.weight", b0.attn_norm, b1.attn_norm, E, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention_connection.writer.write_logit", b0.attn_write, b1.attn_write, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention_connection.writer.discount.retention_logit", b0.attn_retain, b1.attn_retain, WR, f32_sc, err)) return false;
            }

            if (bs.mixer == 'M') {
                auto& g0 = b0.gdp; auto& g1 = b1.gdp;
                const int QK_FULL = cfg.gdp_qk_heads * cfg.gdp_qk_head_dim;
                const int V_FULL = cfg.gdp_v_heads * cfg.gdp_v_head_dim;
                if (!upload_f16_rows(gguf, lp + ".attention.wq.weight", g0.wq, g1.wq, QK_FULL, E, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".attention.wk.weight", g0.wk, g1.wk, NH * QK_FULL, E, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".attention.wv.weight", g0.wv, g1.wv, NH * V_FULL, E, f16_sc, err)) return false;
                if (!upload_f16_cols(gguf, lp + ".attention.wo.weight", g0.wo, g1.wo, E, V_FULL, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".attention.wo_gate.weight", g0.wo_gate, g1.wo_gate, V_FULL, E, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".attention.w_decay.weight", g0.w_decay, g1.w_decay, cfg.gdp_v_heads, E, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".attention.w_beta.weight", g0.w_beta, g1.w_beta, NH * cfg.gdp_v_heads, E, f16_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.q_conv1d.weight", g0.q_conv, g1.q_conv, QK_FULL, cfg.gdp_conv_kernel, f32_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.k_conv1d.weight", g0.k_conv, g1.k_conv, NH * QK_FULL, cfg.gdp_conv_kernel, f32_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.v_conv1d.weight", g0.v_conv, g1.v_conv, NH * V_FULL, cfg.gdp_conv_kernel, f32_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.decay.A_log", g0.a_log, g1.a_log, cfg.gdp_v_heads, 1, f32_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.decay.dt_bias", g0.dt_bias, g1.dt_bias, cfg.gdp_v_heads, 1, f32_sc, err)) return false;
                if (!upload_f32_rows(gguf, lp + ".attention.o_norm.weight", g0.o_norm, g1.o_norm, V_FULL, 1, f32_sc, err)) return false;
            } else if (bs.mixer == '*') {
                auto& a0 = b0.mqa; auto& a1 = b1.mqa;
                if (!upload_f16_rep(gguf, lp + ".attention.wq.weight", a0.wq, a1.wq, (size_t)Q_DIM * E, f16_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".attention.wk.weight", a0.wk, a1.wk, (size_t)KV_DIM * E, f16_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".attention.wv.weight", a0.wv, a1.wv, (size_t)KV_DIM * E, f16_sc, err)) return false;
                if (!upload_f16_cols(gguf, lp + ".attention.wo.weight", a0.wo, a1.wo, E, Q_DIM, f16_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention.indexer.q_input_norm.weight", a0.idx_q_norm_w, a1.idx_q_norm_w, E, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention.indexer.q_input_norm.bias", a0.idx_q_norm_b, a1.idx_q_norm_b, E, f32_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".attention.indexer.wq_b.weight", a0.idx_wq_b, a1.idx_wq_b, (size_t)(IH * ID) * E, f16_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".attention.indexer.wk.weight", a0.idx_wk, a1.idx_wk, (size_t)ID * E, f16_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention.indexer.k_norm.weight", a0.idx_k_norm_w, a1.idx_k_norm_w, ID, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".attention.indexer.k_norm.bias", a0.idx_k_norm_b, a1.idx_k_norm_b, ID, f32_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".attention.indexer.weights_proj.weight", a0.idx_weights, a1.idx_weights, (size_t)IH * E, f16_sc, err)) return false;
            }

            if (bs.ffn == 'E') {
                auto& m0 = b0.moe; auto& m1 = b1.moe;
                if (!upload_f32_rep(gguf, lp + ".shortcut_moe_reader.read_logit", m0.sc_read, m1.sc_read, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".shortcut_moe_pre_norm.weight", m0.sc_norm, m1.sc_norm, E, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.reader.read_logit", m0.ffn_read, m1.ffn_read, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_norm.weight", m0.ffn_norm, m1.ffn_norm, E, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.writer.write_logit", m0.ffn_write, m1.ffn_write, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.writer.discount.retention_logit", m0.ffn_retain, m1.ffn_retain, WR, f32_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".gate.weight", m0.gate, m1.gate, (size_t)NE * E, f16_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".router_biases", m0.router_bias, m1.router_bias, NE, f32_sc, err)) return false;
                if (!upload_f16_rep(gguf, lp + ".routed_expert_down_proj.weight", m0.down_proj, m1.down_proj, (size_t)LD * E, f16_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".routed_expert_norm.weight", m0.up_norm, m1.up_norm, LD, f32_sc, err)) return false;
                if (!upload_f16_cols(gguf, lp + ".routed_expert_up_proj.weight", m0.up_proj, m1.up_proj, E, LD, f16_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".shared_experts.w1.weight", m0.sh_w1, m1.sh_w1, FE, E, f16_sc, err)) return false;
                if (!upload_f16_cols(gguf, lp + ".shared_experts.w2.weight", m0.sh_w2, m1.sh_w2, E, FE, f16_sc, err)) return false;
            } else if (bs.ffn == '-') {
                auto& f0 = b0.dense_ffn; auto& f1 = b1.dense_ffn;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.reader.read_logit", f0.ffn_read, f1.ffn_read, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_norm.weight", f0.ffn_norm, f1.ffn_norm, E, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.writer.write_logit", f0.ffn_write, f1.ffn_write, WR, f32_sc, err)) return false;
                if (!upload_f32_rep(gguf, lp + ".ffn_connection.writer.discount.retention_logit", f0.ffn_retain, f1.ffn_retain, WR, f32_sc, err)) return false;
                if (!upload_f16_rows(gguf, lp + ".ffn.ffn.w1.weight", f0.w1, f1.w1, FD, E, f16_sc, err)) return false;
                if (!upload_f16_cols(gguf, lp + ".ffn.ffn.w2.weight", f0.w2, f1.w2, E, FD, f16_sc, err)) return false;
            }
        }

        // 3. MTP weights (optional, sharded 50:50)
        bool has_mtp = opts.enable_mtp && (gguf.find("mtp_linear.weight") != nullptr);
        n_moe_total = cfg.n_moe_layers + (has_mtp ? 1 : 0);
        if (has_mtp) {
            const std::string mp = "mtp_layers.0";
            auto& m0 = r[0].mtp; auto& m1 = r[1].mtp;
            m0.loaded = m1.loaded = true;
            m0.moe_idx = m1.moe_idx = cfg.n_moe_layers;
            if (!upload_f32_rep(gguf, "mtp_norm_e.weight", m0.norm_e, m1.norm_e, E, f32_sc, err)) return false;
            if (!upload_f32_rep(gguf, "mtp_norm_h.weight", m0.norm_h, m1.norm_h, E, f32_sc, err)) return false;
            if (!upload_f32_rep(gguf, "mtp_norm.weight", m0.norm_out, m1.norm_out, E, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, "mtp_linear.weight", m0.linear, m1.linear, (size_t)E * (2 * E), f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".attention_norm.weight", m0.attn_norm, m1.attn_norm, E, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.wq.weight", m0.mqa.wq, m1.mqa.wq, (size_t)Q_DIM * E, f16_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.wk.weight", m0.mqa.wk, m1.mqa.wk, (size_t)KV_DIM * E, f16_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.wv.weight", m0.mqa.wv, m1.mqa.wv, (size_t)KV_DIM * E, f16_sc, err)) return false;
            if (!upload_f16_cols(gguf, mp + ".attention.wo.weight", m0.mqa.wo, m1.mqa.wo, E, Q_DIM, f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".attention.indexer.q_input_norm.weight", m0.mqa.idx_q_norm_w, m1.mqa.idx_q_norm_w, E, f32_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".attention.indexer.q_input_norm.bias", m0.mqa.idx_q_norm_b, m1.mqa.idx_q_norm_b, E, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.indexer.wq_b.weight", m0.mqa.idx_wq_b, m1.mqa.idx_wq_b, (size_t)(IH * ID) * E, f16_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.indexer.wk.weight", m0.mqa.idx_wk, m1.mqa.idx_wk, (size_t)ID * E, f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".attention.indexer.k_norm.weight", m0.mqa.idx_k_norm_w, m1.mqa.idx_k_norm_w, ID, f32_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".attention.indexer.k_norm.bias", m0.mqa.idx_k_norm_b, m1.mqa.idx_k_norm_b, ID, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".attention.indexer.weights_proj.weight", m0.mqa.idx_weights, m1.mqa.idx_weights, (size_t)IH * E, f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".shortcut_moe_pre_norm.weight", m0.sc_norm, m1.sc_norm, E, f32_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".ffn_norm.weight", m0.ffn_norm, m1.ffn_norm, E, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".gate.weight", m0.gate, m1.gate, (size_t)NE * E, f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".router_biases", m0.router_bias, m1.router_bias, NE, f32_sc, err)) return false;
            if (!upload_f16_rep(gguf, mp + ".routed_expert_down_proj.weight", m0.down_proj, m1.down_proj, (size_t)LD * E, f16_sc, err)) return false;
            if (!upload_f32_rep(gguf, mp + ".routed_expert_norm.weight", m0.up_norm, m1.up_norm, LD, f32_sc, err)) return false;
            if (!upload_f16_cols(gguf, mp + ".routed_expert_up_proj.weight", m0.up_proj, m1.up_proj, E, LD, f16_sc, err)) return false;
            if (!upload_f16_rows(gguf, mp + ".shared_experts.w1.weight", m0.sh_w1, m1.sh_w1, FE, E, f16_sc, err)) return false;
            if (!upload_f16_cols(gguf, mp + ".shared_experts.w2.weight", m0.sh_w2, m1.sh_w2, E, FE, f16_sc, err)) return false;
        }

        // 4. Allocate GDP states (half heads = 15.10 MiB/GPU) + Split-KV Q8_0 caches (3.05 GiB/GPU) + work buffers
        const int ht = std::max(1, cfg.gdp_conv_kernel - 1);
        const size_t s_el = (size_t)VH_loc * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim;
        const size_t qh_el = (size_t)ht * QK_DIM_loc;
        const size_t kh_el = (size_t)ht * NH * QK_DIM_loc;
        const size_t vh_el = (size_t)ht * NH * V_DIM_loc;
        const size_t per_gdp = s_el + qh_el + kh_el + vh_el;
        const int n_kv_layers = cfg.n_attn_layers + (has_mtp ? 1 : 0);
        const int T = kTpBatchT;
        // Issue #174: exact worst-case tile count for moe_gpu_hist_and_plan_kernel:
        // sum_e floor(c_e/32) <= floor(T*K/32), plus at most one M16 tail per expert (NE),
        // times max(W1,W2) N tiles. For T=1024, K=10, NE=512, FE_loc=2048 this is 13312
        // (vs the old fixed 32768 per table).
        const int moe_nt1 = (FE_loc + 127) / 128;
        const int moe_nt2 = (LD + 127) / 128;
        const int64_t moe_tile_cap_m16m32 =
            ((int64_t)kTpBatchT * K / 32 + NE) * std::max(moe_nt1, moe_nt2);
        // Issue #112: opt-in 3-tier planner (M16/M32/M64). M64 tiles live in the upper half
        // of d_moe_tiles[1] (W1) and d_moe_tiles[3] (W2), so each half must hold the worst
        // case of both the M32 tail (<= NE tiles) and the M64 list (<= floor(pairs/64)+NE).
        const int64_t moe_m32_tail_w1_ub = (int64_t)NE * moe_nt1;
        const int64_t moe_m32_tail_w2_ub = (int64_t)NE * moe_nt2;
        const int64_t moe_m64_pairs_ub = (int64_t)kTpBatchT * K / 64 + NE;
        const int64_t moe_m64_w1_ub = moe_m64_pairs_ub * moe_nt1;
        const int64_t moe_m64_w2_ub = moe_m64_pairs_ub * moe_nt2;
        const int64_t moe_tile_cap_m64 = 2 * std::max({moe_m32_tail_w1_ub, moe_m32_tail_w2_ub,
                                                       moe_m64_w1_ub, moe_m64_w2_ub});
        const char* m64_env = std::getenv("STRATA_TP2_MOE_M64");
        const bool moe_m64_requested = (m64_env != nullptr && m64_env[0] == '1');
        const bool moe_m64_cap_ok = moe_tile_cap_m64 <= (int64_t)kMaxMoETiles;
        moe_m64_enabled = moe_m64_requested && moe_m64_cap_ok && (NE <= 512);
        moe_tile_cap = (int)(moe_m64_enabled ? moe_tile_cap_m64 : moe_tile_cap_m16m32);
        if (moe_m64_requested && opts.verbose) {
            if (moe_m64_enabled) {
                std::fprintf(stderr, "[mistral5-tp2] MoE prefill tiles: M16/M32/M64 opt-in ON (STRATA_TP2_MOE_M64=1, tile cap %d)\n",
                             moe_tile_cap);
            } else if (!moe_m64_cap_ok) {
                std::fprintf(stderr, "[mistral5-tp2] note: STRATA_TP2_MOE_M64=1 ignored (worst-case M64 tile cap %lld exceeds %d); using M16/M32\n",
                             (long long)moe_tile_cap_m64, kMaxMoETiles);
            } else {
                std::fprintf(stderr, "[mistral5-tp2] note: STRATA_TP2_MOE_M64=1 ignored (NE=%d > 512); using M16/M32\n", NE);
            }
        }

        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            x.gdp_live_total = (size_t)cfg.n_gdp_layers * per_gdp;
            if (!x.alloc(x.gdp_live_base, x.gdp_live_total, err, true)) return false;
            if (!x.alloc(x.gdp_snap_base, 4 * x.gdp_live_total, err, true)) return false;
            x.gdp_S.resize(cfg.n_gdp_layers);
            x.gdp_q_hist.resize(cfg.n_gdp_layers);
            x.gdp_k_hist.resize(cfg.n_gdp_layers);
            x.gdp_v_hist.resize(cfg.n_gdp_layers);
            for (int i = 0; i < cfg.n_gdp_layers; ++i) {
                float* base = x.gdp_live_base + (size_t)i * per_gdp;
                x.gdp_S[i] = base; base += s_el;
                x.gdp_q_hist[i] = base; base += qh_el;
                x.gdp_k_hist[i] = base; base += kh_el;
                x.gdp_v_hist[i] = base;
            }
            x.kv_k_q8.resize(n_kv_layers); x.kv_k_s.resize(n_kv_layers);
            x.kv_v_q8.resize(n_kv_layers); x.kv_v_s.resize(n_kv_layers);
            x.dsa_k_q8.resize(n_kv_layers); x.dsa_k_s.resize(n_kv_layers);
            for (int i = 0; i < n_kv_layers; ++i) {
                if (!x.alloc(x.kv_k_q8[i], (size_t)max_ctx_loc * KV_DIM, err)) return false;
                if (!x.alloc(x.kv_k_s[i], (size_t)max_ctx_loc * (KV_DIM / 32), err)) return false;
                if (!x.alloc(x.kv_v_q8[i], (size_t)max_ctx_loc * KV_DIM, err)) return false;
                if (!x.alloc(x.kv_v_s[i], (size_t)max_ctx_loc * (KV_DIM / 32), err)) return false;
                if (!x.alloc(x.dsa_k_q8[i], (size_t)max_ctx_loc * ID, err)) return false;
                if (!x.alloc(x.dsa_k_s[i], (size_t)max_ctx_loc * (ID / 32), err)) return false;
            }
            // Work buffers (mb[0] aliases d_*, mb[1] enables Dual-Microbatch Ping-Pong #70)
            if (!x.alloc(x.d_R, (size_t)T * WR * E, err)) return false;
            if (!x.alloc(x.d_x, (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_rx, (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_sx, (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_u, (size_t)T * E, err)) return false;
            // Issue #161: d_u is consumed by wr_write_and_read_rms before FFN/MoE writes d_u2.
            x.d_u2 = x.d_u;
            x.d_R_mb[0] = x.d_R; x.d_x_mb[0] = x.d_x; x.d_rx_mb[0] = x.d_rx;
            x.d_sx_mb[0] = x.d_sx; x.d_u_mb[0] = x.d_u; x.d_u2_mb[0] = x.d_u2;
            if (!x.alloc(x.d_R_mb[1], (size_t)T * WR * E, err)) return false;
            // Issue #161: m0/m1 are stream-serial; d_x_mb is only used inside the mixer.
            x.d_x_mb[1] = x.d_x_mb[0];
            if (!x.alloc(x.d_rx_mb[1], (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_sx_mb[1], (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_u_mb[1], (size_t)T * E, err)) return false;
            // Issue #161: ping-pong deferred copy completes before the next mb1 d_u write (see #70).
            x.d_u2_mb[1] = x.d_u_mb[1];
            if (!x.alloc(x.d_routed_lat_mb[1], (size_t)T * LD, err)) return false;
            if (!x.alloc(x.d_q, (size_t)T * std::max(Q_DIM, QK_DIM_loc), err)) return false;
            if (!x.alloc(x.d_k, (size_t)T * (NH * QK_DIM_loc), err)) return false;
            if (!x.alloc(x.d_v, (size_t)T * (NH * V_DIM_loc), err)) return false;
            if (!x.alloc(x.d_qc, (size_t)T * QK_DIM_loc, err)) return false;
            if (!x.alloc(x.d_kc, (size_t)T * (NH * QK_DIM_loc), err)) return false;
            if (!x.alloc(x.d_vc, (size_t)T * (NH * V_DIM_loc), err)) return false;
            if (!x.alloc(x.d_dec, (size_t)T * VH_loc, err)) return false;
            if (!x.alloc(x.d_beta, (size_t)T * (NH * VH_loc), err)) return false;
            if (!x.alloc(x.d_gate, (size_t)T * V_DIM_loc, err)) return false;
            if (!x.alloc(x.d_gdp_o, (size_t)T * V_DIM_loc, err)) return false;
            if (!x.alloc(x.d_gdp_on, (size_t)T * V_DIM_loc, err)) return false;
            if (!x.alloc(x.d_idx_qn, (size_t)T * E, err)) return false;
            if (!x.alloc(x.d_idx_qi, (size_t)T * (IH * ID), err)) return false;
            if (!x.alloc(x.d_idx_k_tmp, (size_t)T * ID, err)) return false;
            if (!x.alloc(x.d_idx_wi, (size_t)T * IH, err)) return false;
            if (!x.alloc(x.d_dsa_scores, std::max((size_t)kDsaBatch * (size_t)max_ctx_loc,
                                                   kSplitKPartFloats * 2),
                         err)) return false;
            if (!x.alloc(x.d_dsa_my_slots, (size_t)T * cfg.dsa_top_k, err)) return false;
            if (!x.alloc(x.d_dsa_my_scores, (size_t)T * cfg.dsa_top_k, err)) return false;
            if (!x.alloc(x.d_dsa_peer_scores, (size_t)T * cfg.dsa_top_k, err)) return false;
            if (!x.alloc(x.d_dsa_sel, (size_t)T * cfg.dsa_top_k, err)) return false;
            if (!x.alloc(x.d_dsa_cnt, (size_t)T, err)) return false;
            if (!x.alloc(x.d_attn_o_loc, (size_t)T * 16 * 256, err)) return false;
            if (!x.alloc(x.d_attn_m_loc, (size_t)T * 16, err)) return false;
            if (!x.alloc(x.d_attn_l_loc, (size_t)T * 16, err)) return false;
            if (!x.alloc(x.d_attn_peer, (size_t)T * 8 * (256 + 2), err)) return false;
            if (!x.alloc(x.d_attn_o_merged, (size_t)4 * 8 * 256, err)) return false;
            if (!x.alloc(x.d_ffn_h, (size_t)T * std::max({FD_loc, FE_loc, 2 * E}), err)) return false;
            if (!x.alloc(x.d_router_logits, (size_t)T * NE, err)) return false;
            if (!x.alloc(x.d_top_idx, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_top_slot, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_top_w, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_latent, (size_t)T * LD, err)) return false;
            if (!x.alloc(x.d_routed_lat, (size_t)T * LD, err)) return false;
            x.d_routed_lat_mb[0] = x.d_routed_lat;
            if (!x.alloc(x.d_routed_lat_n, (size_t)T * LD, err)) return false;
            if (!x.alloc(x.d_x_f16, (size_t)T * std::max({E, Q_DIM, FD_loc, 2 * E}), err)) return false;
            if (!x.alloc(x.d_moe_x_f16, (size_t)T * K * LD, err)) return false;
            if (!x.alloc(x.d_moe_h_f16, (size_t)T * K * FE_loc, err)) return false;
            if (!x.alloc(x.d_moe_y_f32, (size_t)T * K * LD, err)) return false;
            if (!x.alloc(x.d_moe_tok_idx, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_moe_tok_w, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_moe_pair_dst, (size_t)T * K, err)) return false;
            if (!x.alloc(x.d_gpu_moe_cursors, (size_t)NE * 4, err, true)) return false;
            if (!x.alloc(x.d_gpu_moe_tile_cnts, kMoeTileCntSlots, err, true)) return false;
            for (int ts = 0; ts < 4; ++ts) {
                if (!x.alloc(x.d_moe_tiles[ts], (size_t)moe_tile_cap, err)) return false;
            }
            if (!x.alloc(x.d_emb_u16, (size_t)T * E, err)) return false;
            // Issue #161: safe MTP aliases (same stream order, disjoint live ranges).
            x.d_mtp_emb = x.d_emb_u16;
            x.d_mtp_cat = x.d_ffn_h;
            if (has_mtp) {
                if (!x.alloc(x.d_mtp_h, (size_t)(2 * T) * E, err)) return false;
                if (!x.alloc(x.d_mtp_h_next, (size_t)E, err)) return false;
                if (!x.alloc(x.d_mtp_res, (size_t)T * E, err)) return false;
            }
            if (!x.alloc(x.d_logits, (size_t)4 * x.v_loc, err)) return false;
            if (!x.alloc(x.d_argmax, 4, err, true)) return false;
            if (!x.alloc(x.d_argmax_v, 4, err, true)) return false;
            if (!x.alloc(x.d_argmax_se, 4, err, true)) return false;
            if (!x.alloc(x.d_pos, 1, err, true)) return false;
        }

        // 5. Load all 14,848 MXFP4 half-experts (FE_loc=2048 -> 23.11 GiB/GPU, 100.0% VRAM!) + SOA repack
        const int total_experts = n_moe_total * NE;
        for (int rk = 0; rk < 2; ++rk) {
            if (!r[rk].alloc(r[rk].d_expert_cache, (size_t)total_experts * expert_bytes_loc, err)) return false;
            if (!r[rk].alloc(r[rk].d_slot_of, (size_t)total_experts, err)) return false;
            std::vector<int32_t> flat(total_experts);
            for (int i = 0; i < total_experts; ++i) flat[i] = i;
            cudaSetDevice(r[rk].gpu_id);
            cudaMemcpy(r[rk].d_slot_of, flat.data(), (size_t)total_experts * sizeof(int32_t), cudaMemcpyHostToDevice);
        }

        // Parallel GGUF expert sharding + host-side AOS->SOA repack (#135).
        // Host threads read each full expert into one per-thread slot and emit the final SOA
        // half-expert layout directly, so each GPU receives exactly one H2D copy per wave.
        constexpr int kWave = 8;
        const int load_th = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
        struct PinnedStaging {
            uint8_t* full = nullptr;
            uint8_t* half[2] = {nullptr, nullptr};
            ~PinnedStaging() { release(); }
            void release() {
                if (full) { cudaFreeHost(full); full = nullptr; }
                for (int i = 0; i < 2; ++i) {
                    if (half[i]) { cudaFreeHost(half[i]); half[i] = nullptr; }
                }
            }
        } staging;
        auto alloc_staging = [](uint8_t*& p, size_t bytes) -> cudaError_t {
            p = nullptr;
            void* raw = nullptr;
            cudaError_t ce = cudaHostAlloc(&raw, bytes, cudaHostAllocDefault);
            if (ce == cudaSuccess) p = static_cast<uint8_t*>(raw);
            return ce;
        };
        if (alloc_staging(staging.full, (size_t)load_th * expert_bytes_full) != cudaSuccess ||
            alloc_staging(staging.half[0], (size_t)kWave * expert_bytes_loc) != cudaSuccess ||
            alloc_staging(staging.half[1], (size_t)kWave * expert_bytes_loc) != cudaSuccess) {
            err = "TP2 pinned expert staging alloc failed"; return false;
        }
        uint8_t* const h_full = staging.full;
        uint8_t* const h_half[2] = {staging.half[0], staging.half[1]};
        const uint64_t w1_blks_loc = (uint64_t)FE_loc * (uint64_t)(LD / 32);
        const uint64_t w2_blks_loc = (uint64_t)LD * (uint64_t)(FE_loc / 32);
        const uint64_t w2_blks_row_loc = (uint64_t)(FE_loc / 32);
        const size_t w2_row_half = w2_row_bytes_full / 2;

        if (opts.verbose) {
            std::fprintf(stderr, "[mistral5-tp2] Loading %d sharded MXFP4 experts (FE=%d/GPU, %.2f GiB/GPU = 100.0%% VRAM)...\n",
                         total_experts, FE_loc, (double)total_experts * expert_bytes_loc / (1024.0 * 1024.0 * 1024.0));
        }
        for (int m = 0; m < n_moe_total; ++m) {
            int st_layer = -1;
            if (m < cfg.n_moe_layers) {
                for (int b = 0; b < (int)cfg.blocks.size(); ++b) {
                    if (cfg.blocks[b].ffn == 'E' && cfg.blocks[b].moe_idx == m) {
                        st_layer = cfg.blocks[b].safetensors_layer;
                        break;
                    }
                }
            }
            const std::string pfx = (st_layer >= 0) ? ("layers." + std::to_string(st_layer)) : "mtp_layers.0";
            std::vector<const GgufTensorEntry*> entries(NE, nullptr);
            for (int e = 0; e < NE; ++e) {
                entries[e] = gguf.find(pfx + ".experts." + std::to_string(e) + ".packed");
                if (!entries[e]) { err = "TP2 missing GGUF expert: " + pfx + ".experts." + std::to_string(e) + ".packed"; return false; }
            }
            for (int e0 = 0; e0 < NE; e0 += kWave) {
                const int cnt = std::min(kWave, NE - e0);
                std::atomic<bool> ok{true};
                std::vector<std::thread> ths;
                for (int t = 0; t < load_th; ++t) {
                    ths.emplace_back([&, t]() {
                        uint8_t* src = h_full + (size_t)t * expert_bytes_full;
                        for (int i = t; i < cnt; i += load_th) {
                            if (!gguf.read_tensor(*entries[e0 + i], src)) { ok.store(false); continue; }
                            for (int rk = 0; rk < 2; ++rk) {
                                uint8_t* dst = h_half[rk] + (size_t)i * expert_bytes_loc;
                                // W1: contiguous half of the full rows; emit SOA quants+scales directly.
                                const uint8_t* w1_src = src + (size_t)rk * w1_bytes_loc;
                                uint8_t* w1_q = dst;
                                uint8_t* w1_s = dst + (size_t)w1_blks_loc * 16u;
                                for (uint64_t bi = 0; bi < w1_blks_loc; ++bi) {
                                    const uint8_t* blk = w1_src + bi * 17ull;
                                    std::memcpy(w1_q + bi * 16ull, blk + 1, 16);
                                    w1_s[bi] = blk[0];
                                }
                                // W2: each row keeps K-blocks [0..63] or [64..127], emitted as SOA.
                                const uint8_t* w2_src = src + w1_bytes_full;
                                uint8_t* w2_dst = dst + w1_bytes_loc;
                                uint8_t* w2_q = w2_dst;
                                uint8_t* w2_s = w2_dst + (size_t)w2_blks_loc * 16u;
                                for (int row = 0; row < LD; ++row) {
                                    const uint8_t* row_src = w2_src + (size_t)row * w2_row_bytes_full + (size_t)rk * w2_row_half;
                                    const uint64_t bi0 = (uint64_t)row * w2_blks_row_loc;
                                    for (uint64_t b = 0; b < w2_blks_row_loc; ++b) {
                                        const uint8_t* blk = row_src + b * 17ull;
                                        std::memcpy(w2_q + (bi0 + b) * 16ull, blk + 1, 16);
                                        w2_s[bi0 + b] = blk[0];
                                    }
                                }
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
                if (!ok.load()) { err = "TP2 expert read failed"; return false; }

                const int slot0 = m * NE + e0;
                for (int rk = 0; rk < 2; ++rk) {
                    cudaSetDevice(r[rk].gpu_id);
                    cudaError_t ce = cudaMemcpyAsync(r[rk].d_expert_cache + (size_t)slot0 * expert_bytes_loc,
                                                     h_half[rk], (size_t)cnt * expert_bytes_loc,
                                                     cudaMemcpyHostToDevice, r[rk].stream);
                    if (ce != cudaSuccess) {
                        err = std::string("TP2 expert H2D failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
                for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
            }
        }
        staging.release();
        const size_t expert_cache_bytes = (size_t)total_experts * expert_bytes_loc;
        const size_t kv_state_bytes =
            (size_t)n_kv_layers * (size_t)max_ctx_loc *
                ((size_t)(2 * KV_DIM + ID) + (size_t)(2 * (KV_DIM / 32) + (ID / 32)) * sizeof(__half)) +
            (size_t)cfg.n_gdp_layers * per_gdp * 5 * sizeof(float);
        const size_t total_bytes = std::max(r[0].total_alloc_bytes, r[1].total_alloc_bytes);
        const size_t non_expert = expert_cache_bytes + kv_state_bytes;
        mem_expert_bytes_per_gpu = expert_cache_bytes;
        mem_kv_state_bytes_per_gpu = kv_state_bytes;
        mem_dense_workspace_bytes_per_gpu = (total_bytes > non_expert) ? (total_bytes - non_expert) : 0;
        mem_total_bytes_per_gpu = total_bytes;
        total_experts_loaded = total_experts;
        reset();
        initialized = true;
        if (opts.verbose) {
            const double gib = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                "[mistral5-tp2] Memory plan (per GPU): Dense+LMHead+Workspace=%.2f GiB | Q8 KV+DSA+GDP=%.2f GiB | "
                "MXFP4 Expert Cache=%.2f GiB (%d/%d = 100.0%%) | Total=%.2f GiB\n",
                (double)mem_dense_workspace_bytes_per_gpu / gib,
                (double)mem_kv_state_bytes_per_gpu / gib,
                (double)mem_expert_bytes_per_gpu / gib,
                total_experts, total_experts,
                (double)mem_total_bytes_per_gpu / gib);
            std::fprintf(stderr, "[mistral5-tp2] Ready on 2-GPU Exact TP=2 + Split-KV (GPU %d+%d, P2P=ON, 100.0%% VRAM experts).\n",
                         r[0].gpu_id, r[1].gpu_id);
        }
        return true;
    }

    void reset() {
        pos = 0;
        mtp_pos = 0;
        for (int rk = 0; rk < 2; ++rk) {
            cudaSetDevice(r[rk].gpu_id);
            cudaMemsetAsync(r[rk].gdp_live_base, 0, r[rk].gdp_live_total * sizeof(float), r[rk].stream);
            cudaMemsetAsync(r[rk].d_pos, 0, sizeof(int32_t), r[rk].stream);
            cudaStreamSynchronize(r[rk].stream);
        }
        emb_buf_busy[0] = emb_buf_busy[1] = emb_buf_busy[2] = false;
    }

    bool snapshot_gdp_slot(int slot, std::string& err) {
        if (slot < 0 || slot >= 4) return true;
        for (int rk = 0; rk < 2; ++rk) {
            cudaSetDevice(r[rk].gpu_id);
            cudaError_t ce = cudaMemcpyAsync(r[rk].gdp_snap_base + (size_t)slot * r[rk].gdp_live_total,
                                             r[rk].gdp_live_base, r[rk].gdp_live_total * sizeof(float),
                                             cudaMemcpyDeviceToDevice, r[rk].stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        return true;
    }

    bool restore_gdp_snapshot(int slot, std::string& err) {
        if (slot < 0 || slot >= 4) return true;
        for (int rk = 0; rk < 2; ++rk) {
            cudaSetDevice(r[rk].gpu_id);
            cudaError_t ce = cudaMemcpyAsync(r[rk].gdp_live_base,
                                             r[rk].gdp_snap_base + (size_t)slot * r[rk].gdp_live_total,
                                             r[rk].gdp_live_total * sizeof(float),
                                             cudaMemcpyDeviceToDevice, r[rk].stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        return true;
    }

    // ---- Core TP=2 linear & exact FP32 AllReduce helpers ----
    bool linear_rank(int rk, float* dst, const __half* W, const float* src, int T, int out_d, int in_d,
                     std::string& err, float beta = 0.0f, bool reuse_f16 = false) {
        auto& x = r[rk];
        cudaSetDevice(x.gpu_id);
        if (T <= 4 && beta == 0.0f && (in_d & 7) == 0) {
            dim3 g((uint32_t)((out_d + 7) / 8), 1u);
            if (T == 1) {
                kernels::fp16_gemv_kernel<<<g, 128u, 0, x.stream>>>(dst, W, src, (uint32_t)out_d, (uint32_t)in_d);
            } else if (T == 2) {
                kernels::fp16_gemv_batch_kernel<2><<<g, 128u, 0, x.stream>>>(dst, W, src, (uint32_t)out_d, (uint32_t)in_d);
            } else if (T == 3) {
                kernels::fp16_gemv_batch_kernel<3><<<g, 128u, 0, x.stream>>>(dst, W, src, (uint32_t)out_d, (uint32_t)in_d);
            } else {
                kernels::fp16_gemv_batch_kernel<4><<<g, 128u, 0, x.stream>>>(dst, W, src, (uint32_t)out_d, (uint32_t)in_d);
            }
            return true;
        }
        const int T_gemm = (T > 4 && T <= kTpBatchT && dst != x.d_logits) ? ((T + 7) & ~7) : T;
        if (!reuse_f16) {
            const size_t n_in = (size_t)T * (size_t)in_d;
            kernels::f32_to_f16_kernel<<<(uint32_t)((n_in + 255) / 256), 256u, 0, x.stream>>>(x.d_x_f16, src, n_in);
        }
        const float alpha = 1.0f;
        cublasStatus_t st = cublasGemmEx(
            x.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_d, T_gemm, in_d,
            &alpha,
            W, CUDA_R_16F, in_d,
            x.d_x_f16, CUDA_R_16F, in_d,
            &beta,
            dst, CUDA_R_32F, out_d,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "TP2 cublasGemmEx failed status=" + std::to_string((int)st);
            return false;
        }
        return true;
    }

    // cuBLAS GEMM from the already-FP16 activation in d_x_f16 (fused LSE merge output, #132).
    bool linear_rank_from_f16(int rk, float* dst, const __half* W, int T, int out_d, int in_d,
                              std::string& err) {
        auto& x = r[rk];
        cudaSetDevice(x.gpu_id);
        const int T_gemm = (T > 4 && T <= kTpBatchT && dst != x.d_logits) ? ((T + 7) & ~7) : T;
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            x.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_d, T_gemm, in_d,
            &alpha,
            W, CUDA_R_16F, in_d,
            x.d_x_f16, CUDA_R_16F, in_d,
            &beta,
            dst, CUDA_R_32F, out_d,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "TP2 cublasGemmEx failed status=" + std::to_string((int)st);
            return false;
        }
        return true;
    }

    template <int NM>
    void linear_fused_rank(int rk, const kernels::FusedGemvSpec<NM>& spec, const float* src, int T, int in_d) {
        auto& x = r[rk];
        cudaSetDevice(x.gpu_id);
        const uint32_t total_blks = spec.blk_end[NM - 1];
        if (T == 1) {
            kernels::fp16_gemv_batch_fused_kernel<1, NM><<<total_blks, 128u, 0, x.stream>>>(spec, src, (uint32_t)in_d);
        } else if (T == 2) {
            kernels::fp16_gemv_batch_fused_kernel<2, NM><<<total_blks, 128u, 0, x.stream>>>(spec, src, (uint32_t)in_d);
        } else if (T == 3) {
            kernels::fp16_gemv_batch_fused_kernel<3, NM><<<total_blks, 128u, 0, x.stream>>>(spec, src, (uint32_t)in_d);
        } else {
            kernels::fp16_gemv_batch_fused_kernel<4, NM><<<total_blks, 128u, 0, x.stream>>>(spec, src, (uint32_t)in_d);
        }
    }

    bool sqrelu_linear_rank(int rk, float* dst, const __half* W, float* src, int T, int out_d, int in_d,
                            std::string& err, float beta = 0.0f) {
        auto& x = r[rk];
        cudaSetDevice(x.gpu_id);
        const uint32_t n_in = (uint32_t)((size_t)T * (size_t)in_d);
        if (T <= 4 && beta == 0.0f && (in_d & 7) == 0) {
            kernels::sqrelu_kernel<<<(n_in + 255u) / 256u, 256u, 0, x.stream>>>(src, n_in, cfg.sqrelu_clamp_scale);
            return linear_rank(rk, dst, W, src, T, out_d, in_d, err, 0.0f);
        }
        const int T_gemm = (T > 4 && T <= kTpBatchT) ? ((T + 7) & ~7) : T;
        kernels::sqrelu_f32_to_f16_kernel<<<(n_in + 255u) / 256u, 256u, 0, x.stream>>>(
            x.d_x_f16, src, n_in, cfg.sqrelu_clamp_scale);
        const float alpha = 1.0f;
        cublasStatus_t st = cublasGemmEx(
            x.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_d, T_gemm, in_d,
            &alpha,
            W, CUDA_R_16F, in_d,
            x.d_x_f16, CUDA_R_16F, in_d,
            &beta,
            dst, CUDA_R_32F, out_d,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "TP2 sqrelu cublasGemmEx failed status=" + std::to_string((int)st);
            return false;
        }
        return true;
    }

    bool allreduce_fp32(float* b0, float* b1, int n_floats, bool use_spin, int slot, std::string& err) {
        if (use_spin) {
            cudaSetDevice(r[0].gpu_id);
            if (!p2p.launch_spin_wait(0, b0, n_floats, r[0].stream, slot, err)) return false;
            cudaSetDevice(r[1].gpu_id);
            if (!p2p.launch_spin_wait(1, b1, n_floats, r[1].stream, slot, err)) return false;
            return true;
        }
        return p2p.allreduce_peer_async(b0, b1, n_floats, slot,
                                        r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err);
    }

    // ---- Exact Split-KV MQA + Global Top-2048 DSA + LSE Reduce-Scatter (Issue #69) ----
    bool run_mqa_splitkv(int kv_idx, const MqaDsaWeights& a0, const MqaDsaWeights& a1,
                         int T, int pos0, bool use_d_pos, bool use_spin, std::string& err,
                         int only_rank = -1, int mb_idx = 0, bool defer_allreduce = false) {
        const MqaDsaWeights* aw[2] = {&a0, &a1};
        const bool need_dsa = (pos0 + T > cfg.dsa_top_k);
        const uint32_t max_loc = use_d_pos ? (uint32_t)max_ctx_loc : (uint32_t)((pos0 + T + 1) >> 1);
        const int rk_begin = (only_rank >= 0) ? only_rank : 0;
        const int rk_end   = (only_rank >= 0) ? (only_rank + 1) : 2;

        // 1. Local Q, K, V + Split-KV Q8_0 store + DSA K store
        for (int rk = rk_begin; rk < rk_end; ++rk) {
            auto& x = r[rk];
            const auto& a = *aw[rk];
            float* dx_in = x.d_x_mb[mb_idx];
            if (T <= 4 && (E & 7) == 0) {
                kernels::FusedGemvSpec<4> sp{};
                sp.W[0] = a.wq;     sp.out[0] = x.d_q;         sp.out_dim[0] = (uint32_t)Q_DIM;  sp.blk_end[0] = ((uint32_t)Q_DIM + 7u) / 8u;
                sp.W[1] = a.wk;     sp.out[1] = x.d_k;         sp.out_dim[1] = (uint32_t)KV_DIM; sp.blk_end[1] = sp.blk_end[0] + ((uint32_t)KV_DIM + 7u) / 8u;
                sp.W[2] = a.wv;     sp.out[2] = x.d_v;         sp.out_dim[2] = (uint32_t)KV_DIM; sp.blk_end[2] = sp.blk_end[1] + ((uint32_t)KV_DIM + 7u) / 8u;
                sp.W[3] = a.idx_wk; sp.out[3] = x.d_idx_k_tmp; sp.out_dim[3] = (uint32_t)ID;     sp.blk_end[3] = sp.blk_end[2] + ((uint32_t)ID + 7u) / 8u;
                linear_fused_rank(rk, sp, dx_in, T, E);
            } else {
                if (!linear_rank(rk, x.d_q, a.wq, dx_in, T, Q_DIM, E, err)) return false;
                if (!linear_rank(rk, x.d_k, a.wk, dx_in, T, KV_DIM, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_v, a.wv, dx_in, T, KV_DIM, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_idx_k_tmp, a.idx_wk, dx_in, T, ID, E, err, 0.0f, true)) return false;
            }
            cudaSetDevice(x.gpu_id);
            const int32_t* dp = use_d_pos ? x.d_pos : nullptr;
            kernels::kv_store_q8_splitkv_kernel<<<dim3(1u, (uint32_t)T), 256u, 0, x.stream>>>(
                x.kv_k_q8[kv_idx], x.kv_k_s[kv_idx], x.kv_v_q8[kv_idx], x.kv_v_s[kv_idx],
                x.d_k, x.d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)pos0, dp, (uint32_t)rk);
            kernels::layernorm_to_q8_cache_splitkv_kernel<<<(uint32_t)T, (uint32_t)ID, 0, x.stream>>>(
                x.dsa_k_q8[kv_idx], x.dsa_k_s[kv_idx], x.d_idx_k_tmp, a.idx_k_norm_w, a.idx_k_norm_b,
                (uint32_t)T, (uint32_t)ID, (uint32_t)pos0, dp, cfg.dsa_norm_eps, (uint32_t)rk);
        }

        // 2. Exact Global Top-2048 DSA (when context > 2048)
        if (need_dsa) {
            const int dsa_step = use_d_pos ? kDsaBatch
                : std::min(T, std::max(1, (int)(((size_t)kDsaBatch * (size_t)max_ctx_loc) / (size_t)std::max<uint32_t>(1u, max_loc))));
            for (int rk = rk_begin; rk < rk_end; ++rk) {
                auto& x = r[rk];
                const auto& a = *aw[rk];
                float* dx_in = x.d_x_mb[mb_idx];
                cudaSetDevice(x.gpu_id);
                kernels::layernorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                    x.d_idx_qn, dx_in, a.idx_q_norm_w, a.idx_q_norm_b, (uint32_t)T, (uint32_t)E, cfg.dsa_norm_eps);
                // Share the FP16 copy of dx_in produced by the QKV GEMMs above (T>4 cuBLAS path).
                if (!linear_rank(rk, x.d_idx_wi, a.idx_weights, dx_in, T, IH, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_idx_qi, a.idx_wq_b, x.d_idx_qn, T, IH * ID, E, err)) return false;
                cudaSetDevice(x.gpu_id);
                const int32_t* dp = use_d_pos ? x.d_pos : nullptr;
                for (int t0 = 0; t0 < T; t0 += dsa_step) {
                    const int dT = std::min(dsa_step, T - t0);
                    if (dT >= 16 && !use_d_pos) {
                        dim3 sg((max_loc + 63u) / 64u, (uint32_t)((dT + 31) / 32));
                        kernels::dsa_scores_q8_splitkv_wmma_kernel<<<sg, 128u, 0, x.stream>>>(
                            x.d_dsa_scores, x.d_idx_qi + (size_t)t0 * IH * ID, x.d_idx_wi + (size_t)t0 * IH,
                            x.dsa_k_q8[kv_idx], x.dsa_k_s[kv_idx],
                            (uint32_t)dT, max_loc, (uint32_t)(pos0 + t0), (uint32_t)rk);
                    } else {
                        const uint32_t gx = use_d_pos ? 160u : ((max_loc + 255u) / 256u);
                        dim3 sg(gx, (uint32_t)dT);
                        kernels::dsa_scores_q8_splitkv_kernel<<<sg, 256u, 0, x.stream>>>(
                            x.d_dsa_scores, x.d_idx_qi + (size_t)t0 * IH * ID, x.d_idx_wi + (size_t)t0 * IH,
                            x.dsa_k_q8[kv_idx], x.dsa_k_s[kv_idx],
                            (uint32_t)dT, max_loc, (uint32_t)(pos0 + t0), use_d_pos ? dp : nullptr, (uint32_t)rk);
                    }
                    kernels::dsa_topk_f16_with_scores_kernel<<<(uint32_t)dT, 256u, 0, x.stream>>>(
                        x.d_dsa_my_slots + (size_t)t0 * cfg.dsa_top_k,
                        x.d_dsa_my_scores + (size_t)t0 * cfg.dsa_top_k,
                        x.d_dsa_scores, (uint32_t)dT, max_loc, (uint32_t)(pos0 + t0),
                        use_d_pos ? dp : nullptr, (uint32_t)cfg.dsa_top_k, (uint32_t)rk);
                }
            }
            // Exchange local Top-2048 FP16 scores [T, 2048] (4 KB/tok) across GPUs
            const size_t sc_bytes = (size_t)T * (size_t)cfg.dsa_top_k * sizeof(__half);
            if (use_spin) {
                const int n_u32 = (int)(sc_bytes >> 2);
                for (int rk = rk_begin; rk < rk_end; ++rk) {
                    cudaSetDevice(r[rk].gpu_id);
                    kernels::p2p_exchange_u32_kernel<<<1u, 256u, 0, r[rk].stream>>>(
                        reinterpret_cast<const uint32_t*>(r[rk].d_dsa_my_scores),
                        reinterpret_cast<uint32_t*>(r[rk ^ 1].d_dsa_peer_scores),
                        p2p.d_flag[rk], p2p.d_flag[rk ^ 1], p2p.d_seq[rk],
                        p2p.d_done[rk], n_u32, 1);
                    kernels::dsa_splitkv_merge_global_topk_kernel<<<(uint32_t)T, 256u, 0, r[rk].stream>>>(
                        r[rk].d_dsa_sel, r[rk].d_dsa_cnt,
                        r[rk].d_dsa_my_slots, r[rk].d_dsa_my_scores, r[rk].d_dsa_peer_scores,
                        (uint32_t)T, (uint32_t)cfg.dsa_top_k, (uint32_t)rk);
                    p2p.launch_signal_done(rk, r[rk].stream);
                }
            } else {
                cudaSetDevice(r[0].gpu_id);
                cudaEventRecord(r[0].ev_mqa_ready, r[0].stream);
                cudaStreamWaitEvent(r[0].copy_stream, r[0].ev_mqa_ready, 0);
                cudaMemcpyPeerAsync(r[1].d_dsa_peer_scores, r[1].gpu_id, r[0].d_dsa_my_scores, r[0].gpu_id, sc_bytes, r[0].copy_stream);
                cudaEventRecord(r[0].ev_mqa_copied, r[0].copy_stream);

                cudaSetDevice(r[1].gpu_id);
                cudaEventRecord(r[1].ev_mqa_ready, r[1].stream);
                cudaStreamWaitEvent(r[1].copy_stream, r[1].ev_mqa_ready, 0);
                cudaMemcpyPeerAsync(r[0].d_dsa_peer_scores, r[0].gpu_id, r[1].d_dsa_my_scores, r[1].gpu_id, sc_bytes, r[1].copy_stream);
                cudaEventRecord(r[1].ev_mqa_copied, r[1].copy_stream);

                for (int rk = 0; rk < 2; ++rk) {
                    cudaSetDevice(r[rk].gpu_id);
                    cudaStreamWaitEvent(r[rk].stream, r[rk ^ 1].ev_mqa_copied, 0);
                    cudaStreamWaitEvent(r[rk].stream, r[rk].ev_mqa_copied, 0);
                    kernels::dsa_splitkv_merge_global_topk_kernel<<<(uint32_t)T, 256u, 0, r[rk].stream>>>(
                        r[rk].d_dsa_sel, r[rk].d_dsa_cnt,
                        r[rk].d_dsa_my_slots, r[rk].d_dsa_my_scores, r[rk].d_dsa_peer_scores,
                        (uint32_t)T, (uint32_t)cfg.dsa_top_k, (uint32_t)rk);
                }
            }
        }

        // 3. Split-KV Exact LSE Attention -> (O_loc [T, 16, 256], m [T, 16], l [T, 16])
        for (int rk = rk_begin; rk < rk_end; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            const int32_t* dp = use_d_pos ? x.d_pos : nullptr;
            if (T >= 16 && !use_d_pos) {
                kernels::attn_nope_mqa_q8_splitkv_wmma_lse_kernel<<<(uint32_t)T, 128u, 0, x.stream>>>(
                    x.d_attn_o_loc, x.d_attn_m_loc, x.d_attn_l_loc, x.d_q,
                    x.kv_k_q8[kv_idx], x.kv_k_s[kv_idx], x.kv_v_q8[kv_idx], x.kv_v_s[kv_idx],
                    need_dsa ? x.d_dsa_sel : nullptr, need_dsa ? x.d_dsa_cnt : nullptr,
                    (uint32_t)T, (uint32_t)cfg.dsa_top_k, (uint32_t)pos0, (uint32_t)rk);
            } else if (T <= 4 && (need_dsa || pos0 >= 128)) {
                // Reuse d_dsa_scores as the Split-K=8 partial buffer (allocation is sized >= T=4 partials)
                float* part_o = reinterpret_cast<float*>(x.d_dsa_scores);
                float* part_m = part_o + (size_t)T * 16 * 8 * 256;
                float* part_l = part_m + (size_t)T * 16 * 8;
                kernels::attn_nope_mqa_q8_splitkv_decode_s8_kernel<<<dim3(16u, (uint32_t)T, 8u), 256u, 0, x.stream>>>(
                    part_o, part_m, part_l, x.d_q,
                    x.kv_k_q8[kv_idx], x.kv_k_s[kv_idx], x.kv_v_q8[kv_idx], x.kv_v_s[kv_idx],
                    need_dsa ? x.d_dsa_sel : nullptr, need_dsa ? x.d_dsa_cnt : nullptr,
                    (uint32_t)T, (uint32_t)cfg.dsa_top_k, (uint32_t)pos0, dp, (uint32_t)rk);
                kernels::attn_nope_mqa_q8_splitkv_reduce_s8_kernel<<<dim3(16u, (uint32_t)T), 256u, 0, x.stream>>>(
                    x.d_attn_o_loc, x.d_attn_m_loc, x.d_attn_l_loc, part_o, part_m, part_l, (uint32_t)T);
            } else {
                kernels::attn_nope_mqa_q8_splitkv_lse_kernel<<<dim3(16u, (uint32_t)T), 256u, 0, x.stream>>>(
                    x.d_attn_o_loc, x.d_attn_m_loc, x.d_attn_l_loc, x.d_q,
                    x.kv_k_q8[kv_idx], x.kv_k_s[kv_idx], x.kv_v_q8[kv_idx], x.kv_v_s[kv_idx],
                    need_dsa ? x.d_dsa_sel : nullptr, need_dsa ? x.d_dsa_cnt : nullptr,
                    (uint32_t)T, (uint32_t)cfg.dsa_top_k, (uint32_t)pos0, dp, (uint32_t)rk);
            }
        }

        // 4. Exact LSE Reduce-Scatter: GPU 0 receives heads 0..7 from GPU 1; GPU 1 receives heads 8..15 from GPU 0
        const size_t o_h_bytes = (size_t)8 * 256 * sizeof(float);
        const size_t ml_h_bytes = (size_t)8 * sizeof(float);
        const size_t o_pack_floats = (size_t)T * 8 * 256;
        const size_t ml_pack_floats = (size_t)T * 8;
        const bool merge_f16 = (T > 4);
        if (use_spin) {
            // CUDA-Graph-safe single-stream P2P exchange (zero copy_stream fork!)
            for (int rk = rk_begin; rk < rk_end; ++rk) {
                auto& x = r[rk];
                const int dst_rk = rk ^ 1;
                const int h_off = dst_rk * 8;
                cudaSetDevice(x.gpu_id);
                // One packed O+m+l exchange (#113) reading strided local heads directly (#132).
                kernels::p2p_lse_exchange_pack_kernel<<<1u, 256u, 0, x.stream>>>(
                    x.d_attn_o_loc, x.d_attn_m_loc, x.d_attn_l_loc,
                    r[dst_rk].d_attn_peer,
                    p2p.d_flag[rk], p2p.d_flag[dst_rk], p2p.d_seq[rk],
                    p2p.d_done[rk], T, 8, 256, h_off, 16, 1);
                const int h_loc0 = rk * 8;
                const float* peer_o = x.d_attn_peer;
                const float* peer_m = x.d_attn_peer + o_pack_floats;
                const float* peer_l = peer_m + ml_pack_floats;
                if (!merge_f16) {
                    kernels::p2p_lse_merge_kernel<<<(uint32_t)(T * 8), 256u, 0, x.stream>>>(
                        x.d_attn_o_merged,
                        x.d_attn_o_loc + (size_t)h_loc0 * 256, x.d_attn_m_loc + h_loc0, x.d_attn_l_loc + h_loc0,
                        16 * 256, 16,
                        peer_o, peer_m, peer_l, 8 * 256, 8, T, 8, 256);
                } else {
                    kernels::p2p_lse_merge_f16_kernel<<<(uint32_t)(T * 8), 256u, 0, x.stream>>>(
                        x.d_x_f16,
                        x.d_attn_o_loc + (size_t)h_loc0 * 256, x.d_attn_m_loc + h_loc0, x.d_attn_l_loc + h_loc0,
                        16 * 256, 16,
                        peer_o, peer_m, peer_l, 8 * 256, 8, T, 8, 256);
                }
                p2p.launch_signal_done(rk, x.stream);
                if (!merge_f16) {
                    if (!linear_rank(rk, x.d_u, aw[rk]->wo, x.d_attn_o_merged, T, E, Q_DIM / 2, err)) return false;
                } else {
                    if (!linear_rank_from_f16(rk, x.d_u, aw[rk]->wo, T, E, Q_DIM / 2, err)) return false;
                }
                cudaSetDevice(x.gpu_id);
                if (!p2p.launch_spin_wait(rk, x.d_u, T * E, x.stream, 0, err)) return false;
            }
            return true;
        }

        for (int rk = 0; rk < 2; ++rk) {
            const int dst_rk = rk ^ 1;
            const int h_off = dst_rk * 8;
            cudaSetDevice(r[rk].gpu_id);
            cudaEventRecord(r[rk].ev_mqa_ready, r[rk].stream);
            cudaStreamWaitEvent(r[rk].copy_stream, r[rk].ev_mqa_ready, 0);
            float* dst_peer = r[dst_rk].d_attn_peer;
            cudaMemcpy2DAsync(dst_peer, o_h_bytes, r[rk].d_attn_o_loc + (size_t)h_off * 256, 2 * o_h_bytes, o_h_bytes, (size_t)T, cudaMemcpyDeviceToDevice, r[rk].copy_stream);
            cudaMemcpy2DAsync(dst_peer + o_pack_floats, ml_h_bytes, r[rk].d_attn_m_loc + h_off, 2 * ml_h_bytes, ml_h_bytes, (size_t)T, cudaMemcpyDeviceToDevice, r[rk].copy_stream);
            cudaMemcpy2DAsync(dst_peer + o_pack_floats + ml_pack_floats, ml_h_bytes, r[rk].d_attn_l_loc + h_off, 2 * ml_h_bytes, ml_h_bytes, (size_t)T, cudaMemcpyDeviceToDevice, r[rk].copy_stream);
            cudaEventRecord(r[rk].ev_mqa_copied, r[rk].copy_stream);
        }

        // 5. Merge exact LSE into 8 local heads -> row-parallel wo [3072, 2048] -> exact FP32 AllReduce [T, 3072]
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaStreamWaitEvent(x.stream, r[rk ^ 1].ev_mqa_copied, 0);
            cudaStreamWaitEvent(x.stream, r[rk].ev_mqa_copied, 0);
            const int h_loc0 = rk * 8;
            const float* peer_o = x.d_attn_peer;
            const float* peer_m = x.d_attn_peer + o_pack_floats;
            const float* peer_l = peer_m + ml_pack_floats;
            if (!merge_f16) {
                kernels::p2p_lse_merge_kernel<<<(uint32_t)(T * 8), 256u, 0, x.stream>>>(
                    x.d_attn_o_merged,
                    x.d_attn_o_loc + (size_t)h_loc0 * 256, x.d_attn_m_loc + h_loc0, x.d_attn_l_loc + h_loc0,
                    16 * 256, 16,
                    peer_o, peer_m, peer_l, 8 * 256, 8, T, 8, 256);
                if (!linear_rank(rk, x.d_u_mb[mb_idx], aw[rk]->wo, x.d_attn_o_merged, T, E, Q_DIM / 2, err)) return false;
            } else {
                kernels::p2p_lse_merge_f16_kernel<<<(uint32_t)(T * 8), 256u, 0, x.stream>>>(
                    x.d_x_f16,
                    x.d_attn_o_loc + (size_t)h_loc0 * 256, x.d_attn_m_loc + h_loc0, x.d_attn_l_loc + h_loc0,
                    16 * 256, 16,
                    peer_o, peer_m, peer_l, 8 * 256, 8, T, 8, 256);
                if (!linear_rank_from_f16(rk, x.d_u_mb[mb_idx], aw[rk]->wo, T, E, Q_DIM / 2, err)) return false;
            }
        }
        if (defer_allreduce) return true;
        return allreduce_fp32(r[0].d_u_mb[mb_idx], r[1].d_u_mb[mb_idx], T * E, false, mb_idx, err);
    }

    // GPU-resident grouped MXFP4 MoE dispatch for prefill (T > 4) on one TP2 rank.
    // Default: M16/M32 planner (Issue #174 capacity bound). Opt-in STRATA_TP2_MOE_M64=1
    // adds M64 (MG=8) tiles for experts with 33..64 rows using the upper half of
    // d_moe_tiles[1]/[3] (#112). Per-row MMA K order matches the M32 kernel.
    void run_moe_gpu_tiles(int rk, int mi, int T, float* routed_lat) {
        auto& x = r[rk];
        const int n_pairs = T * K;
        const int n_tiles_w1 = (FE_loc + 127) / 128;
        const int n_tiles_w2 = (LD + 127) / 128;
        const uint32_t grid_m32 = (uint32_t)(x.sm_count * 4);
        const uint32_t grid_m16 = (uint32_t)(x.sm_count * 7);
        const uint32_t grid_m64 = std::max(1u, grid_m32 / 2u);
        const bool use_m64 = moe_m64_enabled && T > 4 && T <= kTpBatchT;
        kernels::MoETile* tl_w1_64 = x.d_moe_tiles[1] + (moe_tile_cap / 2);
        kernels::MoETile* tl_w2_64 = x.d_moe_tiles[3] + (moe_tile_cap / 2);
        cudaSetDevice(x.gpu_id);
        if (use_m64) {
            kernels::moe_gpu_hist_and_plan_m64_kernel<<<1u, 512u, 0, x.stream>>>(
                x.d_top_idx, x.d_slot_of + (size_t)mi * (size_t)NE,
                x.d_gpu_moe_cursors, x.d_gpu_moe_tile_cnts,
                x.d_moe_tiles[0], x.d_moe_tiles[1], tl_w1_64,
                x.d_moe_tiles[2], x.d_moe_tiles[3], tl_w2_64,
                n_pairs, NE, n_tiles_w1, n_tiles_w2,
                n_tiles_w1, n_tiles_w2, (uint64_t)expert_bytes_loc);
        } else {
            kernels::moe_gpu_hist_and_plan_kernel<<<1u, 512u, 0, x.stream>>>(
                x.d_top_idx, x.d_slot_of + (size_t)mi * (size_t)NE,
                x.d_gpu_moe_cursors, x.d_gpu_moe_tile_cnts,
                x.d_moe_tiles[0], x.d_moe_tiles[1], x.d_moe_tiles[2], x.d_moe_tiles[3],
                n_pairs, NE, n_tiles_w1, n_tiles_w2, (uint64_t)expert_bytes_loc);
        }
        kernels::moe_gpu_scatter_pairs_kernel<<<(uint32_t)((n_pairs + 255) / 256), 256u, 0, x.stream>>>(
            x.d_top_idx, x.d_top_w, x.d_gpu_moe_cursors, x.d_moe_tok_idx, x.d_moe_tok_w,
            n_pairs, NE, K);
        kernels::launch_moe_gather_f32_to_f16(
            x.d_moe_x_f16, x.d_latent, x.d_moe_tok_idx, (uint32_t)n_pairs, (uint32_t)LD, x.stream);
        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<true><<<grid_m16, 128u, 0, x.stream>>>(
            x.d_moe_h_f16, x.d_moe_x_f16, x.d_expert_cache, x.d_moe_tiles[0], 0,
            FE_loc, LD, 0ull, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 0);
        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true><<<grid_m32, 128u, 0, x.stream>>>(
            x.d_moe_h_f16, x.d_moe_x_f16, x.d_expert_cache, x.d_moe_tiles[1], 0,
            FE_loc, LD, 0ull, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 1);
        if (use_m64) {
            kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<true, 8><<<grid_m64, 128u, 0, x.stream>>>(
                x.d_moe_h_f16, x.d_moe_x_f16, x.d_expert_cache, tl_w1_64, 0,
                FE_loc, LD, 0ull, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 4);
        }
        kernels::mxfp4_moe_grouped_m8n8k4_m16_kernel<false><<<grid_m16, 128u, 0, x.stream>>>(
            x.d_moe_y_f32, x.d_moe_h_f16, x.d_expert_cache, x.d_moe_tiles[2], 0,
            LD, FE_loc, (uint64_t)w1_bytes_loc, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 2);
        kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false><<<grid_m32, 128u, 0, x.stream>>>(
            x.d_moe_y_f32, x.d_moe_h_f16, x.d_expert_cache, x.d_moe_tiles[3], 0,
            LD, FE_loc, (uint64_t)w1_bytes_loc, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 3);
        if (use_m64) {
            kernels::mxfp4_moe_grouped_m8n8k4_4w8b_kernel<false, 8><<<grid_m64, 128u, 0, x.stream>>>(
                x.d_moe_y_f32, x.d_moe_h_f16, x.d_expert_cache, tl_w2_64, 0,
                LD, FE_loc, (uint64_t)w1_bytes_loc, cfg.sqrelu_clamp_scale, x.d_gpu_moe_tile_cnts + 5);
        }
        cudaMemsetAsync(routed_lat, 0, (size_t)T * LD * sizeof(float), x.stream);
        kernels::moe_scatter_accum_kernel<<<dim3((uint32_t)((LD + 255) / 256), (uint32_t)n_pairs), 256u, 0, x.stream>>>(
            routed_lat, x.d_moe_y_f32, x.d_moe_tok_idx, x.d_moe_tok_w, (uint32_t)n_pairs, (uint32_t)LD);
    }

    // ---- Exact MoE TP=2 (FE_loc=2048 + LD=768 FP32 AllReduce + fused Shared+up_proj AllReduce, Issue #67) ----
    bool run_moe_tp2(int mi, const __half* gate0, const __half* gate1,
                     const float* bias0, const float* bias1,
                     const __half* dp0, const __half* dp1,
                     const float* un0, const float* un1,
                     const __half* up0, const __half* up1,
                     const __half* sw1_0, const __half* sw1_1,
                     const __half* sw2_0, const __half* sw2_1,
                     int T, bool use_spin, std::string& err, int only_rank = -1) {
        const __half* gate[2] = {gate0, gate1};
        const float* bias[2] = {bias0, bias1};
        const __half* down_p[2] = {dp0, dp1};
        const float* up_n[2] = {un0, un1};
        const __half* up_p[2] = {up0, up1};
        const __half* sh_w1[2] = {sw1_0, sw1_1};
        const __half* sh_w2[2] = {sw2_0, sw2_1};
        const int rk_begin = (only_rank >= 0) ? only_rank : 0;
        const int rk_end   = (only_rank >= 0) ? (only_rank + 1) : 2;

        // 1. Router + DownProj (replicated -> identical routing on both GPUs) + Routed MXFP4 half-experts (FE_loc=2048)
        for (int rk = rk_begin; rk < rk_end; ++rk) {
            auto& x = r[rk];
            if (!linear_rank(rk, x.d_router_logits, gate[rk], x.d_rx, T, NE, E, err)) return false;
            if (!linear_rank(rk, x.d_latent, down_p[rk], x.d_rx, T, LD, E, err, 0.0f, true)) return false;
            cudaSetDevice(x.gpu_id);
            kernels::moe_router_split_kernel<<<(uint32_t)T, (NE == 512 && K <= 16) ? 32u : 256u, 0, x.stream>>>(
                x.d_top_idx, x.d_top_slot, x.d_top_w, nullptr,
                x.d_slot_of + (size_t)mi * NE, x.d_router_logits, bias[rk],
                (uint32_t)T, (uint32_t)NE, (uint32_t)K, cfg.router_bias_logit, cfg.routed_scale);
            if (T <= 4) {
                dim3 ug((uint32_t)((FE_loc + 15) / 16), (uint32_t)(T * K));
                kernels::mxfp4_moe_up_sqrelu_soa768_kernel<<<ug, 128u, 0, x.stream>>>(
                    x.d_moe_h_f16, x.d_latent, x.d_top_slot, x.d_expert_cache,
                    (uint32_t)T, (uint32_t)K, (uint32_t)FE_loc, expert_bytes_loc, cfg.sqrelu_clamp_scale);
                dim3 dg((uint32_t)((LD + 3) / 4), (uint32_t)T);
                kernels::mxfp4_moe_down_accum_soa_kernel<4, 5><<<dg, 160u, 0, x.stream>>>(
                    x.d_routed_lat, x.d_moe_h_f16, x.d_top_slot, x.d_top_w, x.d_expert_cache,
                    (uint32_t)T, (uint32_t)K, (uint32_t)FE_loc, (uint32_t)LD, w1_bytes_loc, expert_bytes_loc);
            } else {
                run_moe_gpu_tiles(rk, mi, T, x.d_routed_lat);
            }
            if (use_spin) {
                cudaSetDevice(x.gpu_id);
                if (!p2p.launch_spin_publish(rk, x.d_routed_lat, T * LD, x.stream, 0, err)) return false;
            }
        }

        // 2. Exact FP32 AllReduce in Latent space LD=768 — overlap P2P with independent Shared Expert (#70/#94)!
        if (!use_spin) {
            if (!p2p.start_peer_copy(r[0].d_routed_lat, r[1].d_routed_lat, T * LD, 0,
                                     r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                if (!linear_rank(rk, x.d_ffn_h, sh_w1[rk], x.d_sx, T, FE_loc, E, err)) return false;
                if (!sqrelu_linear_rank(rk, x.d_u2, sh_w2[rk], x.d_ffn_h, T, E, FE_loc, err, 0.0f)) return false;
            }
            if (!p2p.finish_peer_add(r[0].d_routed_lat, r[1].d_routed_lat, T * LD, 0,
                                     r[0].stream, r[1].stream, err)) return false;
        } else {
            // Spin path (#94): publish returned without waiting, so run the independent Shared Expert
            // on the same stream before waiting for/adding the peer's routed-latent partial.
            for (int rk = rk_begin; rk < rk_end; ++rk) {
                auto& x = r[rk];
                if (!linear_rank(rk, x.d_ffn_h, sh_w1[rk], x.d_sx, T, FE_loc, E, err)) return false;
                if (!sqrelu_linear_rank(rk, x.d_u2, sh_w2[rk], x.d_ffn_h, T, E, FE_loc, err, 0.0f)) return false;
            }
            for (int rk = rk_begin; rk < rk_end; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                if (!p2p.launch_spin_wait_add(rk, x.d_routed_lat, T * LD, x.stream, 0, err)) return false;
            }
        }

        // 3. up_norm + sharded up_proj[3072, 384] -> 1 fused FP32 AllReduce [T, 3072]
        for (int rk = rk_begin; rk < rk_end; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_routed_lat_n, x.d_routed_lat, up_n[rk], (uint32_t)T, (uint32_t)LD, cfg.norm_eps);
            cudaSetDevice(x.gpu_id);
            const size_t n_lat = (size_t)T * (size_t)LD;
            kernels::f32_to_f16_kernel<<<(uint32_t)((n_lat + 255) / 256), 256u, 0, x.stream>>>(x.d_x_f16, x.d_routed_lat_n, n_lat);
            const float alpha = 1.0f, beta = 1.0f;
            cublasStatus_t st = cublasGemmEx(
                x.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                E, T, LD / 2,
                &alpha,
                up_p[rk], CUDA_R_16F, LD / 2,
                x.d_x_f16 + rk * (LD / 2), CUDA_R_16F, LD,
                &beta,
                x.d_u2, CUDA_R_32F, E,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) { err = "TP2 up_proj cublasGemmEx failed"; return false; }
            if (use_spin) {
                cudaSetDevice(x.gpu_id);
                if (!p2p.launch_spin_wait(rk, x.d_u2, T * E, x.stream, 1, err)) return false;
            }
        }
        if (!use_spin) {
            return allreduce_fp32(r[0].d_u2, r[1].d_u2, T * E, false, 1, err);
        }
        return true;
    }

    // ---- Ping-Pong MoE Step 1 & Step 2 helpers (micro-batch mb in {0, 1}, #70) ----
    bool run_moe_step1_mb(int mi, int bi, int T, int mb, std::string& err) {
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            const auto& m = x.blocks[(size_t)bi].moe;
            if (!linear_rank(rk, x.d_router_logits, m.gate, x.d_rx_mb[mb], T, NE, E, err)) return false;
            if (!linear_rank(rk, x.d_latent, m.down_proj, x.d_rx_mb[mb], T, LD, E, err, 0.0f, true)) return false;
            cudaSetDevice(x.gpu_id);
            kernels::moe_router_split_kernel<<<(uint32_t)T, (NE == 512 && K <= 16) ? 32u : 256u, 0, x.stream>>>(
                x.d_top_idx, x.d_top_slot, x.d_top_w, nullptr,
                x.d_slot_of + (size_t)mi * NE, x.d_router_logits, m.router_bias,
                (uint32_t)T, (uint32_t)NE, (uint32_t)K, cfg.router_bias_logit, cfg.routed_scale);
            run_moe_gpu_tiles(rk, mi, T, x.d_routed_lat_mb[mb]);
        }
        return true;
    }

    bool run_moe_step2_mb(int bi, int T, int mb, std::string& err) {
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            const auto& m = x.blocks[(size_t)bi].moe;
            cudaSetDevice(x.gpu_id);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_routed_lat_n, x.d_routed_lat_mb[mb], m.up_norm, (uint32_t)T, (uint32_t)LD, cfg.norm_eps);
            if (!linear_rank(rk, x.d_ffn_h, m.sh_w1, x.d_sx_mb[mb], T, FE_loc, E, err)) return false;
            if (!sqrelu_linear_rank(rk, x.d_u2_mb[mb], m.sh_w2, x.d_ffn_h, T, E, FE_loc, err, 0.0f)) return false;
            cudaSetDevice(x.gpu_id);
            const size_t n_lat = (size_t)T * (size_t)LD;
            kernels::f32_to_f16_kernel<<<(uint32_t)((n_lat + 255) / 256), 256u, 0, x.stream>>>(x.d_x_f16, x.d_routed_lat_n, n_lat);
            const float alpha = 1.0f, beta = 1.0f;
            cublasStatus_t st = cublasGemmEx(
                x.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                E, T, LD / 2,
                &alpha,
                m.up_proj, CUDA_R_16F, LD / 2,
                x.d_x_f16 + rk * (LD / 2), CUDA_R_16F, LD,
                &beta,
                x.d_u2_mb[mb], CUDA_R_32F, E,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) { err = "TP2 up_proj cublasGemmEx failed"; return false; }
        }
        return true;
    }

    // ---- Helper methods for MTP hidden state & TP-sharded Prefix Cache (#68) ----
    bool copy_mtp_h_slice(int idx, std::string& err) {
        if (idx <= 0) return true;
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaError_t ce = cudaMemcpyAsync(x.d_mtp_h, x.d_mtp_h + (size_t)idx * E,
                                             (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, x.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        return true;
    }

    bool copy_mtp_h_next_to_h(std::string& err) {
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaError_t ce = cudaMemcpyAsync(x.d_mtp_h, x.d_mtp_h_next,
                                             (size_t)E * sizeof(float), cudaMemcpyDeviceToDevice, x.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        return true;
    }

    // Rank-contiguous prefix checkpoint save (#133): each rank's live GDP state is already one
    // contiguous blob in gdp_live_base, so copy rank 0 then rank 1 with two large D2H copies on
    // copy_stream and defer completion to the engine's pending-checkpoint flush via events.
    bool save_prefix_checkpoint(float* gdp_dst, float* mtp_h_dst,
                                cudaEvent_t ev_ready[2], cudaEvent_t ev_done[2],
                                std::string& err) {
        if (!gdp_dst || !ev_ready || !ev_done) {
            err = "TP2 prefix checkpoint save: null destination";
            return false;
        }
        if (r[0].gdp_live_total != r[1].gdp_live_total) {
            err = "TP2 prefix checkpoint save: rank state size mismatch";
            return false;
        }
        for (int rk = 0; rk < 2; ++rk) { ev_ready[rk] = nullptr; ev_done[rk] = nullptr; }
        auto fail = [&](cudaError_t ce, const char* what) {
            for (int rk = 0; rk < 2; ++rk) {
                cudaSetDevice(r[rk].gpu_id);
                if (ev_done[rk]) { cudaEventDestroy(ev_done[rk]); ev_done[rk] = nullptr; }
                if (ev_ready[rk]) { cudaEventDestroy(ev_ready[rk]); ev_ready[rk] = nullptr; }
            }
            err = std::string("TP2 prefix checkpoint save failed (") + what + "): " + cudaGetErrorString(ce);
            return false;
        };
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaError_t ce = cudaSetDevice(x.gpu_id);
            if (ce != cudaSuccess) return fail(ce, "cudaSetDevice");
            ce = cudaEventCreateWithFlags(&ev_ready[rk], cudaEventDisableTiming);
            if (ce != cudaSuccess) return fail(ce, "cudaEventCreate ready");
            ce = cudaEventCreateWithFlags(&ev_done[rk], cudaEventDisableTiming);
            if (ce != cudaSuccess) return fail(ce, "cudaEventCreate done");
            ce = cudaEventRecord(ev_ready[rk], x.stream);
            if (ce != cudaSuccess) return fail(ce, "cudaEventRecord ready");
            ce = cudaStreamWaitEvent(x.copy_stream, ev_ready[rk], 0);
            if (ce != cudaSuccess) return fail(ce, "cudaStreamWaitEvent ready");
            ce = cudaMemcpyAsync(gdp_dst + (size_t)rk * x.gdp_live_total, x.gdp_live_base,
                                 x.gdp_live_total * sizeof(float), cudaMemcpyDeviceToHost, x.copy_stream);
            if (ce != cudaSuccess) return fail(ce, "cudaMemcpyAsync gdp");
            if (rk == 0 && mtp_h_dst && x.mtp.loaded) {
                ce = cudaMemcpyAsync(mtp_h_dst, x.d_mtp_h, (size_t)E * sizeof(float),
                                     cudaMemcpyDeviceToHost, x.copy_stream);
                if (ce != cudaSuccess) return fail(ce, "cudaMemcpyAsync mtp_h");
            }
            ce = cudaEventRecord(ev_done[rk], x.copy_stream);
            if (ce != cudaSuccess) return fail(ce, "cudaEventRecord done");
            // Next compute on this rank must not overwrite the live GDP state before the D2H finishes.
            ce = cudaStreamWaitEvent(x.stream, ev_done[rk], 0);
            if (ce != cudaSuccess) return fail(ce, "cudaStreamWaitEvent done");
        }
        return true;
    }

    // Rank-contiguous prefix checkpoint restore (#133): two large H2D copies on each rank's compute
    // stream (stream-ordered; no host stream synchronization). The source checkpoint blob stays owned
    // by the engine's prefix_ckpts vector across the restore.
    bool restore_prefix_checkpoint(const float* gdp_src, const float* mtp_h_src, std::string& err) {
        if (!gdp_src) { err = "TP2 prefix checkpoint restore: null source"; return false; }
        if (r[0].gdp_live_total != r[1].gdp_live_total) {
            err = "TP2 prefix checkpoint restore: rank state size mismatch";
            return false;
        }
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaError_t ce = cudaMemcpyAsync(x.gdp_live_base, gdp_src + (size_t)rk * x.gdp_live_total,
                                             x.gdp_live_total * sizeof(float),
                                             cudaMemcpyHostToDevice, x.stream);
            if (ce != cudaSuccess) {
                err = std::string("TP2 prefix checkpoint restore failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (mtp_h_src && x.mtp.loaded) {
                ce = cudaMemcpyAsync(x.d_mtp_h, mtp_h_src, (size_t)E * sizeof(float),
                                     cudaMemcpyHostToDevice, x.stream);
                if (ce != cudaSuccess) {
                    err = std::string("TP2 prefix checkpoint restore failed (mtp_h): ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        return true;
    }

    // ---- Main TP=2 Forward Pass (all blocks + final norm + exact FP16 row-sharded LMHead) ----
    // Supports Dual-GPU CUDA Graph capture & replay for T=1..4 Decode/Verify (#69)!
    bool forward_microbatch(const int32_t* toks, int T, int pos0, bool compute_logits,
                            std::vector<float>* logits_out, bool save_gdp_snap,
                            bool all_logits_argmax, int32_t* out_argmax_toks,
                            bool save_mtp_h, std::vector<float>* all_logits_out,
                            kernels::MtpVerifyResult* out_gpu_verify,
                            const int32_t* gpu_verify_draft_toks,
                            std::string& err) {
        const bool use_spin = (T <= 4);
        const bool on_gpu_argmax = (!compute_logits && !all_logits_out && (all_logits_argmax || out_gpu_verify != nullptr));
        const bool use_graph = (opts.use_cuda_graph && use_spin && on_gpu_argmax);
        const bool need_dsa = (pos0 + T > cfg.dsa_top_k);
        const int gflags = (save_gdp_snap ? 1 : 0) | (save_mtp_h ? 2 : 0);

        // 1. Upload raw uint16 embeddings (+ d_pos for CUDA Graph) to both GPUs
        if (!wait_emb_host_buf(0, err)) return false;
        for (int t = 0; t < T; ++t) {
            int32_t id = toks[t];
            if (id < 0 || id >= cfg.vocab_size) id = 0;
            std::memcpy(h_emb_pin[0] + (size_t)t * E, h_tok_embd + (size_t)id * E, (size_t)E * sizeof(uint16_t));
        }
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaMemcpyAsync(x.d_emb_u16, h_emb_pin[0], (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, x.stream);
            if (!signal_emb_host_buf_rank(0, rk, err)) return false;
            if (use_graph) {
                cudaMemcpyAsync(x.d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, x.stream);
            }
        }
        emb_buf_busy[0] = true;

        // Helper: emit the full 44-block + LMHead (+ on-GPU argmax) pipeline for a single rank `rk`
        // (100% single-stream on `r[rk].stream` when `use_spin=true` -> Dual-GPU CUDA Graph safe!)
        auto emit_rank_body = [&](int rk, bool use_d_pos) -> bool {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            dim3 eg((uint32_t)((E + 255) / 256), (uint32_t)T);
            if (tok_embd_is_f16) {
                kernels::embed_replicate_u16_kernel<true><<<eg, 256u, 0, x.stream>>>(x.d_R, x.d_emb_u16, (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            } else {
                kernels::embed_replicate_u16_kernel<false><<<eg, 256u, 0, x.stream>>>(x.d_R, x.d_emb_u16, (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            }
            for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
                const auto& bs = cfg.blocks[(size_t)bi];
                const auto& bw = x.blocks[(size_t)bi];
                if (bs.mixer != 0) {
                    cudaSetDevice(x.gpu_id);
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_x, x.d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx, x.d_R, bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                    if (bs.mixer == 'M') {
                        const int gi = bs.gdp_idx;
                        const auto& g = bw.gdp;
                        if (T <= 4 && (E & 7) == 0) {
                            kernels::FusedGemvSpec<6> sp{};
                            const uint32_t d0 = (uint32_t)QK_DIM_loc, d1 = (uint32_t)(NH * QK_DIM_loc), d2 = (uint32_t)(NH * V_DIM_loc);
                            const uint32_t d3 = (uint32_t)VH_loc, d4 = (uint32_t)(NH * VH_loc), d5 = (uint32_t)V_DIM_loc;
                            sp.W[0] = g.wq;      sp.out[0] = x.d_q;    sp.out_dim[0] = d0; sp.blk_end[0] = (d0 + 7u) / 8u;
                            sp.W[1] = g.wk;      sp.out[1] = x.d_k;    sp.out_dim[1] = d1; sp.blk_end[1] = sp.blk_end[0] + (d1 + 7u) / 8u;
                            sp.W[2] = g.wv;      sp.out[2] = x.d_v;    sp.out_dim[2] = d2; sp.blk_end[2] = sp.blk_end[1] + (d2 + 7u) / 8u;
                            sp.W[3] = g.w_decay; sp.out[3] = x.d_dec;  sp.out_dim[3] = d3; sp.blk_end[3] = sp.blk_end[2] + (d3 + 7u) / 8u;
                            sp.W[4] = g.w_beta;  sp.out[4] = x.d_beta; sp.out_dim[4] = d4; sp.blk_end[4] = sp.blk_end[3] + (d4 + 7u) / 8u;
                            sp.W[5] = g.wo_gate; sp.out[5] = x.d_gate; sp.out_dim[5] = d5; sp.blk_end[5] = sp.blk_end[4] + (d5 + 7u) / 8u;
                            linear_fused_rank(rk, sp, x.d_x, T, E);
                        } else {
                            if (!linear_rank(rk, x.d_q, g.wq, x.d_x, T, QK_DIM_loc, E, err)) return false;
                            if (!linear_rank(rk, x.d_k, g.wk, x.d_x, T, NH * QK_DIM_loc, E, err)) return false;
                            if (!linear_rank(rk, x.d_v, g.wv, x.d_x, T, NH * V_DIM_loc, E, err)) return false;
                            if (!linear_rank(rk, x.d_gate, g.wo_gate, x.d_x, T, V_DIM_loc, E, err)) return false;
                            if (!linear_rank(rk, x.d_dec, g.w_decay, x.d_x, T, VH_loc, E, err)) return false;
                            if (!linear_rank(rk, x.d_beta, g.w_beta, x.d_x, T, NH * VH_loc, E, err)) return false;
                        }
                        cudaSetDevice(x.gpu_id);
                        const uint32_t c_tot = (uint32_t)(QK_DIM_loc + NH * QK_DIM_loc + NH * V_DIM_loc);
                        float* sq = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_q_hist[gi] - x.gdp_live_base)) : nullptr;
                        float* sk = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_k_hist[gi] - x.gdp_live_base)) : nullptr;
                        float* sv = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_v_hist[gi] - x.gdp_live_base)) : nullptr;
                        float* sS = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_S[gi] - x.gdp_live_base)) : nullptr;
                        const uint64_t snap_stride = (uint64_t)x.gdp_live_total;
                        kernels::conv1d_silu_qkv_kernel<<<(c_tot + 255u) / 256u, 256u, 0, x.stream>>>(
                            x.d_qc, x.gdp_q_hist[gi], x.d_q, g.q_conv, sq, (uint32_t)QK_DIM_loc,
                            x.d_kc, x.gdp_k_hist[gi], x.d_k, g.k_conv, sk, (uint32_t)(NH * QK_DIM_loc),
                            x.d_vc, x.gdp_v_hist[gi], x.d_v, g.v_conv, sv, (uint32_t)(NH * V_DIM_loc),
                            (uint32_t)T, (uint32_t)cfg.gdp_conv_kernel, snap_stride);
                        kernels::gdp_scan_cols_kernel<<<dim3((uint32_t)VH_loc, 4u), 32u, 0, x.stream>>>(
                            x.d_gdp_o, x.gdp_S[gi], x.d_qc, x.d_kc, x.d_vc, x.d_dec, x.d_beta,
                            g.a_log, g.dt_bias, (uint32_t)T, (uint32_t)QKH_loc, (uint32_t)VH_loc,
                            (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                            cfg.gdp_decay_lower_bound, sS, snap_stride);
                        const uint32_t grp_sz = (uint32_t)(V_DIM_loc / QKH_loc);
                        kernels::gdp_gated_rms_kernel<<<dim3((uint32_t)QKH_loc, (uint32_t)T), 256u, 0, x.stream>>>(
                            x.d_gdp_on, x.d_gdp_o, x.d_gate, g.o_norm, (uint32_t)T, (uint32_t)QKH_loc, grp_sz, cfg.norm_eps);
                        if (!linear_rank(rk, x.d_u, g.wo, x.d_gdp_on, T, E, V_DIM_loc, err)) return false;
                        cudaSetDevice(x.gpu_id);
                        if (!p2p.launch_spin_wait(rk, x.d_u, T * E, x.stream, 0, err)) return false;
                    } else {
                        if (!run_mqa_splitkv(bs.attn_idx, r[0].blocks[bi].mqa, r[1].blocks[bi].mqa,
                                             T, pos0, use_d_pos, true, err, rk)) return false;
                    }
                    cudaSetDevice(x.gpu_id);
                    if (bs.ffn != 0) {
                        const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                        const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_sx, x.d_R, x.d_u, nullptr, bw.attn_write, bw.attn_retain, fr, fn,
                            (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps);
                    } else {
                        dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)T);
                        kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                            x.d_R, x.d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    }
                } else if (bs.ffn != 0) {
                    cudaSetDevice(x.gpu_id);
                    const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                    const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_sx, x.d_R, fr, fn, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx, x.d_R, bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
                if (bs.ffn == 'E') {
                    const auto& m0 = r[0].blocks[(size_t)bi].moe;
                    const auto& m1 = r[1].blocks[(size_t)bi].moe;
                    if (!run_moe_tp2(bs.moe_idx, m0.gate, m1.gate, m0.router_bias, m1.router_bias,
                                     m0.down_proj, m1.down_proj, m0.up_norm, m1.up_norm,
                                     m0.up_proj, m1.up_proj, m0.sh_w1, m1.sh_w1, m0.sh_w2, m1.sh_w2,
                                     T, true, err, rk)) return false;
                } else if (bs.ffn == '-') {
                    const auto& f = bw.dense_ffn;
                    if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx, T, FD_loc, E, err)) return false;
                    if (!sqrelu_linear_rank(rk, x.d_u2, f.w2, x.d_ffn_h, T, E, FD_loc, err)) return false;
                    cudaSetDevice(x.gpu_id);
                    if (!p2p.launch_spin_wait(rk, x.d_u2, T * E, x.stream, 1, err)) return false;
                }
                if (bs.ffn != 0) {
                    cudaSetDevice(x.gpu_id);
                    const float* fw = (bs.ffn == 'E') ? bw.moe.ffn_write : bw.dense_ffn.ffn_write;
                    const float* frt = (bs.ffn == 'E') ? bw.moe.ffn_retain : bw.dense_ffn.ffn_retain;
                    dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)T);
                    kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                        x.d_R, x.d_u2, nullptr, fw, frt, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            }
            cudaSetDevice(x.gpu_id);
            if (save_mtp_h) {
                kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_mtp_h, x.d_R, x.d_wr_readout, x.d_final_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            }
            kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                x.d_x, x.d_R, x.d_wr_readout, x.d_final_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            if (!linear_rank(rk, x.d_logits, x.d_lm_head, x.d_x, T, x.v_loc, E, err)) return false;
            cudaSetDevice(x.gpu_id);
            kernels::tp2_logits_argmax_conf_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_argmax, x.d_argmax_v, nullptr, x.d_logits, x.v_loc, x.v_offset, T);
            return true;
        };

        // Fast path (#69): Dual-GPU CUDA Graph Replay/Capture for T=1..4 Greedy Decode/Verify!
        if (use_graph) {
            bool need_capture = false;
            for (int rk = 0; rk < 2; ++rk) {
                if (!r[rk].dec_graph[T] || r[rk].dec_graph_dsa[T] != need_dsa || r[rk].dec_graph_flags[T] != gflags) {
                    need_capture = true;
                }
            }
            if (need_capture) {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    cudaSetDevice(x.gpu_id);
                    if (x.dec_graph[T]) { cudaGraphExecDestroy(x.dec_graph[T]); x.dec_graph[T] = nullptr; }
                    cudaError_t ce = cudaStreamBeginCapture(x.stream, cudaStreamCaptureModeRelaxed);
                    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
                    bool ok = emit_rank_body(rk, true);
                    cudaGraph_t g = nullptr;
                    cudaError_t ee = cudaStreamEndCapture(x.stream, &g);
                    if (!ok || ee != cudaSuccess) {
                        if (g) cudaGraphDestroy(g);
                        if (ok) err = cudaGetErrorString(ee);
                        return false;
                    }
                    cudaError_t ie = cudaGraphInstantiate(&x.dec_graph[T], g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) { err = cudaGetErrorString(ie); return false; }
                    x.dec_graph_dsa[T] = need_dsa;
                    x.dec_graph_flags[T] = gflags;
                }
            }
            for (int rk = 0; rk < 2; ++rk) {
                cudaSetDevice(r[rk].gpu_id);
                cudaError_t le = cudaGraphLaunch(r[rk].dec_graph[T], r[rk].stream);
                if (le != cudaSuccess) { err = cudaGetErrorString(le); return false; }
            }
            int32_t idx0[4], idx1[4];
            float val0[4], val1[4];
            cudaSetDevice(r[0].gpu_id);
            cudaMemcpyAsync(idx0, r[0].d_argmax, (size_t)T * 4, cudaMemcpyDeviceToHost, r[0].stream);
            cudaMemcpyAsync(val0, r[0].d_argmax_v, (size_t)T * 4, cudaMemcpyDeviceToHost, r[0].stream);
            cudaSetDevice(r[1].gpu_id);
            cudaMemcpyAsync(idx1, r[1].d_argmax, (size_t)T * 4, cudaMemcpyDeviceToHost, r[1].stream);
            cudaMemcpyAsync(val1, r[1].d_argmax_v, (size_t)T * 4, cudaMemcpyDeviceToHost, r[1].stream);
            for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
            int32_t argm[4];
            for (int t = 0; t < T; ++t) {
                argm[t] = (val1[t] > val0[t]) ? idx1[t] : idx0[t];
                if (all_logits_argmax && out_argmax_toks) out_argmax_toks[t] = argm[t];
            }
            if (out_gpu_verify) {
                int n_acc = 0;
                for (int d = 0; d < T - 1; ++d) {
                    if (gpu_verify_draft_toks && argm[d] == gpu_verify_draft_toks[d]) ++n_acc;
                    else break;
                }
                out_gpu_verify->n_accept = n_acc;
                out_gpu_verify->bonus = argm[n_acc];
                if (save_mtp_h && n_acc > 0) {
                    if (!copy_mtp_h_slice(n_acc, err)) return false;
                }
            }
            return true;
        }

        // Standard eager path (Prefill T > 4, or full logits requested)
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            dim3 eg((uint32_t)((E + 255) / 256), (uint32_t)T);
            if (tok_embd_is_f16) {
                kernels::embed_replicate_u16_kernel<true><<<eg, 256u, 0, x.stream>>>(x.d_R, x.d_emb_u16, (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            } else {
                kernels::embed_replicate_u16_kernel<false><<<eg, 256u, 0, x.stream>>>(x.d_R, x.d_emb_u16, (uint32_t)T, (uint32_t)E, (uint32_t)WR);
            }
        }

        // 2. All blocks (GDP 32L + MQA 8L + standalone Dense FFN 4L, MoE 28L)
        for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
            const auto& bs = cfg.blocks[(size_t)bi];

            if (bs.mixer != 0) {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_x, x.d_R, bw.attn_read, bw.attn_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx, x.d_R, bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }

                // Mixer: GDP (12/12 v_heads) or MQA+DSA (Split-KV)
                if (bs.mixer == 'M') {
                    const int gi = bs.gdp_idx;
                    for (int rk = 0; rk < 2; ++rk) {
                        auto& x = r[rk];
                        const auto& g = x.blocks[(size_t)bi].gdp;
                        if (!linear_rank(rk, x.d_q, g.wq, x.d_x, T, QK_DIM_loc, E, err)) return false;
                        if (!linear_rank(rk, x.d_k, g.wk, x.d_x, T, NH * QK_DIM_loc, E, err, 0.0f, true)) return false;
                        if (!linear_rank(rk, x.d_v, g.wv, x.d_x, T, NH * V_DIM_loc, E, err, 0.0f, true)) return false;
                        if (!linear_rank(rk, x.d_gate, g.wo_gate, x.d_x, T, V_DIM_loc, E, err, 0.0f, true)) return false;
                        if (!linear_rank(rk, x.d_dec, g.w_decay, x.d_x, T, VH_loc, E, err, 0.0f, true)) return false;
                        if (!linear_rank(rk, x.d_beta, g.w_beta, x.d_x, T, NH * VH_loc, E, err, 0.0f, true)) return false;
                        cudaSetDevice(x.gpu_id);
                        if (!save_gdp_snap && T >= 64) {
                            const uint32_t ty = (uint32_t)((T + 63) / 64);
                            kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((QK_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                                x.d_qc, x.gdp_q_hist[gi], x.d_q, g.q_conv, (uint32_t)T, (uint32_t)QK_DIM_loc, (uint32_t)cfg.gdp_conv_kernel);
                            kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * QK_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                                x.d_kc, x.gdp_k_hist[gi], x.d_k, g.k_conv, (uint32_t)T, (uint32_t)(NH * QK_DIM_loc), (uint32_t)cfg.gdp_conv_kernel);
                            kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * V_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                                x.d_vc, x.gdp_v_hist[gi], x.d_v, g.v_conv, (uint32_t)T, (uint32_t)(NH * V_DIM_loc), (uint32_t)cfg.gdp_conv_kernel);
                        } else {
                            const uint32_t c_tot = (uint32_t)(QK_DIM_loc + NH * QK_DIM_loc + NH * V_DIM_loc);
                            float* sq = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_q_hist[gi] - x.gdp_live_base)) : nullptr;
                            float* sk = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_k_hist[gi] - x.gdp_live_base)) : nullptr;
                            float* sv = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_v_hist[gi] - x.gdp_live_base)) : nullptr;
                            const uint64_t snap_stride = (uint64_t)x.gdp_live_total;
                            kernels::conv1d_silu_qkv_kernel<<<(c_tot + 255u) / 256u, 256u, 0, x.stream>>>(
                                x.d_qc, x.gdp_q_hist[gi], x.d_q, g.q_conv, sq, (uint32_t)QK_DIM_loc,
                                x.d_kc, x.gdp_k_hist[gi], x.d_k, g.k_conv, sk, (uint32_t)(NH * QK_DIM_loc),
                                x.d_vc, x.gdp_v_hist[gi], x.d_v, g.v_conv, sv, (uint32_t)(NH * V_DIM_loc),
                                (uint32_t)T, (uint32_t)cfg.gdp_conv_kernel, snap_stride);
                        }
                        if (T >= 16 && !save_gdp_snap) {
                            kernels::gdp_chunkwise_wmma_kernel<<<dim3((uint32_t)VH_loc, 2u), 256u, sizeof(kernels::GdpChunkSmem), x.stream>>>(
                                x.d_gdp_o, x.gdp_S[gi], x.d_qc, x.d_kc, x.d_vc, x.d_dec, x.d_beta,
                                g.a_log, g.dt_bias, (uint32_t)T, (uint32_t)QKH_loc, (uint32_t)VH_loc, cfg.gdp_decay_lower_bound);
                        } else {
                            float* sS = save_gdp_snap ? (x.gdp_snap_base + (size_t)(x.gdp_S[gi] - x.gdp_live_base)) : nullptr;
                            kernels::gdp_scan_cols_kernel<<<dim3((uint32_t)VH_loc, 4u), 32u, 0, x.stream>>>(
                                x.d_gdp_o, x.gdp_S[gi], x.d_qc, x.d_kc, x.d_vc, x.d_dec, x.d_beta,
                                g.a_log, g.dt_bias, (uint32_t)T, (uint32_t)QKH_loc, (uint32_t)VH_loc,
                                (uint32_t)cfg.gdp_qk_head_dim, (uint32_t)cfg.gdp_v_head_dim, (uint32_t)NH,
                                cfg.gdp_decay_lower_bound, sS, (uint64_t)x.gdp_live_total);
                        }
                        const uint32_t grp_sz = (uint32_t)(V_DIM_loc / QKH_loc);
                        kernels::gdp_gated_rms_kernel<<<dim3((uint32_t)QKH_loc, (uint32_t)T), 256u, 0, x.stream>>>(
                            x.d_gdp_on, x.d_gdp_o, x.d_gate, g.o_norm, (uint32_t)T, (uint32_t)QKH_loc, grp_sz, cfg.norm_eps);
                        if (!linear_rank(rk, x.d_u, g.wo, x.d_gdp_on, T, E, V_DIM_loc, err)) return false;
                    }
                    if (!allreduce_fp32(r[0].d_u, r[1].d_u, T * E, use_spin, 0, err)) return false;
                } else {
                    if (!run_mqa_splitkv(bs.attn_idx, r[0].blocks[bi].mqa, r[1].blocks[bi].mqa,
                                         T, pos0, false, use_spin, err)) return false;
                }

                // Write mixer output to WR (and fuse FFN read if this block also has an FFN!)
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    if (bs.ffn != 0) {
                        const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                        const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_sx, x.d_R, x.d_u, nullptr, bw.attn_write, bw.attn_retain, fr, fn,
                            (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps);
                    } else {
                        dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)T);
                        kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                            x.d_R, x.d_u, nullptr, bw.attn_write, bw.attn_retain, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    }
                }
            } else if (bs.ffn != 0) {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                    const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                    kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_sx, x.d_R, fr, fn, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx, x.d_R, bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
            }

            // FFN: MoE (28L) or Dense FFN (4L)
            if (bs.ffn == 'E') {
                const auto& m0 = r[0].blocks[(size_t)bi].moe;
                const auto& m1 = r[1].blocks[(size_t)bi].moe;
                if (!run_moe_tp2(bs.moe_idx, m0.gate, m1.gate, m0.router_bias, m1.router_bias,
                                 m0.down_proj, m1.down_proj, m0.up_norm, m1.up_norm,
                                 m0.up_proj, m1.up_proj, m0.sh_w1, m1.sh_w1, m0.sh_w2, m1.sh_w2,
                                 T, use_spin, err)) return false;
            } else if (bs.ffn == '-') {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& f = x.blocks[(size_t)bi].dense_ffn;
                    if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx, T, FD_loc, E, err)) return false;
                    if (!sqrelu_linear_rank(rk, x.d_u2, f.w2, x.d_ffn_h, T, E, FD_loc, err)) return false;
                }
                if (!allreduce_fp32(r[0].d_u2, r[1].d_u2, T * E, use_spin, 1, err)) return false;
            }

            // Write FFN output to WR
            if (bs.ffn != 0) {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    const float* fw = (bs.ffn == 'E') ? bw.moe.ffn_write : bw.dense_ffn.ffn_write;
                    const float* frt = (bs.ffn == 'E') ? bw.moe.ffn_retain : bw.dense_ffn.ffn_retain;
                    dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)T);
                    kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                        x.d_R, x.d_u2, nullptr, fw, frt, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                }
            }
        }

        // 3. Save MTP hidden states if requested (d_mtp_h = wr_read_rms(d_R, readout, final_norm))
        if (save_mtp_h) {
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_mtp_h, x.d_R, x.d_wr_readout, x.d_final_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            }
        }

        // 4. Exact FP16 Row-Sharded LMHead (V/2 per GPU)
        if (compute_logits && logits_out) {
            logits_out->resize((size_t)cfg.vocab_size);
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                const float* R_last = x.d_R + (size_t)(T - 1) * WR * E;
                kernels::wr_read_rms_kernel<<<1u, (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_x, R_last, x.d_wr_readout, x.d_final_norm, 1u, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                if (!linear_rank(rk, x.d_logits, x.d_lm_head, x.d_x, 1, x.v_loc, E, err)) return false;
                cudaMemcpyAsync(logits_out->data() + x.v_offset, x.d_logits, (size_t)x.v_loc * sizeof(float), cudaMemcpyDeviceToHost, x.stream);
            }
            for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
        } else if (all_logits_out || all_logits_argmax || out_gpu_verify) {
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                kernels::wr_read_rms_kernel<<<(uint32_t)T, (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_x, x.d_R, x.d_wr_readout, x.d_final_norm, (uint32_t)T, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                if (!linear_rank(rk, x.d_logits, x.d_lm_head, x.d_x, T, x.v_loc, E, err)) return false;
            }
            if (on_gpu_argmax) {
                int32_t idx0[4], idx1[4];
                float val0[4], val1[4];
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    cudaSetDevice(x.gpu_id);
                    kernels::tp2_logits_argmax_conf_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                        x.d_argmax, x.d_argmax_v, nullptr, x.d_logits, x.v_loc, x.v_offset, T);
                    cudaMemcpyAsync(rk == 0 ? idx0 : idx1, x.d_argmax, (size_t)T * 4, cudaMemcpyDeviceToHost, x.stream);
                    cudaMemcpyAsync(rk == 0 ? val0 : val1, x.d_argmax_v, (size_t)T * 4, cudaMemcpyDeviceToHost, x.stream);
                }
                for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
                int32_t argm[4];
                for (int t = 0; t < T; ++t) {
                    argm[t] = (val1[t] > val0[t]) ? idx1[t] : idx0[t];
                    if (all_logits_argmax && out_argmax_toks) out_argmax_toks[t] = argm[t];
                }
                if (out_gpu_verify) {
                    int n_acc = 0;
                    for (int d = 0; d < T - 1; ++d) {
                        if (gpu_verify_draft_toks && argm[d] == gpu_verify_draft_toks[d]) ++n_acc;
                        else break;
                    }
                    out_gpu_verify->n_accept = n_acc;
                    out_gpu_verify->bonus = argm[n_acc];
                    if (save_mtp_h && n_acc > 0) {
                        if (!copy_mtp_h_slice(n_acc, err)) return false;
                    }
                }
            } else {
                const bool use_pin = (T <= (int)h_logits_pin_toks && h_logits_pin[0] && h_logits_pin[1]);
                std::vector<float> l0_fb, l1_fb;
                float* l0 = nullptr;
                float* l1 = nullptr;
                if (use_pin) {
                    l0 = h_logits_pin[0];
                    l1 = h_logits_pin[1];
                } else {
                    l0_fb.resize((size_t)T * r[0].v_loc);
                    l1_fb.resize((size_t)T * r[1].v_loc);
                    l0 = l0_fb.data();
                    l1 = l1_fb.data();
                }
                cudaSetDevice(r[0].gpu_id); cudaMemcpyAsync(l0, r[0].d_logits, (size_t)T * r[0].v_loc * 4, cudaMemcpyDeviceToHost, r[0].stream);
                cudaSetDevice(r[1].gpu_id); cudaMemcpyAsync(l1, r[1].d_logits, (size_t)T * r[1].v_loc * 4, cudaMemcpyDeviceToHost, r[1].stream);
                for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
                if (all_logits_out) {
                    all_logits_out->resize((size_t)T * cfg.vocab_size);
                    for (int t = 0; t < T; ++t) {
                        std::memcpy(all_logits_out->data() + (size_t)t * cfg.vocab_size, l0 + (size_t)t * r[0].v_loc, (size_t)r[0].v_loc * 4);
                        std::memcpy(all_logits_out->data() + (size_t)t * cfg.vocab_size + r[1].v_offset, l1 + (size_t)t * r[1].v_loc, (size_t)r[1].v_loc * 4);
                    }
                }
            }
        }
        return true;
    }

    // ---- Dual-Microbatch Ping-Pong Exact TP=2 Prefill (Issue #70) ----
    // Splits chunk T (up to 2*kTpBatchT=2048) into A (T0) and B (T1), overlapping 100% of
    // bidirectional P2P FP32 AllReduces on copy_stream behind the alternate micro-batch's GPU compute!
    bool forward_prefill_pingpong(const int32_t* toks, int T, int pos0, bool compute_logits,
                                  std::vector<float>* logits_out, bool save_mtp_h, std::string& err) {
        const int t_mb[2] = {T / 2, T - T / 2};
        const int p_mb[2] = {pos0, pos0 + t_mb[0]};

        // 1. Upload & replicate embeddings for both micro-batches (A -> d_R_mb[0], B -> d_R_mb[1])
        for (int m = 0; m < 2; ++m) {
            const int tm = t_mb[m];
            const int32_t* tok_m = toks + (m == 0 ? 0 : t_mb[0]);
            if (!wait_emb_host_buf(m, err)) return false;
            for (int t = 0; t < tm; ++t) {
                int32_t id = tok_m[t];
                if (id < 0 || id >= cfg.vocab_size) id = 0;
                std::memcpy(h_emb_pin[m] + (size_t)t * E, h_tok_embd + (size_t)id * E, (size_t)E * sizeof(uint16_t));
            }
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                cudaMemcpyAsync(x.d_emb_u16, h_emb_pin[m], (size_t)tm * E * sizeof(uint16_t), cudaMemcpyHostToDevice, x.stream);
                if (!signal_emb_host_buf_rank(m, rk, err)) return false;
                dim3 eg((uint32_t)((E + 255) / 256), (uint32_t)tm);
                if (tok_embd_is_f16) {
                    kernels::embed_replicate_u16_kernel<true><<<eg, 256u, 0, x.stream>>>(x.d_R_mb[m], x.d_emb_u16, (uint32_t)tm, (uint32_t)E, (uint32_t)WR);
                } else {
                    kernels::embed_replicate_u16_kernel<false><<<eg, 256u, 0, x.stream>>>(x.d_R_mb[m], x.d_emb_u16, (uint32_t)tm, (uint32_t)E, (uint32_t)WR);
                }
            }
            emb_buf_busy[m] = true;
        }

        auto run_gdp_mb = [&](int bi, int gi, int m) -> bool {
            const int tm = t_mb[m];
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                const auto& g = x.blocks[(size_t)bi].gdp;
                float* dx = x.d_x_mb[m];
                if (!linear_rank(rk, x.d_q, g.wq, dx, tm, QK_DIM_loc, E, err)) return false;
                if (!linear_rank(rk, x.d_k, g.wk, dx, tm, NH * QK_DIM_loc, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_v, g.wv, dx, tm, NH * V_DIM_loc, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_gate, g.wo_gate, dx, tm, V_DIM_loc, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_dec, g.w_decay, dx, tm, VH_loc, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_beta, g.w_beta, dx, tm, NH * VH_loc, E, err, 0.0f, true)) return false;
                cudaSetDevice(x.gpu_id);
                const uint32_t ty = (uint32_t)((tm + 63) / 64);
                kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((QK_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                    x.d_qc, x.gdp_q_hist[gi], x.d_q, g.q_conv, (uint32_t)tm, (uint32_t)QK_DIM_loc, (uint32_t)cfg.gdp_conv_kernel);
                kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * QK_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                    x.d_kc, x.gdp_k_hist[gi], x.d_k, g.k_conv, (uint32_t)tm, (uint32_t)(NH * QK_DIM_loc), (uint32_t)cfg.gdp_conv_kernel);
                kernels::conv1d_silu_2d_kernel<<<dim3((uint32_t)((NH * V_DIM_loc + 255) / 256), ty), 256u, 0, x.stream>>>(
                    x.d_vc, x.gdp_v_hist[gi], x.d_v, g.v_conv, (uint32_t)tm, (uint32_t)(NH * V_DIM_loc), (uint32_t)cfg.gdp_conv_kernel);
                kernels::gdp_chunkwise_wmma_kernel<<<dim3((uint32_t)VH_loc, 2u), 256u, sizeof(kernels::GdpChunkSmem), x.stream>>>(
                    x.d_gdp_o, x.gdp_S[gi], x.d_qc, x.d_kc, x.d_vc, x.d_dec, x.d_beta,
                    g.a_log, g.dt_bias, (uint32_t)tm, (uint32_t)QKH_loc, (uint32_t)VH_loc, cfg.gdp_decay_lower_bound);
                const uint32_t grp_sz = (uint32_t)(V_DIM_loc / QKH_loc);
                kernels::gdp_gated_rms_kernel<<<dim3((uint32_t)QKH_loc, (uint32_t)tm), 256u, 0, x.stream>>>(
                    x.d_gdp_on, x.d_gdp_o, x.d_gate, g.o_norm, (uint32_t)tm, (uint32_t)QKH_loc, grp_sz, cfg.norm_eps);
                if (!linear_rank(rk, x.d_u_mb[m], g.wo, x.d_gdp_on, tm, E, V_DIM_loc, err)) return false;
            }
            return true;
        };

        auto finish_ffn_write = [&](int bi_prev, int m) -> bool {
            const auto& bs_p = cfg.blocks[(size_t)bi_prev];
            if (!p2p.finish_peer_add(r[0].d_u2_mb[m], r[1].d_u2_mb[m], t_mb[m] * E, m,
                                     r[0].stream, r[1].stream, err)) return false;
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                const auto& bw = x.blocks[(size_t)bi_prev];
                cudaSetDevice(x.gpu_id);
                const float* fw = (bs_p.ffn == 'E') ? bw.moe.ffn_write : bw.dense_ffn.ffn_write;
                const float* frt = (bs_p.ffn == 'E') ? bw.moe.ffn_retain : bw.dense_ffn.ffn_retain;
                dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)t_mb[m]);
                kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                    x.d_R_mb[m], x.d_u2_mb[m], nullptr, fw, frt, (uint32_t)t_mb[m], (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
            }
            return true;
        };

        bool pending_u2_m1 = false;
        int pending_u2_bi = -1;

        for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
            const auto& bs = cfg.blocks[(size_t)bi];

            if (bs.mixer != 0) {
                // Mixer Micro-batch 0 (runs in parallel with pending_u2_m1 from previous block!)
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_x_mb[0], x.d_R_mb[0], bw.attn_read, bw.attn_norm, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx_mb[0], x.d_R_mb[0], bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
                if (bs.mixer == 'M') {
                    if (!run_gdp_mb(bi, bs.gdp_idx, 0)) return false;
                } else {
                    if (!run_mqa_splitkv(bs.attn_idx, r[0].blocks[bi].mqa, r[1].blocks[bi].mqa,
                                         t_mb[0], p_mb[0], false, false, err, -1, 0, true)) return false;
                }
                if (!p2p.start_peer_copy(r[0].d_u_mb[0], r[1].d_u_mb[0], t_mb[0] * E, 0,
                                         r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;

                // Flush previous block's m=1 FFN write before m=1 reads d_R_mb[1]
                if (pending_u2_m1) {
                    if (!finish_ffn_write(pending_u2_bi, 1)) return false;
                    pending_u2_m1 = false;
                }

                // Mixer Micro-batch 1 (runs in parallel with d_u_mb[0] P2P copy!)
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_x_mb[1], x.d_R_mb[1], bw.attn_read, bw.attn_norm, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx_mb[1], x.d_R_mb[1], bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
                if (bs.mixer == 'M') {
                    if (!run_gdp_mb(bi, bs.gdp_idx, 1)) return false;
                } else {
                    if (!run_mqa_splitkv(bs.attn_idx, r[0].blocks[bi].mqa, r[1].blocks[bi].mqa,
                                         t_mb[1], p_mb[1], false, false, err, -1, 1, true)) return false;
                }
                if (!p2p.start_peer_copy(r[0].d_u_mb[1], r[1].d_u_mb[1], t_mb[1] * E, 1,
                                         r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;

                // Finish Mixer m=0 (+ launch FFN step1 m=0 in parallel with d_u_mb[1] copy!)
                if (!p2p.finish_peer_add(r[0].d_u_mb[0], r[1].d_u_mb[0], t_mb[0] * E, 0,
                                         r[0].stream, r[1].stream, err)) return false;
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    if (bs.ffn != 0) {
                        const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                        const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_sx_mb[0], x.d_R_mb[0], x.d_u_mb[0], nullptr, bw.attn_write, bw.attn_retain, fr, fn,
                            (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps);
                    } else {
                        dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)t_mb[0]);
                        kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                            x.d_R_mb[0], x.d_u_mb[0], nullptr, bw.attn_write, bw.attn_retain, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    }
                }
                if (bs.ffn == 'E') {
                    if (!run_moe_step1_mb(bs.moe_idx, bi, t_mb[0], 0, err)) return false;
                    if (!p2p.start_peer_copy(r[0].d_routed_lat_mb[0], r[1].d_routed_lat_mb[0], t_mb[0] * LD, 0,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                } else if (bs.ffn == '-') {
                    for (int rk = 0; rk < 2; ++rk) {
                        auto& x = r[rk];
                        const auto& f = x.blocks[(size_t)bi].dense_ffn;
                        if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx_mb[0], t_mb[0], FD_loc, E, err)) return false;
                        if (!sqrelu_linear_rank(rk, x.d_u2_mb[0], f.w2, x.d_ffn_h, t_mb[0], E, FD_loc, err)) return false;
                    }
                    if (!p2p.start_peer_copy(r[0].d_u2_mb[0], r[1].d_u2_mb[0], t_mb[0] * E, 0,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                }

                // Finish Mixer m=1 (+ launch FFN step1 m=1 in parallel with m=0 FFN copy!)
                if (!p2p.finish_peer_add(r[0].d_u_mb[1], r[1].d_u_mb[1], t_mb[1] * E, 1,
                                         r[0].stream, r[1].stream, err)) return false;
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    if (bs.ffn != 0) {
                        const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                        const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                        kernels::wr_write_and_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_sx_mb[1], x.d_R_mb[1], x.d_u_mb[1], nullptr, bw.attn_write, bw.attn_retain, fr, fn,
                            (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget, cfg.norm_eps);
                    } else {
                        dim3 wg((uint32_t)((E + 255) / 256), (uint32_t)t_mb[1]);
                        kernels::wr_write_kernel<<<wg, 256u, 0, x.stream>>>(
                            x.d_R_mb[1], x.d_u_mb[1], nullptr, bw.attn_write, bw.attn_retain, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.wr_max_forget);
                    }
                }
                if (bs.ffn == 'E') {
                    if (!run_moe_step1_mb(bs.moe_idx, bi, t_mb[1], 1, err)) return false;
                    if (!p2p.start_peer_copy(r[0].d_routed_lat_mb[1], r[1].d_routed_lat_mb[1], t_mb[1] * LD, 1,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                } else if (bs.ffn == '-') {
                    for (int rk = 0; rk < 2; ++rk) {
                        auto& x = r[rk];
                        const auto& f = x.blocks[(size_t)bi].dense_ffn;
                        if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx_mb[1], t_mb[1], FD_loc, E, err)) return false;
                        if (!sqrelu_linear_rank(rk, x.d_u2_mb[1], f.w2, x.d_ffn_h, t_mb[1], E, FD_loc, err)) return false;
                    }
                    if (!p2p.start_peer_copy(r[0].d_u2_mb[1], r[1].d_u2_mb[1], t_mb[1] * E, 1,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                }
            } else if (bs.ffn != 0) {
                // Standalone FFN block (no mixer)
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                    const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                    kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_sx_mb[0], x.d_R_mb[0], fr, fn, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx_mb[0], x.d_R_mb[0], bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
                if (bs.ffn == 'E') {
                    if (!run_moe_step1_mb(bs.moe_idx, bi, t_mb[0], 0, err)) return false;
                    if (!p2p.start_peer_copy(r[0].d_routed_lat_mb[0], r[1].d_routed_lat_mb[0], t_mb[0] * LD, 0,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                } else {
                    for (int rk = 0; rk < 2; ++rk) {
                        auto& x = r[rk];
                        const auto& f = x.blocks[(size_t)bi].dense_ffn;
                        if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx_mb[0], t_mb[0], FD_loc, E, err)) return false;
                        if (!sqrelu_linear_rank(rk, x.d_u2_mb[0], f.w2, x.d_ffn_h, t_mb[0], E, FD_loc, err)) return false;
                    }
                    if (!p2p.start_peer_copy(r[0].d_u2_mb[0], r[1].d_u2_mb[0], t_mb[0] * E, 0,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                }

                if (pending_u2_m1) {
                    if (!finish_ffn_write(pending_u2_bi, 1)) return false;
                    pending_u2_m1 = false;
                }
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    const auto& bw = x.blocks[(size_t)bi];
                    cudaSetDevice(x.gpu_id);
                    const float* fr = (bs.ffn == 'E') ? bw.moe.ffn_read : bw.dense_ffn.ffn_read;
                    const float* fn = (bs.ffn == 'E') ? bw.moe.ffn_norm : bw.dense_ffn.ffn_norm;
                    kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                        x.d_sx_mb[1], x.d_R_mb[1], fr, fn, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    if (bs.ffn == 'E') {
                        kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                            x.d_rx_mb[1], x.d_R_mb[1], bw.moe.sc_read, bw.moe.sc_norm, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                    }
                }
                if (bs.ffn == 'E') {
                    if (!run_moe_step1_mb(bs.moe_idx, bi, t_mb[1], 1, err)) return false;
                    if (!p2p.start_peer_copy(r[0].d_routed_lat_mb[1], r[1].d_routed_lat_mb[1], t_mb[1] * LD, 1,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                } else {
                    for (int rk = 0; rk < 2; ++rk) {
                        auto& x = r[rk];
                        const auto& f = x.blocks[(size_t)bi].dense_ffn;
                        if (!linear_rank(rk, x.d_ffn_h, f.w1, x.d_sx_mb[1], t_mb[1], FD_loc, E, err)) return false;
                        if (!sqrelu_linear_rank(rk, x.d_u2_mb[1], f.w2, x.d_ffn_h, t_mb[1], E, FD_loc, err)) return false;
                    }
                    if (!p2p.start_peer_copy(r[0].d_u2_mb[1], r[1].d_u2_mb[1], t_mb[1] * E, 1,
                                             r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
                }
            }

            // Finish FFN (MoE Step 2 Ping-Pong + defer m=1 wr_write across block boundary!)
            if (bs.ffn == 'E') {
                if (!p2p.finish_peer_add(r[0].d_routed_lat_mb[0], r[1].d_routed_lat_mb[0], t_mb[0] * LD, 0,
                                         r[0].stream, r[1].stream, err)) return false;
                if (!run_moe_step2_mb(bi, t_mb[0], 0, err)) return false;
                if (!p2p.start_peer_copy(r[0].d_u2_mb[0], r[1].d_u2_mb[0], t_mb[0] * E, 0,
                                         r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;

                if (!p2p.finish_peer_add(r[0].d_routed_lat_mb[1], r[1].d_routed_lat_mb[1], t_mb[1] * LD, 1,
                                         r[0].stream, r[1].stream, err)) return false;
                if (!run_moe_step2_mb(bi, t_mb[1], 1, err)) return false;
                if (!p2p.start_peer_copy(r[0].d_u2_mb[1], r[1].d_u2_mb[1], t_mb[1] * E, 1,
                                         r[0].stream, r[1].stream, r[0].copy_stream, r[1].copy_stream, err)) return false;
            }
            if (bs.ffn != 0) {
                if (!finish_ffn_write(bi, 0)) return false;
                pending_u2_m1 = true;
                pending_u2_bi = bi;
            }
        }

        if (pending_u2_m1) {
            if (!finish_ffn_write(pending_u2_bi, 1)) return false;
        }

        if (save_mtp_h) {
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[0], (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_mtp_h, x.d_R_mb[0], x.d_wr_readout, x.d_final_norm, (uint32_t)t_mb[0], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                kernels::wr_read_rms_kernel<<<(uint32_t)t_mb[1], (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_mtp_h + (size_t)t_mb[0] * E, x.d_R_mb[1], x.d_wr_readout, x.d_final_norm, (uint32_t)t_mb[1], (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
            }
        }

        if (compute_logits && logits_out) {
            logits_out->resize((size_t)cfg.vocab_size);
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                const float* R_last = x.d_R_mb[1] + (size_t)(t_mb[1] - 1) * WR * E;
                kernels::wr_read_rms_kernel<<<1u, (uint32_t)(E >> 2), 0, x.stream>>>(
                    x.d_x_mb[1], R_last, x.d_wr_readout, x.d_final_norm, 1u, (uint32_t)E, (uint32_t)WR, cfg.norm_eps);
                if (!linear_rank(rk, x.d_logits, x.d_lm_head, x.d_x_mb[1], 1, x.v_loc, E, err)) return false;
                cudaMemcpyAsync(logits_out->data() + x.v_offset, x.d_logits, (size_t)x.v_loc * sizeof(float), cudaMemcpyDeviceToHost, x.stream);
            }
            for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
        }
        return true;
    }

    bool forward_chunk(int start_pos, const int32_t* toks, int T, bool compute_logits, std::vector<float>* logits_out,
                       std::string& err, bool save_gdp_snap = false, bool all_logits_argmax = false,
                       int32_t* out_argmax_toks = nullptr, bool save_mtp_h = false,
                       std::vector<float>* all_logits_out = nullptr,
                       kernels::MtpVerifyResult* out_gpu_verify = nullptr,
                       const int32_t* gpu_verify_draft_toks = nullptr) {
        if (T >= 256 && T <= 2 * kTpBatchT && !save_gdp_snap && !all_logits_argmax &&
            !out_gpu_verify && !all_logits_out) {
            if (!forward_prefill_pingpong(toks, T, start_pos, compute_logits, logits_out, save_mtp_h, err)) {
                return false;
            }
            pos = start_pos + T;
            return true;
        }
        int off = 0;
        while (off < T) {
            const int cur = std::min(kTpBatchT, T - off);
            const bool is_last = (off + cur == T);
            if (!forward_microbatch(toks + off, cur, start_pos + off,
                                    is_last && compute_logits, is_last ? logits_out : nullptr,
                                    save_gdp_snap, all_logits_argmax,
                                    out_argmax_toks ? (out_argmax_toks + off) : nullptr,
                                    save_mtp_h && is_last, is_last ? all_logits_out : nullptr,
                                    is_last ? out_gpu_verify : nullptr, gpu_verify_draft_toks, err)) {
                return false;
            }
            off += cur;
        }
        pos = start_pos + T;
        return true;
    }

    bool mtp_forward(const int32_t* toks, int T, int start_mtp_pos, bool compute_next_tok,
                     bool write_h_next, int32_t* next_tok_out, std::vector<float>* draft_logits_out,
                     float* out_conf_prob, std::string& err, int h_off = 0) {
        if (!r[0].mtp.loaded) { err = "TP2 MTP not loaded"; return false; }
        if (T > kTpBatchT) {
            int off = 0;
            while (off < T) {
                const int cur = std::min(kTpBatchT, T - off);
                const bool is_last = (off + cur == T);
                if (!mtp_forward(toks + off, cur, start_mtp_pos + off,
                                 is_last && compute_next_tok, is_last && write_h_next,
                                 is_last ? next_tok_out : nullptr, is_last ? draft_logits_out : nullptr,
                                 is_last ? out_conf_prob : nullptr, err, h_off + off)) {
                    return false;
                }
                off += cur;
            }
            return true;
        }
        const bool use_spin = (T <= 4);
        const int kv_idx = cfg.n_attn_layers;
        const bool fast_draft = (T == 1 && compute_next_tok && draft_logits_out == nullptr);
        const bool use_graph = (opts.use_cuda_graph && fast_draft);
        const bool need_dsa = (start_mtp_pos + T > cfg.dsa_top_k);

        if (!wait_emb_host_buf(2, err)) return false;
        for (int t = 0; t < T; ++t) {
            int32_t id = toks[t];
            if (id < 0 || id >= cfg.vocab_size) id = 0;
            std::memcpy(h_mtp_emb_pin + (size_t)t * E, h_tok_embd + (size_t)id * E, (size_t)E * sizeof(uint16_t));
        }
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            cudaMemcpyAsync(x.d_mtp_emb, h_mtp_emb_pin, (size_t)T * E * sizeof(uint16_t), cudaMemcpyHostToDevice, x.stream);
            if (!signal_emb_host_buf_rank(2, rk, err)) return false;
            if (use_graph) {
                cudaMemcpyAsync(x.d_pos, &start_mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, x.stream);
            }
        }
        emb_buf_busy[2] = true;

        // Fast path (#69): Dual-GPU CUDA Graph + on-GPU argmax & softmax confidence for T=1 MTP Draft!
        if (use_graph) {
            auto emit_mtp_rank = [&](int rk) -> bool {
                auto& x = r[rk];
                cudaSetDevice(x.gpu_id);
                const float* mtp_h_in = x.d_mtp_h + (size_t)h_off * E;
                if (tok_embd_is_f16) {
                    kernels::mtp_concat_norm_u16_kernel<true><<<1u, 256u, 0, x.stream>>>(
                        x.d_mtp_cat, x.d_mtp_emb, mtp_h_in, x.mtp.norm_e, x.mtp.norm_h, 1u, (uint32_t)E, cfg.norm_eps);
                } else {
                    kernels::mtp_concat_norm_u16_kernel<false><<<1u, 256u, 0, x.stream>>>(
                        x.d_mtp_cat, x.d_mtp_emb, mtp_h_in, x.mtp.norm_e, x.mtp.norm_h, 1u, (uint32_t)E, cfg.norm_eps);
                }
                if (!linear_rank(rk, x.d_mtp_res, x.mtp.linear, x.d_mtp_cat, 1, E, 2 * E, err)) return false;
                cudaSetDevice(x.gpu_id);
                kernels::rmsnorm_kernel<<<1u, 256u, 0, x.stream>>>(x.d_x, x.d_mtp_res, x.mtp.attn_norm, 1u, (uint32_t)E, cfg.norm_eps);
                if (!run_mqa_splitkv(kv_idx, r[0].mtp.mqa, r[1].mtp.mqa, 1, start_mtp_pos, true, true, err, rk)) return false;
                cudaSetDevice(x.gpu_id);
                kernels::rmsnorm_kernel<<<1u, 256u, 0, x.stream>>>(x.d_rx, x.d_mtp_res, x.mtp.sc_norm, 1u, (uint32_t)E, cfg.norm_eps);
                kernels::p2p_add_fp32_kernel<<<(E / 4 + 255) / 256, 256u, 0, x.stream>>>(x.d_mtp_res, x.d_u, E);
                kernels::rmsnorm_kernel<<<1u, 256u, 0, x.stream>>>(x.d_sx, x.d_mtp_res, x.mtp.ffn_norm, 1u, (uint32_t)E, cfg.norm_eps);
                if (!run_moe_tp2(r[0].mtp.moe_idx, r[0].mtp.gate, r[1].mtp.gate, r[0].mtp.router_bias, r[1].mtp.router_bias,
                                 r[0].mtp.down_proj, r[1].mtp.down_proj, r[0].mtp.up_norm, r[1].mtp.up_norm,
                                 r[0].mtp.up_proj, r[1].mtp.up_proj, r[0].mtp.sh_w1, r[1].mtp.sh_w1, r[0].mtp.sh_w2, r[1].mtp.sh_w2,
                                 1, true, err, rk)) return false;
                cudaSetDevice(x.gpu_id);
                kernels::p2p_add_fp32_kernel<<<(E / 4 + 255) / 256, 256u, 0, x.stream>>>(x.d_mtp_res, x.d_u2, E);
                float* h_dst = write_h_next ? x.d_mtp_h_next : x.d_mtp_h;
                kernels::rmsnorm_kernel<<<1u, 256u, 0, x.stream>>>(h_dst, x.d_mtp_res, x.mtp.norm_out, 1u, (uint32_t)E, cfg.norm_eps);
                if (!linear_rank(rk, x.d_logits, x.d_lm_head, h_dst, 1, x.v_loc, E, err)) return false;
                cudaSetDevice(x.gpu_id);
                kernels::tp2_logits_argmax_conf_kernel<<<1u, 256u, 0, x.stream>>>(
                    x.d_argmax, x.d_argmax_v, x.d_argmax_se, x.d_logits, x.v_loc, x.v_offset, 1);
                return true;
            };
            bool need_capture = false;
            for (int rk = 0; rk < 2; ++rk) {
                if (!r[rk].mtp_graph || r[rk].mtp_graph_dsa != need_dsa ||
                    r[rk].mtp_graph_hnext != write_h_next || r[rk].mtp_graph_h_off != h_off) {
                    need_capture = true;
                }
            }
            if (need_capture) {
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    cudaSetDevice(x.gpu_id);
                    if (x.mtp_graph) { cudaGraphExecDestroy(x.mtp_graph); x.mtp_graph = nullptr; }
                    cudaError_t ce = cudaStreamBeginCapture(x.stream, cudaStreamCaptureModeRelaxed);
                    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
                    bool ok = emit_mtp_rank(rk);
                    cudaGraph_t g = nullptr;
                    cudaError_t ee = cudaStreamEndCapture(x.stream, &g);
                    if (!ok || ee != cudaSuccess) {
                        if (g) cudaGraphDestroy(g);
                        if (ok) err = cudaGetErrorString(ee);
                        return false;
                    }
                    cudaError_t ie = cudaGraphInstantiate(&x.mtp_graph, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) { err = cudaGetErrorString(ie); return false; }
                    x.mtp_graph_dsa = need_dsa;
                    x.mtp_graph_hnext = write_h_next;
                    x.mtp_graph_h_off = h_off;
                }
            }
            for (int rk = 0; rk < 2; ++rk) {
                cudaSetDevice(r[rk].gpu_id);
                cudaError_t le = cudaGraphLaunch(r[rk].mtp_graph, r[rk].stream);
                if (le != cudaSuccess) { err = cudaGetErrorString(le); return false; }
            }
            int32_t idx[2]; float val[2], se[2];
            for (int rk = 0; rk < 2; ++rk) {
                cudaSetDevice(r[rk].gpu_id);
                cudaMemcpyAsync(&idx[rk], r[rk].d_argmax, 4, cudaMemcpyDeviceToHost, r[rk].stream);
                cudaMemcpyAsync(&val[rk], r[rk].d_argmax_v, 4, cudaMemcpyDeviceToHost, r[rk].stream);
                cudaMemcpyAsync(&se[rk], r[rk].d_argmax_se, 4, cudaMemcpyDeviceToHost, r[rk].stream);
            }
            for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
            const int win = (val[1] > val[0]) ? 1 : 0;
            if (next_tok_out) *next_tok_out = idx[win];
            if (out_conf_prob) {
                const float gmax = val[win];
                const double sum_tot = (double)se[0] * std::exp((double)(val[0] - gmax))
                                     + (double)se[1] * std::exp((double)(val[1] - gmax));
                *out_conf_prob = (float)(1.0 / sum_tot);
            }
            return true;
        }

        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            const float* mtp_h_in = x.d_mtp_h + (size_t)h_off * E;
            if (tok_embd_is_f16) {
                kernels::mtp_concat_norm_u16_kernel<true><<<(uint32_t)T, 256u, 0, x.stream>>>(
                    x.d_mtp_cat, x.d_mtp_emb, mtp_h_in, x.mtp.norm_e, x.mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            } else {
                kernels::mtp_concat_norm_u16_kernel<false><<<(uint32_t)T, 256u, 0, x.stream>>>(
                    x.d_mtp_cat, x.d_mtp_emb, mtp_h_in, x.mtp.norm_e, x.mtp.norm_h, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            }
            if (!linear_rank(rk, x.d_mtp_res, x.mtp.linear, x.d_mtp_cat, T, E, 2 * E, err)) return false;
            cudaSetDevice(x.gpu_id);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_x, x.d_mtp_res, x.mtp.attn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
        }

        // KV-only prefill fast path (#65)
        if (!compute_next_tok && !write_h_next && draft_logits_out == nullptr) {
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                if (!linear_rank(rk, x.d_k, x.mtp.mqa.wk, x.d_x, T, KV_DIM, E, err)) return false;
                if (!linear_rank(rk, x.d_v, x.mtp.mqa.wv, x.d_x, T, KV_DIM, E, err, 0.0f, true)) return false;
                if (!linear_rank(rk, x.d_idx_k_tmp, x.mtp.mqa.idx_wk, x.d_x, T, ID, E, err, 0.0f, true)) return false;
                cudaSetDevice(x.gpu_id);
                kernels::kv_store_q8_splitkv_kernel<<<dim3(1u, (uint32_t)T), 256u, 0, x.stream>>>(
                    x.kv_k_q8[kv_idx], x.kv_k_s[kv_idx], x.kv_v_q8[kv_idx], x.kv_v_s[kv_idx],
                    x.d_k, x.d_v, (uint32_t)T, (uint32_t)KV_DIM, (uint32_t)start_mtp_pos, nullptr, (uint32_t)rk);
                kernels::layernorm_to_q8_cache_splitkv_kernel<<<(uint32_t)T, (uint32_t)ID, 0, x.stream>>>(
                    x.dsa_k_q8[kv_idx], x.dsa_k_s[kv_idx], x.d_idx_k_tmp, x.mtp.mqa.idx_k_norm_w, x.mtp.mqa.idx_k_norm_b,
                    (uint32_t)T, (uint32_t)ID, (uint32_t)start_mtp_pos, nullptr, cfg.dsa_norm_eps, (uint32_t)rk);
            }
            return true;
        }

        // Full MTP draft forward (eager fallback)
        if (!run_mqa_splitkv(kv_idx, r[0].mtp.mqa, r[1].mtp.mqa, T, start_mtp_pos, false, use_spin, err)) return false;
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_rx, x.d_mtp_res, x.mtp.sc_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
            kernels::p2p_add_fp32_kernel<<<((T * E) / 4 + 255) / 256, 256u, 0, x.stream>>>(x.d_mtp_res, x.d_u, T * E);
            kernels::rmsnorm_kernel<<<(uint32_t)T, 256u, 0, x.stream>>>(
                x.d_sx, x.d_mtp_res, x.mtp.ffn_norm, (uint32_t)T, (uint32_t)E, cfg.norm_eps);
        }
        if (!run_moe_tp2(r[0].mtp.moe_idx, r[0].mtp.gate, r[1].mtp.gate, r[0].mtp.router_bias, r[1].mtp.router_bias,
                         r[0].mtp.down_proj, r[1].mtp.down_proj, r[0].mtp.up_norm, r[1].mtp.up_norm,
                         r[0].mtp.up_proj, r[1].mtp.up_proj, r[0].mtp.sh_w1, r[1].mtp.sh_w1, r[0].mtp.sh_w2, r[1].mtp.sh_w2,
                         T, use_spin, err)) return false;
        for (int rk = 0; rk < 2; ++rk) {
            auto& x = r[rk];
            cudaSetDevice(x.gpu_id);
            kernels::p2p_add_fp32_kernel<<<((T * E) / 4 + 255) / 256, 256u, 0, x.stream>>>(x.d_mtp_res, x.d_u2, T * E);
            float* h_dst = write_h_next ? x.d_mtp_h_next : x.d_mtp_h;
            kernels::rmsnorm_kernel<<<1u, 256u, 0, x.stream>>>(
                h_dst, x.d_mtp_res + (size_t)(T - 1) * E, x.mtp.norm_out, 1u, (uint32_t)E, cfg.norm_eps);
        }
        if (compute_next_tok || draft_logits_out) {
            for (int rk = 0; rk < 2; ++rk) {
                auto& x = r[rk];
                const float* h_src = write_h_next ? x.d_mtp_h_next : x.d_mtp_h;
                if (!linear_rank(rk, x.d_logits, x.d_lm_head, h_src, 1, x.v_loc, E, err)) return false;
            }
            if (fast_draft) {
                int32_t idx[2]; float val[2], se[2];
                for (int rk = 0; rk < 2; ++rk) {
                    auto& x = r[rk];
                    cudaSetDevice(x.gpu_id);
                    kernels::tp2_logits_argmax_conf_kernel<<<1u, 256u, 0, x.stream>>>(
                        x.d_argmax, x.d_argmax_v, x.d_argmax_se, x.d_logits, x.v_loc, x.v_offset, 1);
                    cudaMemcpyAsync(&idx[rk], x.d_argmax, 4, cudaMemcpyDeviceToHost, x.stream);
                    cudaMemcpyAsync(&val[rk], x.d_argmax_v, 4, cudaMemcpyDeviceToHost, x.stream);
                    cudaMemcpyAsync(&se[rk], x.d_argmax_se, 4, cudaMemcpyDeviceToHost, x.stream);
                }
                for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
                const int win = (val[1] > val[0]) ? 1 : 0;
                if (next_tok_out) *next_tok_out = idx[win];
                if (out_conf_prob) {
                    const float gmax = val[win];
                    const double sum_tot = (double)se[0] * std::exp((double)(val[0] - gmax))
                                         + (double)se[1] * std::exp((double)(val[1] - gmax));
                    *out_conf_prob = (float)(1.0 / sum_tot);
                }
            } else {
                const bool use_pin = (h_logits_pin[0] && h_logits_pin[1] && h_logits_pin_toks >= 1);
                std::vector<float> full_l_fb;
                float* full_l = nullptr;
                if (use_pin) {
                    cudaSetDevice(r[0].gpu_id); cudaMemcpyAsync(h_logits_pin[0], r[0].d_logits, (size_t)r[0].v_loc * 4, cudaMemcpyDeviceToHost, r[0].stream);
                    cudaSetDevice(r[1].gpu_id); cudaMemcpyAsync(h_logits_pin[1], r[1].d_logits, (size_t)r[1].v_loc * 4, cudaMemcpyDeviceToHost, r[1].stream);
                    for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
                    if (draft_logits_out) {
                        draft_logits_out->resize((size_t)cfg.vocab_size);
                        std::memcpy(draft_logits_out->data(), h_logits_pin[0], (size_t)r[0].v_loc * 4);
                        std::memcpy(draft_logits_out->data() + r[1].v_offset, h_logits_pin[1], (size_t)r[1].v_loc * 4);
                    }
                } else {
                    full_l_fb.resize(cfg.vocab_size);
                    full_l = full_l_fb.data();
                    cudaSetDevice(r[0].gpu_id); cudaMemcpyAsync(full_l, r[0].d_logits, (size_t)r[0].v_loc * 4, cudaMemcpyDeviceToHost, r[0].stream);
                    cudaSetDevice(r[1].gpu_id); cudaMemcpyAsync(full_l + r[1].v_offset, r[1].d_logits, (size_t)r[1].v_loc * 4, cudaMemcpyDeviceToHost, r[1].stream);
                    for (int rk = 0; rk < 2; ++rk) { cudaSetDevice(r[rk].gpu_id); cudaStreamSynchronize(r[rk].stream); }
                    if (draft_logits_out) *draft_logits_out = full_l_fb;
                }
                if (next_tok_out || out_conf_prob) {
                    auto logit_at = [&](int i) -> float {
                        if (!use_pin) return full_l[i];
                        return (i >= r[1].v_offset) ? h_logits_pin[1][i - r[1].v_offset] : h_logits_pin[0][i];
                    };
                    int best_i = 0; float best_v = -3.4e38f;
                    for (int i = 0; i < cfg.vocab_size; ++i) {
                        const float v = logit_at(i);
                        if (v > best_v) { best_v = v; best_i = i; }
                    }
                    if (next_tok_out) *next_tok_out = best_i;
                    if (out_conf_prob) {
                        double sum_e = 0.0;
                        for (int i = 0; i < cfg.vocab_size; ++i) sum_e += std::exp((double)(logit_at(i) - best_v));
                        *out_conf_prob = (float)(1.0 / sum_e);
                    }
                }
            }
        }
        return true;
    }
};

} // namespace strata::mistral5

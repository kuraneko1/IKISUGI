// src/gigachat4/gigachat4_engine.cu - Full-GPU CUDA engine for GigaChat 4 (zero CPU fallback + MTP + profiler).
#include "strata/gigachat4/engine.hpp"
#include "gigachat4_kernels.cuh"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace strata::gigachat4 {
namespace {

using Clock = std::chrono::steady_clock;
namespace K = strata::kernels;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#define CK(call)                                                                                           \
    do {                                                                                                   \
        cudaError_t err_ = (call);                                                                         \
        if (err_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "strata-gigachat4 CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err_));                                                        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

#define CKB(call)                                                                                          \
    do {                                                                                                   \
        cublasStatus_t err_ = (call);                                                                      \
        if (err_ != CUBLAS_STATUS_SUCCESS) {                                                               \
            std::fprintf(stderr, "strata-gigachat4 cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__,       \
                         (int) err_);                                                                      \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

enum ProfCat {
    P_EMBED = 0,
    P_GATED_NORM,
    P_GDN_PROJ,
    P_GDN_CONV_L2,
    P_GDN_RECURR,
    P_GDN_OUT,
    P_MLA_PROJ_ROPE,
    P_MLA_KB_ABSORB,
    P_MLA_INDEXER_TC,
    P_MLA_GPU_TOPK,
    P_MLA_SPARSE_ATTN,
    P_MLA_VB_OUT,
    P_FFN_DENSE,
    P_MOE_ROUTER,
    P_MOE_SHARED,
    P_MOE_ROUTED8,
    P_LM_HEAD,
    P_MTP_STEP,
    P_COUNT
};

static const char* kProfNames[P_COUNT] = {
    "embed",           "gated_norm",     "gdn_proj",       "gdn_conv_l2",
    "gdn_recurr",      "gdn_out",        "mla_proj_rope",  "mla_kb_absorb",
    "mla_indexer_tc",  "mla_gpu_topk",   "mla_sparse_attn","mla_vb_out",
    "ffn_dense",       "moe_router",     "moe_shared",     "moe_routed8",
    "lm_head",         "mtp_step"
};

struct Profiler {
    bool enabled = false;
    cudaStream_t st = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    double ms[P_COUNT] = {};
    int64_t calls[P_COUNT] = {};

    void init(bool en, cudaStream_t stream) {
        enabled = en;
        st = stream;
        if (enabled) {
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
        }
    }
    ~Profiler() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
    void reset() {
        for (int i = 0; i < P_COUNT; ++i) { ms[i] = 0.0; calls[i] = 0; }
    }
    void begin() {
        if (enabled) CK(cudaEventRecord(ev0, st));
    }
    void end(ProfCat cat) {
        if (!enabled) return;
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float dt = 0.0f;
        CK(cudaEventElapsedTime(&dt, ev0, ev1));
        ms[cat] += (double) dt;
        calls[cat] += 1;
    }
    void report(int n_tokens) const {
        if (!enabled || n_tokens <= 0) return;
        double total = 0.0;
        for (int i = 0; i < P_COUNT; ++i) total += ms[i];
        std::vector<int> ord(P_COUNT);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ms[a] > ms[b]; });
        std::fprintf(stderr, "\n=== CUDA Kernel Profile (%d decode tokens, total=%.2f ms, %.2f ms/tok) ===\n",
                     n_tokens, total, total / n_tokens);
        std::fprintf(stderr, "%-18s %9s %9s %7s %8s\n", "Stage", "Total(ms)", "ms/tok", "Share%", "Calls");
        for (int idx : ord) {
            if (calls[idx] == 0) continue;
            std::fprintf(stderr, "%-18s %9.2f %9.3f %6.1f%% %8lld\n",
                         kProfNames[idx], ms[idx], ms[idx] / n_tokens,
                         total > 0.0 ? (ms[idx] * 100.0 / total) : 0.0,
                         (long long) calls[idx]);
        }
    }
};

struct Hparams {
    int64_t n_layer = 32;
    int64_t n_nextn = 0;
    int64_t n_embd = 2560;
    int64_t n_head = 32;
    int64_t n_head_kv = 1;
    int64_t n_lora_q = 1536;
    int64_t n_lora_kv = 512;
    int64_t head_k_mla = 192;
    int64_t head_v_mla = 128;
    int64_t n_rot = 64;
    int64_t n_dense_lead = 1;
    int64_t n_ff_dense = 8192;
    int64_t n_expert = 192;
    int64_t n_expert_used = 8;
    int64_t n_ff_exp = 768;
    int64_t n_ff_shexp = 768;
    int64_t norm_gate_rank = 16;
    int64_t vocab_size = 128256;

    int64_t ssm_d_conv = 4;
    int64_t ssm_d_state = 128;
    int64_t ssm_n_group = 16;
    int64_t ssm_dt_rank = 32;
    int64_t ssm_d_inner = 4096;

    int64_t idx_n_head = 64;
    int64_t idx_head_dim = 128;
    int64_t idx_top_k = 2048;

    float rms_eps = 1e-6f;
    float expert_weights_scale = 2.5f;
    float final_logit_softcap = 30.0f;
    float swiglu_clamp_exp = 10.0f;
    float swiglu_clamp_shexp = 10.0f;

    float rope_freq_base = 100000.0f;
    float rope_factor = 32.0f;
    int64_t rope_orig_ctx = 32768;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_log_mul = 0.1f;

    std::vector<bool> is_recurrent;
};

struct DenseMat {
    int type = -1;
    int64_t n_in = 0;
    int64_t n_out = 0;
    void* d = nullptr;
    size_t bytes = 0;
};

struct GatedNormW {
    float* weight = nullptr;
    float* gate_up = nullptr;
    float* gate_down = nullptr;
    int64_t dim = 0;
};

struct LayerWeights {
    bool is_recr = true;
    bool is_dense_ffn = false;

    GatedNormW attn_norm;
    GatedNormW post_attn_norm;
    GatedNormW ffn_norm;
    GatedNormW post_ffn_norm;

    // Recurrent (GDN)
    DenseMat attn_qkv;
    DenseMat attn_gate;
    DenseMat ssm_alpha;
    DenseMat ssm_beta;
    DenseMat ssm_out;
    float* ssm_a = nullptr;
    float* ssm_dt_bias = nullptr;
    float* ssm_conv1d = nullptr;
    float* ssm_norm = nullptr;

    // MLA + DSA Indexer
    DenseMat q_a;
    GatedNormW q_a_norm;
    DenseMat q_b;
    DenseMat kv_a_mqa;
    GatedNormW kv_a_norm;
    DenseMat k_b;
    size_t k_b_head_bytes = 0;
    DenseMat v_b;
    size_t v_b_head_bytes = 0;
    DenseMat attn_o;

    DenseMat idx_q_b;
    DenseMat idx_k;
    float* idx_k_norm = nullptr;
    DenseMat idx_proj;

    // Dense FFN
    DenseMat ffn_gate;
    DenseMat ffn_up;
    DenseMat ffn_down;

    // MoE FFN
    float* ffn_gate_inp = nullptr;
    float* exp_probs_b = nullptr;
    DenseMat ffn_gate_exps;
    size_t gate_exp_bytes = 0;
    DenseMat ffn_up_exps;
    size_t up_exp_bytes = 0;
    DenseMat ffn_down_exps;
    size_t down_exp_bytes = 0;

    DenseMat ffn_gate_shexp;
    DenseMat ffn_up_shexp;
    DenseMat ffn_down_shexp;
};

struct MtpWeights {
    bool present = false;
    DenseMat embed_tokens;     // [2560, 128256] Q4_K (on GPU)
    GatedNormW enorm;          // 2560
    GatedNormW hnorm;          // 2560
    DenseMat eh_proj;          // [5120, 2560] Q4_K
    LayerWeights block;        // blk.32 MLA + DSA Indexer + Dense FFN
    GatedNormW shared_head_norm;
    DenseMat shared_head_head; // [2560, 128256] Q4_K
};

struct Model {
    std::unique_ptr<strata::GgufModel> gguf;
    Hparams hp;
    std::vector<void*> gpu_allocs;

    DenseMat tok_embd;       // On GPU! Zero CPU embedding fallback
    GatedNormW output_norm;
    DenseMat output_weight;
    std::vector<LayerWeights> layers;
    MtpWeights mtp;

    ~Model() {
        for (void* p : gpu_allocs) cudaFree(p);
    }

    const uint8_t* find_tensor(const char* name, const strata::TensorInfo** out = nullptr) const {
        size_t shard = 0;
        const strata::TensorInfo* t = gguf->find(name, &shard);
        if (out) *out = t;
        return t ? gguf->shard(shard).tensor_data(*t) : nullptr;
    }

    void* gpu_malloc(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        return p;
    }

    // load_model walks the tensors twice: first `checking` (names, types and that the data is inside the file; nothing on the GPU), then to
    // upload them, so that a missing or cut-off tensor is reported before anything is allocated.
    bool checking = false;
    std::string problem;   // the checking walk's first finding

    void found(const std::string& what) {
        if (problem.empty()) problem = what;
    }
    const strata::TensorInfo* check_tensor(const char* name) {
        size_t shard = 0;
        const strata::TensorInfo* t = gguf->find(name, &shard);
        if (!t) {
            found(std::string("missing tensor: ") + name);
            return nullptr;
        }
        if (!gguf->in_bounds(*t, shard)) {
            found(std::string(name) + ": its data is not inside the file, or its type is unknown");
            return nullptr;
        }
        return t;
    }

    float* upload_f32(const char* name) {
        if (checking) {
            const strata::TensorInfo* t = check_tensor(name);
            if (!t) return nullptr;
            if (t->shape.empty() || t->elements() == 0)
                found(std::string(name) + ": empty tensor shape");
            else if (t->type != 0 && !strata::quant::can_dequant((strata::quant::Type) t->type))
                found(std::string(name) + ": type " + std::to_string(t->type) + " cannot be read as fp32");
            return nullptr;
        }
        const strata::TensorInfo* t = nullptr;
        const uint8_t* raw = find_tensor(name, &t);
        if (!raw || !t) {
            std::fprintf(stderr, "strata-gigachat4: missing tensor %s\n", name);
            std::exit(1);
        }
        size_t n = (size_t) t->elements();
        float* d = (float*) gpu_malloc(n * sizeof(float));
        if (t->type == 0) {
            CK(cudaMemcpy(d, raw, n * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> tmp(n);
            if (!strata::quant::dequant_row((strata::quant::Type) t->type, raw, tmp.data(), (int64_t) n)) {
                std::fprintf(stderr, "strata-gigachat4: cannot dequant %s (type=%u)\n", name, t->type);
                std::exit(1);
            }
            CK(cudaMemcpy(d, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
        return d;
    }

    DenseMat upload_mat(const char* name) {
        const strata::TensorInfo* t = nullptr;
        const uint8_t* raw = nullptr;
        if (checking) {
            t = check_tensor(name);
            if (!t) return {};
        } else {
            raw = find_tensor(name, &t);
            if (!raw || !t) {
                std::fprintf(stderr, "strata-gigachat4: missing tensor %s\n", name);
                std::exit(1);
            }
        }
        if (t->shape.size() < 2) {
            if (checking) {
                found(std::string(name) + ": expected matrix (at least 2 dims), got " + std::to_string(t->shape.size()) + "D");
                return {};
            }
            std::fprintf(stderr, "strata-gigachat4: %s has %zu dims (expected >= 2)\n", name, t->shape.size());
            std::exit(1);
        }
        DenseMat m;
        m.type = (int) t->type;
        if (t->shape[0] == 0 || t->shape[0] > (uint64_t) std::numeric_limits<int>::max()) {
            if (checking) {
                found(std::string(name) + ": invalid matrix input dimension " + std::to_string(t->shape[0]));
                return {};
            }
            std::fprintf(stderr, "strata-gigachat4: invalid n_in for %s\n", name);
            std::exit(1);
        }
        m.n_in = (int64_t) t->shape[0];
        uint64_t n_out_u = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) {
            if (t->shape[i] == 0 || n_out_u > (uint64_t) std::numeric_limits<int>::max() / t->shape[i]) {
                if (checking) {
                    found(std::string(name) + ": invalid matrix output dimensions");
                    return {};
                }
                std::fprintf(stderr, "strata-gigachat4: invalid n_out for %s\n", name);
                std::exit(1);
            }
            n_out_u *= t->shape[i];
        }
        m.n_out = (int64_t) n_out_u;
        if (m.type != 0 && !K::native_mmvq_supported(m.type)) {
            if (checking) {
                found(std::string(name) + ": type " + std::to_string(m.type) + " is not supported for a matrix");
                return {};
            }
            std::fprintf(stderr, "strata-gigachat4: %s has unsupported matrix type %d\n", name, m.type);
            std::exit(1);
        }
        if (m.type == 0) {
            m.bytes = (size_t) t->elements() * sizeof(float);
        } else {
            try {
                m.bytes = K::native_mmvq_weight_bytes(m.type, (int) m.n_in, (int) m.n_out);
            } catch (const std::exception& ex) {
                if (checking) {
                    found(std::string(name) + ": " + ex.what());
                    return {};
                }
                std::fprintf(stderr, "strata-gigachat4: %s: %s\n", name, ex.what());
                std::exit(1);
            }
        }
        if (checking) {
            const uint64_t payload = strata::tensor_payload_bytes(*t);
            if ((uint64_t) m.bytes != payload)
                found(std::string(name) + ": " + std::to_string(m.bytes) + " bytes expected, the file has " +
                      std::to_string(payload));
            return m;
        }
        m.d = gpu_malloc(m.bytes);
        CK(cudaMemcpy(m.d, raw, m.bytes, cudaMemcpyHostToDevice));
        return m;
    }

    GatedNormW upload_gated_norm(const std::string& prefix, int64_t dim) {
        GatedNormW g;
        g.dim = dim;
        g.weight = upload_f32((prefix + ".weight").c_str());
        g.gate_up = upload_f32((prefix + "_gate_up.weight").c_str());
        g.gate_down = upload_f32((prefix + "_gate_down.weight").c_str());
        return g;
    }
};

struct Runtime {
    const Model* m = nullptr;
    int max_ctx = 8192;
    cudaStream_t st = nullptr;
    cudaStream_t st_idx = nullptr;
    cudaEvent_t ev_idx_start = nullptr;
    cudaEvent_t ev_idx_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_mla_done[2] = {nullptr, nullptr};
    cublasHandle_t blas = nullptr;
    Profiler prof;
    struct PfProf {
        bool enabled = false;
        double ms[8] = {};
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaStream_t st = nullptr;
        void init(cudaStream_t s) { st = s; cudaEventCreate(&ev0); cudaEventCreate(&ev1); }
        void begin() { if (enabled) cudaEventRecord(ev0, st); }
        void end(int idx) {
            if (!enabled) return;
            cudaEventRecord(ev1, st);
            cudaEventSynchronize(ev1);
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, ev0, ev1);
            ms[idx] += dt;
        }
        void dump(int n_tok) const {
            if (!enabled) return;
            static const char* names[8] = {
                "pf_norm", "pf_gdn_proj", "pf_gdn_recurr", "pf_mla_proj",
                "pf_mla_indexer", "pf_mla_attn", "pf_moe_shared_rtr", "pf_moe_routed_tc"
            };
            double tot = 0; for (int i = 0; i < 8; ++i) tot += ms[i];
            std::fprintf(stderr, "\n=== Prefill Kernel Profile (%d tok, total=%.1f ms, %.1f tok/s) ===\n",
                         n_tok, tot, n_tok * 1000.0 / (tot > 0 ? tot : 1.0));
            std::fprintf(stderr, "%-18s %10s %8s\n", "Stage", "Total(ms)", "Share%");
            for (int i = 0; i < 8; ++i) {
                std::fprintf(stderr, "%-18s %10.1f %7.1f%%\n", names[i], ms[i], tot > 0 ? 100.0 * ms[i] / tot : 0.0);
            }
        }
    } pf_prof;
    std::vector<void*> allocs;

    // Recurrent states
    std::vector<float*> conv_states;
    std::vector<float*> ssm_states;

    // Trunk MLA (FP16 or Q8_0) + Indexer (always lossless FP16) KV caches
    bool kv_q8 = false;
    int pf_chunk_cap = PF_CHUNK;
    std::vector<__half*> kv_caches;
    std::vector<int8_t*> kv_caches_q;
    std::vector<__half*> kv_caches_s;
    std::vector<__half*> idx_caches;

    // MTP MLA + Indexer FP16 KV caches
    static constexpr int MTP_PREFILL_AUTO_THRESH = 512;
    int mtp_kv_cap = 0;
    __half* mtp_kv_cache = nullptr;
    __half* mtp_idx_cache = nullptr;

    // Core scratch
    float* x = nullptr;
    float* residual = nullptr;
    float* norm_buf = nullptr;
    float* h_nextn = nullptr;
    float* norm_gate_mid = nullptr;
    uint32_t* gvr_hist_buf = nullptr;
    bool   coop_norm_ok = false;
    int* gn_bar = nullptr;
    int32_t* ver_uniq_exp = nullptr;
    uint32_t* ver_uniq_mask = nullptr;
    int8_t* ver_uniq_slot = nullptr;
    float* ver_uniq_w = nullptr;
    float* norm_gate_out = nullptr;
    void* q8_1_scratch = nullptr;
    void* moe_act_q8_1 = nullptr;

    // Recurrent scratch
    float* qkv = nullptr;
    float* conv_out = nullptr;
    float* z_gate = nullptr;
    float* alpha_raw = nullptr;
    float* beta_raw = nullptr;
    float* gdn_gate = nullptr;
    float* gdn_beta = nullptr;
    float* gdn_out = nullptr;
    float* gdn_q_rep = nullptr;
    float* gdn_k_rep = nullptr;
    float* attn_out = nullptr;

    // MLA + Tensor-Core Indexer + GPU Radix Top-K scratch
    float* mla_gate = nullptr;
    float* qr = nullptr;
    float* q_all = nullptr;
    float* q_nope = nullptr;
    float* q_pe = nullptr;
    float* q_abs = nullptr;
    float* Qcur = nullptr;
    float* kv_raw = nullptr;
    float* kv_cmpr = nullptr;
    float* k_pe = nullptr;
    float* idx_q = nullptr;
    __half* idx_q_f16 = nullptr;
    float* idx_k = nullptr;
    float* idx_w = nullptr;
    float* idx_dots = nullptr;   // [max_ctx, 64] FP32
    float* idx_scores = nullptr; // [max_ctx] FP32
    RadixTopKState* radix_st = nullptr;
    int32_t* sel_idx = nullptr;  // [2048]
    float* mla_ctx = nullptr;
    float* mla_vout = nullptr;
    float* mla_part_out = nullptr;
    float* mla_part_m = nullptr;
    float* mla_part_l = nullptr;

    // FFN / MoE scratch (100% GPU)
    float* ffn_gate = nullptr;
    float* ffn_up = nullptr;
    float* ffn_act = nullptr;
    float* ffn_out = nullptr;
    float* moe_logits = nullptr;
    int32_t* moe_ids = nullptr;
    float* moe_w = nullptr;
    float* moe_act = nullptr;    // [8, 768]
    float* moe_shared = nullptr; // [2560]

    // MTP scratch
    float* mtp_e = nullptr;      // [2560]
    float* mtp_h = nullptr;      // [2560]
    float* mtp_eh = nullptr;     // [5120]
    float* mtp_x = nullptr;      // [2560]
    float* mtp_res = nullptr;    // [2560]

    // Output logits + GPU Argmax scratch
    float* logits = nullptr;
    float* argmax_vals = nullptr;
    float* argmax_sums = nullptr;
    float* d_mtp_pmax = nullptr;
    int32_t* argmax_ids = nullptr;
    int32_t* d_next_tok = nullptr;
    int32_t* d_dec_tok = nullptr;
    int32_t* d_dec_pos = nullptr;
    cudaGraphExec_t dec_graph_exec = nullptr;
    int dec_graph_seq_cap = 0;
    bool dec_graph_sparse = false;
    // Phase 13: MTP Batch Speculative Verification buffers (B <= 4)
    static constexpr int MAX_SPEC_K = 7;
    float* verify_h_nextn = nullptr;       // [4, 2560]
    float* verify_logits = nullptr;        // [4, vocab_size]
    float* verify_amax_vals = nullptr;     // [4, 256]
    int32_t* verify_amax_ids = nullptr;    // [4, 256]
    int32_t* d_verify_preds = nullptr;     // [4]
    float* pf_h_nextn = nullptr;           // [PF_CHUNK, 2560] (only when MTP present)
    std::vector<std::vector<float*>> ssm_snap;  // [MAX_SPEC_K][n_layer]
    std::vector<std::vector<float*>> conv_snap; // [MAX_SPEC_K][n_layer]
    cudaGraphExec_t ver_graph_exec = nullptr;
    int ver_graph_B = 0;
    int ver_graph_seq_cap = 0;
    cudaGraphExec_t mtp_graph_exec = nullptr;
    bool mtp_graph_sparse = false;
    int mtp_graph_seq_cap = 0;
    bool ver_graph_sparse = false;
    float* ver_part_out = nullptr;   // [4, 32, 16, 512]
    float* ver_part_m = nullptr;     // [4, 32, 16]
    float* ver_part_l = nullptr;     // [4, 32, 16]


    // Batched Prefill (V100 FP16 Tensor Core GEMM, T <= PF_CHUNK)
    static constexpr int PF_CHUNK = 5120;
    static constexpr int PF_SUB_T = 160;
    static constexpr size_t PF_IDX_SCORES_CAP = 17ULL * 1024ULL * 1024ULL;
    __half* pf_w_f16 = nullptr;      // [8192 * 2560] scratch for dequant_f16
    __half* pf_x_f16 = nullptr;      // [PF_CHUNK * 8192]
    float* pf_x = nullptr;           // [PF_CHUNK, 2560]
    float* pf_res = nullptr;         // [PF_CHUNK, 2560]
    float* pf_norm = nullptr;        // [PF_CHUNK, 2560]
    float* pf_gn_norm = nullptr;     // [PF_CHUNK, 2560]
    float* pf_gn_mid = nullptr;      // [PF_CHUNK, 16]
    float* pf_gn_raw = nullptr;      // [PF_CHUNK, 2560]
    float* pf_attn_out = nullptr;    // [PF_CHUNK, 2560]
    float* pf_qkv = nullptr;         // [PF_CHUNK, 8192]
    float* pf_z_gate = nullptr;      // [PF_CHUNK, 4096]
    float* pf_alpha = nullptr;       // [PF_CHUNK, 32]
    float* pf_beta = nullptr;        // [PF_CHUNK, 32]
    float* pf_gdn_out = nullptr;     // [PF_CHUNK, 4096]
    float* pf_mla_gate = nullptr;    // [PF_CHUNK, 4096]
    float* pf_qr = nullptr;          // [PF_CHUNK, 1536]
    float* pf_q_all = nullptr;       // [PF_CHUNK, 6144]
    float* pf_q_nope = nullptr;      // [PF_CHUNK, 32*128]
    float* pf_q_pe = nullptr;        // [PF_CHUNK, 32*64]
    float* pf_Qcur = nullptr;        // [PF_CHUNK, 32*576]
    float* pf_kv_raw = nullptr;      // [PF_CHUNK, 576]
    float* pf_kv_cmpr = nullptr;     // [PF_CHUNK, 512]
    float* pf_k_pe = nullptr;        // [PF_CHUNK, 64]
    float* pf_idx_q = nullptr;       // [PF_CHUNK, 64*128]
    float* pf_idx_k = nullptr;       // [PF_CHUNK, 128]
    float* pf_idx_w = nullptr;       // [PF_CHUNK, 64]
    float* pf_mla_ctx = nullptr;     // [PF_CHUNK, 32*512]
    float* pf_mla_vout = nullptr;    // [PF_CHUNK, 32*128]
    float* pf_ffn_gate = nullptr;    // [PF_CHUNK, 8192]
    float* pf_ffn_up = nullptr;      // [PF_CHUNK, 8192]
    float* pf_ffn_act = nullptr;     // [PF_CHUNK, 8192]
    float* pf_ffn_out = nullptr;     // [PF_CHUNK, 2560]
    float* pf_moe_logits = nullptr;  // [PF_CHUNK, 192]
    int32_t* pf_moe_ids = nullptr;   // [PF_CHUNK, 8]
    float* pf_moe_w = nullptr;       // [PF_CHUNK, 8]
    float* pf_moe_act = nullptr;     // [PF_CHUNK, 8*768]
    float* pf_moe_shared = nullptr;  // [PF_CHUNK, 2560]
    Q81BlockDev* pf_x_q8_1 = nullptr;       // [PF_CHUNK * (2560/32)]
    Q81BlockDev* pf_moe_act_q8_1 = nullptr; // [PF_CHUNK * 8 * (768/32)]
    // Phase 6 High-Throughput Batched Prefill buffers
    float* pf_conv_out = nullptr;           // [PF_CHUNK, 8192]
    float* pf_gdn_gate = nullptr;           // [PF_CHUNK, 32]
    float* pf_gdn_beta = nullptr;           // [PF_CHUNK, 32]
    __half* pf_idx_q_f16 = nullptr;         // [PF_SUB_T, 64*128]
    float* pf_idx_scores = nullptr;         // [PF_IDX_SCORES_CAP]
    int32_t* pf_sel_idx = nullptr;          // [PF_SUB_T, 2048]
    int32_t* pf_exp_off = nullptr;
    int32_t* pf_tile_exp = nullptr;
    int32_t* pf_tile_m0 = nullptr;
    int32_t* pf_tile_m1 = nullptr;
    int32_t* pf_n_tiles = nullptr;          // [n_expert + 1]
    int32_t* pf_exp_tok = nullptr;          // [PF_CHUNK * 8]
    float* pf_exp_w = nullptr;              // [PF_CHUNK * 8]
    // Phase 7/8: Tensor-Core Batched Sparse/Causal MLA + 3-Pass 2K Radix + 1-launch MoE Gather/Scatter
    Radix2KState* pf_radix2k_st = nullptr;  // [PF_SUB_T]
    __half* pf_moe_x_f16 = nullptr;         // [PF_CHUNK * 8, 2560]
    float* pf_moe_y_f32 = nullptr;          // [PF_CHUNK * 8, 2560]
    __half* pf_kv_gather = nullptr;         // [PF_SUB_T, 2048, 576]
    __half* pf_mla_q_f16 = nullptr;         // [PF_SUB_T, 32, 576]
    float* pf_mla_scores = nullptr;
    int32_t* pf_toks = nullptr;             // [PF_CHUNK]         // [PF_SUB_T, 32, 2048]
    __half* pf_mla_probs_f16 = nullptr;     // [PF_SUB_T, 32, 2048]

    // YaRN constants
    float rope_freq_scale = 1.0f / 32.0f;
    float rope_ext_factor = 1.0f;
    float rope_attn_factor = 1.0f;
    float yarn_corr0 = 0.0f;
    float yarn_corr1 = 63.0f;
    float kq_scale = 1.0f;

    template <typename T>
    T* alloc(size_t n) {
        T* p = nullptr;
        CK(cudaMalloc(&p, n * sizeof(T)));
        allocs.push_back(p);
        return p;
    }

    ~Runtime() {
        for (void* p : allocs) cudaFree(p);
        if (blas) cublasDestroy(blas);
        if (dec_graph_exec) cudaGraphExecDestroy(dec_graph_exec);
        if (ver_graph_exec) cudaGraphExecDestroy(ver_graph_exec);
        for (int i = 0; i < 2; ++i) {
            if (ev_idx_done[i]) cudaEventDestroy(ev_idx_done[i]);
            if (ev_mla_done[i]) cudaEventDestroy(ev_mla_done[i]);
        }
        if (ev_idx_start) cudaEventDestroy(ev_idx_start);
        if (st_idx) cudaStreamDestroy(st_idx);
        if (st) cudaStreamDestroy(st);
    }

    void init(const Model& model, int max_context, bool enable_prof, int mtp_cap_hint = 0, bool alloc_full_pf_h_nextn = false, bool use_kv_q8 = false) {
        m = &model;
        max_ctx = max_context;
        kv_q8 = use_kv_q8;
        pf_chunk_cap = (max_ctx > 262144) ? 4096 : PF_CHUNK;
        CK(cudaStreamCreate(&st));
        CK(cudaStreamCreateWithFlags(&st_idx, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_idx_start, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CK(cudaEventCreateWithFlags(&ev_idx_done[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_mla_done[i], cudaEventDisableTiming));
        }
        CKB(cublasCreate(&blas));
        CKB(cublasSetStream(blas, st));
        CKB(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));
        prof.init(enable_prof, st);
        pf_prof.init(st);

        const auto& hp = m->hp;
        rope_freq_scale = 1.0f / hp.rope_factor;
        rope_ext_factor = 1.0f;
        const float yarn_mscale = 1.0f + 0.1f * std::log(1.0f / rope_freq_scale);
        rope_attn_factor = 1.0f / yarn_mscale;
        auto corr_dim = [&](float rot) {
            return (float) hp.n_rot * std::log((float) hp.rope_orig_ctx / (rot * 2.0f * 3.14159265358979323846f)) /
                   (2.0f * std::log(hp.rope_freq_base));
        };
        yarn_corr0 = std::max(0.0f, std::floor(corr_dim(hp.yarn_beta_fast)));
        yarn_corr1 = std::min((float) (hp.n_rot - 1), std::ceil(corr_dim(hp.yarn_beta_slow)));
        const float attn_factor_org = rope_attn_factor * yarn_mscale;
        const float mscale_kq = attn_factor_org * (1.0f + 0.1f * hp.yarn_log_mul * std::log(1.0f / rope_freq_scale));
        kq_scale = (mscale_kq * mscale_kq) / std::sqrt((float) hp.head_k_mla);

        conv_states.resize(hp.n_layer, nullptr);
        ssm_states.resize(hp.n_layer, nullptr);
        kv_caches.resize(hp.n_layer, nullptr);
        kv_caches_q.resize(hp.n_layer, nullptr);
        kv_caches_s.resize(hp.n_layer, nullptr);
        idx_caches.resize(hp.n_layer, nullptr);

        const size_t conv_ch = (size_t) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recurrent[il]) {
                conv_states[il] = alloc<float>(3 * conv_ch);
                ssm_states[il] = alloc<float>((size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state);
                CK(cudaMemsetAsync(conv_states[il], 0, 3 * conv_ch * sizeof(float), st));
                CK(cudaMemsetAsync(ssm_states[il], 0,
                                   (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float), st));
            } else {
                if (kv_q8) {
                    const size_t dk_sz = (size_t) (hp.n_lora_kv + hp.n_rot);
                    kv_caches_q[il] = alloc<int8_t>((size_t) max_ctx * dk_sz);
                    kv_caches_s[il] = alloc<__half>((size_t) max_ctx * (dk_sz / 32));
                } else {
                    kv_caches[il] = alloc<__half>((size_t) max_ctx * (hp.n_lora_kv + hp.n_rot));
                }
                idx_caches[il] = alloc<__half>((size_t) max_ctx * hp.idx_head_dim);
            }
        }
        if (m->mtp.present) {
            mtp_kv_cap = (mtp_cap_hint > 0) ? std::min(max_ctx, mtp_cap_hint) : max_ctx;
            mtp_kv_cache = alloc<__half>((size_t) mtp_kv_cap * (hp.n_lora_kv + hp.n_rot));
            mtp_idx_cache = alloc<__half>((size_t) mtp_kv_cap * hp.idx_head_dim);
        }

        x = alloc<float>(hp.n_embd);
        residual = alloc<float>(hp.n_embd);
        norm_buf = alloc<float>(hp.n_embd);
        h_nextn = alloc<float>(hp.n_embd);
        norm_gate_mid = alloc<float>(std::max<size_t>(hp.norm_gate_rank, 80));
        gvr_hist_buf = alloc<uint32_t>(16 * 256 + 8);
        {
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, dev);
            const char* no_coop = std::getenv("STRATA_NO_COOP_NORM");
            coop_norm_ok = (prop.cooperativeLaunch != 0 && prop.multiProcessorCount >= 80 &&
                            !(no_coop && no_coop[0] == '1'));
        }
        gn_bar = alloc<int>(2);
        CK(cudaMemsetAsync(gn_bar, 0, 2 * sizeof(int), st));
        ver_uniq_exp  = alloc<int32_t>(64);
        ver_uniq_mask = alloc<uint32_t>(64);
        ver_uniq_slot = alloc<int8_t>(64 * 8);
        ver_uniq_w    = alloc<float>(64 * 8);
        CK(cudaFuncSetAttribute(k_flash_mla_sparse_wmma_f16,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 90112));
        CK(cudaFuncSetAttribute(k_flash_mla_sparse_wmma_q8,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 90112));
        CK(cudaFuncSetAttribute(k_mla_decode_splitk_wmma_q8,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 90112));
        CK(cudaFuncSetAttribute(k_mla_decode_splitk_wmma_f16,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 90112));
        CK(cudaFuncSetAttribute(k_flash_indexer_wmma_f16,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CK(cudaFuncSetAttribute(k_gdn_chunk64_wy_prep,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        norm_gate_out = alloc<float>(hp.n_embd);
        q8_1_scratch = alloc<uint8_t>(K::native_q8_1_bytes(8192, 1));
        moe_act_q8_1 = alloc<uint8_t>((size_t) (hp.n_expert_used + 1) * (hp.n_ff_exp / 32) * sizeof(Q81BlockDev));

        qkv = alloc<float>(conv_ch);
        conv_out = alloc<float>(conv_ch);
        z_gate = alloc<float>(hp.ssm_d_inner);
        alpha_raw = alloc<float>(hp.ssm_dt_rank);
        beta_raw = alloc<float>(hp.ssm_dt_rank);
        gdn_gate = alloc<float>(hp.ssm_dt_rank);
        gdn_beta = alloc<float>(hp.ssm_dt_rank);
        gdn_out = alloc<float>(hp.ssm_d_inner);
        gdn_q_rep = alloc<float>(hp.ssm_d_inner);
        gdn_k_rep = alloc<float>(hp.ssm_d_inner);
        attn_out = alloc<float>(hp.n_embd);

        mla_gate = alloc<float>(hp.n_head * hp.head_v_mla);
        qr = alloc<float>(hp.n_lora_q);
        q_all = alloc<float>(hp.n_head * hp.head_k_mla);
        q_nope = alloc<float>(hp.n_head * (hp.head_k_mla - hp.n_rot));
        q_pe = alloc<float>(hp.n_head * hp.n_rot);
        q_abs = alloc<float>(hp.n_head * hp.n_lora_kv);
        Qcur = alloc<float>(hp.n_head * (hp.n_lora_kv + hp.n_rot));
        kv_raw = alloc<float>(hp.n_lora_kv + hp.n_rot);
        kv_cmpr = alloc<float>(hp.n_lora_kv);
        k_pe = alloc<float>(hp.n_rot);
        idx_q = alloc<float>(hp.idx_n_head * hp.idx_head_dim);
        idx_q_f16 = alloc<__half>(hp.idx_n_head * hp.idx_head_dim);
        idx_k = alloc<float>(hp.idx_head_dim);
        idx_w = alloc<float>(hp.idx_n_head);
        idx_dots = enable_prof ? alloc<float>((size_t) max_ctx * hp.idx_n_head) : nullptr;
        idx_scores = alloc<float>(max_ctx);
        radix_st = alloc<RadixTopKState>(1);
        sel_idx = alloc<int32_t>(hp.idx_top_k);
        mla_ctx = alloc<float>(hp.n_head * hp.n_lora_kv);
        mla_vout = alloc<float>(hp.n_head * hp.head_v_mla);
        mla_part_out = alloc<float>(hp.n_head * 64 * hp.n_lora_kv);
        mla_part_m = alloc<float>(hp.n_head * 64);
        mla_part_l = alloc<float>(hp.n_head * 64);

        ffn_gate = alloc<float>(hp.n_ff_dense);
        ffn_up = alloc<float>(hp.n_ff_dense);
        ffn_act = alloc<float>(hp.n_ff_dense);
        ffn_out = alloc<float>(hp.n_embd);
        moe_logits = alloc<float>(hp.n_expert);
        moe_ids = alloc<int32_t>(hp.n_expert_used);
        moe_w = alloc<float>(hp.n_expert_used);
        moe_act = alloc<float>((hp.n_expert_used + 1) * hp.n_ff_exp);
        moe_shared = alloc<float>(hp.n_embd);

        mtp_e = alloc<float>(hp.n_embd);
        mtp_h = alloc<float>(hp.n_embd);
        mtp_eh = alloc<float>(hp.n_embd * 2);
        mtp_x = alloc<float>(hp.n_embd);
        mtp_res = alloc<float>(hp.n_embd);

        logits = alloc<float>(hp.vocab_size);
        argmax_vals = alloc<float>(256);
        argmax_sums = alloc<float>(256);
        d_mtp_pmax = alloc<float>(1);
        argmax_ids = alloc<int32_t>(256);
        d_next_tok = alloc<int32_t>(1);
        d_dec_tok = alloc<int32_t>(1);
        d_dec_pos = alloc<int32_t>(1);
        if (m->mtp.present) {
            verify_h_nextn = alloc<float>(8ULL * hp.n_embd);
            verify_logits = alloc<float>(8ULL * hp.vocab_size);
            verify_amax_vals = alloc<float>(8ULL * 256ULL);
            verify_amax_ids = alloc<int32_t>(8ULL * 256ULL);
            d_verify_preds = alloc<int32_t>(8);
            ver_part_out = alloc<float>(8ULL * hp.n_head * 16ULL * hp.n_lora_kv);
            ver_part_m = alloc<float>(8ULL * hp.n_head * 16ULL);
            ver_part_l = alloc<float>(8ULL * hp.n_head * 16ULL);
            const int pf_hn_rows = alloc_full_pf_h_nextn ? pf_chunk_cap : std::min(pf_chunk_cap, MTP_PREFILL_AUTO_THRESH);
            pf_h_nextn = alloc<float>((size_t) pf_hn_rows * hp.n_embd);
            ssm_snap.resize(MAX_SPEC_K);
            conv_snap.resize(MAX_SPEC_K);
            for (int k = 0; k < MAX_SPEC_K; ++k) {
                ssm_snap[k].resize(hp.n_layer, nullptr);
                conv_snap[k].resize(hp.n_layer, nullptr);
                for (int il = 0; il < hp.n_layer; ++il) {
                    if (m->layers[il].is_recr) {
                        ssm_snap[k][il] = alloc<float>((size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state);
                        conv_snap[k][il] = alloc<float>(3ULL * conv_ch);
                    }
                }
            }
        }

        pf_w_f16 = alloc<__half>(8192ULL * 2560ULL);
        pf_x_f16 = alloc<__half>((size_t) pf_chunk_cap * 16384ULL);
        pf_x = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        pf_res = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        pf_norm = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        pf_gn_norm = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        pf_gn_mid = alloc<float>((size_t) pf_chunk_cap * hp.norm_gate_rank);
        pf_gn_raw = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        pf_attn_out = alloc<float>((size_t) pf_chunk_cap * hp.n_embd);
        // Phase 30: Phase-disjoint Prefill Arena (MLA / GDN / FFN+MoE never overlap -> saves ~1.8 GiB VRAM!)
        auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
        const size_t pc = (size_t) pf_chunk_cap;
        const size_t sz_mla_gate = align256(pc * hp.n_head * hp.head_v_mla * sizeof(float));
        const size_t sz_q_all    = align256(pc * hp.n_head * hp.head_k_mla * sizeof(float));
        const size_t sz_q_nope   = align256(pc * hp.n_head * (hp.head_k_mla - hp.n_rot) * sizeof(float));
        const size_t sz_q_pe     = align256(pc * hp.n_head * hp.n_rot * sizeof(float));
        const size_t sz_Qcur     = align256(pc * hp.n_head * (hp.n_lora_kv + hp.n_rot) * sizeof(float));
        const size_t sz_idx_q    = align256(pc * hp.idx_n_head * hp.idx_head_dim * sizeof(float));
        const size_t sz_mla_ctx  = align256(pc * hp.n_head * hp.n_lora_kv * sizeof(float));
        const size_t sz_mla_vout = align256(pc * hp.n_head * hp.head_v_mla * sizeof(float));
        const size_t mla_bytes   = sz_mla_gate + sz_q_all + sz_q_nope + sz_q_pe + sz_Qcur + sz_idx_q + sz_mla_ctx + sz_mla_vout;

        const size_t sz_qkv      = align256(pc * conv_ch * sizeof(float));
        const size_t sz_conv_out = align256(pc * conv_ch * sizeof(float));
        const size_t sz_z_gate   = align256(pc * hp.ssm_d_inner * sizeof(float));
        const size_t sz_gdn_out  = align256(pc * hp.ssm_d_inner * sizeof(float));
        const size_t gdn_bytes   = sz_qkv + sz_conv_out + sz_z_gate + sz_gdn_out;

        const size_t sz_ffn_g    = align256(pc * hp.n_ff_dense * sizeof(float));
        const size_t sz_ffn_u    = align256(pc * hp.n_ff_dense * sizeof(float));
        const size_t sz_ffn_a    = align256(pc * hp.n_ff_dense * sizeof(float));
        const bool need_legacy_moe = (std::getenv("STRATA_NO_HMMA_MOE") && std::getenv("STRATA_NO_HMMA_MOE")[0] == '1');
        const size_t sz_moe_x    = need_legacy_moe ? align256(pc * hp.n_expert_used * hp.n_embd * sizeof(__half)) : 0;
        const size_t sz_moe_y    = need_legacy_moe ? align256(pc * hp.n_expert_used * hp.n_embd * sizeof(float)) : 0;
        // Phase 32a: Indexed HMMA MoE needs only 48 MiB pf_moe_h16 (reuses pf_ffn_gate after shared expert) -> -480 MiB VRAM!
        const size_t ffn_bytes   = sz_ffn_g + sz_ffn_u + sz_ffn_a + sz_moe_x + sz_moe_y;

        uint8_t* pf_arena = alloc<uint8_t>(std::max({mla_bytes, gdn_bytes, ffn_bytes}));
        size_t off = 0;
        pf_mla_gate = reinterpret_cast<float*>(pf_arena + off); off += sz_mla_gate;
        pf_q_all    = reinterpret_cast<float*>(pf_arena + off); off += sz_q_all;
        pf_q_nope   = reinterpret_cast<float*>(pf_arena + off); off += sz_q_nope;
        pf_q_pe     = reinterpret_cast<float*>(pf_arena + off); off += sz_q_pe;
        pf_Qcur     = reinterpret_cast<float*>(pf_arena + off); off += sz_Qcur;
        pf_idx_q    = reinterpret_cast<float*>(pf_arena + off); off += sz_idx_q;
        pf_mla_ctx  = reinterpret_cast<float*>(pf_arena + off); off += sz_mla_ctx;
        pf_mla_vout = reinterpret_cast<float*>(pf_arena + off);

        off = 0;
        pf_qkv      = reinterpret_cast<float*>(pf_arena + off); off += sz_qkv;
        pf_conv_out = reinterpret_cast<float*>(pf_arena + off); off += sz_conv_out;
        pf_z_gate   = reinterpret_cast<float*>(pf_arena + off); off += sz_z_gate;
        pf_gdn_out  = reinterpret_cast<float*>(pf_arena + off);

        off = 0;
        pf_ffn_gate  = reinterpret_cast<float*>(pf_arena + off); off += sz_ffn_g;
        pf_ffn_up    = reinterpret_cast<float*>(pf_arena + off); off += sz_ffn_u;
        pf_ffn_act   = reinterpret_cast<float*>(pf_arena + off); off += sz_ffn_a;
        pf_moe_x_f16 = reinterpret_cast<__half*>(pf_arena + off); off += sz_moe_x;
        pf_moe_y_f32 = reinterpret_cast<float*>(pf_arena + off);

        pf_alpha = alloc<float>(pc * hp.ssm_dt_rank);
        pf_beta = alloc<float>(pc * hp.ssm_dt_rank);
        pf_qr = alloc<float>(pc * hp.n_lora_q);
        pf_kv_raw = alloc<float>(pc * (hp.n_lora_kv + hp.n_rot));
        pf_kv_cmpr = alloc<float>(pc * hp.n_lora_kv);
        pf_k_pe = alloc<float>(pc * hp.n_rot);
        pf_idx_k = alloc<float>(pc * hp.idx_head_dim);
        pf_idx_w = alloc<float>(pc * hp.idx_n_head);
        pf_ffn_out = alloc<float>(pc * hp.n_embd);
        pf_moe_logits = alloc<float>(pc * hp.n_expert);
        pf_moe_ids = alloc<int32_t>(pc * hp.n_expert_used);
        pf_moe_w = alloc<float>(pc * hp.n_expert_used);
        // Verify-only buffers (B <= 8 -> 0.5 MiB instead of 330 MiB!)
        pf_moe_act = alloc<float>(8ULL * (hp.n_expert_used + 1) * hp.n_ff_exp);
        pf_moe_shared = alloc<float>(pc * hp.n_embd);
        pf_x_q8_1 = alloc<Q81BlockDev>(8ULL * (hp.n_embd / 32));
        pf_moe_act_q8_1 = alloc<Q81BlockDev>(8ULL * (hp.n_expert_used + 1) * (hp.n_ff_exp / 32));
        pf_gdn_gate = alloc<float>(pc * hp.ssm_dt_rank);
        pf_gdn_beta = alloc<float>(pc * hp.ssm_dt_rank);
        pf_idx_q_f16 = alloc<__half>((size_t) PF_SUB_T * hp.idx_n_head * hp.idx_head_dim);
        pf_idx_scores = alloc<float>(PF_IDX_SCORES_CAP);
        pf_sel_idx = alloc<int32_t>((size_t) PF_SUB_T * hp.idx_top_k);
        pf_exp_off = alloc<int32_t>((size_t) hp.n_expert + 1);
        const size_t max_tiles_cap = (size_t) (pf_chunk_cap * hp.n_expert_used) / 64 + hp.n_expert + 16;
        pf_tile_exp = alloc<int32_t>(max_tiles_cap);
        pf_tile_m0  = alloc<int32_t>(max_tiles_cap);
        pf_tile_m1  = alloc<int32_t>(max_tiles_cap);
        pf_n_tiles  = alloc<int32_t>(1);
        pf_exp_tok = alloc<int32_t>(pc * hp.n_expert_used);
        pf_exp_w = alloc<float>(pc * hp.n_expert_used);
        pf_radix2k_st = alloc<Radix2KState>((size_t) PF_SUB_T);
        pf_kv_gather = nullptr; // Freed 150 MB: Phase 20 Flash-MLA-Sparse reads kv_caches directly!
        pf_mla_q_f16 = alloc<__half>((size_t) 64 * hp.n_head * (hp.n_lora_kv + hp.n_rot));
        pf_mla_scores = alloc<float>((size_t) 64 * hp.n_head * hp.idx_top_k);
        pf_toks = alloc<int32_t>((size_t) PF_CHUNK);
        pf_mla_probs_f16 = alloc<__half>((size_t) 64 * hp.n_head * hp.idx_top_k);
        CK(cudaStreamSynchronize(st));
    }

    void reset_state() {
        const auto& hp = m->hp;
        const size_t conv_ch = (size_t) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recurrent[il]) {
                CK(cudaMemsetAsync(conv_states[il], 0, conv_bytes, st));
                CK(cudaMemsetAsync(ssm_states[il], 0, ssm_bytes, st));
            }
        }
    }

    size_t gdn_blob_bytes() const {
        const auto& hp = m->hp;
        const size_t conv_ch = (size_t) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);
        size_t total = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recurrent[il]) total += conv_bytes + ssm_bytes;
        }
        return total;
    }

    void save_gdn_blob(uint8_t* dst) const {
        const auto& hp = m->hp;
        const size_t conv_ch = (size_t) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);
        size_t off = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recurrent[il]) {
                CK(cudaMemcpyAsync(dst + off, conv_states[il], conv_bytes, cudaMemcpyDeviceToHost, st)); off += conv_bytes;
                CK(cudaMemcpyAsync(dst + off, ssm_states[il], ssm_bytes, cudaMemcpyDeviceToHost, st));   off += ssm_bytes;
            }
        }
        CK(cudaStreamSynchronize(st));
    }

    void restore_gdn_blob(const uint8_t* src) {
        const auto& hp = m->hp;
        const size_t conv_ch = (size_t) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);
        size_t off = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recurrent[il]) {
                CK(cudaMemcpyAsync(conv_states[il], src + off, conv_bytes, cudaMemcpyHostToDevice, st)); off += conv_bytes;
                CK(cudaMemcpyAsync(ssm_states[il], src + off, ssm_bytes, cudaMemcpyHostToDevice, st));   off += ssm_bytes;
            }
        }
    }

    void gemv_f32(const float* W, const float* in, float* out, int n_in, int n_out) {
        const float alpha = 1.0f, beta = 0.0f;
        CKB(cublasSgemv(blas, CUBLAS_OP_T, n_in, n_out, &alpha, W, n_in, in, 1, &beta, out, 1));
    }

    void linear(const DenseMat& W, const float* in, float* out) {
        if (W.type == 0) {
            gemv_f32((const float*) W.d, in, out, (int) W.n_in, (int) W.n_out);
        } else {
            K::native_quantize_q8_1(in, q8_1_scratch, (int) W.n_in, 1, st);
            K::native_mmvq(W.type, W.d, q8_1_scratch, out, (int) W.n_in, (int) W.n_out, 1, st);
        }
    }

    void quantize_q8_1(const float* in, int n_in) {
        K::native_quantize_q8_1(in, q8_1_scratch, n_in, 1, st);
    }

    void linear_q8_1(const DenseMat& W, const float* in_f32_fallback, float* out) {
        if (W.type == 0) {
            gemv_f32((const float*) W.d, in_f32_fallback, out, (int) W.n_in, (int) W.n_out);
        } else if (W.type == 14 && (W.n_in & 255) == 0 && W.n_in <= 4096) {
            k_gemv_q6k_q81_u2_f32<<<((int) W.n_out + 15) / 16, 256, 0, st>>>(
                (const uint8_t*) W.d, q8_1_scratch, out, (int) W.n_in, (int) W.n_out);
        } else {
            K::native_mmvq(W.type, W.d, q8_1_scratch, out, (int) W.n_in, (int) W.n_out, 1, st);
        }
    }

    // Phase 43a: Fused multi-output 128-bit uint4 Q4_K GEMV (batches all type==12 mats sharing q8_1_scratch!)
    void linear_q8_1_multi(int count, const DenseMat* const* mats, float* const* outs, const float* in_f32) {
        MultiQ4kDesc desc{};
        desc.n_mats = 0;
        desc.cum_rows[0] = 0;
        int n_in = 0;
        for (int i = 0; i < count; ++i) {
            if (mats[i]->type == 12 && (mats[i]->n_in & 255) == 0 && mats[i]->n_in <= 2560 && desc.n_mats < 5) {
                int idx = desc.n_mats++;
                desc.w[idx]    = (const uint8_t*) mats[i]->d;
                desc.out[idx]  = outs[i];
                desc.rows[idx] = (int) mats[i]->n_out;
                desc.cum_rows[idx + 1] = desc.cum_rows[idx] + desc.rows[idx];
                n_in = (int) mats[i]->n_in;
            } else {
                linear_q8_1(*mats[i], in_f32, outs[i]);
            }
        }
        if (desc.n_mats > 0) {
            const int tot_rows = desc.cum_rows[desc.n_mats];
            k_gemv_q4k_q81_multi_f32<<<(tot_rows + 15) / 16, 128, 0, st>>>(desc, q8_1_scratch, n_in);
        }
    }

    void embed_gpu(const DenseMat& emb_w, int32_t tok, float* dst) {
        if (emb_w.type == 0) {
            CK(cudaMemcpyAsync(dst, (const float*) emb_w.d + (size_t) tok * m->hp.n_embd,
                               (size_t) m->hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        } else {
            K::dequant_f32(emb_w.type, emb_w.d, tok, 1, m->hp.n_embd, dst, st);
        }
    }

    void gated_rmsnorm(const float* in, const GatedNormW& g, float* out,
                       bool track_prof = true, float* residual_add = nullptr, float post_scale = 1.0f,
                       bool also_q8_1 = false) {
        if (track_prof) prof.begin();
        int n = (int) g.dim;
        Q81BlockDev* q8_dst = also_q8_1 ? reinterpret_cast<Q81BlockDev*>(q8_1_scratch) : nullptr;
        if (coop_norm_ok && (n & 31) == 0 && m->hp.norm_gate_rank == 16) {
            const float* w_ptr  = g.weight;
            const float* gu_ptr = g.gate_up;
            const float* gd_ptr = g.gate_down;
            float eps = m->hp.rms_eps;
            void* args[] = { &in, &w_ptr, &gu_ptr, &gd_ptr, &norm_gate_mid,
                             &out, &residual_add, &n, &eps, &post_scale, &q8_dst };
            CK(cudaLaunchCooperativeKernel(
                (void*) k_gated_rmsnorm_fused_coop_f32, dim3(80), dim3(128), args, 0, st));
        } else {
            k_rmsnorm_gate_up_f32<<<16, 256, 0, st>>>(
                in, g.weight, g.gate_up, norm_gate_out, norm_gate_mid, n, m->hp.rms_eps);
            k_gated_norm_down_apply_vec4_f32<<<(n + 31) / 32, 128, 0, st>>>(
                norm_gate_out, g.gate_down, norm_gate_mid, out, residual_add, n, post_scale, q8_dst);
        }
        if (track_prof) prof.end(P_GATED_NORM);
    }

    // Phase 39c: 4-in-1 Cooperative Pair Norm (post_norm + residual_add + next_norm + Q8_1 in 1 launch!)
    void gated_rmsnorm_pair(const float* in1, const GatedNormW& g1, float* res_x,
                            const GatedNormW& g2, float* out2,
                            bool track_prof = true, bool also_q8_1 = true) {
        if (track_prof) prof.begin();
        int n = (int) g1.dim;
        Q81BlockDev* q8_dst = also_q8_1 ? reinterpret_cast<Q81BlockDev*>(q8_1_scratch) : nullptr;
        if (coop_norm_ok && n == 2560 && (int) g2.dim == 2560 && m->hp.norm_gate_rank == 16) {
            const float* w1_p  = g1.weight;
            const float* gu1_p = g1.gate_up;
            const float* gd1_p = g1.gate_down;
            const float* w2_p  = g2.weight;
            const float* gu2_p = g2.gate_up;
            const float* gd2_p = g2.gate_down;
            float eps = m->hp.rms_eps;
            void* args[] = { &in1, &w1_p, &gu1_p, &gd1_p, &res_x,
                             &w2_p, &gu2_p, &gd2_p, &norm_gate_mid,
                             &out2, &q8_dst, &n, &eps };
            CK(cudaLaunchCooperativeKernel(
                (void*) k_gated_rmsnorm_pair_coop_f32, dim3(80), dim3(128), args, 0, st));
        } else {
            gated_rmsnorm(in1, g1, res_x, false, res_x, 1.0f, false);
            gated_rmsnorm(res_x, g2, out2, false, nullptr, 1.0f, also_q8_1);
        }
        if (track_prof) prof.end(P_GATED_NORM);
    }

    // Shared MLA + V100 FP16 Tensor-Core DSA Indexer + Full-GPU Radix Top-2048 + Direct Sparse Gather
    void run_mla_dsa(const LayerWeights& L, __half* kv_cache, __half* idx_cache,
                     const float* in_norm, int pos, float* out, bool track_prof,
                     int8_t* kv_q = nullptr, __half* kv_s = nullptr, bool in_already_q8_1 = false) {
        const auto& hp = m->hp;
        const float alpha_q = std::sqrt((float) hp.n_embd / (float) hp.n_lora_q);
        const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);
        const int d_nope = (int) (hp.head_k_mla - hp.n_rot);
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);

        if (track_prof) prof.begin();
        if (!in_already_q8_1) quantize_q8_1(in_norm, (int) hp.n_embd);
        {
            const DenseMat* ms[5] = { &L.attn_gate, &L.q_a, &L.kv_a_mqa, &L.idx_k, &L.idx_proj };
            float* os[5] = { mla_gate, qr, kv_raw, idx_k, idx_w };
            linear_q8_1_multi((pos + 1 > hp.idx_top_k) ? 5 : 4, ms, os, in_norm);
        }

        gated_rmsnorm(qr, L.q_a_norm, qr, false, nullptr, alpha_q, true);
        linear_q8_1(L.q_b, qr, q_all);
        k_split_q_mla_f32<<<(int) hp.n_head, 256, 0, st>>>(q_all, q_nope, q_pe, (int) hp.n_head, d_nope, d_rot);

        k_rope_yarn_f32<<<(int) hp.n_head, 32, 0, st>>>(
            q_pe, (int) hp.n_head, d_rot, d_rot, pos, 0,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
        k_rope_yarn_f32<<<1, 32, 0, st>>>(
            kv_raw + hp.n_lora_kv, 1, d_rot, d_rot, pos, 0,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);

        gated_rmsnorm(kv_raw, L.kv_a_norm, kv_cmpr, false, nullptr, alpha_kv);
        if (kv_q) {
            k_store_kv_q8<<<dk / 32, 32, 0, st>>>(
                kv_cmpr, kv_raw + hp.n_lora_kv, kv_q, kv_s, pos, nullptr, (int) hp.n_lora_kv, d_rot);
        } else {
            k_store_kv_f16<<<(dk + 255) / 256, 256, 0, st>>>(
                kv_cmpr, kv_raw + hp.n_lora_kv, kv_cache + (size_t) pos * dk, (int) hp.n_lora_kv, d_rot);
        }
        if (track_prof) prof.end(P_MLA_PROJ_ROPE);

        if (track_prof) prof.begin();
        dim3 g_kb((int) hp.n_lora_kv / 4, (int) hp.n_head);
        k_mla_kb_absorb_concat_q5_0_f32<<<g_kb, 128, 0, st>>>(
            (const uint8_t*) L.k_b.d, q_nope, q_pe, Qcur, L.k_b_head_bytes);
        if (track_prof) prof.end(P_MLA_KB_ABSORB);

        // DSA Lightning Indexer (V100 FP16 Tensor Core GEMM + Full-GPU Radix Top-K)
        if (track_prof) prof.begin();
        k_rmsnorm_f32<<<1, 128, 0, st>>>(idx_k, L.idx_k_norm, idx_k, (int) hp.idx_head_dim, 1e-6f);
        k_rope_yarn_f32<<<1, 32, 0, st>>>(
            idx_k, 1, (int) hp.idx_head_dim, d_rot, pos, 1,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
        k_f32_to_f16<<<1, 128, 0, st>>>(idx_k, idx_cache + (size_t) pos * hp.idx_head_dim, (int) hp.idx_head_dim);

        const int seq_len = pos + 1;
        const int32_t* d_sel = nullptr;
        int n_sel = seq_len;
        if (seq_len > hp.idx_top_k) {
            linear_q8_1(L.idx_q_b, qr, idx_q);
            k_rope_yarn_f32<<<(int) hp.idx_n_head, 32, 0, st>>>(
                idx_q, (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, pos, 1,
                hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
            k_f32_to_f16<<<((int) (hp.idx_n_head * hp.idx_head_dim) + 255) / 256, 256, 0, st>>>(
                idx_q, idx_q_f16, (int) (hp.idx_n_head * hp.idx_head_dim));

            const float iw_scale = 1.0f / std::sqrt((float) (hp.idx_head_dim * hp.idx_n_head));
            k_scale_inplace_f32<<<1, 64, 0, st>>>(idx_w, (int) hp.idx_n_head, iw_scale);

            // V100 FP16 Tensor Core GEMM:
            // Row-major dots[seq_len, 64] = ik_cache[seq_len, 128] * iq_f16[64, 128]^T
            // In col-major: C[64, seq_len] = A(iq_f16)^T [64, 128] * B(ik_cache) [128, seq_len]
            const float alpha = 1.0f, beta = 0.0f;
            CKB(cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int) hp.idx_n_head, seq_len, (int) hp.idx_head_dim,
                &alpha,
                idx_q_f16, CUDA_R_16F, (int) hp.idx_head_dim,
                idx_cache, CUDA_R_16F, (int) hp.idx_head_dim,
                &beta,
                idx_dots, CUDA_R_32F, (int) hp.idx_n_head,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            dim3 blk(32, 4);
            dim3 grd((seq_len + 3) / 4);
            k_indexer_relu_wsum_f32<<<grd, blk, 0, st>>>(
                idx_dots, idx_w, idx_scores, seq_len, (int) hp.idx_n_head);
        }
        if (track_prof) prof.end(P_MLA_INDEXER_TC);

        if (seq_len > hp.idx_top_k) {
            if (track_prof) prof.begin();
            n_sel = (int) hp.idx_top_k;
            static const bool no_gvr = (std::getenv("STRATA_NO_GVR") && std::getenv("STRATA_NO_GVR")[0] == '1');
            if (!no_gvr && seq_len <= 131072) {
                // Phase 38b: 1-Launch Single-CTA 2048-bin SMEM Exact Top-K (-80 launches/tok!)
                if (coop_norm_ok) {
                    const float* sc_p = idx_scores;
                    int sl = seq_len, tk = n_sel;
                    const int32_t* dp = nullptr;
                    void* g_args[] = { &sc_p, &sl, &dp, &tk, &gvr_hist_buf, &sel_idx };
                    CK(cudaLaunchCooperativeKernel((void*) k_gvr_exact_topk_coop, dim3(16), dim3(256), g_args, 0, st));
                } else {
                    k_gvr_exact_topk_single_cta<<<1, 512, 0, st>>>(idx_scores, seq_len, nullptr, n_sel, sel_idx);
                }
            } else {
                const int r_blks = std::min(128, (seq_len + 255) / 256);
                k_radix_init<<<1, 256, 0, st>>>(radix_st, n_sel);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    k_radix_hist<<<r_blks, 256, 0, st>>>(idx_scores, seq_len, shift, radix_st);
                    k_radix_pick_bin<<<1, 256, 0, st>>>(shift, radix_st);
                }
                k_radix_emit_gt<<<r_blks, 256, 0, st>>>(idx_scores, seq_len, n_sel, radix_st, sel_idx);
                k_radix_emit_eq<<<r_blks, 256, 0, st>>>(idx_scores, seq_len, n_sel, radix_st, sel_idx);
            }
            d_sel = sel_idx;
            if (track_prof) prof.end(P_MLA_GPU_TOPK);
        }

        if (track_prof) prof.begin();
        {
            const int split_k = (n_sel >= 256) ? 64 : 4;
            dim3 g_sk((int) hp.n_head / 4, split_k);
            if (kv_q && n_sel >= 256) {
                k_mla_decode_splitk_wmma_q8<<<split_k, 256, 87040, st>>>(
                    Qcur, kv_q, kv_s, d_sel, mla_part_out, mla_part_m, mla_part_l, n_sel, nullptr, split_k, kq_scale);
                k_mla_decode_merge_wmma_f32<<<(int) hp.n_head, 256, 0, st>>>(
                    mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
            } else if (kv_q) {
                dim3 g_sk8((int) hp.n_head / 8, split_k);
                k_mla_sparse_attn_splitk_4h_q8<<<g_sk8, 256, 0, st>>>(
                    Qcur, kv_q, kv_s, d_sel, mla_part_out, mla_part_m, mla_part_l, n_sel, nullptr, split_k, kq_scale);
                k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                    mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
            } else if (n_sel >= 256) {
                k_mla_decode_splitk_wmma_f16<<<split_k, 256, 87040, st>>>(
                    Qcur, kv_cache, d_sel, mla_part_out, mla_part_m, mla_part_l, n_sel, nullptr, split_k, kq_scale);
                k_mla_decode_merge_wmma_f32<<<(int) hp.n_head, 256, 0, st>>>(
                    mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
            } else {
                k_mla_sparse_attn_splitk_4h_f16<<<g_sk, 256, 0, st>>>(
                    Qcur, kv_cache, d_sel, mla_part_out, mla_part_m, mla_part_l, n_sel, nullptr, split_k, kq_scale);
                k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                    mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
            }
        }
        if (track_prof) prof.end(P_MLA_SPARSE_ATTN);

        if (track_prof) prof.begin();
        dim3 g_vb((int) hp.head_v_mla / 32, (int) hp.n_head);
        k_mla_vb_gate_q4_k_q8_1_f32<<<g_vb, 256, 0, st>>>(
            (const uint8_t*) L.v_b.d, mla_ctx, mla_gate, mla_vout,
            reinterpret_cast<Q81BlockDev*>(q8_1_scratch), L.v_b_head_bytes);
        linear_q8_1(L.attn_o, mla_vout, out);
        if (track_prof) prof.end(P_MLA_VB_OUT);
    }


    // Batched FP16 Tensor-Core Linear: Y[T, N] = X[T, K] * W[N, K]^T
    void linear_batch(const DenseMat& W, const float* X, float* Y, int T, bool x_already_f16 = false) {
        const int K_dim = (int) W.n_in;
        const int N_dim = (int) W.n_out;
        if (W.type == 0) {
            const float alpha = 1.0f, beta = 0.0f;
            CKB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N_dim, T, K_dim,
                            &alpha, (const float*) W.d, K_dim, X, K_dim, &beta, Y, N_dim));
            return;
        }
        if (!x_already_f16) {
            const int tot = T * K_dim;
            k_f32_to_f16<<<(((tot & 3) == 0 ? (tot >> 2) : tot) + 255) / 256, 256, 0, st>>>(X, pf_x_f16, tot);
        }
        K::dequant_f16(W.type, W.d, 0, N_dim, K_dim, reinterpret_cast<uint16_t*>(pf_w_f16), st);
        const float alpha = 1.0f, beta = 0.0f;
        CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N_dim, T, K_dim,
                         &alpha,
                         pf_w_f16, CUDA_R_16F, K_dim,
                         pf_x_f16, CUDA_R_16F, K_dim,
                         &beta,
                         Y, CUDA_R_32F, N_dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void gated_rmsnorm_batch(const float* in, const GatedNormW& g, float* out, int T,
                             float* residual_add = nullptr, float post_scale = 1.0f,
                             bool also_f16 = false) {
        const int dim = (int) g.dim;
        const int r = (int) m->hp.norm_gate_rank;
        k_rmsnorm_batch_f32<<<T, 256, 0, st>>>(in, g.weight, pf_gn_norm, dim, m->hp.rms_eps);
        const float alpha = 1.0f, beta = 0.0f;
        CKB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, r, T, dim,
                        &alpha, g.gate_up, dim, pf_gn_norm, dim, &beta, pf_gn_mid, r));
        k_silu_inplace_f32<<<(T * r + 255) / 256, 256, 0, st>>>(pf_gn_mid, T * r);
        if (r == 16) {
            dim3 g_dn((dim + 127) / 128, (T + 15) / 16);
            k_gated_norm_down_apply_batch_f32<<<g_dn, 128, 0, st>>>(
                pf_gn_norm, g.gate_down, pf_gn_mid, out, residual_add, T, dim, post_scale,
                also_f16 ? pf_x_f16 : nullptr);
        } else {
            CKB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, dim, T, r,
                            &alpha, g.gate_down, r, pf_gn_mid, r, &beta, pf_gn_raw, dim));
            const int tot = T * dim;
            k_gated_norm_apply_batch_f32<<<((tot >> 2) + 255) / 256, 256, 0, st>>>(
                pf_gn_norm, pf_gn_raw, out, residual_add, tot, post_scale);
        }
    }

    void forward_prefill_chunk(const int32_t* toks, int pos0, int T, bool compute_last_logits, bool store_h_nextn = false) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const int d_nope = (int) (hp.head_k_mla - hp.n_rot);
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);

        // 1. 1-Launch GPU Batch Embed
        if (m->tok_embd.type == 12 || m->tok_embd.type == 14 || m->tok_embd.type == 0) {
            CK(cudaMemcpyAsync(pf_toks, toks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            if (m->tok_embd.type == 12) {
                dim3 g_e((int) hp.n_embd / 256, T);
                k_embed_batch_q4k_f32<<<g_e, 256, 0, st>>>((const uint8_t*) m->tok_embd.d, pf_toks, pf_x, (int) hp.n_embd);
            } else if (m->tok_embd.type == 14) {
                dim3 g_e((int) hp.n_embd / 256, T);
                k_embed_batch_q6k_f32<<<g_e, 256, 0, st>>>((const uint8_t*) m->tok_embd.d, pf_toks, pf_x, (int) hp.n_embd);
            } else {
                dim3 g_e(((int) hp.n_embd + 255) / 256, T);
                k_embed_batch_f32<<<g_e, 256, 0, st>>>((const float*) m->tok_embd.d, pf_toks, pf_x, (int) hp.n_embd);
            }
        } else {
            for (int t = 0; t < T; ++t) {
                embed_gpu(m->tok_embd, toks[t], pf_x + (size_t) t * hp.n_embd);
            }
        }

        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = m->layers[il];
            pf_prof.begin(); gated_rmsnorm_batch(pf_x, L.attn_norm, pf_norm, T, nullptr, 1.0f, true); pf_prof.end(0);

            if (L.is_recr) {
                pf_prof.begin(); // pf_x_f16 already emitted by attn_norm!
                linear_batch(L.attn_qkv,  pf_norm, pf_qkv,   T, true);
                linear_batch(L.attn_gate, pf_norm, pf_z_gate,T, true);
                linear_batch(L.ssm_alpha, pf_norm, pf_alpha, T, true);
                linear_batch(L.ssm_beta,  pf_norm, pf_beta,  T, true);

                pf_prof.end(1); pf_prof.begin(); // Phase 9: Parallel Conv1D + Pre-Exp + Zero-Sync 2-Col GDN
                k_gdn_exp_gate_beta_batch_f32<<<T, 32, 0, st>>>(
                    pf_alpha, pf_beta, L.ssm_dt_bias, L.ssm_a,
                    pf_gdn_gate, pf_gdn_beta, (int) hp.ssm_dt_rank);
                dim3 g_cv(conv_ch / 128, T);
                k_ssm_conv1d_silu_qk_l2norm_batch_f32<<<g_cv, 128, 0, st>>>(
                    conv_states[il], pf_qkv, L.ssm_conv1d, pf_conv_out, conv_ch, (int) hp.ssm_n_group * 2, 1e-6f);
                k_ssm_conv1d_update_state_f32<<<(conv_ch + 255) / 256, 256, 0, st>>>(
                    conv_states[il], pf_qkv, conv_ch, T);
                const float gdn_scale = 1.0f / std::sqrt((float) hp.ssm_d_state);
                static const bool no_chunk_gdn = (std::getenv("STRATA_NO_CHUNK_GDN") && std::getenv("STRATA_NO_CHUNK_GDN")[0] == '1');
                if (!no_chunk_gdn && T >= 64 && hp.ssm_d_state == 128) {
                    // Phase 37: Chunkwise WY Tensor-Core GDN (C=64), 0 extra VRAM via dead pf_qkv reuse!
                    const int n_ch = (T + 63) / 64;
                    const size_t ch_v = (size_t) n_ch * hp.ssm_dt_rank;
                    uint8_t* scr = reinterpret_cast<uint8_t*>(pf_qkv);
                    size_t off = 0;
                    auto al256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
                    __half* buf_W     = reinterpret_cast<__half*>(scr + off); off += al256(ch_v * 64 * 128 * sizeof(__half));
                    __half* buf_U     = reinterpret_cast<__half*>(scr + off); off += al256(ch_v * 64 * 128 * sizeof(__half));
                    __half* buf_K_dec = reinterpret_cast<__half*>(scr + off); off += al256(ch_v * 64 * 128 * sizeof(__half));
                    __half* buf_M     = reinterpret_cast<__half*>(scr + off); off += al256(ch_v * 64 * 64  * sizeof(__half));
                    float*  buf_L     = reinterpret_cast<float*>(scr + off);  off += al256(ch_v * 64 * sizeof(float));
                    float*  buf_gend  = reinterpret_cast<float*>(scr + off);
                    k_gdn_chunk64_wy_prep<<<dim3((int) hp.ssm_dt_rank, n_ch), 256, 61440, st>>>(
                        pf_conv_out, pf_gdn_gate, pf_gdn_beta,
                        buf_W, buf_U, buf_K_dec, buf_M, buf_L, buf_gend,
                        conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, T);
                    k_gdn_chunk64_state_recur<<<dim3((int) hp.ssm_dt_rank, 2), 256, 0, st>>>(
                        ssm_states[il], pf_conv_out,
                        buf_W, buf_U, buf_K_dec, buf_M, buf_L, buf_gend, pf_gdn_out,
                        conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, T, gdn_scale);
                } else {
                    dim3 g_gdn((int) hp.ssm_dt_rank, 1, (int) hp.ssm_d_state / 16);
                    k_gdn_step_multi_4col_f32<<<g_gdn, dim3(32, 4), 0, st>>>(
                        ssm_states[il], pf_conv_out, pf_gdn_gate, pf_gdn_beta, pf_gdn_out,
                        conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, T, gdn_scale);
                }
                pf_prof.end(2); pf_prof.begin();
                k_gdn_rmsnorm_gate_batch_f32<<<T * (int) hp.ssm_dt_rank, 128, 0, st>>>(
                    pf_gdn_out, L.ssm_norm, pf_z_gate, hp.rms_eps,
                    (L.ssm_out.type != 0) ? pf_x_f16 : nullptr);
                linear_batch(L.ssm_out, pf_gdn_out, pf_attn_out, T, L.ssm_out.type != 0); pf_prof.end(1);
            } else {
                const float alpha_q = std::sqrt((float) hp.n_embd / (float) hp.n_lora_q);
                const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);
                pf_prof.begin(); const bool need_indexer = (pos0 + T > (int) hp.idx_top_k);
                // pf_x_f16 already emitted by attn_norm!
                linear_batch(L.attn_gate, pf_norm, pf_mla_gate, T, true);
                linear_batch(L.q_a,       pf_norm, pf_qr,       T, true);
                linear_batch(L.kv_a_mqa,  pf_norm, pf_kv_raw,   T, true);
                linear_batch(L.idx_k,     pf_norm, pf_idx_k,    T, true);
                if (need_indexer) linear_batch(L.idx_proj, pf_norm, pf_idx_w, T, true);

                gated_rmsnorm_batch(pf_qr, L.q_a_norm, pf_qr, T, nullptr, alpha_q, true);
                linear_batch(L.q_b, pf_qr, pf_q_all, T, true);
                if (need_indexer) linear_batch(L.idx_q_b, pf_qr, pf_idx_q, T, true);

                dim3 g_sp((int) hp.n_head, T);
                k_split_q_mla_batch_f32<<<g_sp, 256, 0, st>>>(pf_q_all, pf_q_nope, pf_q_pe, (int) hp.n_head, d_nope, d_rot);
                k_split_kv_raw_batch_f32<<<T, 256, 0, st>>>(pf_kv_raw, pf_kv_cmpr, pf_k_pe, (int) hp.n_lora_kv, d_rot);

                k_rope_yarn_batch_f32<<<g_sp, 32, 0, st>>>(
                    pf_q_pe, (int) hp.n_head, d_rot, d_rot, pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                k_rope_yarn_batch_f32<<<dim3(1, T), 32, 0, st>>>(
                    pf_k_pe, 1, d_rot, d_rot, pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);

                gated_rmsnorm_batch(pf_kv_cmpr, L.kv_a_norm, pf_kv_cmpr, T, nullptr, alpha_kv);
                if (kv_q8) {
                    k_store_kv_batch_q8<<<dim3(dk / 32, T), 32, 0, st>>>(
                        pf_kv_cmpr, pf_k_pe, kv_caches_q[il], kv_caches_s[il], pos0, nullptr, (int) hp.n_lora_kv, d_rot);
                } else {
                    k_store_kv_batch_f16<<<T, 256, 0, st>>>(
                        pf_kv_cmpr, pf_k_pe, kv_caches[il], pos0, (int) hp.n_lora_kv, d_rot);
                }

                // FP16 TC Batched K_b absorption
                {
                    const int H = (int) hp.n_head;
                    const int Lkv = (int) hp.n_lora_kv;
                    K::dequant_f16(L.k_b.type, L.k_b.d, 0, (int64_t) H * Lkv, d_nope,
                                   reinterpret_cast<uint16_t*>(pf_w_f16), st);
                    const int tot_qn = T * H * d_nope;
                    k_transpose_th_to_ht_f32_to_f16<<<(tot_qn + 255) / 256, 256, 0, st>>>(
                        pf_q_nope, pf_x_f16, T, H, d_nope);
                    const float tc_a = 1.0f, tc_b = 0.0f;
                    CKB(cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        Lkv, T, d_nope, &tc_a,
                        pf_w_f16, CUDA_R_16F, d_nope, (long long) Lkv * d_nope,
                        pf_x_f16, CUDA_R_16F, d_nope, (long long) T * d_nope,
                        &tc_b,
                        pf_mla_ctx, CUDA_R_32F, Lkv, (long long) T * Lkv,
                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    dim3 g_cc(H, T);
                    k_concat_qcur_ht_to_th_f32<<<g_cc, 256, 0, st>>>(pf_mla_ctx, pf_q_pe, pf_Qcur, T, H);
                }

                k_rmsnorm_batch_f32<<<T, 128, 0, st>>>(pf_idx_k, L.idx_k_norm, pf_idx_k, (int) hp.idx_head_dim, 1e-6f);
                k_rope_yarn_batch_f32<<<dim3(1, T), 32, 0, st>>>(
                    pf_idx_k, 1, (int) hp.idx_head_dim, d_rot, pos0, 1,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                k_f32_to_f16<<<(T * (int) hp.idx_head_dim + 255) / 256, 256, 0, st>>>(pf_idx_k, idx_caches[il] + (size_t) pos0 * hp.idx_head_dim, T * (int) hp.idx_head_dim);

                if (need_indexer) {
                    dim3 g_iq((int) hp.idx_n_head, T);
                    k_rope_yarn_batch_f32<<<g_iq, 32, 0, st>>>(
                        pf_idx_q, (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, pos0, 1,
                        hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                    const float iw_scale = 1.0f / std::sqrt((float) (hp.idx_head_dim * hp.idx_n_head));
                    const int tot_iw = T * (int) hp.idx_n_head;
                    k_scale_inplace_f32<<<(tot_iw + 255) / 256, 256, 0, st>>>(pf_idx_w, tot_iw, iw_scale);
                }
                pf_prof.end(3);

                const float kq_scale = (1.0f / std::sqrt((float) hp.head_k_mla)) * rope_attn_factor * rope_attn_factor;
                const int H = (int) hp.n_head;
                const int Lkv = (int) hp.n_lora_kv;
                const int top_k = (int) hp.idx_top_k;
                const float tc_a = 1.0f, tc_b = 0.0f;

                bool dense_kv_ready = false;
                const int dense_kv_lim = std::min(pos0 + T, top_k);
                int t0 = 0;
                while (t0 < T) {
                    int max_sub = std::min((pos0 + t0 + 1 <= (int) hp.idx_top_k) ? 64 : PF_SUB_T, T - t0);
                    int sub_T = max_sub;
                    if (pos0 + t0 + 1 <= top_k && pos0 + t0 + sub_T > top_k) {
                        sub_T = top_k - (pos0 + t0);
                    }
                    const int sub_pos0 = pos0 + t0;
                    const int seq_end = sub_pos0 + sub_T;
                    if (seq_end > top_k) {
                        const int fit_sub = std::max(1, (int) (PF_IDX_SCORES_CAP / (size_t) seq_end));
                        if (sub_T > fit_sub) sub_T = fit_sub;
                    }
                    const int seq_end2 = sub_pos0 + sub_T;
                    if (seq_end2 <= top_k) {
                        pf_prof.begin();
                        const int q_elems = sub_T * H * dk;
                        k_f32_to_f16<<<(q_elems + 255) / 256, 256, 0, st>>>(
                            pf_Qcur + (size_t) t0 * H * dk, pf_mla_q_f16, q_elems);
                        const __half* kv_dense_f16 = kv_caches[il];
                        if (kv_q8) {
                            if (!dense_kv_ready) {
                                k_dequant_kv_q8_to_f16<<<dim3(dk / 32, dense_kv_lim), 32, 0, st>>>(
                                    kv_caches_q[il], kv_caches_s[il], pf_w_f16, dk);
                                dense_kv_ready = true;
                            }
                            kv_dense_f16 = pf_w_f16;
                        }
                        CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                         seq_end2, sub_T * H, dk, &tc_a,
                                         kv_dense_f16, CUDA_R_16F, dk,
                                         pf_mla_q_f16, CUDA_R_16F, dk,
                                         &tc_b, pf_mla_scores, CUDA_R_32F, seq_end2,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        dim3 g_sm(H, sub_T);
                        k_mla_softmax_to_f16_fast<<<g_sm, 256, 0, st>>>(
                            pf_mla_scores, pf_mla_probs_f16, seq_end2, sub_pos0, 1, kq_scale);
                        CKB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                         Lkv, sub_T * H, seq_end2, &tc_a,
                                         kv_dense_f16, CUDA_R_16F, dk,
                                         pf_mla_probs_f16, CUDA_R_16F, seq_end2,
                                         &tc_b, pf_mla_ctx + (size_t) t0 * H * Lkv, CUDA_R_32F, Lkv,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        pf_prof.end(5);
                    } else {
                        pf_prof.begin();
                        const int iq_elems = sub_T * (int) (hp.idx_n_head * hp.idx_head_dim);
                        k_f32_to_f16<<<(iq_elems + 255) / 256, 256, 0, st>>>(
                            pf_idx_q + (size_t) t0 * hp.idx_n_head * hp.idx_head_dim,
                            pf_idx_q_f16, iq_elems);
                        dim3 grd_fi((seq_end2 + 127) / 128, (sub_T + 15) / 16);
                        k_flash_indexer_wmma_f16<<<grd_fi, 128, 45312, st>>>(
                            pf_idx_q_f16, idx_caches[il],
                            pf_idx_w + (size_t) t0 * hp.idx_n_head,
                            pf_idx_scores, seq_end2, sub_T, sub_pos0);

                        static const bool no_pf_gvr = (std::getenv("STRATA_NO_GVR") && std::getenv("STRATA_NO_GVR")[0] == '1');
                        if (!no_pf_gvr && seq_end2 <= 131072) {
                            k_gvr_exact_topk_batch_cta<<<sub_T, 512, 0, st>>>(
                                pf_idx_scores, seq_end2, sub_pos0, top_k, pf_sel_idx);
                        } else {
                            const int r_blks = std::min(16, (seq_end2 + 255) / 256);
                            dim3 g_rb(r_blks, sub_T);
                            k_radix2k_init_batch<<<sub_T, 256, 0, st>>>(pf_radix2k_st, top_k);
                            const int r_shifts[3] = {21, 10, 0};
                            const uint32_t r_masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
                            const int r_bins[3] = {2048, 2048, 1024};
                            for (int p = 0; p < 3; ++p) {
                                k_radix2k_hist_batch<<<g_rb, 256, 0, st>>>(
                                    pf_idx_scores, seq_end2, sub_pos0, r_shifts[p], r_masks[p], pf_radix2k_st);
                                k_radix2k_pick_batch<<<sub_T, 256, 0, st>>>(
                                    r_shifts[p], r_masks[p], r_bins[p], pf_radix2k_st);
                            }
                            k_radix2k_emit_gt_batch<<<g_rb, 256, 0, st>>>(
                                pf_idx_scores, seq_end2, sub_pos0, top_k, pf_radix2k_st, pf_sel_idx);
                            k_radix2k_emit_eq_batch<<<g_rb, 256, 0, st>>>(
                                pf_idx_scores, seq_end2, sub_pos0, top_k, pf_radix2k_st, pf_sel_idx);
                        }
                        pf_prof.end(4);

                        // Phase 20: 1-Launch Fused Flash-MLA-Sparse WMMA
                        pf_prof.begin();
                        if (kv_q8) {
                            static const float skip_sm = []() -> float {
                                const char* v = std::getenv("STRATA_SKIP_SOFTMAX");
                                return (v && v[0]) ? (float) std::atof(v) : 0.0f;
                            }();
                            k_flash_mla_sparse_wmma_q8<<<sub_T, 256, 87040, st>>>(
                                pf_Qcur + (size_t) t0 * H * dk,
                                kv_caches_q[il], kv_caches_s[il], pf_sel_idx,
                                pf_mla_ctx + (size_t) t0 * H * Lkv,
                                top_k, kq_scale, skip_sm);
                        } else {
                            k_flash_mla_sparse_wmma_f16<<<sub_T, 256, 87040, st>>>(
                                pf_Qcur + (size_t) t0 * H * dk,
                                kv_caches[il], pf_sel_idx,
                                pf_mla_ctx + (size_t) t0 * H * Lkv,
                                top_k, kq_scale);
                        }
                        pf_prof.end(5);
                    }
                    t0 += sub_T;
                }

                pf_prof.begin();
                {
                    const int Dv = (int) hp.head_v_mla;
                    K::dequant_f16(L.v_b.type, L.v_b.d, 0, (int64_t) H * Dv, Lkv,
                                   reinterpret_cast<uint16_t*>(pf_w_f16), st);
                    const int tot_ctx = T * H * Lkv;
                    k_transpose_th_to_ht_f32_to_f16<<<(tot_ctx + 255) / 256, 256, 0, st>>>(
                        pf_mla_ctx, pf_x_f16, T, H, Lkv);
                    CKB(cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        Dv, T, Lkv, &tc_a,
                        pf_w_f16, CUDA_R_16F, Lkv, (long long) Dv * Lkv,
                        pf_x_f16, CUDA_R_16F, Lkv, (long long) T * Lkv,
                        &tc_b,
                        pf_Qcur, CUDA_R_32F, Dv, (long long) T * Dv,
                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    dim3 g_vg(H, T);
                    k_vb_gate_ht_to_th_f32<<<g_vg, 128, 0, st>>>(pf_Qcur, pf_mla_gate, pf_mla_vout, T, H);
                }
                linear_batch(L.attn_o, pf_mla_vout, pf_attn_out, T); pf_prof.end(3);
            }

            pf_prof.begin(); gated_rmsnorm_batch(pf_attn_out, L.post_attn_norm, pf_x, T, pf_x, 1.0f);
            gated_rmsnorm_batch(pf_x, L.ffn_norm, pf_norm, T, nullptr, 1.0f, true); pf_prof.end(0);

            if (L.is_dense_ffn) {
                linear_batch(L.ffn_gate, pf_norm, pf_ffn_gate, T, true);
                linear_batch(L.ffn_up,   pf_norm, pf_ffn_up,   T, true);
                const int tot_f = T * (int) hp.n_ff_dense;
                k_swiglu_clamp_f32<<<(tot_f + 255) / 256, 256, 0, st>>>(
                    pf_ffn_gate, pf_ffn_up, pf_ffn_act, tot_f, hp.swiglu_clamp_shexp);
                linear_batch(L.ffn_down, pf_ffn_act, pf_ffn_out, T);
            } else {
                pf_prof.begin();
                const float alpha = 1.0f, beta = 0.0f;
                CKB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) hp.n_expert, T, (int) hp.n_embd,
                                &alpha, L.ffn_gate_inp, (int) hp.n_embd, pf_norm, (int) hp.n_embd,
                                &beta, pf_moe_logits, (int) hp.n_expert));
                k_moe_sigmoid_topk_batch_f32<<<T, 256, 0, st>>>(
                    pf_moe_logits, L.exp_probs_b, pf_moe_ids, pf_moe_w,
                    (int) hp.n_expert, (int) hp.n_expert_used, hp.expert_weights_scale);

                // Phase 48c: Run routed gu_swiglu BEFORE ffn_down_shexp to reuse pf_x_f16 (zero 2nd f32_to_f16!)
                linear_batch(L.ffn_gate_shexp, pf_norm, pf_ffn_gate, T, true);
                linear_batch(L.ffn_up_shexp,   pf_norm, pf_ffn_up,   T, true);
                const int tot_sh = T * (int) hp.n_ff_shexp;
                k_swiglu_clamp_f32<<<(tot_sh + 255) / 256, 256, 0, st>>>(
                    pf_ffn_gate, pf_ffn_up, pf_ffn_act, tot_sh, hp.swiglu_clamp_shexp);

                pf_prof.end(6); pf_prof.begin();
                k_moe_group_tokens_gpu<<<1, 256, 0, st>>>(
                    pf_moe_ids, pf_moe_w, pf_exp_off, pf_exp_tok, pf_exp_w,
                    T, (int) hp.n_expert_used, (int) hp.n_expert);
                const int n_emb = (int) hp.n_embd;
                const int n_ff  = (int) hp.n_ff_exp;
                const int tot_slots = T * (int) hp.n_expert_used;
                static const bool no_hmma_moe = (std::getenv("STRATA_NO_HMMA_MOE") && std::getenv("STRATA_NO_HMMA_MOE")[0] == '1');
                const bool use_hmma_moe = (!no_hmma_moe &&
                                           L.ffn_gate_exps.type == 12 && L.ffn_up_exps.type == 12 &&
                                           (L.ffn_down_exps.type == 12 || L.ffn_down_exps.type == 14) &&
                                           (n_emb % 256) == 0 && (n_ff % 256) == 0);
                if (use_hmma_moe) {
                    k_moe_build_tiles_bm64<<<1, 1, 0, st>>>(
                        pf_exp_off, (int) hp.n_expert, pf_tile_exp, pf_tile_m0, pf_tile_m1, pf_n_tiles);
                    const int max_tiles = std::min((int) hp.n_expert + (tot_slots / 128) + 1, tot_slots);
                    __half* pf_moe_h16 = reinterpret_cast<__half*>(pf_ffn_gate);
                    k_moe_prefill_gu_swiglu_hmma_q4k<<<dim3(n_ff / 64, max_tiles), 256, 0, st>>>(
                        (const uint8_t*) L.ffn_gate_exps.d, (const uint8_t*) L.ffn_up_exps.d,
                        pf_x_f16, pf_exp_tok, pf_tile_exp, pf_tile_m0, pf_tile_m1, pf_n_tiles,
                        pf_moe_h16, n_emb, n_ff, L.gate_exp_bytes, L.up_exp_bytes, hp.swiglu_clamp_exp);
                    linear_batch(L.ffn_down_shexp, pf_ffn_act, pf_ffn_out, T);
                    if (L.ffn_down_exps.type == 12) {
                        k_moe_prefill_down_hmma<12><<<dim3(n_emb / 128, max_tiles), 256, 0, st>>>(
                            (const uint8_t*) L.ffn_down_exps.d, pf_moe_h16,
                            pf_tile_exp, pf_tile_m0, pf_tile_m1, pf_n_tiles,
                            pf_exp_tok, pf_exp_w, pf_ffn_out, n_ff, n_emb, L.down_exp_bytes);
                    } else {
                        k_moe_prefill_down_hmma<14><<<dim3(n_emb / 128, max_tiles), 256, 0, st>>>(
                            (const uint8_t*) L.ffn_down_exps.d, pf_moe_h16,
                            pf_tile_exp, pf_tile_m0, pf_tile_m1, pf_n_tiles,
                            pf_exp_tok, pf_exp_w, pf_ffn_out, n_ff, n_emb, L.down_exp_bytes);
                    }
                } else {
                    linear_batch(L.ffn_down_shexp, pf_ffn_act, pf_ffn_out, T);
                    k_gather_rows_f32_to_f16<<<dim3((n_emb + 255) / 256, tot_slots), 256, 0, st>>>(
                        pf_norm, pf_exp_tok, pf_moe_x_f16, tot_slots, n_emb);
                    int32_t h_exp_off[256];
                    CK(cudaMemcpyAsync(h_exp_off, pf_exp_off, ((size_t) hp.n_expert + 1) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    const float tc_alpha = 1.0f, tc_beta = 0.0f;
                    for (int e = 0; e < (int) hp.n_expert; ++e) {
                        const int off = h_exp_off[e];
                        const int M   = h_exp_off[e + 1] - off;
                        if (M <= 0) continue;

                        const __half* x_e = pf_moe_x_f16 + (size_t) off * n_emb;
                        K::dequant_f16(L.ffn_gate_exps.type,
                                       (const uint8_t*) L.ffn_gate_exps.d + (size_t) e * L.gate_exp_bytes,
                                       0, n_ff, n_emb, reinterpret_cast<uint16_t*>(pf_w_f16), st);
                        K::dequant_f16(L.ffn_up_exps.type,
                                       (const uint8_t*) L.ffn_up_exps.d + (size_t) e * L.up_exp_bytes,
                                       0, n_ff, n_emb, reinterpret_cast<uint16_t*>(pf_w_f16 + (size_t) n_ff * n_emb), st);
                        CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * n_ff, M, n_emb,
                                         &tc_alpha, pf_w_f16, CUDA_R_16F, n_emb,
                                         x_e, CUDA_R_16F, n_emb,
                                         &tc_beta, pf_ffn_gate, CUDA_R_32F, 2 * n_ff,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        k_swiglu_interleaved_clamp_to_f16<<<(M * n_ff + 255) / 256, 256, 0, st>>>(
                            pf_ffn_gate, pf_x_f16, M, n_ff, hp.swiglu_clamp_exp);

                        K::dequant_f16(L.ffn_down_exps.type,
                                       (const uint8_t*) L.ffn_down_exps.d + (size_t) e * L.down_exp_bytes,
                                       0, n_emb, n_ff, reinterpret_cast<uint16_t*>(pf_w_f16), st);
                        CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_emb, M, n_ff,
                                         &tc_alpha, pf_w_f16, CUDA_R_16F, n_ff,
                                         pf_x_f16, CUDA_R_16F, n_ff,
                                         &tc_beta, pf_moe_y_f32 + (size_t) off * n_emb, CUDA_R_32F, n_emb,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    k_scatter_add_weighted_f32<<<dim3((n_emb + 255) / 256, tot_slots), 256, 0, st>>>(
                        pf_moe_y_f32, pf_exp_tok, pf_exp_w, pf_ffn_out, tot_slots, n_emb);
                }
            }

            if (!L.is_dense_ffn) pf_prof.end(7);
            pf_prof.begin(); gated_rmsnorm_batch(pf_ffn_out, L.post_ffn_norm, pf_x, T, pf_x, 1.0f); pf_prof.end(0);
        }

        if (store_h_nextn && m->mtp.present && pf_h_nextn) {
            gated_rmsnorm_batch(pf_x, m->output_norm, pf_h_nextn, T);
        }

        if (compute_last_logits) {
            if (store_h_nextn && m->mtp.present && pf_h_nextn) {
                CK(cudaMemcpyAsync(h_nextn, pf_h_nextn + (size_t) (T - 1) * hp.n_embd,
                                   (size_t) hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
            } else {
                gated_rmsnorm(pf_x + (size_t) (T - 1) * hp.n_embd, m->output_norm, h_nextn, false);
            }
            linear(m->output_weight, h_nextn, logits);
            if (hp.final_logit_softcap > 0.0f) {
                k_softcap_f32<<<((int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                    logits, (int) hp.vocab_size, hp.final_logit_softcap);
            }
        }
    }

    void forward_mtp_prefill_chunk(const int32_t* toks, const float* h_in, int pos0, int T) {
        if (!m->mtp.present || !h_in || T <= 0) return;
        const auto& hp = m->hp;
        const auto& M = m->mtp;
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);

        if (M.embed_tokens.type == 12) {
            CK(cudaMemcpyAsync(pf_toks, toks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            k_embed_batch_q4k_f32<<<dim3((int) hp.n_embd / 256, T), 256, 0, st>>>(
                (const uint8_t*) M.embed_tokens.d, pf_toks, pf_x, (int) hp.n_embd);
        } else {
            for (int t = 0; t < T; ++t) embed_gpu(M.embed_tokens, toks[t], pf_x + (size_t) t * hp.n_embd);
        }
        gated_rmsnorm_batch(pf_x, M.enorm, pf_x, T);
        gated_rmsnorm_batch(h_in, M.hnorm, pf_res, T);
        const size_t row_b = (size_t) hp.n_embd * sizeof(float);
        CK(cudaMemcpy2DAsync(pf_qkv, 2 * row_b, pf_x, row_b, row_b, T, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpy2DAsync(pf_qkv + hp.n_embd, 2 * row_b, pf_res, row_b, row_b, T, cudaMemcpyDeviceToDevice, st));
        linear_batch(M.eh_proj, pf_qkv, pf_x, T);
        gated_rmsnorm_batch(pf_x, M.block.attn_norm, pf_norm, T);
        const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);
        k_f32_to_f16<<<(T * (int) hp.n_embd + 255) / 256, 256, 0, st>>>(pf_norm, pf_x_f16, T * (int) hp.n_embd);
        linear_batch(M.block.kv_a_mqa, pf_norm, pf_kv_raw, T, true);
        linear_batch(M.block.idx_k,    pf_norm, pf_idx_k,  T, true);
        k_split_kv_raw_batch_f32<<<T, 256, 0, st>>>(pf_kv_raw, pf_kv_cmpr, pf_k_pe, (int) hp.n_lora_kv, d_rot);
        k_rope_yarn_batch_f32<<<dim3(1, T), 32, 0, st>>>(
            pf_k_pe, 1, d_rot, d_rot, pos0, 0,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
        gated_rmsnorm_batch(pf_kv_cmpr, M.block.kv_a_norm, pf_kv_cmpr, T, nullptr, alpha_kv);
        k_store_kv_batch_f16<<<T, 256, 0, st>>>(
            pf_kv_cmpr, pf_k_pe, mtp_kv_cache, pos0, (int) hp.n_lora_kv, d_rot);
        k_rmsnorm_batch_f32<<<T, 128, 0, st>>>(pf_idx_k, M.block.idx_k_norm, pf_idx_k, (int) hp.idx_head_dim, 1e-6f);
        k_rope_yarn_batch_f32<<<dim3(1, T), 32, 0, st>>>(
            pf_idx_k, 1, (int) hp.idx_head_dim, d_rot, pos0, 1,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
        k_f32_to_f16<<<(T * (int) hp.idx_head_dim + 255) / 256, 256, 0, st>>>(
            pf_idx_k, mtp_idx_cache + (size_t) pos0 * hp.idx_head_dim, T * (int) hp.idx_head_dim);
    }

    template <int B>
    void linear_vec(const DenseMat& W, const float* X, float* Y, bool x_already_q8_1 = false) {
        const int K_dim = (int) W.n_in;
        const int N_dim = (int) W.n_out;
        if (W.type == 0) {
            k_gemv_f32_vec_f32<B><<<(N_dim + 3) / 4, 128, 0, st>>>((const float*) W.d, X, Y, K_dim, N_dim);
            return;
        }
        if (!x_already_q8_1) {
            const int n_blks = B * (K_dim / 32);
            k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(X, pf_x_q8_1, n_blks);
        }
        if (W.type == 12) {
            k_gemv_q4k_q81_vec_f32<B><<<(N_dim + 15) / 16, 128, 0, st>>>((const uint8_t*) W.d, pf_x_q8_1, Y, K_dim, N_dim);
        } else if (W.type == 14) {
            k_gemv_q6k_q81_vec_f32<B><<<(N_dim + 7) / 8, 256, 0, st>>>((const uint8_t*) W.d, pf_x_q8_1, Y, K_dim, N_dim);
        } else {
            linear_batch(W, X, Y, B, false);
        }
    }

    void gated_rmsnorm_vec(const float* in, const GatedNormW& g, float* out, int B,
                           float* residual_add = nullptr, float post_scale = 1.0f) {
        const int dim = (int) g.dim;
        k_rmsnorm_gate_up_batch_f32<<<dim3(16, B), 256, 0, st>>>(
            in, g.weight, g.gate_up, pf_gn_norm, pf_gn_mid, dim, m->hp.rms_eps);
        k_gated_norm_down_apply_vec4_batch_f32<<<dim3((dim + 31) / 32, B), 128, 0, st>>>(
            pf_gn_norm, g.gate_down, pf_gn_mid, out, residual_add, dim, post_scale);
    }

    void restore_gdn_snapshot(int snap_idx) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (m->layers[il].is_recr) {
                CK(cudaMemcpyAsync(ssm_states[il], ssm_snap[snap_idx][il], ssm_bytes, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(conv_states[il], conv_snap[snap_idx][il], conv_bytes, cudaMemcpyDeviceToDevice, st));
            }
        }
    }

    template <int B>
    void forward_verify_batch_dpos(const int32_t* d_toks, const int32_t* d_pos0,
                                   bool use_sparse, int seq_cap) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const int d_nope = (int) (hp.head_k_mla - hp.n_rot);
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);

        if (m->tok_embd.type == 12) {
            k_embed_batch_q4k_f32<<<dim3((int) hp.n_embd / 256, B), 256, 0, st>>>(
                (const uint8_t*) m->tok_embd.d, d_toks, pf_x, (int) hp.n_embd);
        } else if (m->tok_embd.type == 14) {
            k_embed_batch_q6k_f32<<<dim3((int) hp.n_embd / 256, B), 256, 0, st>>>(
                (const uint8_t*) m->tok_embd.d, d_toks, pf_x, (int) hp.n_embd);
        } else {
            k_embed_batch_f32<<<dim3(((int) hp.n_embd + 255) / 256, B), 256, 0, st>>>(
                (const float*) m->tok_embd.d, d_toks, pf_x, (int) hp.n_embd);
        }

        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = m->layers[il];
            CK(cudaMemcpyAsync(pf_res, pf_x, (size_t) B * hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
            prof.begin(); gated_rmsnorm_vec(pf_x, L.attn_norm, pf_norm, B); prof.end(P_GATED_NORM);

            if (L.is_recr) {
                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                prof.begin();
                linear_vec<B>(L.attn_qkv,  pf_norm, pf_qkv,    true);
                linear_vec<B>(L.attn_gate, pf_norm, pf_z_gate, true);
                linear_vec<B>(L.ssm_alpha, pf_norm, pf_alpha,  true);
                linear_vec<B>(L.ssm_beta,  pf_norm, pf_beta,   true);
                prof.end(P_GDN_PROJ); prof.begin();
                // Phase 24a: 4-launch Register-Resident B<=4 Conv1D + GDN with inline snapshots (ZERO D2D memcpy!)
                const float gdn_scale = 1.0f / std::sqrt((float) hp.ssm_d_state);
                k_gdn_exp_gate_beta_batch_f32<<<B, 32, 0, st>>>(
                    pf_alpha, pf_beta, L.ssm_dt_bias, L.ssm_a,
                    pf_gdn_gate, pf_gdn_beta, (int) hp.ssm_dt_rank);
                k_ssm_conv1d_silu_b4_snap_f32<B><<<(conv_ch + 255) / 256, 256, 0, st>>>(
                    conv_states[il], conv_snap[0][il], conv_snap[1][il], conv_snap[2][il], conv_snap[3][il], conv_snap[4][il], conv_snap[5][il], conv_snap[6][il],
                    pf_qkv, L.ssm_conv1d, pf_conv_out, conv_ch);
                k_gdn_qk_l2norm_batch_f32<<<dim3((int) hp.ssm_n_group * 2, B), 128, 0, st>>>(
                    pf_conv_out, conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_d_state, 1e-6f);
                dim3 g_gdn1((int) hp.ssm_dt_rank, 1, (int) hp.ssm_d_state / 16);
                k_gdn_step_b4_snap_f32<B><<<g_gdn1, dim3(32, 4), 0, st>>>(
                    ssm_states[il], ssm_snap[0][il], ssm_snap[1][il], ssm_snap[2][il], ssm_snap[3][il], ssm_snap[4][il], ssm_snap[5][il], ssm_snap[6][il],
                    pf_conv_out, pf_gdn_gate, pf_gdn_beta, pf_gdn_out,
                    conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, gdn_scale);
                prof.end(P_GDN_RECURR); prof.begin();
                k_gdn_rmsnorm_gate_f32<<<B * (int) hp.ssm_dt_rank, 128, 0, st>>>(
                    pf_gdn_out, L.ssm_norm, pf_z_gate, (int) hp.ssm_d_state, hp.rms_eps);
                linear_vec<B>(L.ssm_out, pf_gdn_out, pf_attn_out, false);
                prof.end(P_GDN_OUT);
            } else {
                const float alpha_q = std::sqrt((float) hp.n_embd / (float) hp.n_lora_q);
                const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);

                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.attn_gate, pf_norm, pf_mla_gate, true);
                linear_vec<B>(L.q_a,       pf_norm, pf_qr,       true);
                linear_vec<B>(L.kv_a_mqa,  pf_norm, pf_kv_raw,   true);
                linear_vec<B>(L.idx_k,     pf_norm, pf_idx_k,    true);
                if (use_sparse) linear_vec<B>(L.idx_proj, pf_norm, pf_idx_w, true);

                gated_rmsnorm_vec(pf_qr, L.q_a_norm, pf_qr, B, nullptr, alpha_q);
                const int q_blks = B * ((int) hp.n_lora_q / 32);
                k_quantize_q8_1_batch_f32<<<q_blks, 32, 0, st>>>(pf_qr, pf_x_q8_1, q_blks);
                linear_vec<B>(L.q_b, pf_qr, pf_q_all, true);
                if (use_sparse) linear_vec<B>(L.idx_q_b, pf_qr, pf_idx_q, true);

                dim3 g_sp((int) hp.n_head, B);
                k_split_q_mla_batch_f32<<<g_sp, 256, 0, st>>>(pf_q_all, pf_q_nope, pf_q_pe, (int) hp.n_head, d_nope, d_rot);
                k_split_kv_raw_batch_f32<<<B, 256, 0, st>>>(pf_kv_raw, pf_kv_cmpr, pf_k_pe, (int) hp.n_lora_kv, d_rot);

                k_rope_yarn_batch_dpos_f32<<<g_sp, 32, 0, st>>>(
                    pf_q_pe, (int) hp.n_head, d_rot, d_rot, d_pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                dim3 g_k1(1, B);
                k_rope_yarn_batch_dpos_f32<<<g_k1, 32, 0, st>>>(
                    pf_k_pe, 1, d_rot, d_rot, d_pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);

                gated_rmsnorm_vec(pf_kv_cmpr, L.kv_a_norm, pf_kv_cmpr, B, nullptr, alpha_kv);
                if (kv_q8) {
                    k_store_kv_batch_q8<<<dim3(dk / 32, B), 32, 0, st>>>(
                        pf_kv_cmpr, pf_k_pe, kv_caches_q[il], kv_caches_s[il], 0, d_pos0, (int) hp.n_lora_kv, d_rot);
                } else {
                    k_store_kv_batch_dpos_f16<<<B, 256, 0, st>>>(pf_kv_cmpr, pf_k_pe, kv_caches[il], d_pos0, (int) hp.n_lora_kv, d_rot);
                }

                k_rmsnorm_heads_f32<<<B, 128, 0, st>>>(pf_idx_k, L.idx_k_norm, pf_idx_k, (int) hp.idx_head_dim, 1e-6f);
                k_rope_yarn_batch_dpos_f32<<<g_k1, 32, 0, st>>>(
                    pf_idx_k, 1, (int) hp.idx_head_dim, d_rot, d_pos0, 1,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                k_store_idx_k_batch_dpos_f16<<<B, 128, 0, st>>>(pf_idx_k, idx_caches[il], d_pos0, (int) hp.idx_head_dim);

                dim3 g_kb((int) hp.n_lora_kv / 4, (int) hp.n_head, B);
                k_mla_kb_absorb_concat_batch_q5_0_f32<<<g_kb, 128, 0, st>>>(
                    (const uint8_t*) L.k_b.d, pf_q_nope, pf_q_pe, pf_Qcur, L.k_b_head_bytes);

                const int top_k = (int) hp.idx_top_k;
                const int32_t* d_sel = nullptr;
                if (use_sparse) {
                    dim3 g_iq((int) hp.idx_n_head, B);
                    k_rope_yarn_batch_dpos_f32<<<g_iq, 32, 0, st>>>(
                        pf_idx_q, (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, d_pos0, 1,
                        hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                    const float iw_scale = 1.0f / std::sqrt((float) (hp.idx_head_dim * hp.idx_n_head));
                    k_scale_inplace_f32<<<(B * (int) hp.idx_n_head + 255) / 256, 256, 0, st>>>(
                        pf_idx_w, B * (int) hp.idx_n_head, iw_scale);

                    const int iq_elems = B * (int) (hp.idx_n_head * hp.idx_head_dim);
                    k_f32_to_f16<<<(iq_elems + 255) / 256, 256, 0, st>>>(pf_idx_q, pf_idx_q_f16, iq_elems);
                    k_flash_indexer_wmma_batch_dpos_f16<<<(seq_cap + 63) / 64, 128, 0, st>>>(
                        pf_idx_q_f16, idx_caches[il], pf_idx_w, pf_idx_scores, d_pos0, B, seq_cap);

                    const int r_blks = std::min(16, (seq_cap + 255) / 256);
                    dim3 g_rb(r_blks, B);
                    k_radix2k_init_batch<<<B, 256, 0, st>>>(pf_radix2k_st, top_k);
                    const int r_shifts[3] = {21, 10, 0};
                    const uint32_t r_masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
                    const int r_bins[3] = {2048, 2048, 1024};
                    for (int p = 0; p < 3; ++p) {
                        k_radix2k_hist_batch_dpos<<<g_rb, 256, 0, st>>>(
                            pf_idx_scores, seq_cap, d_pos0, r_shifts[p], r_masks[p], pf_radix2k_st);
                        k_radix2k_pick_batch<<<B, 256, 0, st>>>(r_shifts[p], r_masks[p], r_bins[p], pf_radix2k_st);
                    }
                    k_radix2k_emit_gt_batch_dpos<<<g_rb, 256, 0, st>>>(
                        pf_idx_scores, seq_cap, d_pos0, top_k, pf_radix2k_st, pf_sel_idx);
                    k_radix2k_emit_eq_batch_dpos<<<g_rb, 256, 0, st>>>(
                        pf_idx_scores, seq_cap, d_pos0, top_k, pf_radix2k_st, pf_sel_idx);
                    d_sel = pf_sel_idx;
                }

                const int split_k = use_sparse ? 16 : 4;
                dim3 g_sk((int) hp.n_head / 4, split_k, B);
                if (kv_q8) {
                    dim3 g_sk8((int) hp.n_head / 8, split_k, B);
                    k_mla_sparse_attn_splitk_4h_batch_dpos_q8<<<g_sk8, 256, 0, st>>>(
                        pf_Qcur, kv_caches_q[il], kv_caches_s[il], d_sel, ver_part_out, ver_part_m, ver_part_l,
                        d_pos0, top_k, split_k, kq_scale);
                } else {
                    k_mla_sparse_attn_splitk_4h_batch_dpos_f16<<<g_sk, 256, 0, st>>>(
                        pf_Qcur, kv_caches[il], d_sel, ver_part_out, ver_part_m, ver_part_l,
                        d_pos0, top_k, split_k, kq_scale);
                }
                dim3 g_mg((int) hp.n_head, B);
                k_mla_sparse_attn_merge_batch_f32<<<g_mg, 256, 0, st>>>(
                    ver_part_out, ver_part_m, ver_part_l, pf_mla_ctx, split_k);

                dim3 g_vb((int) hp.head_v_mla / 4, (int) hp.n_head, B);
                k_mla_vb_gate_batch_q4_k_f32<<<g_vb, 128, 0, st>>>(
                    (const uint8_t*) L.v_b.d, pf_mla_ctx, pf_mla_gate, pf_mla_vout, L.v_b_head_bytes);
                linear_vec<B>(L.attn_o, pf_mla_vout, pf_attn_out, false);
            }

            prof.begin();
            gated_rmsnorm_vec(pf_attn_out, L.post_attn_norm, pf_x, B, pf_res, 1.0f);
            gated_rmsnorm_vec(pf_x, L.ffn_norm, pf_norm, B);
            prof.end(P_GATED_NORM);

            if (L.is_dense_ffn) {
                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.ffn_gate, pf_norm, pf_ffn_gate, true);
                linear_vec<B>(L.ffn_up,   pf_norm, pf_ffn_up,   true);
                const int tot_f = B * (int) hp.n_ff_dense;
                k_swiglu_clamp_f32<<<(tot_f + 255) / 256, 256, 0, st>>>(
                    pf_ffn_gate, pf_ffn_up, pf_ffn_act, tot_f, hp.swiglu_clamp_shexp);
                linear_vec<B>(L.ffn_down, pf_ffn_act, pf_ffn_out, false);
            } else {
                k_gemv_f32_vec_f32<B><<<((int) hp.n_expert + 3) / 4, 128, 0, st>>>(
                    L.ffn_gate_inp, pf_norm, pf_moe_logits, (int) hp.n_embd, (int) hp.n_expert);
                k_moe_sigmoid_topk_batch_f32<<<B, 256, 0, st>>>(
                    pf_moe_logits, L.exp_probs_b, pf_moe_ids, pf_moe_w,
                    (int) hp.n_expert, (int) hp.n_expert_used, hp.expert_weights_scale);

                prof.begin();
                // Phase 23: Expert-Deduplicated + Fused Shared Expert Batched MoE (100% CUDA Graph safe!)
                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                k_moe_dedup_build_b4<B><<<1, 32, 0, st>>>(
                    pf_moe_ids, pf_moe_w, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, ver_uniq_w);

                dim3 g_gu(((int) hp.n_ff_exp + 15) / 16, 8 * B + 1);
                k_moe_q4k_gate_up_swiglu_dedup_b4<B><<<g_gu, 128, 0, st>>>(
                    (const uint8_t*) L.ffn_gate_exps.d, (const uint8_t*) L.ffn_up_exps.d,
                    (const uint8_t*) L.ffn_gate_shexp.d, (const uint8_t*) L.ffn_up_shexp.d,
                    pf_x_q8_1, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, pf_moe_act,
                    (int) hp.n_embd, (int) hp.n_ff_exp, L.gate_exp_bytes,
                    hp.swiglu_clamp_exp, hp.swiglu_clamp_shexp);
                const int act_blks = B * 9 * ((int) hp.n_ff_exp / 32);
                k_quantize_q8_1_batch_f32<<<act_blks, 32, 0, st>>>(pf_moe_act, pf_moe_act_q8_1, act_blks);

                const int out_elems = B * (int) hp.n_embd;
                k_zero_f32<<<(out_elems + 255) / 256, 256, 0, st>>>(pf_ffn_out, out_elems);
                dim3 g_dn(((int) hp.n_embd + 7) / 8, 8 * B + 1);
                if (L.ffn_down_exps.type == 12 && L.ffn_down_shexp.type == 12) {
                    k_moe_down_dedup_scatter_b4<B, 12, 12><<<g_dn, 256, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        pf_moe_act_q8_1, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, ver_uniq_w,
                        pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (L.ffn_down_exps.type == 12) {
                    k_moe_down_dedup_scatter_b4<B, 12, 14><<<g_dn, 256, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        pf_moe_act_q8_1, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, ver_uniq_w,
                        pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (L.ffn_down_shexp.type == 12) {
                    k_moe_down_dedup_scatter_b4<B, 14, 12><<<g_dn, 256, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        pf_moe_act_q8_1, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, ver_uniq_w,
                        pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else {
                    k_moe_down_dedup_scatter_b4<B, 14, 14><<<g_dn, 256, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        pf_moe_act_q8_1, ver_uniq_exp, ver_uniq_mask, ver_uniq_slot, ver_uniq_w,
                        pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                }
            }

            if (!L.is_dense_ffn) prof.end(P_MOE_ROUTED8);
            prof.begin(); gated_rmsnorm_vec(pf_ffn_out, L.post_ffn_norm, pf_x, B, pf_res, 1.0f); prof.end(P_GATED_NORM);
        }

        gated_rmsnorm_vec(pf_x, m->output_norm, verify_h_nextn, B);
        prof.begin(); linear_vec<B>(m->output_weight, verify_h_nextn, verify_logits, false); prof.end(P_LM_HEAD);
        if (hp.final_logit_softcap > 0.0f) {
            k_softcap_f32<<<(B * (int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                verify_logits, B * (int) hp.vocab_size, hp.final_logit_softcap);
        }
        k_argmax_batch_pass1_f32<<<dim3(256, B), 256, 0, st>>>(
            verify_logits, (int) hp.vocab_size, verify_amax_vals, verify_amax_ids);
        k_argmax_batch_pass2_f32<<<B, 256, 0, st>>>(
            verify_amax_vals, verify_amax_ids, 256, d_verify_preds);
    }

    template <int B>
    void forward_verify_graphed(const int32_t* cand_toks, int pos0, int32_t* out_preds) {
        const bool use_sparse = (pos0 + 1 > (int) m->hp.idx_top_k);
        // Handle exact 2048 boundary safely with non-graphed fallback
        if (!use_sparse && pos0 + B > (int) m->hp.idx_top_k) {
            forward_verify_batch<B>(cand_toks, pos0, out_preds);
            return;
        }
        const int need_cap = ((pos0 + B + 4095) / 4096) * 4096;
        CK(cudaMemcpyAsync(pf_toks, cand_toks, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_dec_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        if (prof.enabled) {
            forward_verify_batch_dpos<B>(pf_toks, d_dec_pos, use_sparse, need_cap);
            CK(cudaMemcpyAsync(out_preds, d_verify_preds, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            return;
        }
        if (!ver_graph_exec || ver_graph_B != B || ver_graph_sparse != use_sparse || need_cap > ver_graph_seq_cap) {
            if (ver_graph_exec) { cudaGraphExecDestroy(ver_graph_exec); ver_graph_exec = nullptr; }
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            forward_verify_batch_dpos<B>(pf_toks, d_dec_pos, use_sparse, need_cap);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&ver_graph_exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            ver_graph_B = B;
            ver_graph_sparse = use_sparse;
            ver_graph_seq_cap = need_cap;
        }

        CK(cudaGraphLaunch(ver_graph_exec, st));
        CK(cudaMemcpyAsync(out_preds, d_verify_preds, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    // Phase 13: MTP Batch Speculative Verification (B = K + 1 tokens in ONE weight read!)
    template <int B>
    void forward_verify_batch(const int32_t* cand_toks, int pos0, int32_t* out_preds) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);
        const int d_nope = (int) (hp.head_k_mla - hp.n_rot);
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);
        const size_t ssm_bytes = (size_t) hp.ssm_d_state * hp.ssm_dt_rank * hp.ssm_d_state * sizeof(float);
        const size_t conv_bytes = 3ULL * conv_ch * sizeof(float);

        // 1-launch GPU Batch Embed
        CK(cudaMemcpyAsync(pf_toks, cand_toks, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        if (m->tok_embd.type == 12) {
            k_embed_batch_q4k_f32<<<dim3((int) hp.n_embd / 256, B), 256, 0, st>>>((const uint8_t*) m->tok_embd.d, pf_toks, pf_x, (int) hp.n_embd);
        } else if (m->tok_embd.type == 14) {
            k_embed_batch_q6k_f32<<<dim3((int) hp.n_embd / 256, B), 256, 0, st>>>((const uint8_t*) m->tok_embd.d, pf_toks, pf_x, (int) hp.n_embd);
        } else {
            for (int t = 0; t < B; ++t) embed_gpu(m->tok_embd, cand_toks[t], pf_x + (size_t) t * hp.n_embd);
        }

        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = m->layers[il];
            CK(cudaMemcpyAsync(pf_res, pf_x, (size_t) B * hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
            gated_rmsnorm_batch(pf_x, L.attn_norm, pf_norm, B);

            if (L.is_recr) {
                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.attn_qkv,  pf_norm, pf_qkv,    true);
                linear_vec<B>(L.attn_gate, pf_norm, pf_z_gate, true);
                linear_vec<B>(L.ssm_alpha, pf_norm, pf_alpha,  true);
                linear_vec<B>(L.ssm_beta,  pf_norm, pf_beta,   true);

                const float gdn_scale = 1.0f / std::sqrt((float) hp.ssm_d_state);
                dim3 g_gdn1((int) hp.ssm_dt_rank, 1, (int) hp.ssm_d_state / 16);
                for (int t = 0; t < B; ++t) {
                    k_gdn_alpha_beta_f32<<<1, 32, 0, st>>>(
                        pf_alpha + (size_t) t * hp.ssm_dt_rank,
                        pf_beta  + (size_t) t * hp.ssm_dt_rank,
                        L.ssm_dt_bias, L.ssm_a, gdn_gate, gdn_beta, (int) hp.ssm_dt_rank);
                    k_ssm_conv1d_silu_f32<<<(conv_ch + 255) / 256, 256, 0, st>>>(
                        conv_states[il], pf_qkv + (size_t) t * conv_ch, L.ssm_conv1d, conv_out, conv_ch);
                    k_gdn_qk_l2norm_batch_f32<<<dim3((int) hp.ssm_n_group * 2, 1), 128, 0, st>>>(
                        conv_out, conv_ch, (int) hp.ssm_n_group, (int) hp.ssm_d_state, 1e-6f);
                    k_gdn_step_1tok_direct_f32<<<g_gdn1, dim3(32, 4), 0, st>>>(
                        ssm_states[il], conv_out, gdn_gate, gdn_beta,
                        pf_gdn_out + (size_t) t * hp.ssm_d_inner,
                        (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, gdn_scale);
                    if (t < B - 1) {
                        CK(cudaMemcpyAsync(ssm_snap[t][il], ssm_states[il], ssm_bytes, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(conv_snap[t][il], conv_states[il], conv_bytes, cudaMemcpyDeviceToDevice, st));
                    }
                }
                k_gdn_rmsnorm_gate_f32<<<B * (int) hp.ssm_dt_rank, 128, 0, st>>>(
                    pf_gdn_out, L.ssm_norm, pf_z_gate, (int) hp.ssm_d_state, hp.rms_eps);
                linear_vec<B>(L.ssm_out, pf_gdn_out, pf_attn_out, false);
            } else {
                const float alpha_q = std::sqrt((float) hp.n_embd / (float) hp.n_lora_q);
                const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);
                const bool need_indexer = (pos0 + B > (int) hp.idx_top_k);

                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.attn_gate, pf_norm, pf_mla_gate, true);
                linear_vec<B>(L.q_a,       pf_norm, pf_qr,       true);
                linear_vec<B>(L.kv_a_mqa,  pf_norm, pf_kv_raw,   true);
                linear_vec<B>(L.idx_k,     pf_norm, pf_idx_k,    true);
                if (need_indexer) linear_vec<B>(L.idx_proj, pf_norm, pf_idx_w, true);

                gated_rmsnorm_batch(pf_qr, L.q_a_norm, pf_qr, B, nullptr, alpha_q);
                const int q_blks = B * ((int) hp.n_lora_q / 32);
                k_quantize_q8_1_batch_f32<<<q_blks, 32, 0, st>>>(pf_qr, pf_x_q8_1, q_blks);
                linear_vec<B>(L.q_b, pf_qr, pf_q_all, true);
                if (need_indexer) linear_vec<B>(L.idx_q_b, pf_qr, pf_idx_q, true);

                dim3 g_sp((int) hp.n_head, B);
                k_split_q_mla_batch_f32<<<g_sp, 256, 0, st>>>(pf_q_all, pf_q_nope, pf_q_pe, (int) hp.n_head, d_nope, d_rot);
                k_split_kv_raw_batch_f32<<<B, 256, 0, st>>>(pf_kv_raw, pf_kv_cmpr, pf_k_pe, (int) hp.n_lora_kv, d_rot);

                k_rope_yarn_batch_f32<<<g_sp, 32, 0, st>>>(
                    pf_q_pe, (int) hp.n_head, d_rot, d_rot, pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                dim3 g_k1(1, B);
                k_rope_yarn_batch_f32<<<g_k1, 32, 0, st>>>(
                    pf_k_pe, 1, d_rot, d_rot, pos0, 0,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);

                gated_rmsnorm_batch(pf_kv_cmpr, L.kv_a_norm, pf_kv_cmpr, B, nullptr, alpha_kv);
                if (kv_q8) {
                    k_store_kv_batch_q8<<<dim3(dk / 32, B), 32, 0, st>>>(
                        pf_kv_cmpr, pf_k_pe, kv_caches_q[il], kv_caches_s[il], pos0, nullptr, (int) hp.n_lora_kv, d_rot);
                } else {
                    k_store_kv_batch_f16<<<B, 256, 0, st>>>(pf_kv_cmpr, pf_k_pe, kv_caches[il], pos0, (int) hp.n_lora_kv, d_rot);
                }

                k_rmsnorm_heads_f32<<<B, 128, 0, st>>>(pf_idx_k, L.idx_k_norm, pf_idx_k, (int) hp.idx_head_dim, 1e-6f);
                k_rope_yarn_batch_f32<<<g_k1, 32, 0, st>>>(
                    pf_idx_k, 1, (int) hp.idx_head_dim, d_rot, pos0, 1,
                    hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                k_f32_to_f16<<<(B * (int) hp.idx_head_dim + 255) / 256, 256, 0, st>>>(
                    pf_idx_k, idx_caches[il] + (size_t) pos0 * hp.idx_head_dim, B * (int) hp.idx_head_dim);

                dim3 g_kb((int) hp.n_lora_kv / 4, (int) hp.n_head, B);
                k_mla_kb_absorb_concat_batch_q5_0_f32<<<g_kb, 128, 0, st>>>(
                    (const uint8_t*) L.k_b.d, pf_q_nope, pf_q_pe, pf_Qcur, L.k_b_head_bytes);

                const int seq_end = pos0 + B;
                const int top_k = (int) hp.idx_top_k;
                if (need_indexer) {
                    dim3 g_iq((int) hp.idx_n_head, B);
                    k_rope_yarn_batch_f32<<<g_iq, 32, 0, st>>>(
                        pf_idx_q, (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, pos0, 1,
                        hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);
                    const float iw_scale = 1.0f / std::sqrt((float) (hp.idx_head_dim * hp.idx_n_head));
                    k_scale_inplace_f32<<<(B * (int) hp.idx_n_head + 255) / 256, 256, 0, st>>>(
                        pf_idx_w, B * (int) hp.idx_n_head, iw_scale);

                    const int iq_elems = B * (int) (hp.idx_n_head * hp.idx_head_dim);
                    k_f32_to_f16<<<(iq_elems + 255) / 256, 256, 0, st>>>(pf_idx_q, pf_idx_q_f16, iq_elems);
                    dim3 grd_fi((seq_end + 127) / 128, 1);
                    k_flash_indexer_wmma_f16<<<grd_fi, 128, 45312, st>>>(
                        pf_idx_q_f16, idx_caches[il], pf_idx_w, pf_idx_scores, seq_end, B, pos0);

                    const int r_blks = std::min(16, (seq_end + 255) / 256);
                    dim3 g_rb(r_blks, B);
                    k_radix2k_init_batch<<<B, 256, 0, st>>>(pf_radix2k_st, top_k);
                    const int r_shifts[3] = {21, 10, 0};
                    const uint32_t r_masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
                    const int r_bins[3] = {2048, 2048, 1024};
                    for (int p = 0; p < 3; ++p) {
                        k_radix2k_hist_batch<<<g_rb, 256, 0, st>>>(
                            pf_idx_scores, seq_end, pos0, r_shifts[p], r_masks[p], pf_radix2k_st);
                        k_radix2k_pick_batch<<<B, 256, 0, st>>>(r_shifts[p], r_masks[p], r_bins[p], pf_radix2k_st);
                    }
                    k_radix2k_emit_gt_batch<<<g_rb, 256, 0, st>>>(
                        pf_idx_scores, seq_end, pos0, top_k, pf_radix2k_st, pf_sel_idx);
                    k_radix2k_emit_eq_batch<<<g_rb, 256, 0, st>>>(
                        pf_idx_scores, seq_end, pos0, top_k, pf_radix2k_st, pf_sel_idx);
                }

                for (int t = 0; t < B; ++t) {
                    const int seq_len = pos0 + t + 1;
                    const bool sp = (seq_len > top_k);
                    const int n_sel = sp ? top_k : seq_len;
                    const int32_t* d_sel = sp ? (pf_sel_idx + (size_t) t * top_k) : nullptr;
                    const int split_k = (n_sel >= 256) ? 16 : 1;
                    const float* q_t = pf_Qcur + (size_t) t * hp.n_head * dk;
                    float* ctx_t = pf_mla_ctx + (size_t) t * hp.n_head * hp.n_lora_kv;
                    if (kv_q8) {
                        const int sk_q8 = (n_sel >= 256) ? 16 : 4;
                        dim3 g_sk((int) hp.n_head / 8, sk_q8);
                        k_mla_sparse_attn_splitk_4h_q8<<<g_sk, 256, 0, st>>>(
                            q_t, kv_caches_q[il], kv_caches_s[il], d_sel,
                            mla_part_out, mla_part_m, mla_part_l, n_sel, nullptr, sk_q8, kq_scale);
                        k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                            mla_part_out, mla_part_m, mla_part_l, ctx_t, sk_q8);
                    } else if (split_k == 1) {
                        k_mla_sparse_attn_f16<<<(int) hp.n_head, 256, 0, st>>>(
                            q_t, kv_caches[il], d_sel, ctx_t, n_sel, (int) hp.n_lora_kv, d_rot, kq_scale);
                    } else {
                        dim3 g_sk((int) hp.n_head, split_k);
                        k_mla_sparse_attn_splitk_f16<<<g_sk, 256, 0, st>>>(
                            q_t, kv_caches[il], d_sel, mla_part_out, mla_part_m, mla_part_l, n_sel, split_k, kq_scale);
                        k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                            mla_part_out, mla_part_m, mla_part_l, ctx_t, split_k);
                    }
                }

                dim3 g_vb((int) hp.head_v_mla / 4, (int) hp.n_head, B);
                k_mla_vb_gate_batch_q4_k_f32<<<g_vb, 128, 0, st>>>(
                    (const uint8_t*) L.v_b.d, pf_mla_ctx, pf_mla_gate, pf_mla_vout, L.v_b_head_bytes);
                linear_vec<B>(L.attn_o, pf_mla_vout, pf_attn_out, false);
            }

            gated_rmsnorm_batch(pf_attn_out, L.post_attn_norm, pf_x, B, pf_res, 1.0f);
            gated_rmsnorm_batch(pf_x, L.ffn_norm, pf_norm, B);

            if (L.is_dense_ffn) {
                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.ffn_gate, pf_norm, pf_ffn_gate, true);
                linear_vec<B>(L.ffn_up,   pf_norm, pf_ffn_up,   true);
                const int tot_f = B * (int) hp.n_ff_dense;
                k_swiglu_clamp_f32<<<(tot_f + 255) / 256, 256, 0, st>>>(
                    pf_ffn_gate, pf_ffn_up, pf_ffn_act, tot_f, hp.swiglu_clamp_shexp);
                linear_vec<B>(L.ffn_down, pf_ffn_act, pf_ffn_out, false);
            } else {
                k_gemv_f32_vec_f32<B><<<((int) hp.n_expert + 3) / 4, 128, 0, st>>>(
                    L.ffn_gate_inp, pf_norm, pf_moe_logits, (int) hp.n_embd, (int) hp.n_expert);
                k_moe_sigmoid_topk_batch_f32<<<B, 256, 0, st>>>(
                    pf_moe_logits, L.exp_probs_b, pf_moe_ids, pf_moe_w,
                    (int) hp.n_expert, (int) hp.n_expert_used, hp.expert_weights_scale);

                const int n_blks = B * ((int) hp.n_embd / 32);
                k_quantize_q8_1_batch_f32<<<n_blks, 32, 0, st>>>(pf_norm, pf_x_q8_1, n_blks);
                linear_vec<B>(L.ffn_gate_shexp, pf_norm, pf_ffn_gate, true);
                linear_vec<B>(L.ffn_up_shexp,   pf_norm, pf_ffn_up,   true);
                const int tot_sh = B * (int) hp.n_ff_shexp;
                k_swiglu_clamp_f32<<<(tot_sh + 255) / 256, 256, 0, st>>>(
                    pf_ffn_gate, pf_ffn_up, pf_ffn_act, tot_sh, hp.swiglu_clamp_shexp);

                dim3 g_gu(((int) hp.n_ff_exp + 3) / 4, (int) hp.n_expert_used, B);
                k_moe_q4k_gate_up_swiglu_dp4a_batch_f32<<<g_gu, 128, 0, st>>>(
                    (const uint8_t*) L.ffn_gate_exps.d, (const uint8_t*) L.ffn_up_exps.d,
                    pf_x_q8_1, pf_moe_ids, pf_moe_act,
                    (int) hp.n_embd, (int) hp.n_ff_exp, (int) hp.n_expert_used,
                    L.gate_exp_bytes, hp.swiglu_clamp_exp);
                const int act_blks = B * (int) hp.n_expert_used * ((int) hp.n_ff_exp / 32);
                k_quantize_q8_1_batch_f32<<<act_blks, 32, 0, st>>>(pf_moe_act, pf_moe_act_q8_1, act_blks);

                linear_vec<B>(L.ffn_down_shexp, pf_ffn_act, pf_moe_shared, false);

                dim3 g_dn(((int) hp.n_embd + 3) / 4, B);
                if (L.ffn_down_exps.type == 12) {
                    k_moe_down_combine_dp4a_batch_f32<12><<<g_dn, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, pf_moe_act_q8_1, pf_moe_ids, pf_moe_w,
                        pf_moe_shared, pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd,
                        (int) hp.n_expert_used, L.down_exp_bytes);
                } else {
                    k_moe_down_combine_dp4a_batch_f32<14><<<g_dn, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, pf_moe_act_q8_1, pf_moe_ids, pf_moe_w,
                        pf_moe_shared, pf_ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd,
                        (int) hp.n_expert_used, L.down_exp_bytes);
                }
            }

            gated_rmsnorm_batch(pf_ffn_out, L.post_ffn_norm, pf_x, B, pf_res, 1.0f);
        }

        gated_rmsnorm_batch(pf_x, m->output_norm, verify_h_nextn, B);
        linear_vec<B>(m->output_weight, verify_h_nextn, verify_logits, false);
        if (hp.final_logit_softcap > 0.0f) {
            k_softcap_f32<<<(B * (int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                verify_logits, B * (int) hp.vocab_size, hp.final_logit_softcap);
        }
        k_argmax_batch_pass1_f32<<<dim3(256, B), 256, 0, st>>>(
            verify_logits, (int) hp.vocab_size, verify_amax_vals, verify_amax_ids);
        k_argmax_batch_pass2_f32<<<B, 256, 0, st>>>(
            verify_amax_vals, verify_amax_ids, 256, d_verify_preds);
        CK(cudaMemcpyAsync(out_preds, d_verify_preds, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    void forward_token(int32_t tok, int pos) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);

        prof.begin();
        embed_gpu(m->tok_embd, tok, x);
        prof.end(P_EMBED);


        gated_rmsnorm(x, m->layers[0].attn_norm, norm_buf, true, nullptr, 1.0f, true);
        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = m->layers[il];

            if (L.is_recr) {
                prof.begin();
                {
                    const DenseMat* ms[2] = { &L.attn_qkv, &L.attn_gate };
                    float* os[2] = { qkv, z_gate };
                    linear_q8_1_multi(2, ms, os, norm_buf);
                }
                if (L.ssm_alpha.type == 12 && L.ssm_beta.type == 12) {
                    k_gdn_alpha_beta_q4k_fused_f32<<<(int) hp.ssm_dt_rank, 64, 0, st>>>(
                        (const uint8_t*) L.ssm_alpha.d, (const uint8_t*) L.ssm_beta.d,
                        q8_1_scratch, L.ssm_dt_bias, L.ssm_a, gdn_gate, gdn_beta, (int) hp.n_embd);
                    prof.end(P_GDN_PROJ);
                    prof.begin();
                } else {
                    linear_q8_1(L.ssm_alpha, norm_buf, alpha_raw);
                    linear_q8_1(L.ssm_beta, norm_buf, beta_raw);
                    prof.end(P_GDN_PROJ);
                    prof.begin();
                    k_gdn_alpha_beta_f32<<<1, 32, 0, st>>>(alpha_raw, beta_raw, L.ssm_dt_bias, L.ssm_a,
                                                           gdn_gate, gdn_beta, (int) hp.ssm_dt_rank);
                }
                k_ssm_conv1d_silu_qk_l2norm_1tok_f32<<<conv_ch / 128, 128, 0, st>>>(
                    conv_states[il], qkv, L.ssm_conv1d, conv_out, conv_ch, (int) hp.ssm_n_group * 2, 1e-6f);
                prof.end(P_GDN_CONV_L2);

                prof.begin();
                const float gdn_sc = 1.0f / std::sqrt((float) hp.ssm_d_state);
                k_gdn_step_1tok_direct_f32<<<dim3((int) hp.ssm_dt_rank, 1, (int) hp.ssm_d_state / 16), dim3(32, 4), 0, st>>>(
                    ssm_states[il], conv_out, gdn_gate, gdn_beta, gdn_out,
                    (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, gdn_sc);
                prof.end(P_GDN_RECURR);

                prof.begin();
                k_gdn_rmsnorm_gate_f32<<<(int) hp.ssm_dt_rank, 128, 0, st>>>(
                    gdn_out, L.ssm_norm, z_gate, (int) hp.ssm_d_state, hp.rms_eps,
                    reinterpret_cast<Q81BlockDev*>(q8_1_scratch));
                linear_q8_1(L.ssm_out, gdn_out, attn_out);
                prof.end(P_GDN_OUT);
            } else {
                run_mla_dsa(L, kv_caches[il], idx_caches[il], norm_buf, pos, attn_out, true, kv_caches_q[il], kv_caches_s[il], true);
            }

            gated_rmsnorm_pair(attn_out, L.post_attn_norm, x, L.ffn_norm, norm_buf, true, true);

            if (L.is_dense_ffn) {
                prof.begin();
                {
                    const DenseMat* ms[2] = { &L.ffn_gate, &L.ffn_up };
                    float* os[2] = { ffn_gate, ffn_up };
                    linear_q8_1_multi(2, ms, os, norm_buf);
                }
                k_swiglu_clamp_f32<<<((int) hp.n_ff_dense + 255) / 256, 256, 0, st>>>(
                    ffn_gate, ffn_up, ffn_act, (int) hp.n_ff_dense, hp.swiglu_clamp_shexp);
                linear(L.ffn_down, ffn_act, ffn_out);
                prof.end(P_FFN_DENSE);
            } else {
                prof.begin();
                if (coop_norm_ok && hp.n_expert == 192 && hp.n_expert_used == 8) {
                    const float* r_w = L.ffn_gate_inp;
                    const float* r_x = norm_buf;
                    const float* r_b = L.exp_probs_b;
                    int r_in = (int) hp.n_embd, r_ne = (int) hp.n_expert, r_tk = (int) hp.n_expert_used;
                    float r_sc = hp.expert_weights_scale;
                    void* r_args[] = { &r_w, &r_x, &r_b, &moe_logits, &moe_ids, &moe_w, &r_in, &r_ne, &r_tk, &r_sc };
                    CK(cudaLaunchCooperativeKernel((void*) k_moe_router_topk_coop_f32, dim3(64), dim3(256), r_args, 0, st));
                } else {
                    k_moe_router_gemv_192b_f32<<<(int) hp.n_expert, 256, 0, st>>>(
                        L.ffn_gate_inp, norm_buf, moe_logits, (int) hp.n_embd);
                    k_moe_sigmoid_topk_warp_f32<<<1, 32, 0, st>>>(
                        moe_logits, L.exp_probs_b, moe_ids, moe_w,
                        (int) hp.n_expert, (int) hp.n_expert_used, hp.expert_weights_scale);
                }
                prof.end(P_MOE_ROUTER);

                // Phase 17 + 35c: Fused 9-Expert MoE (q8_1_scratch already quantized by ffn_norm!)
                prof.begin();
                dim3 g_gu(((int) hp.n_ff_exp + 31) / 32, (int) hp.n_expert_used + 1);
                k_moe_q4k_gate_up_swiglu_9exp_f32<<<g_gu, 256, 0, st>>>(
                    (const uint8_t*) L.ffn_gate_exps.d, (const uint8_t*) L.ffn_up_exps.d,
                    (const uint8_t*) L.ffn_gate_shexp.d, (const uint8_t*) L.ffn_up_shexp.d,
                    q8_1_scratch, moe_ids, moe_act,
                    (int) hp.n_embd, (int) hp.n_ff_exp, L.gate_exp_bytes,
                    hp.swiglu_clamp_exp, hp.swiglu_clamp_shexp,
                    reinterpret_cast<Q81BlockDev*>(moe_act_q8_1));
                dim3 g_dn(((int) hp.n_embd + 3) / 4);
                const int et = L.ffn_down_exps.type;
                const int st_t = L.ffn_down_shexp.type;
                if (et == 12 && st_t == 12) {
                    dim3 g_dn8(((int) hp.n_embd + 7) / 8);
                    k_moe_down_combine_9exp_q4k_u4_f32<<<g_dn8, 64, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (et == 12 && st_t == 14) {
                    k_moe_down_combine_9exp_f32<12, 14><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (et == 14 && st_t == 12) {
                    k_moe_down_combine_9exp_f32<14, 12><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else {
                    k_moe_down_combine_9exp_f32<14, 14><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                }
                prof.end(P_MOE_ROUTED8);
            }

            if (il + 1 < hp.n_layer) {
                gated_rmsnorm_pair(ffn_out, L.post_ffn_norm, x, m->layers[il + 1].attn_norm, norm_buf, true, true);
            } else {
                gated_rmsnorm_pair(ffn_out, L.post_ffn_norm, x, m->output_norm, h_nextn, true, true);
            }
        }

        prof.begin();
        linear_q8_1(m->output_weight, h_nextn, logits);
        if (hp.final_logit_softcap > 0.0f) {
            k_softcap_f32<<<((int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                logits, (int) hp.vocab_size, hp.final_logit_softcap);
        }
        prof.end(P_LM_HEAD);
    }

    void embed_gpu_dpos(const DenseMat& emb_w, const int32_t* d_tok, float* dst) {
        const int n = (int) m->hp.n_embd;
        if (emb_w.type == 12) {
            dim3 g_e(n / 256, 1);
            k_embed_batch_q4k_f32<<<g_e, 256, 0, st>>>((const uint8_t*) emb_w.d, d_tok, dst, n);
        } else if (emb_w.type == 14) {
            dim3 g_e(n / 256, 1);
            k_embed_batch_q6k_f32<<<g_e, 256, 0, st>>>((const uint8_t*) emb_w.d, d_tok, dst, n);
        } else {
            dim3 g_e((n + 255) / 256, 1);
            k_embed_batch_f32<<<g_e, 256, 0, st>>>((const float*) emb_w.d, d_tok, dst, n);
        }
    }

    void run_mla_dsa_dpos(const LayerWeights& L, __half* kv_cache, __half* idx_cache,
                          const float* in_norm, const int32_t* d_pos, float* out,
                          bool use_sparse, int seq_cap,
                          int8_t* kv_q = nullptr, __half* kv_s = nullptr, bool in_already_q8_1 = false) {
        const auto& hp = m->hp;
        const float alpha_q = std::sqrt((float) hp.n_embd / (float) hp.n_lora_q);
        const float alpha_kv = std::sqrt((float) hp.n_embd / (float) hp.n_lora_kv);
        const int d_nope = (int) (hp.head_k_mla - hp.n_rot);
        const int d_rot = (int) hp.n_rot;
        const int dk = (int) (hp.n_lora_kv + hp.n_rot);

        if (!in_already_q8_1) quantize_q8_1(in_norm, (int) hp.n_embd);
        {
            const DenseMat* ms[5] = { &L.attn_gate, &L.q_a, &L.kv_a_mqa, &L.idx_k, &L.idx_proj };
            float* os[5] = { mla_gate, qr, kv_raw, idx_k, idx_w };
            linear_q8_1_multi(use_sparse ? 5 : 4, ms, os, in_norm);
        }

        gated_rmsnorm(qr, L.q_a_norm, qr, false, nullptr, alpha_q, true);
        // Phase 51b: 2-way Q4_K fusion (L.q_b + L.idx_q_b) + 2-stream CUDA-Graph parallel Indexer on st_idx
        if (use_sparse) {
            const DenseMat* ms_q[2] = { &L.q_b, &L.idx_q_b };
            float* os_q[2] = { q_all, idx_q };
            linear_q8_1_multi(2, ms_q, os_q, qr);
        } else {
            linear_q8_1(L.q_b, qr, q_all);
        }

        const int32_t* d_sel = nullptr;
        if (use_sparse) {
            CK(cudaEventRecord(ev_idx_start, st));
            CK(cudaStreamWaitEvent(st_idx, ev_idx_start, 0));

            // Phase 56b: 6-in-1 Fused Indexer Prep on st_idx (-40 launches/tok!)
            const float iw_scale = 1.0f / std::sqrt((float) (hp.idx_head_dim * hp.idx_n_head));
            k_mla_idx_prep_dpos_f16<<<(int) hp.idx_n_head + 1, 128, 0, st_idx>>>(
                idx_k, L.idx_k_norm, idx_cache, idx_q, idx_q_f16, idx_w,
                (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, d_pos,
                hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1,
                iw_scale, 1);

            if (seq_cap > 32768) {
                k_flash_indexer_wmma_dpos_128k_f16<8><<<(seq_cap + 511) / 512, 128, 0, st_idx>>>(
                    idx_q_f16, idx_cache, idx_w, idx_scores, d_pos);
            } else {
                k_flash_indexer_wmma_dpos_128k_f16<2><<<(seq_cap + 127) / 128, 128, 0, st_idx>>>(
                    idx_q_f16, idx_cache, idx_w, idx_scores, d_pos);
            }

            const int n_sel = (int) hp.idx_top_k;
            static const bool no_gvr = (std::getenv("STRATA_NO_GVR") && std::getenv("STRATA_NO_GVR")[0] == '1');
            if (!no_gvr && seq_cap <= 131072) {
                k_gvr_exact_topk_single_cta<<<1, 512, 0, st_idx>>>(idx_scores, 0, d_pos, n_sel, sel_idx);
            } else {
                const int r_blks = std::min(80, (seq_cap + 255) / 256);
                dim3 g_rb(r_blks, 1);
                k_radix2k_init_batch<<<1, 256, 0, st_idx>>>(pf_radix2k_st, n_sel);
                const int r_shifts[3] = {21, 10, 0};
                const uint32_t r_masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
                const int r_bins[3] = {2048, 2048, 1024};
                for (int p = 0; p < 3; ++p) {
                    k_radix2k_hist_batch_dpos<<<g_rb, 256, 0, st_idx>>>(
                        idx_scores, seq_cap, d_pos, r_shifts[p], r_masks[p], pf_radix2k_st);
                    k_radix2k_pick_batch<<<1, 256, 0, st_idx>>>(r_shifts[p], r_masks[p], r_bins[p], pf_radix2k_st);
                }
                k_radix2k_emit_gt_batch_dpos<<<g_rb, 256, 0, st_idx>>>(
                    idx_scores, seq_cap, d_pos, n_sel, pf_radix2k_st, sel_idx);
                k_radix2k_emit_eq_batch_dpos<<<g_rb, 256, 0, st_idx>>>(
                    idx_scores, seq_cap, d_pos, n_sel, pf_radix2k_st, sel_idx);
            }
            CK(cudaEventRecord(ev_idx_done[0], st_idx));
            d_sel = sel_idx;
        }

        // Phase 56b: 3-in-1 Fused Split Q + RoPE(q_pe) + RoPE(k_pe) on st (-16 launches/tok!)
        k_mla_split_q_rope_qk_dpos_f32<<<(int) hp.n_head + 1, 128, 0, st>>>(
            q_all, q_nope, q_pe, kv_raw + hp.n_lora_kv,
            (int) hp.n_head, d_nope, d_rot, d_pos,
            hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1);

        gated_rmsnorm(kv_raw, L.kv_a_norm, kv_cmpr, false, nullptr, alpha_kv);
        if (kv_q) {
            k_store_kv_q8<<<dk / 32, 32, 0, st>>>(
                kv_cmpr, kv_raw + hp.n_lora_kv, kv_q, kv_s, 0, d_pos, (int) hp.n_lora_kv, d_rot);
        } else {
            k_store_kv_dpos_f16<<<(dk + 255) / 256, 256, 0, st>>>(
                kv_cmpr, kv_raw + hp.n_lora_kv, kv_cache, d_pos, (int) hp.n_lora_kv, d_rot);
        }

        dim3 g_kb((int) hp.n_lora_kv / 4, (int) hp.n_head);
        k_mla_kb_absorb_concat_q5_0_f32<<<g_kb, 128, 0, st>>>(
            (const uint8_t*) L.k_b.d, q_nope, q_pe, Qcur, L.k_b_head_bytes);

        if (use_sparse) {
            CK(cudaStreamWaitEvent(st, ev_idx_done[0], 0));
        } else {
            k_mla_idx_prep_dpos_f16<<<1, 128, 0, st>>>(
                idx_k, L.idx_k_norm, idx_cache, nullptr, nullptr, nullptr,
                (int) hp.idx_n_head, (int) hp.idx_head_dim, d_rot, d_pos,
                hp.rope_freq_base, rope_freq_scale, rope_ext_factor, rope_attn_factor, yarn_corr0, yarn_corr1,
                1.0f, 0);
        }

        const int split_k = use_sparse ? 64 : 4;
        dim3 g_sk((int) hp.n_head / 4, split_k);
        if (kv_q && use_sparse) {
            k_mla_decode_splitk_wmma_q8<<<split_k, 256, 87040, st>>>(
                Qcur, kv_q, kv_s, d_sel, mla_part_out, mla_part_m, mla_part_l,
                (int) hp.idx_top_k, d_pos, split_k, kq_scale);
            k_mla_decode_merge_wmma_f32<<<(int) hp.n_head, 256, 0, st>>>(
                mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
        } else if (kv_q) {
            dim3 g_sk8((int) hp.n_head / 8, split_k);
            k_mla_sparse_attn_splitk_4h_q8<<<g_sk8, 256, 0, st>>>(
                Qcur, kv_q, kv_s, d_sel, mla_part_out, mla_part_m, mla_part_l,
                (int) hp.idx_top_k, d_pos, split_k, kq_scale);
            k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
        } else if (use_sparse) {
            k_mla_decode_splitk_wmma_f16<<<split_k, 256, 87040, st>>>(
                Qcur, kv_cache, d_sel, mla_part_out, mla_part_m, mla_part_l,
                (int) hp.idx_top_k, d_pos, split_k, kq_scale);
            k_mla_decode_merge_wmma_f32<<<(int) hp.n_head, 256, 0, st>>>(
                mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
        } else {
            k_mla_sparse_attn_splitk_4h_f16<<<g_sk, 256, 0, st>>>(
                Qcur, kv_cache, d_sel, mla_part_out, mla_part_m, mla_part_l,
                (int) hp.idx_top_k, d_pos, split_k, kq_scale);
            k_mla_sparse_attn_merge_f32<<<(int) hp.n_head, 256, 0, st>>>(
                mla_part_out, mla_part_m, mla_part_l, mla_ctx, split_k);
        }

        dim3 g_vb((int) hp.head_v_mla / 32, (int) hp.n_head);
        k_mla_vb_gate_q4_k_q8_1_f32<<<g_vb, 256, 0, st>>>(
            (const uint8_t*) L.v_b.d, mla_ctx, mla_gate, mla_vout,
            reinterpret_cast<Q81BlockDev*>(q8_1_scratch), L.v_b_head_bytes);
        linear_q8_1(L.attn_o, mla_vout, out);
    }

    void forward_token_dpos(const int32_t* d_tok, const int32_t* d_pos, bool use_sparse, int seq_cap) {
        const auto& hp = m->hp;
        const int conv_ch = (int) (hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state);

        embed_gpu_dpos(m->tok_embd, d_tok, x);

        gated_rmsnorm(x, m->layers[0].attn_norm, norm_buf, false, nullptr, 1.0f, true);
        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = m->layers[il];

            if (L.is_recr) {
                // Phase 55c: 4-way Q4_K fusion {attn_qkv, attn_gate, ssm_alpha, ssm_beta} + inline alpha/beta in GDN step (-24 launches/tok!)
                {
                    const DenseMat* ms[4] = { &L.attn_qkv, &L.attn_gate, &L.ssm_alpha, &L.ssm_beta };
                    float* os[4] = { qkv, z_gate, alpha_raw, beta_raw };
                    linear_q8_1_multi(4, ms, os, norm_buf);
                }
                k_ssm_conv1d_silu_qk_l2norm_1tok_f32<<<conv_ch / 128, 128, 0, st>>>(
                    conv_states[il], qkv, L.ssm_conv1d, conv_out, conv_ch, (int) hp.ssm_n_group * 2, 1e-6f);

                const float gdn_sc = 1.0f / std::sqrt((float) hp.ssm_d_state);
                k_gdn_step_1tok_direct_f32<<<dim3((int) hp.ssm_dt_rank, 1, (int) hp.ssm_d_state / 16), dim3(32, 4), 0, st>>>(
                    ssm_states[il], conv_out, alpha_raw, beta_raw, gdn_out,
                    (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, gdn_sc, L.ssm_dt_bias, L.ssm_a);

                k_gdn_rmsnorm_gate_f32<<<(int) hp.ssm_dt_rank, 128, 0, st>>>(
                    gdn_out, L.ssm_norm, z_gate, (int) hp.ssm_d_state, hp.rms_eps,
                    reinterpret_cast<Q81BlockDev*>(q8_1_scratch));
                linear_q8_1(L.ssm_out, gdn_out, attn_out);
            } else {
                run_mla_dsa_dpos(L, kv_caches[il], idx_caches[il], norm_buf, d_pos, attn_out, use_sparse, seq_cap, kv_caches_q[il], kv_caches_s[il], true);
            }

            gated_rmsnorm_pair(attn_out, L.post_attn_norm, x, L.ffn_norm, norm_buf, false, true);

            if (L.is_dense_ffn) {
                {
                    const DenseMat* ms[2] = { &L.ffn_gate, &L.ffn_up };
                    float* os[2] = { ffn_gate, ffn_up };
                    linear_q8_1_multi(2, ms, os, norm_buf);
                }
                k_swiglu_clamp_f32<<<((int) hp.n_ff_dense + 255) / 256, 256, 0, st>>>(
                    ffn_gate, ffn_up, ffn_act, (int) hp.n_ff_dense, hp.swiglu_clamp_shexp);
                linear(L.ffn_down, ffn_act, ffn_out);
            } else {
                if (coop_norm_ok && hp.n_expert == 192 && hp.n_expert_used == 8) {
                    const float* r_w = L.ffn_gate_inp;
                    const float* r_x = norm_buf;
                    const float* r_b = L.exp_probs_b;
                    int r_in = (int) hp.n_embd, r_ne = (int) hp.n_expert, r_tk = (int) hp.n_expert_used;
                    float r_sc = hp.expert_weights_scale;
                    void* r_args[] = { &r_w, &r_x, &r_b, &moe_logits, &moe_ids, &moe_w, &r_in, &r_ne, &r_tk, &r_sc };
                    CK(cudaLaunchCooperativeKernel((void*) k_moe_router_topk_coop_f32, dim3(64), dim3(256), r_args, 0, st));
                } else {
                    k_moe_router_gemv_192b_f32<<<(int) hp.n_expert, 256, 0, st>>>(
                        L.ffn_gate_inp, norm_buf, moe_logits, (int) hp.n_embd);
                    k_moe_sigmoid_topk_warp_f32<<<1, 32, 0, st>>>(
                        moe_logits, L.exp_probs_b, moe_ids, moe_w,
                        (int) hp.n_expert, (int) hp.n_expert_used, hp.expert_weights_scale);
                }

                dim3 g_gu(((int) hp.n_ff_exp + 31) / 32, (int) hp.n_expert_used + 1);
                k_moe_q4k_gate_up_swiglu_9exp_f32<<<g_gu, 256, 0, st>>>(
                    (const uint8_t*) L.ffn_gate_exps.d, (const uint8_t*) L.ffn_up_exps.d,
                    (const uint8_t*) L.ffn_gate_shexp.d, (const uint8_t*) L.ffn_up_shexp.d,
                    q8_1_scratch, moe_ids, moe_act,
                    (int) hp.n_embd, (int) hp.n_ff_exp, L.gate_exp_bytes,
                    hp.swiglu_clamp_exp, hp.swiglu_clamp_shexp,
                    reinterpret_cast<Q81BlockDev*>(moe_act_q8_1));
                dim3 g_dn(((int) hp.n_embd + 3) / 4);
                const int et = L.ffn_down_exps.type;
                const int st_t = L.ffn_down_shexp.type;
                if (et == 12 && st_t == 12) {
                    dim3 g_dn8(((int) hp.n_embd + 7) / 8);
                    k_moe_down_combine_9exp_q4k_u4_f32<<<g_dn8, 64, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (et == 12 && st_t == 14) {
                    k_moe_down_combine_9exp_f32<12, 14><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else if (et == 14 && st_t == 12) {
                    k_moe_down_combine_9exp_f32<14, 12><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                } else {
                    k_moe_down_combine_9exp_f32<14, 14><<<((int) hp.n_embd + 7) / 8, 128, 0, st>>>(
                        (const uint8_t*) L.ffn_down_exps.d, (const uint8_t*) L.ffn_down_shexp.d,
                        moe_act_q8_1, moe_ids, moe_w, ffn_out, (int) hp.n_ff_exp, (int) hp.n_embd, L.down_exp_bytes);
                }
            }

            if (il + 1 < hp.n_layer) {
                gated_rmsnorm_pair(ffn_out, L.post_ffn_norm, x, m->layers[il + 1].attn_norm, norm_buf, false, true);
            } else {
                gated_rmsnorm_pair(ffn_out, L.post_ffn_norm, x, m->output_norm, h_nextn, false, true);
            }
        }
        linear_q8_1(m->output_weight, h_nextn, logits);
        if (hp.final_logit_softcap > 0.0f) {
            k_softcap_f32<<<((int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                logits, (int) hp.vocab_size, hp.final_logit_softcap);
        }
        k_argmax_pass1_f32<<<256, 256, 0, st>>>(logits, (int) hp.vocab_size, argmax_vals, argmax_ids);
        k_argmax_pass2_f32<<<1, 256, 0, st>>>(argmax_vals, argmax_ids, 256, d_next_tok);
    }

    int32_t forward_token_graphed(int32_t tok, int pos) {
        const bool use_sparse = (pos + 1 > (int) m->hp.idx_top_k);
        const int need_cap = ((pos + 1 + 4095) / 4096) * 4096;

        CK(cudaMemcpyAsync(d_dec_tok, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_dec_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        if (!dec_graph_exec || dec_graph_sparse != use_sparse || need_cap > dec_graph_seq_cap) {
            if (dec_graph_exec) {
                cudaGraphExecDestroy(dec_graph_exec);
                dec_graph_exec = nullptr;
            }
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            forward_token_dpos(d_dec_tok, d_dec_pos, use_sparse, need_cap);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&dec_graph_exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            dec_graph_sparse = use_sparse;
            dec_graph_seq_cap = need_cap;
        }

        CK(cudaGraphLaunch(dec_graph_exec, st));
        int32_t next_tok = 0;
        CK(cudaMemcpyAsync(&next_tok, d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return next_tok;
    }

    // Full-GPU MTP (layer 32 / NextN) step: takes next token + trunk normed hidden state h_in -> predicts token at pos+1
    int32_t forward_mtp_step(int32_t tok, const float* h_in, int pos, float* h_out) {
        if (!m->mtp.present) return -1;
        const auto& hp = m->hp;
        const auto& M = m->mtp;

        prof.begin();
        embed_gpu(M.embed_tokens, tok, mtp_e);
        gated_rmsnorm(mtp_e, M.enorm, mtp_eh, false);
        gated_rmsnorm(h_in, M.hnorm, mtp_eh + hp.n_embd, false);
        linear(M.eh_proj, mtp_eh, mtp_res);

        gated_rmsnorm(mtp_res, M.block.attn_norm, norm_buf, false);
        run_mla_dsa(M.block, mtp_kv_cache, mtp_idx_cache, norm_buf, pos, attn_out, false);
        gated_rmsnorm(attn_out, M.block.post_attn_norm, mtp_res, false, mtp_res, 1.0f);

        gated_rmsnorm(mtp_res, M.block.ffn_norm, norm_buf, false);
        quantize_q8_1(norm_buf, (int) hp.n_embd);
        linear_q8_1(M.block.ffn_gate, norm_buf, ffn_gate);
        linear_q8_1(M.block.ffn_up, norm_buf, ffn_up);
        k_swiglu_clamp_f32<<<((int) hp.n_ff_dense + 255) / 256, 256, 0, st>>>(
            ffn_gate, ffn_up, ffn_act, (int) hp.n_ff_dense, hp.swiglu_clamp_shexp);
        linear(M.block.ffn_down, ffn_act, ffn_out);
        gated_rmsnorm(ffn_out, M.block.post_ffn_norm, mtp_res, false, mtp_res, 1.0f);

        gated_rmsnorm(mtp_res, M.shared_head_norm, h_out, false);
        linear(M.shared_head_head, h_out, logits);
        if (hp.final_logit_softcap > 0.0f) {
            k_softcap_f32<<<((int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                logits, (int) hp.vocab_size, hp.final_logit_softcap);
        }
        int32_t pred = argmax_gpu();
        prof.end(P_MTP_STEP);
        return pred;
    }

    int32_t forward_mtp_step_graphed(int32_t tok, const float* h_in, int pos, float* h_out, float* out_pmax = nullptr) {
        if (!m->mtp.present) return -1;
        const auto& hp = m->hp;
        const auto& M = m->mtp;
        if (M.embed_tokens.type != 12 && M.embed_tokens.type != 14 && M.embed_tokens.type != 0) {
            return forward_mtp_step(tok, h_in, pos, h_out);
        }
        const bool use_sparse = (pos + 1 > (int) hp.idx_top_k);
        const int need_cap = std::min(mtp_kv_cap, ((pos + 4096) / 4096) * 4096);
        if (h_in != mtp_h) {
            CK(cudaMemcpyAsync(mtp_h, h_in, (size_t) hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(d_dec_tok, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_dec_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        if (!mtp_graph_exec || mtp_graph_sparse != use_sparse || need_cap > mtp_graph_seq_cap) {
            if (mtp_graph_exec) { cudaGraphExecDestroy(mtp_graph_exec); mtp_graph_exec = nullptr; }
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            if (M.embed_tokens.type == 12) {
                k_embed_batch_q4k_f32<<<(int) hp.n_embd / 256, 256, 0, st>>>((const uint8_t*) M.embed_tokens.d, d_dec_tok, mtp_e, (int) hp.n_embd);
            } else if (M.embed_tokens.type == 14) {
                k_embed_batch_q6k_f32<<<(int) hp.n_embd / 256, 256, 0, st>>>((const uint8_t*) M.embed_tokens.d, d_dec_tok, mtp_e, (int) hp.n_embd);
            } else {
                k_embed_batch_f32<<<((int) hp.n_embd + 255) / 256, 256, 0, st>>>((const float*) M.embed_tokens.d, d_dec_tok, mtp_e, (int) hp.n_embd);
            }
            gated_rmsnorm(mtp_e, M.enorm, mtp_eh, false);
            gated_rmsnorm(mtp_h, M.hnorm, mtp_eh + hp.n_embd, false);
            linear(M.eh_proj, mtp_eh, mtp_res);
            gated_rmsnorm(mtp_res, M.block.attn_norm, norm_buf, false);
            run_mla_dsa_dpos(M.block, mtp_kv_cache, mtp_idx_cache, norm_buf, d_dec_pos, attn_out, use_sparse, need_cap);
            gated_rmsnorm(attn_out, M.block.post_attn_norm, mtp_res, false, mtp_res, 1.0f);
            gated_rmsnorm(mtp_res, M.block.ffn_norm, norm_buf, false);
            quantize_q8_1(norm_buf, (int) hp.n_embd);
            linear_q8_1(M.block.ffn_gate, norm_buf, ffn_gate);
            linear_q8_1(M.block.ffn_up, norm_buf, ffn_up);
            k_swiglu_clamp_f32<<<((int) hp.n_ff_dense + 255) / 256, 256, 0, st>>>(
                ffn_gate, ffn_up, ffn_act, (int) hp.n_ff_dense, hp.swiglu_clamp_shexp);
            linear(M.block.ffn_down, ffn_act, ffn_out);
            gated_rmsnorm(ffn_out, M.block.post_ffn_norm, mtp_res, false, mtp_res, 1.0f);
            gated_rmsnorm(mtp_res, M.shared_head_norm, mtp_h, false);
            linear(M.shared_head_head, mtp_h, logits);
            if (hp.final_logit_softcap > 0.0f) {
                k_softcap_f32<<<((int) hp.vocab_size + 255) / 256, 256, 0, st>>>(
                    logits, (int) hp.vocab_size, hp.final_logit_softcap);
            }
            k_argmax_pmax_pass1_f32<<<256, 256, 0, st>>>(logits, (int) hp.vocab_size, argmax_vals, argmax_ids, argmax_sums);
            k_argmax_pmax_pass2_f32<<<1, 256, 0, st>>>(argmax_vals, argmax_ids, argmax_sums, 256, d_next_tok, d_mtp_pmax);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&mtp_graph_exec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            mtp_graph_sparse = use_sparse;
            mtp_graph_seq_cap = need_cap;
        }

        CK(cudaGraphLaunch(mtp_graph_exec, st));
        int32_t pred = 0;
        float pmax = 1.0f;
        CK(cudaMemcpyAsync(&pred, d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        if (out_pmax) CK(cudaMemcpyAsync(&pmax, d_mtp_pmax, sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (out_pmax) *out_pmax = pmax;
        if (h_out != mtp_h) {
            CK(cudaMemcpyAsync(h_out, mtp_h, (size_t) hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }
        return pred;
    }

    int32_t argmax_gpu() {
        k_argmax_pass1_f32<<<256, 256, 0, st>>>(logits, (int) m->hp.vocab_size, argmax_vals, argmax_ids);
        k_argmax_pass2_f32<<<1, 256, 0, st>>>(argmax_vals, argmax_ids, 256, d_next_tok);
        int32_t tok = 0;
        CK(cudaMemcpyAsync(&tok, d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return tok;
    }
};

void load_mla_dsa_weights(Model& m, LayerWeights& L, const std::string& p) {
    const auto& hp = m.hp;
    L.attn_gate = m.upload_mat((p + "attn_gate.weight").c_str());
    L.q_a = m.upload_mat((p + "attn_q_a.weight").c_str());
    L.q_a_norm = m.upload_gated_norm(p + "attn_q_a_norm", hp.n_lora_q);
    L.q_b = m.upload_mat((p + "attn_q_b.weight").c_str());
    L.kv_a_mqa = m.upload_mat((p + "attn_kv_a_mqa.weight").c_str());
    L.kv_a_norm = m.upload_gated_norm(p + "attn_kv_a_norm", hp.n_lora_kv);
    L.k_b = m.upload_mat((p + "attn_k_b.weight").c_str());
    L.k_b_head_bytes = L.k_b.bytes / (size_t) hp.n_head;
    L.v_b = m.upload_mat((p + "attn_v_b.weight").c_str());
    L.v_b_head_bytes = L.v_b.bytes / (size_t) hp.n_head;
    L.attn_o = m.upload_mat((p + "attn_output.weight").c_str());

    L.idx_q_b = m.upload_mat((p + "indexer.attn_q_b.weight").c_str());
    L.idx_k = m.upload_mat((p + "indexer.attn_k.weight").c_str());
    L.idx_k_norm = m.upload_f32((p + "indexer.k_norm.weight").c_str());
    L.idx_proj = m.upload_mat((p + "indexer.proj.weight").c_str());
}

/// Every tensor of the model, one after another: checked (m.checking) or uploaded.
void load_tensors(Model& m, bool load_mtp) {
    auto& hp = m.hp;
    // Upload embedding + output head directly to GPU
    m.tok_embd = m.upload_mat("token_embd.weight");
    m.output_norm = m.upload_gated_norm("output_norm", hp.n_embd);
    m.output_weight = m.upload_mat("output.weight");

    m.layers.resize((size_t) hp.n_layer);
    for (int il = 0; il < hp.n_layer; ++il) {
        auto& L = m.layers[il];
        L.is_recr = hp.is_recurrent[il];
        L.is_dense_ffn = (il < hp.n_dense_lead);
        const std::string p = "blk." + std::to_string(il) + ".";

        L.attn_norm = m.upload_gated_norm(p + "attn_norm", hp.n_embd);
        L.post_attn_norm = m.upload_gated_norm(p + "post_attention_norm", hp.n_embd);
        L.ffn_norm = m.upload_gated_norm(p + "ffn_norm", hp.n_embd);
        L.post_ffn_norm = m.upload_gated_norm(p + "post_ffw_norm", hp.n_embd);

        if (L.is_recr) {
            L.attn_qkv = m.upload_mat((p + "attn_qkv.weight").c_str());
            L.attn_gate = m.upload_mat((p + "attn_gate.weight").c_str());
            L.ssm_alpha = m.upload_mat((p + "ssm_alpha.weight").c_str());
            L.ssm_beta = m.upload_mat((p + "ssm_beta.weight").c_str());
            L.ssm_out = m.upload_mat((p + "ssm_out.weight").c_str());
            L.ssm_a = m.upload_f32((p + "ssm_a").c_str());
            L.ssm_dt_bias = m.upload_f32((p + "ssm_dt.bias").c_str());
            L.ssm_conv1d = m.upload_f32((p + "ssm_conv1d.weight").c_str());
            L.ssm_norm = m.upload_f32((p + "ssm_norm.weight").c_str());
        } else {
            load_mla_dsa_weights(m, L, p);
        }

        if (L.is_dense_ffn) {
            L.ffn_gate = m.upload_mat((p + "ffn_gate.weight").c_str());
            L.ffn_up = m.upload_mat((p + "ffn_up.weight").c_str());
            L.ffn_down = m.upload_mat((p + "ffn_down.weight").c_str());
            hp.n_ff_dense = L.ffn_gate.n_out;
        } else {
            L.ffn_gate_inp = m.upload_f32((p + "ffn_gate_inp.weight").c_str());
            L.exp_probs_b = m.upload_f32((p + "exp_probs_b.bias").c_str());
            L.ffn_gate_exps = m.upload_mat((p + "ffn_gate_exps.weight").c_str());
            L.gate_exp_bytes = L.ffn_gate_exps.bytes / (size_t) hp.n_expert;
            L.ffn_up_exps = m.upload_mat((p + "ffn_up_exps.weight").c_str());
            L.up_exp_bytes = L.ffn_up_exps.bytes / (size_t) hp.n_expert;
            L.ffn_down_exps = m.upload_mat((p + "ffn_down_exps.weight").c_str());
            L.down_exp_bytes = L.ffn_down_exps.bytes / (size_t) hp.n_expert;

            L.ffn_gate_shexp = m.upload_mat((p + "ffn_gate_shexp.weight").c_str());
            L.ffn_up_shexp = m.upload_mat((p + "ffn_up_shexp.weight").c_str());
            L.ffn_down_shexp = m.upload_mat((p + "ffn_down_shexp.weight").c_str());
        }
    }

    // Load MTP (the block behind the trunk)
    if (load_mtp && hp.n_nextn > 0 && m.find_tensor(("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight").c_str()) != nullptr) {
        const std::string p = "blk." + std::to_string(hp.n_layer) + ".";
        auto& M = m.mtp;
        M.present = true;
        M.embed_tokens = m.upload_mat((p + "nextn.embed_tokens.weight").c_str());
        M.enorm = m.upload_gated_norm(p + "nextn.enorm", hp.n_embd);
        M.hnorm = m.upload_gated_norm(p + "nextn.hnorm", hp.n_embd);
        M.eh_proj = m.upload_mat((p + "nextn.eh_proj.weight").c_str());

        M.block.is_recr = false;
        M.block.is_dense_ffn = true;
        M.block.attn_norm = m.upload_gated_norm(p + "attn_norm", hp.n_embd);
        M.block.post_attn_norm = m.upload_gated_norm(p + "post_attention_norm", hp.n_embd);
        M.block.ffn_norm = m.upload_gated_norm(p + "ffn_norm", hp.n_embd);
        M.block.post_ffn_norm = m.upload_gated_norm(p + "post_ffw_norm", hp.n_embd);
        load_mla_dsa_weights(m, M.block, p);
        M.block.ffn_gate = m.upload_mat((p + "ffn_gate.weight").c_str());
        M.block.ffn_up = m.upload_mat((p + "ffn_up.weight").c_str());
        M.block.ffn_down = m.upload_mat((p + "ffn_down.weight").c_str());

        M.shared_head_norm = m.upload_gated_norm(p + "nextn.shared_head_norm", hp.n_embd);
        M.shared_head_head = m.upload_mat((p + "nextn.shared_head_head.weight").c_str());
    }
}

bool load_model(const std::string& path, Model& m, bool load_mtp, std::string& err) {
    try {
        m.gguf = std::make_unique<strata::GgufModel>(strata::gguf_split_paths(path));
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    const strata::GgufFile& meta = m.gguf->meta();
    const auto* arch_v = meta.get("general.architecture");
    std::string arch = arch_v ? arch_v->s : "";
    if (arch != "gigachat4") {
        err = "Expected general.architecture == 'gigachat4', got '" + arch + "'";
        return false;
    }

    auto& hp = m.hp;
    auto get_i = [&](const char* k, int64_t def) -> int64_t {
        if (const auto* kv = meta.get(k)) return kv->is_num() ? (int64_t) kv->num() : def;
        return def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        if (const auto* kv = meta.get(k)) return (float) kv->num();
        return def;
    };

    const int64_t block_count = get_i("gigachat4.block_count", 33);
    hp.n_nextn = get_i("gigachat4.nextn_predict_layers", 0);   // no key: no MTP block
    hp.n_layer = block_count - hp.n_nextn;
    hp.n_embd = get_i("gigachat4.embedding_length", 2560);
    hp.n_head = get_i("gigachat4.attention.head_count", 32);
    hp.n_head_kv = get_i("gigachat4.attention.head_count_kv", 1);
    hp.n_lora_q = get_i("gigachat4.attention.q_lora_rank", 1536);
    hp.n_lora_kv = get_i("gigachat4.attention.kv_lora_rank", 512);
    hp.head_k_mla = get_i("gigachat4.attention.key_length_mla", 192);
    hp.head_v_mla = get_i("gigachat4.attention.value_length_mla", 128);
    hp.n_rot = get_i("gigachat4.rope.dimension_count", 64);
    hp.n_dense_lead = get_i("gigachat4.leading_dense_block_count", 1);
    hp.n_expert = get_i("gigachat4.expert_count", 192);
    hp.n_expert_used = get_i("gigachat4.expert_used_count", 8);
    hp.n_ff_exp = get_i("gigachat4.expert_feed_forward_length", 768);
    hp.n_ff_shexp = get_i("gigachat4.expert_shared_feed_forward_length", 768);
    hp.norm_gate_rank = get_i("gigachat4.norm_gate_rank", 16);
    hp.vocab_size = get_i("gigachat4.vocab_size", 128256);

    hp.ssm_d_conv = get_i("gigachat4.ssm.conv_kernel", 4);
    hp.ssm_d_state = get_i("gigachat4.ssm.state_size", 128);
    hp.ssm_n_group = get_i("gigachat4.ssm.group_count", 16);
    hp.ssm_dt_rank = get_i("gigachat4.ssm.time_step_rank", 32);
    hp.ssm_d_inner = get_i("gigachat4.ssm.inner_size", 4096);

    hp.idx_n_head = get_i("gigachat4.attention.indexer.head_count", 64);
    hp.idx_head_dim = get_i("gigachat4.attention.indexer.key_length", 128);
    hp.idx_top_k = get_i("gigachat4.attention.indexer.top_k", 2048);

    hp.rms_eps = get_f("gigachat4.attention.layer_norm_rms_epsilon", 1e-6f);
    hp.expert_weights_scale = get_f("gigachat4.expert_weights_scale", 2.5f);
    hp.final_logit_softcap = get_f("gigachat4.final_logit_softcapping", 30.0f);
    hp.rope_freq_base = get_f("gigachat4.rope.freq_base", 100000.0f);
    hp.rope_factor = get_f("gigachat4.rope.scaling.factor", 32.0f);
    hp.rope_orig_ctx = get_i("gigachat4.rope.scaling.original_context_length", 32768);
    hp.yarn_beta_fast = get_f("gigachat4.rope.scaling.yarn_beta_fast", 32.0f);
    hp.yarn_beta_slow = get_f("gigachat4.rope.scaling.yarn_beta_slow", 1.0f);
    hp.yarn_log_mul = get_f("gigachat4.rope.scaling.yarn_log_multiplier", 0.1f);

    if (hp.n_layer <= 0 || hp.n_head <= 0 || hp.n_expert <= 0) {
        err = "invalid gigachat4 dimensions (n_layer=" + std::to_string(hp.n_layer) +
              ", n_head=" + std::to_string(hp.n_head) + ", n_expert=" + std::to_string(hp.n_expert) + ")";
        return false;
    }
    hp.is_recurrent.assign((size_t) hp.n_layer, true);
    if (const auto* kv = meta.get("gigachat4.attention.recurrent_layers")) {
        for (int i = 0; i < hp.n_layer && i < (int) kv->items.size(); ++i) {
            hp.is_recurrent[i] = kv->items[i].u != 0;
        }
    }

    m.checking = true;
    load_tensors(m, load_mtp);
    m.checking = false;
    if (!m.problem.empty()) {
        err = m.problem;
        return false;
    }
    load_tensors(m, load_mtp);
    return true;
}

// Phase 32b: Adaptive Prompt Lookup / Suffix-Match Drafter (1Cat PR #366 + Inkling2 PLD)
// Zero VRAM, ~10 us CPU single-pass scan over recent history (up to 16K tokens) for longest suffix match (3..8).
// Phase 38a: Full-1M O(1) 4-gram Rolling-Hash Suffix Index Drafter (0 VRAM, <1 us lookup across all 1,048,576 tokens!)
struct PromptSuffixDrafter {
    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = (uint64_t)(uint32_t) a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t) b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t) c * 0x94D049BB133111EBULL;
        h ^= (uint64_t)(uint32_t) d * 0xD6E8FEB86659FD93ULL;
        h ^= (h >> 30); h *= 0xBF58476D1CE4E5B9ULL; h ^= (h >> 27);
        return h;
    }
    static constexpr uint32_t HT_BITS = 20;
    static constexpr uint32_t HT_MASK = (1u << HT_BITS) - 1u;
    static int try_draft(const std::vector<int32_t>& hist, int32_t anchor,
                         int max_k, int32_t* out_cand, int min_match = 4,
                         int max_window = 16384) {
        static std::vector<int32_t> ht_pos;
        static const int32_t* last_data = nullptr;
        static size_t indexed_n = 0;
        const int n = (int) hist.size();
        if (max_k <= 0 || n < 4) return 0;

        if (ht_pos.empty()) ht_pos.assign(1u << HT_BITS, -1);
        if (hist.data() != last_data || (size_t) n < indexed_n) {
            std::fill(ht_pos.begin(), ht_pos.end(), -1);
            indexed_n = 0;
            last_data = hist.data();
        }
        const int i_start = std::max(3, (int) indexed_n);
        for (int i = i_start; i <= n - 2; ++i) {
            const uint32_t slot = (uint32_t) (hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]) & HT_MASK);
            ht_pos[slot] = i;
        }
        indexed_n = (size_t) std::max(0, n - 1);

        const uint32_t qslot = (uint32_t) (hash4(hist[n - 3], hist[n - 2], hist[n - 1], anchor) & HT_MASK);
        const int hit_i = ht_pos[qslot];
        if (hit_i >= 3 && hit_i <= n - 2 &&
            hist[hit_i] == anchor &&
            hist[hit_i - 1] == hist[n - 1] &&
            hist[hit_i - 2] == hist[n - 2] &&
            hist[hit_i - 3] == hist[n - 3]) {
            int L = 4;
            const int lim = std::min(8, hit_i + 1);
            while (L < lim && hist[hit_i - L] == hist[n - L]) L++;
            if (L >= min_match) {
                const int k = std::min(max_k, n - (hit_i + 1));
                for (int t = 0; t < k; ++t) out_cand[t] = hist[hit_i + 1 + t];
                return k;
            }
        }
        const int start = std::max(0, n - std::min(max_window, 2048));
        int best_L = 0, best_i = -1;
        const int max_L = std::min(8, n);
        for (int i = n - 2; i >= start + min_match - 1; --i) {
            if (hist[i] != anchor) continue;
            int L = 1;
            const int lim = std::min(max_L, i + 1);
            while (L < lim && hist[i - L] == hist[n - L]) L++;
            if (L >= min_match && L > best_L) {
                best_L = L; best_i = i;
                if (best_L == max_L) break;
            }
        }
        if (best_i < 0) return 0;
        const int k = std::min(max_k, n - (best_i + 1));
        for (int t = 0; t < k; ++t) out_cand[t] = hist[best_i + 1 + t];
        return k;
    }
};

}  // namespace

int run(int argc, char** argv) {
    std::string model_path;
    std::string tokens_str = "1";
    int max_ctx = 8192;
    int max_new = 32;
    int bench_ctx = 0;
    int bench_sweep = 0;
    int mtp_spec_k = 2;
    bool enable_prof = false;
    bool enable_pf_prof = false;
    bool test_mtp = true;
    bool kv_q8 = false;
    bool serve_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-gigachat4: missing arg for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "--native" || a == "-m") model_path = next();
        else if (a == "--tokens") tokens_str = next();
        else if (a == "--max-context") max_ctx = std::atoi(next());
        else if (a == "--max-new" || a == "-n") max_new = std::atoi(next());
        else if (a == "--profile") enable_prof = true;
        else if (a == "--profile-prefill") enable_pf_prof = true;
        else if (a == "--no-mtp") test_mtp = false;
        else if (a == "--bench-ctx") bench_ctx = std::atoi(next());
        else if (a == "--bench-sweep") bench_sweep = std::atoi(next());
        else if (a == "--mtp-spec") mtp_spec_k = std::atoi(next());
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--serve") serve_mode = true;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: strata-gigachat4 --model <file.gguf> [--tokens 1,2,...] [--max-new 32] [--max-context 8192] [--profile] [--no-mtp]\n");
        return 2;
    }

    std::vector<int32_t> prompt_tokens;
    {
        std::stringstream ss(tokens_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt_tokens.push_back(std::atoi(item.c_str()));
        }
    }
    if (bench_sweep > 0) {
        if (max_ctx < bench_sweep + 512) max_ctx = bench_sweep + 512;
        test_mtp = false;
    }
    if (bench_ctx > 0) {
        if (max_ctx < bench_ctx + max_new + 64) max_ctx = bench_ctx + max_new + 64;
        std::vector<int32_t> seed = prompt_tokens.empty() ? std::vector<int32_t>{1, 1153, 11319, 367, 19880, 465} : prompt_tokens;
        prompt_tokens.clear();
        prompt_tokens.reserve((size_t) bench_ctx);
        for (int i = 0; i < bench_ctx; ++i) prompt_tokens.push_back(seed[i % seed.size()]);
    }

    auto t_load0 = Clock::now();
    std::string err;
    // what the file is, before any GPU allocation (docs/MODEL_ADDITION_RULES.md, rule 1)
    strata::ModelFamily fam;
    strata::ModelVariant variant;
    if (strata::classify_model(model_path, fam, variant, err) != strata::ModelCheck::Identified) {
        std::fprintf(stderr, "strata-gigachat4: %s\n", err.c_str());
        return 2;
    }
    if (fam != strata::ModelFamily::GigaChat4) {
        std::fprintf(stderr, "strata-gigachat4: %s holds %s; this program runs %s only (use `strata`)\n", model_path.c_str(),
                     strata::model_family_title(fam), strata::model_family_title(strata::ModelFamily::GigaChat4));
        return 2;
    }
    Model model;
    if (!load_model(model_path, model, test_mtp, err)) {
        std::fprintf(stderr, "strata-gigachat4: load failed: %s\n", err.c_str());
        return 2;
    }
    const char* env_skip_mtp = std::getenv("STRATA_MTP_SKIP_PREFILL");
    const bool force_full_mtp_pp = (env_skip_mtp && env_skip_mtp[0] == '0');
    const bool force_skip_mtp_pp = (env_skip_mtp && env_skip_mtp[0] == '1');
    const bool skip_mtp_prefill = force_skip_mtp_pp ? true
                                : force_full_mtp_pp ? false
                                : ((int) prompt_tokens.size() > Runtime::MTP_PREFILL_AUTO_THRESH);
    const int mtp_cap_hint = force_full_mtp_pp
                           ? max_ctx
                           : std::max(serve_mode ? 16384 : 8192, max_new + Runtime::MTP_PREFILL_AUTO_THRESH + 512);
    Runtime rt;
    rt.init(model, max_ctx, enable_prof, mtp_cap_hint, force_full_mtp_pp, kv_q8);
    if (model.mtp.present) {
        std::fprintf(stderr, "strata-gigachat4: loaded %lld trunk layers + MTP(ON, kv_cap=%d, prefill=%s) in %.2f s (max_ctx=%d, kv=%s, pf_chunk=%d, 100%% GPU)\n",
                     (long long) model.hp.n_layer, rt.mtp_kv_cap,
                     skip_mtp_prefill ? "skip" : "full",
                     ms_since(t_load0) / 1000.0, max_ctx, kv_q8 ? "Q8_0" : "FP16", rt.pf_chunk_cap);
    } else {
        std::fprintf(stderr, "strata-gigachat4: loaded %lld trunk layers + MTP(OFF) in %.2f s (max_ctx=%d, kv=%s, pf_chunk=%d, 100%% GPU)\n",
                     (long long) model.hp.n_layer,
                     ms_since(t_load0) / 1000.0, max_ctx, kv_q8 ? "Q8_0" : "FP16", rt.pf_chunk_cap);
    }

    if (serve_mode) {
        std::printf("INFO engine=0.2.17-gigachat4 context=%d kv=%s kv_resident=%d\n",
                    max_ctx, kv_q8 ? "int8" : "fp16", max_ctx);
        std::printf("READY %d\n", max_ctx);
        std::fflush(stdout);

        const int spec_k = (model.mtp.present && mtp_spec_k > 0) ? std::min(mtp_spec_k, Runtime::MAX_SPEC_K) : 0;
        auto env_f = [](const char* k, float def) -> float {
            const char* v = std::getenv(k);
            return (v && v[0]) ? (float) std::atof(v) : def;
        };
        const bool conf_gate = !(std::getenv("STRATA_MTP_CONF_GATE") && std::getenv("STRATA_MTP_CONF_GATE")[0] == '0');
        const float tau_min0 = env_f("STRATA_MTP_TAU0", 0.50f);
        const float tau_step = env_f("STRATA_MTP_TAU_STEP", 0.55f);
        const float tau_cum  = env_f("STRATA_MTP_TAU_CUM",  0.30f);

        auto is_eos_tok = [](int32_t t) -> bool {
            return t == 2 || t == 128001; // </s> or <|message_sep|>\n\n
        };

        // Prefix Cache: VRAM MLA KV/Idx is append-only; Host RAM stores ~50 MiB GDN checkpoints!
        struct StateCheckpoint {
            std::vector<int32_t> tokens;
            std::vector<uint8_t> gdn_blob;
        };
        std::vector<int32_t> live_tokens;
        std::deque<StateCheckpoint> snaps;
        constexpr size_t kMaxSnaps = 8;
        const size_t blob_sz = rt.gdn_blob_bytes();
        auto save_ckpt = [&](const std::vector<int32_t>& toks) {
            if (toks.empty()) return;
            if (!snaps.empty() && snaps.back().tokens.size() == toks.size() && snaps.back().tokens == toks) return;
            if (snaps.size() >= kMaxSnaps) snaps.pop_front();
            snaps.emplace_back();
            snaps.back().tokens = toks;
            snaps.back().gdn_blob.resize(blob_sz);
            rt.save_gdn_blob(snaps.back().gdn_blob.data());
        };

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT" || line == "EXIT") break;
            if (line.rfind("GEN ", 0) != 0 && line != "GEN") {
                std::printf("ERR unsupported command\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.size() > 4 ? line.substr(4) : "");
            int req_new = 0;
            iss >> req_new;
            std::vector<int32_t> prompt;
            std::string tok;
            while (iss >> tok) {
                if (tok.find('=') != std::string::npos) continue;
                std::stringstream ss(tok);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) prompt.push_back(std::atoi(item.c_str()));
                }
            }
            if (prompt.empty()) {
                std::printf("DONE 0 0 0 0 stop\n");
                std::fflush(stdout);
                continue;
            }
            if ((int) prompt.size() >= max_ctx) {
                std::printf("ERR prompt (%zu) exceeds max_context (%d)\n", prompt.size(), max_ctx);
                std::fflush(stdout);
                continue;
            }
            const int room = max_ctx - (int) prompt.size() - 1;
            const int limit = (req_new > 0) ? std::min(req_new, room) : room;

            // Prefix Cache lookup: find longest checkpoint that strictly prefixes `prompt` AND matches live VRAM KV!
            int reuse = 0;
            const StateCheckpoint* best_cp = nullptr;
            for (const auto& cp : snaps) {
                const size_t cl = cp.tokens.size();
                if (cl == 0 || cl >= prompt.size() || cl > live_tokens.size()) continue;
                if ((int) cl <= reuse) continue;
                if (std::memcmp(cp.tokens.data(), prompt.data(), cl * sizeof(int32_t)) == 0 &&
                    std::memcmp(cp.tokens.data(), live_tokens.data(), cl * sizeof(int32_t)) == 0) {
                    reuse = (int) cl;
                    best_cp = &cp;
                }
            }
            if (best_cp) {
                rt.restore_gdn_blob(best_cp->gdn_blob.data());
                live_tokens.resize((size_t) reuse);
            } else {
                rt.reset_state();
                live_tokens.clear();
                snaps.clear();
            }

            rt.prof.enabled = false;
            rt.pf_prof.enabled = false;
            const int n_p = (int) prompt.size();
            const int fresh = n_p - reuse;
            const bool req_skip_mtp_pp = force_skip_mtp_pp ? true
                                       : force_full_mtp_pp ? false
                                       : (reuse > 0 || n_p > Runtime::MTP_PREFILL_AUTO_THRESH);

            auto t_pp0 = Clock::now();
            if (fresh > 1) {
                size_t last_mid_cp = live_tokens.size();
                for (int pos0 = reuse; pos0 < n_p; pos0 += rt.pf_chunk_cap) {
                    const int T = std::min(rt.pf_chunk_cap, n_p - pos0);
                    const bool is_last = (pos0 + T == n_p);
                    rt.forward_prefill_chunk(prompt.data() + pos0, pos0, T, is_last,
                                             model.mtp.present && !req_skip_mtp_pp);
                    if (model.mtp.present && !req_skip_mtp_pp) {
                        const int T_mtp = is_last ? (T - 1) : T;
                        if (T_mtp > 0) {
                            rt.forward_mtp_prefill_chunk(prompt.data() + pos0 + 1, rt.pf_h_nextn, pos0, T_mtp);
                        }
                    }
                    live_tokens.insert(live_tokens.end(), prompt.begin() + pos0, prompt.begin() + pos0 + T);
                    const double el_ms = ms_since(t_pp0);
                    const double tps = (double) (pos0 + T - reuse) / std::max(1e-6, el_ms / 1000.0);
                    std::printf("PP %d %d %.0f %.1f\n", pos0 + T, n_p, el_ms, tps);
                    std::fflush(stdout);
                    if (!is_last && live_tokens.size() - last_mid_cp >= 8192) {
                        save_ckpt(live_tokens);
                        last_mid_cp = live_tokens.size();
                    }
                }
            } else {
                rt.forward_token(prompt[reuse], reuse);
                live_tokens.push_back(prompt[reuse]);
            }
            int32_t next_tok = rt.argmax_gpu();
            const double pp_ms = ms_since(t_pp0);
            save_ckpt(live_tokens);

            auto t_tg0 = Clock::now();
            int emitted = 0;
            const char* finish = "length";
            auto emit_tok = [&](int32_t t) -> bool {
                std::printf("T %d\n", (int) t);
                std::fflush(stdout);
                emitted++;
                if (is_eos_tok(t)) { finish = "stop"; return false; }
                return emitted < limit;
            };

            const bool use_pld = !(std::getenv("STRATA_NO_PLD") && std::getenv("STRATA_NO_PLD")[0] == '1');
            if (limit > 0 && emit_tok(next_tok)) {
                int pos = n_p;
                int mtp_pos = req_skip_mtp_pp ? 0 : (pos - 1);
                float alpha_num = 3.25f, alpha_den = 5.0f;
                int consec_abort = 0, skip_cd = 0, cd_backoff = 8;
                int pld_min_match = 4, pld_cd = 0;

                while (emitted < limit) {
                    const int rem = limit - emitted;
                    const int k_lim = (spec_k > 0) ? std::min(spec_k, rem - 1) : 0;
                    const int pld_max_k = (use_pld && spec_k > 0 && pld_cd == 0)
                                        ? std::min(Runtime::MAX_SPEC_K, rem - 1) : 0;

                    int32_t cand[8];
                    cand[0] = next_tok;
                    int k_use = 0;
                    bool used_pld = false;
                    if (pld_max_k > 0) {
                        k_use = PromptSuffixDrafter::try_draft(live_tokens, next_tok, pld_max_k, cand + 1, pld_min_match);
                        if (k_use > 0) used_pld = true;
                    }
                    if (!used_pld) {
                        if (pld_cd > 0) pld_cd--;
                        if (k_lim <= 0 || mtp_pos + k_lim >= rt.mtp_kv_cap || (conf_gate && skip_cd > 0)) {
                            live_tokens.push_back(next_tok);
                            next_tok = rt.forward_token_graphed(next_tok, pos++);
                            if (!emit_tok(next_tok)) break;
                            if (conf_gate && skip_cd > 0) skip_cd--;
                            continue;
                        }
                        const float* h_cur = rt.h_nextn;
                        float cum_p = 1.0f;
                        for (int k = 0; k < k_lim; ++k) {
                            float pmax = 1.0f;
                            int32_t d_tok = rt.forward_mtp_step_graphed(cand[k], h_cur, mtp_pos + k, rt.mtp_h, conf_gate ? &pmax : nullptr);
                            h_cur = rt.mtp_h;
                            if (conf_gate) {
                                if (k == 0 && pmax < tau_min0) break;
                                cum_p *= pmax;
                                if (k > 0 && (pmax < tau_step || cum_p < tau_cum)) break;
                            }
                            cand[k + 1] = d_tok;
                            k_use = k + 1;
                        }
                        if (k_use == 0) {
                            live_tokens.push_back(next_tok);
                            next_tok = rt.forward_token_graphed(next_tok, pos++);
                            mtp_pos++;
                            if (!emit_tok(next_tok)) break;
                            consec_abort++;
                            if (consec_abort >= 3) {
                                skip_cd = cd_backoff;
                                cd_backoff = std::min(32, cd_backoff * 2);
                                consec_abort = 0;
                            }
                            continue;
                        }
                        consec_abort = 0;
                    }

                    int32_t preds[8] = {};
                    if (k_use == 1)      rt.forward_verify_graphed<2>(cand, pos, preds);
                    else if (k_use == 2) rt.forward_verify_graphed<3>(cand, pos, preds);
                    else if (k_use == 3) rt.forward_verify_graphed<4>(cand, pos, preds);
                    else if (k_use == 4) rt.forward_verify_graphed<5>(cand, pos, preds);
                    else if (k_use == 5) rt.forward_verify_graphed<6>(cand, pos, preds);
                    else if (k_use == 6) rt.forward_verify_graphed<7>(cand, pos, preds);
                    else                 rt.forward_verify_graphed<8>(cand, pos, preds);

                    int n_acc = 0;
                    bool stop_now = false;
                    live_tokens.push_back(cand[0]);
                    for (int k = 0; k < k_use; ++k) {
                        if (preds[k] == cand[k + 1]) {
                            n_acc++;
                            if (!emit_tok(cand[k + 1])) {
                                // Rollback GDN to snapshot before unconsumed tokens
                                if (n_acc - 1 < k_use) rt.restore_gdn_snapshot(n_acc - 1);
                                stop_now = true;
                                break;
                            }
                            live_tokens.push_back(cand[k + 1]);
                        } else {
                            break;
                        }
                    }
                    if (stop_now) break;
                    if (used_pld) {
                        if (n_acc == 0) {
                            pld_min_match = std::min(5, pld_min_match + 1);
                            pld_cd = 4;
                        } else {
                            pld_min_match = 4;
                        }
                    } else if (conf_gate) {
                        const int trials = std::min(k_use, n_acc + 1);
                        alpha_num = 0.85f * alpha_num + (float) n_acc;
                        alpha_den = 0.85f * alpha_den + (float) trials;
                        const float alpha = alpha_num / std::max(1e-6f, alpha_den);
                        if (n_acc == 0 && alpha < 0.55f) {
                            skip_cd = cd_backoff;
                            cd_backoff = std::min(32, cd_backoff * 2);
                        } else if (alpha >= 0.70f) {
                            cd_backoff = 8;
                        }
                    }
                    if (n_acc < k_use) rt.restore_gdn_snapshot(n_acc);
                    next_tok = preds[n_acc];
                    if (!emit_tok(next_tok)) break;
                    CK(cudaMemcpyAsync(rt.h_nextn, rt.verify_h_nextn + (size_t) n_acc * model.hp.n_embd,
                                       (size_t) model.hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, rt.st));
                    pos += (n_acc + 1);
                    if (!used_pld) mtp_pos += (n_acc + 1);
                }
            }
            save_ckpt(live_tokens);
            const double tg_ms = ms_since(t_tg0);
            std::printf("DONE %d %d %.2f %.2f %s 0 0 %d 0 0 0 0 0.0 %d\n",
                        emitted, n_p, pp_ms, tg_ms, finish, reuse, fresh);
            std::fflush(stdout);
        }
        return 0;
    }

    if (bench_sweep > 0) {
        rt.prof.enabled = false;
        rt.pf_prof.enabled = false;
        std::vector<int32_t> seed = {1, 1153, 11319, 367, 19880, 465};
        std::vector<int32_t> sweep_toks((size_t) bench_sweep);
        for (int i = 0; i < bench_sweep; ++i) sweep_toks[i] = seed[i % seed.size()];

        std::vector<int> cps = {4096, 8192, 10240, 16384, 24576, 32768, 49152, 65536,
                                98304, 131072, 163840, 196608, 229376, 262144};
        std::printf("SWEEP_HEADER,ctx,seg_pp_toks,cum_pp_toks,dec_toks,dec_ms_tok,cum_pp_sec\n");
        std::fflush(stdout);

        int pos = 0;
        int pp_total_toks = 0;
        double cum_pp_ms = 0.0;
        for (int cp : cps) {
            if (cp > bench_sweep) break;
            int seg_toks = 0;
            auto t_seg0 = Clock::now();
            while (pos < cp) {
                const int T = std::min(rt.pf_chunk_cap, cp - pos);
                const bool is_last = (pos + T == cp);
                rt.forward_prefill_chunk(sweep_toks.data() + (pos % bench_sweep), pos, T, is_last);
                pos += T;
                seg_toks += T;
            }
            CK(cudaStreamSynchronize(rt.st));
            const double seg_ms = ms_since(t_seg0);
            pp_total_toks += seg_toks;
            cum_pp_ms += seg_ms;
            int32_t tok = rt.argmax_gpu();

            // Measure 16-token decode at this exact context depth
            constexpr int N_DEC = 16;
            auto t_d0 = Clock::now();
            for (int d = 0; d < N_DEC; ++d) {
                tok = rt.forward_token_graphed(tok, pos++);
            }
            const double dec_ms = ms_since(t_d0);
            const double seg_pp_tps = seg_toks * 1000.0 / (seg_ms > 0 ? seg_ms : 1.0);
            const double cum_pp_tps = pp_total_toks * 1000.0 / (cum_pp_ms > 0 ? cum_pp_ms : 1.0);
            const double dec_tps = N_DEC * 1000.0 / (dec_ms > 0 ? dec_ms : 1.0);
            std::printf("SWEEP,%d,%.2f,%.2f,%.2f,%.3f,%.2f\n",
                        cp, seg_pp_tps, cum_pp_tps, dec_tps, dec_ms / N_DEC, cum_pp_ms / 1000.0);
            std::fflush(stdout);
        }
        return 0;
    }

    // Prefill prompt (disable per-op sync profiling during prefill)
    rt.prof.enabled = false;
    rt.pf_prof.enabled = enable_pf_prof;
    auto t_pp0 = Clock::now();
    if ((int) prompt_tokens.size() > 1) {
        const int n_p = (int) prompt_tokens.size();
        for (int pos0 = 0; pos0 < n_p; pos0 += rt.pf_chunk_cap) {
            const int T = std::min(rt.pf_chunk_cap, n_p - pos0);
            const bool is_last = (pos0 + T == n_p);
            rt.forward_prefill_chunk(prompt_tokens.data() + pos0, pos0, T, is_last,
                                     model.mtp.present && !skip_mtp_prefill);
            if (model.mtp.present && !skip_mtp_prefill) {
                const int T_mtp = is_last ? (T - 1) : T;
                if (T_mtp > 0) {
                    rt.forward_mtp_prefill_chunk(prompt_tokens.data() + pos0 + 1, rt.pf_h_nextn, pos0, T_mtp);
                }
            }
        }
    } else {
        rt.forward_token(prompt_tokens[0], 0);
    }
    int32_t next_tok = rt.argmax_gpu();
    const double pp_ms = ms_since(t_pp0);
    if (enable_pf_prof) rt.pf_prof.dump((int) prompt_tokens.size());

    // Enable & reset profiler before decode so profile reflects pure decode steady-state
    rt.prof.enabled = enable_prof;
    rt.prof.reset();

    std::vector<int32_t> gen;
    gen.push_back(next_tok);
    int mtp_hits = 0, mtp_total = 0;

    auto t_dec0 = Clock::now();
    int pos = (int) prompt_tokens.size();
    const int spec_k = (model.mtp.present && mtp_spec_k > 0) ? std::min(mtp_spec_k, Runtime::MAX_SPEC_K) : 0;
    int mtp_pos = skip_mtp_prefill ? 0 : (pos - 1);
    int spec_steps = 0, pld_steps = 0, pld_hits = 0, pld_total = 0;
    double s_draft_ms = 0.0, s_ver_ms = 0.0;
    int s_b1_fallbacks = 0;
    if (spec_k > 0) {
        // Phase 27 + 32b: Adaptive Prompt Lookup (PLD) + Confidence-Gated Speculative MTP!
        auto env_f = [](const char* k, float def) -> float {
            const char* v = std::getenv(k);
            return (v && v[0]) ? (float) std::atof(v) : def;
        };
        const bool conf_gate = !(std::getenv("STRATA_MTP_CONF_GATE") && std::getenv("STRATA_MTP_CONF_GATE")[0] == '0');
        const bool use_pld   = !(std::getenv("STRATA_NO_PLD") && std::getenv("STRATA_NO_PLD")[0] == '1');
        const float tau_min0 = env_f("STRATA_MTP_TAU0", 0.50f);
        const float tau_step = env_f("STRATA_MTP_TAU_STEP", 0.55f);
        const float tau_cum  = env_f("STRATA_MTP_TAU_CUM",  0.30f);
        float alpha_num = 3.25f, alpha_den = 5.0f;
        int consec_abort = 0, skip_cd = 0, cd_backoff = 8;
        int pld_min_match = 4, pld_cd = 0;
        std::vector<int32_t> hist_tokens(prompt_tokens.begin(), prompt_tokens.end());

        while ((int) gen.size() < max_new) {
            const int rem = max_new - (int) gen.size();
            const int k_lim = std::min(spec_k, rem - 1);
            const int pld_max_k = (use_pld && pld_cd == 0) ? std::min(Runtime::MAX_SPEC_K, rem - 1) : 0;

            int32_t cand[8];
            cand[0] = next_tok;
            int k_use = 0;
            bool used_pld = false;
            if (pld_max_k > 0) {
                k_use = PromptSuffixDrafter::try_draft(hist_tokens, next_tok, pld_max_k, cand + 1, pld_min_match);
                if (k_use > 0) used_pld = true;
            }
            if (!used_pld) {
                if (pld_cd > 0) pld_cd--;
                if (k_lim <= 0 || mtp_pos + k_lim >= rt.mtp_kv_cap) {
                    hist_tokens.push_back(next_tok);
                    next_tok = rt.forward_token_graphed(next_tok, pos++);
                    gen.push_back(next_tok);
                    if (k_lim <= 0) break;
                    s_b1_fallbacks++;
                    continue;
                }
                if (conf_gate && skip_cd > 0) {
                    hist_tokens.push_back(next_tok);
                    next_tok = rt.forward_token_graphed(next_tok, pos++);
                    gen.push_back(next_tok);
                    skip_cd--;
                    s_b1_fallbacks++;
                    continue;
                }

                auto t_dr0 = Clock::now();
                // Draft up to k_lim tokens with Inkling2-style confidence early-abort!
                const float* h_cur = rt.h_nextn;
                float cum_p = 1.0f;
                for (int k = 0; k < k_lim; ++k) {
                    float pmax = 1.0f;
                    int32_t d_tok = rt.forward_mtp_step_graphed(cand[k], h_cur, mtp_pos + k, rt.mtp_h, conf_gate ? &pmax : nullptr);
                    h_cur = rt.mtp_h;
                    if (conf_gate) {
                        if (k == 0 && pmax < tau_min0) break;
                        cum_p *= pmax;
                        if (k > 0 && (pmax < tau_step || cum_p < tau_cum)) break;
                    }
                    cand[k + 1] = d_tok;
                    k_use = k + 1;
                }
                s_draft_ms += ms_since(t_dr0);

                if (k_use == 0) {
                    hist_tokens.push_back(next_tok);
                    next_tok = rt.forward_token_graphed(next_tok, pos++);
                    gen.push_back(next_tok);
                    mtp_pos++;
                    s_b1_fallbacks++;
                    consec_abort++;
                    if (consec_abort >= 3) {
                        skip_cd = cd_backoff;
                        cd_backoff = std::min(32, cd_backoff * 2);
                        consec_abort = 0;
                    }
                    continue;
                }
                consec_abort = 0;
            }

            auto t_vr0 = Clock::now();
            // Verify B = k_use + 1 tokens in ONE weight-read trunk pass!
            int32_t preds[8] = {};
            if (k_use == 1)      rt.forward_verify_graphed<2>(cand, pos, preds);
            else if (k_use == 2) rt.forward_verify_graphed<3>(cand, pos, preds);
            else if (k_use == 3) rt.forward_verify_graphed<4>(cand, pos, preds);
            else if (k_use == 4) rt.forward_verify_graphed<5>(cand, pos, preds);
            else if (k_use == 5) rt.forward_verify_graphed<6>(cand, pos, preds);
            else if (k_use == 6) rt.forward_verify_graphed<7>(cand, pos, preds);
            else                 rt.forward_verify_graphed<8>(cand, pos, preds);
            s_ver_ms += ms_since(t_vr0);
            spec_steps++;
            if (used_pld) pld_steps++;

            int n_acc = 0;
            hist_tokens.push_back(cand[0]);
            for (int k = 0; k < k_use; ++k) {
                if (used_pld) pld_total++; else mtp_total++;
                if (preds[k] == cand[k + 1]) {
                    if (used_pld) pld_hits++; else mtp_hits++;
                    n_acc++;
                    gen.push_back(cand[k + 1]);
                    hist_tokens.push_back(cand[k + 1]);
                } else {
                    break;
                }
            }
            if (used_pld) {
                if (n_acc == 0) {
                    pld_min_match = std::min(5, pld_min_match + 1);
                    pld_cd = 4;
                } else {
                    pld_min_match = 4;
                }
            } else if (conf_gate) {
                const int trials = std::min(k_use, n_acc + 1);
                alpha_num = 0.85f * alpha_num + (float) n_acc;
                alpha_den = 0.85f * alpha_den + (float) trials;
                const float alpha = alpha_num / std::max(1e-6f, alpha_den);
                if (n_acc == 0 && alpha < 0.55f) {
                    skip_cd = cd_backoff;
                    cd_backoff = std::min(32, cd_backoff * 2);
                } else if (alpha >= 0.70f) {
                    cd_backoff = 8;
                }
            }
            next_tok = preds[n_acc];
            gen.push_back(next_tok);
            if (n_acc < k_use) {
                rt.restore_gdn_snapshot(n_acc);
            }
            // Update h_nextn to the last accepted/verified token's hidden state
            CK(cudaMemcpyAsync(rt.h_nextn, rt.verify_h_nextn + (size_t) n_acc * model.hp.n_embd,
                               (size_t) model.hp.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, rt.st));
            pos += (n_acc + 1);
            if (!used_pld) mtp_pos += (n_acc + 1);
        }
    } else {
        for (int step = 1; step < max_new; ++step) {
            int32_t mtp_pred = -1;
            if (model.mtp.present) {
                mtp_pred = rt.forward_mtp_step(next_tok, rt.h_nextn, mtp_pos++, rt.mtp_h);
                mtp_total++;
            }
            if (!enable_prof) {
                next_tok = rt.forward_token_graphed(next_tok, pos++);
            } else {
                rt.forward_token(next_tok, pos++);
                next_tok = rt.argmax_gpu();
            }
            if (mtp_pred == next_tok) mtp_hits++;
            gen.push_back(next_tok);
        }
    }
    const double dec_ms = ms_since(t_dec0);

    std::printf("GENERATED_TOKENS:");
    for (size_t i = 0; i < gen.size(); ++i) {
        std::printf("%s%d", i ? "," : " ", gen[i]);
    }
    std::printf("\n");
    std::fprintf(stderr, "prefill: %zu tok in %.1f ms (%.2f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)\n",
                 prompt_tokens.size(), pp_ms, prompt_tokens.size() * 1000.0 / std::max(0.01, pp_ms),
                 std::max(0, max_new - 1), dec_ms,
                 (max_new > 1) ? ((max_new - 1) * 1000.0 / std::max(0.01, dec_ms)) : 0.0);
    if (spec_steps > 0 || s_b1_fallbacks > 0) std::fprintf(stderr, "MTP_BREAKDOWN: ver_steps=%d pld_steps=%d pld_acc=%d/%d b1_fallbacks=%d draft=%.1fms verify=%.1fms\n", spec_steps, pld_steps, pld_hits, pld_total, s_b1_fallbacks, s_draft_ms, s_ver_ms);
    if (mtp_total > 0) {
        std::fprintf(stderr, "MTP-1 accuracy: %d / %d (%.1f%%)\n",
                     mtp_hits, mtp_total, 100.0 * mtp_hits / mtp_total);
    }
    rt.prof.report(std::max(1, max_new - 1));
    return 0;
}

}  // namespace strata::gigachat4

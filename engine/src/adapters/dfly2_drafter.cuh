#pragma once
// src/adapters/dfly2_drafter.cuh - the GQA-adapted DFly2 drafter (3 layers + IntraBlockCorrection) for the qwen35 engines: a direct
// .safetensors loader and an FP16 / Q8_0 / Q4 runtime.  Exact mathematical parity with src/qsa_dfly2/model.py
// (ZeroCenteredRMSNorm: +1 baked on upload).
//
// The drafter's layers attend to the context of three target layers.  How the target keeps that context (which positions, which KV
// format) is the family's: it implements DFly2Context.  Not loaded: no allocation, no launch.
// The kernels are compiled once, in dfly2_drafter.cu.
#include "../qwen35_common/qwen35_types.hpp"
#include "safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::adapters {

static constexpr int kDfly2Gamma = qwen35_common::kSpecMaxDrafts;      // draft slots
static constexpr int kDfly2BlockLen = qwen35_common::kSpecBlockLen;    // 1 anchor + 5 draft slots
static constexpr int kDfly2PairedLayers = 3;                           // the target layers whose context the drafter reads

/// The target's context as the drafter's attention reads it.  Shapes: H query heads, HKV key heads, head_dim HD.
class DFly2Context {
public:
    virtual ~DFly2Context() = default;
    /// Before a round, outside any graph capture: the context ends at position `anchor` (exclusive).
    virtual void begin(cudaStream_t st, int anchor) = 0;
    /// Whether block_attn / slot_attn may be recorded in a CUDA graph: their launches depend on nothing begin() changes on the host.
    virtual bool block_capturable() const = 0;
    virtual bool slot_capturable() const = 0;
    /// Drafter layer `layer`: att[B, H, HD] = sigmoid(gate) * attention of q[B, H, HD] over the context of paired target layer `layer`
    /// and over the block's own k_blk / v_blk [B, HKV, HD] (all of them).  d_anchor: the block's first position.
    virtual void block_attn(cublasHandle_t blas, cudaStream_t st, int layer, const int32_t* d_anchor, const float* q, const float* gate,
                            const float* k_blk, const float* v_blk, int B, float scale, float* att) = 0;
    /// The correction of slot `slot`: att[H, HD] = attention of q[H, HD] over the last paired layer's context
    /// + tanh(gate_lin[h] + gate_bias[h, slot]) * attention over k_pre / v_pre [0 .. slot].
    virtual void slot_attn(cublasHandle_t blas, cudaStream_t st, int slot, const int32_t* d_anchor, const float* q, const float* k_pre,
                           const float* v_pre, const float* gate_lin, const float* gate_bias, int max_slots, float scale, float* att) = 0;
};

struct DFly2LayerWeights {
    const float* in_norm = nullptr;      // [N] f32 (+1 baked)
    const float* post_norm = nullptr;    // [N] f32 (+1 baked)
    const __half* q_proj = nullptr;      // [2*H*HD, N] f16
    const __half* k_proj = nullptr;      // [HKV*HD, N] f16
    const __half* v_proj = nullptr;      // [HKV*HD, N] f16
    const __half* o_proj = nullptr;      // [N, H*HD] f16
    const float* q_norm = nullptr;       // [HD] f32 (+1 baked)
    const float* k_norm = nullptr;       // [HD] f32 (+1 baked)
    const __half* gate_proj = nullptr;   // [FF, N] f16
    const __half* up_proj = nullptr;     // [FF, N] f16
    const __half* down_proj = nullptr;   // [N, FF] f16
};

struct DFly2CorrWeights {
    bool present = false;
    bool has_ctx_attn = false;
    const float* norm_h = nullptr;        // [N] f32 (+1 baked)
    const float* norm_e = nullptr;        // [N] f32 (+1 baked)
    const __half* swiglu_gate = nullptr;  // [N, 2N] f16
    const __half* swiglu_up = nullptr;    // [N, 2N] f16
    const __half* swiglu_down = nullptr;  // [N, N] f16
    const __half* q_proj = nullptr;       // [H*HD, 2N] f16
    const float* q_norm = nullptr;        // [HD] f32 (+1 baked)
    const __half* k_blk_proj = nullptr;   // [HKV*HD, N] f16
    const __half* v_blk_proj = nullptr;   // [HKV*HD, N] f16
    const float* k_blk_norm = nullptr;    // [HD] f32 (+1 baked)
    const float* block_gate = nullptr;    // [H, 2N] f32
    const float* block_gate_bias = nullptr; // [H, 16] f32
    const __half* o_proj = nullptr;       // [N, H*HD] f16
};

class DFly2Drafter {
public:
    bool loaded = false;
    bool use_graph = true;

    DFly2Drafter() = default;
    DFly2Drafter(const DFly2Drafter&) = delete;
    DFly2Drafter& operator=(const DFly2Drafter&) = delete;
    ~DFly2Drafter();

    /// qmode: 0 = FP16, 8 = Q8_0, 2 = Q4_0, 12 = Q4_K
    bool load(const std::string& path, std::string& err, int qmode = 0);

    /// The 3-layer parallel backbone from the anchor's embedding and the target's last hidden state; d_vis_c1_emb (or nullptr): the
    /// first draft, already known.  Then refine_slot for every slot.
    void forward_backbone(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, const float* d_anchor_emb, const float* d_last_hidden,
                          int anchor, const float* d_vis_c1_emb = nullptr);
    /// Draft slot k (1 <= slot_idx <= gamma) after the draft before it -> its hidden state [N].
    const float* refine_slot(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, int slot_idx, const float* d_prev_emb);

private:
    int N = 5120, FF = 17408, H = 24, HKV = 4, HD = 256, n_rot = 64, gamma = kDfly2Gamma, B = kDfly2BlockLen;
    float eps = 1e-6f, rope_base = 1e7f;

    const float* mask_emb = nullptr;       // [gamma, N] f32
    bool has_inj = false;
    const float* inj_norm_emb = nullptr;   // [N] f32 (+1 baked)
    const float* inj_norm_hid = nullptr;   // [N] f32 (+1 baked)
    const __half* inj_proj = nullptr;      // [N, 2N] f16
    const float* inj_gate = nullptr;       // [N] f32

    DFly2LayerWeights layers[kDfly2PairedLayers];
    DFly2CorrWeights corr;

    // Scratch buffers
    float *h_blk = nullptr, *h_norm = nullptr, *y = nullptr;
    float *z_cat = nullptr;  // [2N]
    float *qg = nullptr, *kx = nullptr, *vx = nullptr, *q = nullptr, *gate = nullptr, *att = nullptr;
    float *k_blk = nullptr, *v_blk = nullptr;
    float *k_pre = nullptr, *v_pre = nullptr;
    float *ff_g = nullptr, *ff_u = nullptr, *ff_h = nullptr;
    float *corr_z = nullptr, *corr_g = nullptr, *corr_u = nullptr, *corr_h = nullptr, *corr_out = nullptr;
    float *corr_q_raw = nullptr, *corr_q = nullptr, *corr_gate_lin = nullptr, *corr_att = nullptr;
    __half* x16 = nullptr;
    void* q8_buf = nullptr;
    void* q8_il_buf = nullptr;
    int quant_mode = 0; // 0=FP16, 8=Q8_0, 2=Q4_0, 12=Q4_K
    int32_t* d_anchor = nullptr;

    cudaGraphExec_t graph_bb = nullptr;
    cudaGraphExec_t graph_bb_vis = nullptr;
    cudaGraphExec_t graph_slot[8] = {};
    std::vector<void*> allocs;

    // the input that q8_buf / x16 hold
    const float* last_prep_ptr = nullptr;
    int last_prep_elems = 0;
    bool last_prep_has_il = false;

    void* dalloc(size_t bytes);
    const float* upload_f32(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf, const std::string& name, bool add_one = false);
    const __half* upload_f16(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf, const std::string& name, uint64_t& vram_bytes);
    void gemm_f16(cublasHandle_t blas, cudaStream_t st, const __half* W, const float* xin, float* out, int n_in, int n_out, int rows, bool reuse_in = false);
    void swiglu_down_mm(cublasHandle_t blas, cudaStream_t st, const __half* W_down, const float* g, const float* u, float* tmp_h, float* out,
                        int n_in, int n_out, int rows);
    void backbone_body(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, const float* d_anchor_emb, const float* d_last_hidden,
                       const float* d_vis_c1_emb);
    void slot_body(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, int slot_idx, const float* d_prev_emb);
    template <typename Body>
    void launch(cudaStream_t st, cudaGraphExec_t& graph, bool capturable, const char* what, Body&& body);
};

}  // namespace strata::adapters

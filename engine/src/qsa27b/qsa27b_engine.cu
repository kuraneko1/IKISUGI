// src/qsa27b/qsa27b_engine.cu - strata-qsa27b: Qwen3.8-27B with the QSA v2 attention (the sparse indexer over an FP16 KV cache, or over
// the latent KV cache of QSA v2 MLA), and DFly2 / FoRE speculation.  Built on the qwen35 trunk (../qwen35_common/).
#include "strata/qsa27b/engine.hpp"

#include "qsa27b_kernels.cuh"

#include "../adapters/dfly2_drafter.cuh"
#include "../adapters/looped_adapter.cuh"
#include "../qwen35_common/qwen35_driver.hpp"
#include "../qwen35_common/qwen35_ops.hpp"
#include "../qwen35_common/qwen35_trunk.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace strata::qsa27b {

namespace K = strata::kernels;
using namespace strata::qwen35_common;
using strata::adapters::DFly2Context;
using strata::adapters::DFly2Drafter;
using strata::adapters::kDfly2BlockLen;
using strata::adapters::kDfly2Gamma;
using strata::adapters::kDfly2PairedLayers;
#define CK(x) QWEN35_CK(x)

/// A full-attention layer.
struct AttnLayer {
    GqaWeights gqa;               // wk, wv: FP16 KV only

    // latent KV (QSA v2 MLA)
    Mat w_dkv, w_kr;                       // [5120, R], [5120, 256]
    const __half* w_kb_f16 = nullptr;      // [4, R, 192] fused w_uk_gamma^T
    const __half* w_uk_raw_f16 = nullptr;  // [4, 192, R] unfused w_uk (for pre-quant inv_rms)
    const __half* w_vb_f16 = nullptr;      // [4, 256, R] w_uv
    int mla_rank = 0;

    // QSA v2 indexer (f32)
    const float* idx_q_proj = nullptr;      // [512, N]
    const float* idx_k_proj = nullptr;      // [128, N]
    const float* idx_q_norm = nullptr;      // [128]
    const float* idx_k_pre_norm = nullptr;  // [128]
    const float* idx_k_norm = nullptr;      // [128]
};

struct Model : TrunkModel {
    bool is_mla = false;
    int mla_max_rank = 0;
    std::vector<AttnLayer> attn;

    bool check_shape(std::string& err) const;
    void visit_attn(WeightVisitor& v);
};

bool Model::check_shape(std::string& err) const {
    int heads = 0, dim = 0, top_k = 0;
    if (!meta_count("attention.indexer.head_count", heads, err) || !meta_count("attention.indexer.key_length", dim, err) ||
        !meta_count("attention.indexer.top_k", top_k, err)) return false;
    if (heads != kQsaIdxHeads || dim != kQsaIdxDim) {
        err = "unsupported indexer: " + std::to_string(heads) + " heads of " + std::to_string(dim) + " (expected " +
              std::to_string(kQsaIdxHeads) + " of " + std::to_string(kQsaIdxDim) + ")";
        return false;
    }
    if (top_k != kQsaTopBlocks * kQsaBlock) {
        std::fprintf(stderr, "%s: warning: indexer.top_k is %d, this engine selects %d tokens\n", prog(), top_k, kQsaTopBlocks * kQsaBlock);
    }
    if (is_mla) {
        const strata::MetaValue* rope_heads = file->meta().get(prefix + "attention.mla_num_rope_heads");
        if (rope_heads && (int) rope_heads->u != n_head_kv) {
            err = "unsupported MLA config (expected rope_heads=n_head_kv)";
            return false;
        }
        if (n_rot != 64 || head_dim != 256) {
            err = "unsupported MLA config (expected rope.dimension_count 64 and key_length 256)";
            return false;
        }
    }
    return true;
}

void Model::visit_attn(WeightVisitor& v) {
    const int64_t N = n_embd, H = n_head, HKV = n_head_kv, HD = head_dim, nope = head_dim - n_rot;
    attn.resize((size_t) n_attn);
    for (int i = 0; i < n_attn; ++i) {
        AttnLayer& y = attn[(size_t) i];
        const int l = attn_slot_to_layer[(size_t) i];
        const std::string b = "blk." + std::to_string(l) + ".";
        v.mat(y.gqa.wq, b + "attn_q.weight", N, H * 2 * HD);
        v.mat(y.gqa.wo, b + "attn_output.weight", H * HD, N);
        v.vec(y.gqa.q_norm, b + "attn_q_norm.weight", HD);
        v.vec(y.gqa.k_norm, b + "attn_k_norm.weight", HD);
        if (!is_mla) {
            v.mat(y.gqa.wk, b + "attn_k.weight", N, HKV * HD);
            v.mat(y.gqa.wv, b + "attn_v.weight", N, HKV * HD);
        } else {
            v.mat(y.w_dkv, b + "attn_kv_a_mqa.weight", N, -1);
            const int R = y.mla_rank = y.w_dkv.n_out;
            if (R <= 0 || (R % 32) != 0 || R > 1024)
                return v.fail("unsupported per-layer MLA rank at layer " + std::to_string(l) + ": " + std::to_string(R));
            mla_max_rank = std::max(mla_max_rank, R);
            v.mat(y.w_kr, b + "attn_k_rope.weight", N, HKV * n_rot);
            std::vector<float> h_kb, h_vb, h_kn;
            v.host(h_kb, b + "attn_k_b.weight", HKV * nope * R);
            v.host(h_vb, b + "attn_v_b.weight", HKV * HD * R);
            v.host(h_kn, b + "attn_k_norm.weight", HD);
            if (!v.checking()) {
                y.w_kb_f16 = upload_f16(h_kb);
                y.w_vb_f16 = upload_f16(h_vb);
                // Reconstruct unfused w_uk_raw [4, 192, R] from fused w_kb [4, R, 192] / gamma_nope
                std::vector<float> h_uk_raw((size_t) (HKV * nope * R));
                for (int g = 0; g < (int) HKV; ++g) {
                    for (int c = 0; c < R; ++c) {
                        for (int d = 0; d < (int) nope; ++d) {
                            const float gn = h_kn[(size_t) (n_rot + d)];
                            h_uk_raw[((size_t) g * nope + d) * R + c] = h_kb[((size_t) g * R + c) * nope + d] / gn;
                        }
                    }
                }
                y.w_uk_raw_f16 = upload_f16(h_uk_raw);
            }
        }
        v.vec(y.idx_q_proj, b + "indexer.q_proj.weight", kQsaIdxHeads * kQsaIdxDim * N);
        v.vec(y.idx_k_proj, b + "indexer.k_proj.weight", kQsaIdxDim * N);
        v.vec(y.idx_q_norm, b + "indexer.q_norm.weight", kQsaIdxDim);
        v.vec(y.idx_k_pre_norm, b + "indexer.k_norm.pre_weight", kQsaIdxDim);
        v.vec(y.idx_k_norm, b + "indexer.k_norm.weight", kQsaIdxDim);
    }
}

static bool scalar_sparse() {
    static const bool on = (std::getenv("STRATA_SCALAR_SPARSE") != nullptr);
    return on;
}
static bool wmma_rank(int R) { return R == 256 || R == 384 || R == 512; }

class Engine : public TrunkEngine {
public:
    enum { PB_QSA_PROJ = kProfFamily, PB_IDX_PREP, PB_IDX_SCORE, PB_IDX_TOPK, PB_MLA_PROJ, PB_ATTN };

    const Model* qm = nullptr;
    int max_blks = 0;

    // FP16 KV cache + indexer state
    std::vector<__half*> kc, vc;
    // QSA-MLA compressed 3-buffer KV cache (Milestone 14: 744 B/tok/layer Q4_0, 936 B Q8_0)
    bool mla_kv_q8 = false;
    bool mla_krope_q8 = true;
    int mla_2p_gen = 0;
    bool mla_2p_mixed = false;
    int two_phase_split = 0;
    int32_t* d_2p_split = nullptr;
    int gen_blks = 0;
    std::vector<uint8_t*> mla_c_kv;
    std::vector<uint8_t*> mla_k_rope;
    std::vector<float*> mla_k_inv_rms;
    float *mla_c_raw = nullptr, *mla_kr_raw = nullptr, *mla_u_f32 = nullptr;
    float *mla_q_rope = nullptr, *mla_q_lat_f32 = nullptr, *mla_pacc = nullptr, *mla_ctx_f32 = nullptr;
    __half *mla_c_f16 = nullptr, *mla_q_nope_f16 = nullptr, *mla_out_lat_f16 = nullptr;
    __half *mla_tc_c_f16 = nullptr, *mla_tc_kr_f16 = nullptr, *mla_tc_qr_f16 = nullptr, *mla_tc_ql_f16 = nullptr;
    std::vector<__half*> idx_k_pre;
    std::vector<__half*> idx_pooled;
    std::vector<__half*> idx_stage;
    __half* idx_pool_tmp = nullptr;

    // Index share snapshots for the DFly2 drafter's paired layers L51 (slot 12), L55 (slot 13), L59 (slot 14)
    static constexpr int kPairedSlot0 = 12;
    int32_t* snap_top_blocks[kDfly2PairedLayers] = {};
    int32_t snap_n_sel[kDfly2PairedLayers] = {};
    // Per-row verify snapshots (up to kMaxVerify rows) so we pick row `n_accept` after verify!
    int32_t* ver_top_blocks[kDfly2PairedLayers] = {};
    int32_t ver_n_sel[kDfly2PairedLayers][kMaxVerify] = {};
    int32_t* d_ver_n_sel[kDfly2PairedLayers] = {};

    // speculation
    std::unique_ptr<DFly2Context> dfly2_ctx;
    cudaEvent_t ev_df_bb0 = nullptr, ev_df_bb1 = nullptr, ev_df_sl0 = nullptr, ev_df_sl1 = nullptr;
    float* d_tok_emb = nullptr;    // [N] single token embedding staging for DFly2
    float* d_vis_c1_emb = nullptr; // [N] visible slot-1 embedding staging for FoRE 1b/2a
    int32_t* d_spec_qrows_b = nullptr;
    int fore_mode = 2; // 0=1a, 1=1b, 2=2a
    bool fore_vis = false;
    bool fore_mtp_shortlist = false;
    float fore_fork_p1 = 0.65f;
    float fore_fork_p2 = 0.15f;
    double prof_fore_mtp_ms = 0.0;
    int fore_forks = 0, fore_a_hits = 0, fore_b_hits = 0, fore_misses = 0, fore_b_bonus_toks = 0;

    // attention scratch
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;
    static constexpr int kMaxAllBlocksL = (kQsaTopBlocks + 1) * kQsaBlock;   // up to here every block is selected
    __half *q_tc_f16 = nullptr, *attn_p_f16 = nullptr;
    float *attn_s_f32 = nullptr, *attn_o_f32 = nullptr;
    float *idx_q_raw = nullptr, *idx_k_raw = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
    int32_t *top_blocks = nullptr, *n_sel = nullptr;

    explicit Engine(const Model& model) : qm(&model) {
        for (const char* n : {"qsa_proj", "idx_prep", "idx_score", "idx_topk", "lat_proj", "attn"}) prof_names.push_back(n);
    }
    ~Engine() override {
        for (cudaEvent_t e : {ev_df_bb0, ev_df_bb1, ev_df_sl0, ev_df_sl1})
            if (e) cudaEventDestroy(e);
    }

    void on_reset_stats() override {
        prof_fore_mtp_ms = 0.0;
        fore_forks = fore_a_hits = fore_b_hits = fore_misses = fore_b_bonus_toks = 0;
    }

    bool is_2p_slot(int slot) const { return mla_2p_gen > 0 && slot >= m->n_attn; }
    int base_attn_slot(int slot) const { return m->layers[(size_t) attn_layer_for_slot(slot)].attn_idx; }
    bool slot_kv_q8(int slot) const { return is_2p_slot(slot) ? (mla_kv_q8 || mla_2p_mixed) : mla_kv_q8; }
    bool slot_krope_q8(int slot) const { return is_2p_slot(slot) ? (mla_2p_mixed ? false : mla_krope_q8) : mla_krope_q8; }
    int slot_cap(int slot) const { return is_2p_slot(slot) ? mla_2p_gen : ctx; }
    size_t c_row_bytes(int slot) const {
        const int R = qm->attn[(size_t) m->layers[(size_t) attn_layer_for_slot(slot)].attn_idx].mla_rank;
        return (size_t) (R / 32) * (slot_kv_q8(slot) ? 34 : 18);
    }
    size_t kr_row_bytes(int slot) const {
        return slot_krope_q8(slot) ? (size_t) kMlaKRopeQ8RowBytes : (size_t) (m->n_rot * 2);
    }
    TwoPhaseKvDesc make_2p_desc(int slot) const {
        const int bs = base_attn_slot(slot);
        return TwoPhaseKvDesc{mla_c_kv[bs], mla_k_rope[bs], mla_k_inv_rms[bs], d_2p_split, mla_2p_gen};
    }

    bool attn_init(int n_slots) override {
        const int N = m->n_embd, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int T = std::max(max_chunk, kMaxVerify);
        max_blks = (ctx + kQsaBlock - 1) / kQsaBlock;
        for (cudaEvent_t* e : {&ev_df_bb0, &ev_df_bb1, &ev_df_sl0, &ev_df_sl1}) CK(cudaEventCreate(e));

        if (mla_2p_gen > 0) {
            gen_blks = mla_2p_gen / kQsaBlock + 1;
            d_2p_split = (int32_t*) dalloc(sizeof(int32_t));
            CK(cudaMemsetAsync(d_2p_split, 0, sizeof(int32_t), st));
            two_phase_split = 0;
        }
        bool all_wmma_ranks = H == 24 && HKV == 4;
        for (const AttnLayer& ly : qm->attn) all_wmma_ranks = all_wmma_ranks && wmma_rank(ly.mla_rank);
        const bool wmma_2p_ok = (mla_2p_gen == 0) || mla_2p_wmma_supported(
            mla_kv_q8, mla_krope_q8, mla_kv_q8 || mla_2p_mixed, mla_2p_mixed ? false : mla_krope_q8);
        const bool use_mla_wmma = !scalar_sparse() && all_wmma_ranks && wmma_2p_ok;
        for (int i = 0; i < n_slots; ++i) {
            const int blk_cap = is_2p_slot(i) ? gen_blks : max_blks;
            idx_k_pre.push_back((__half*) dalloc((size_t) kQsaIdxPreRing * kQsaIdxDim * 2));
            idx_pooled.push_back((__half*) dalloc((size_t) blk_cap * kQsaIdxDim * 2));
        }
        if (qm->is_mla) {
            preconfigure_mla_wmma_kernels();
            size_t total_bytes = 0;
            int rank_sum = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int scap = slot_cap(i);
                const size_t crb = c_row_bytes(i);
                const size_t krrb = kr_row_bytes(i);
                mla_c_kv.push_back((uint8_t*) dalloc((size_t) scap * crb));
                mla_k_rope.push_back((uint8_t*) dalloc((size_t) HKV * scap * krrb));
                mla_k_inv_rms.push_back((float*) dalloc((size_t) HKV * scap * 4));
                idx_stage.push_back((__half*) dalloc((size_t) kMaxVerify * kQsaIdxDim * 2));
                total_bytes += (size_t) scap * (crb + (size_t) HKV * krrb + (size_t) HKV * 4);
                rank_sum += qm->attn[(size_t) m->layers[(size_t) attn_layer_for_slot(i)].attn_idx].mla_rank;
            }
            idx_pool_tmp = (__half*) dalloc((size_t) 4 * kQsaIdxDim * 2);
            const int nope_dim = HD - m->n_rot;
            const int max_r = qm->mla_max_rank > 0 ? qm->mla_max_rank : kMlaRank;
            const int mla_pacc_t = use_mla_wmma ? kMaxVerify : T;
            mla_c_raw       = (float*) dalloc((size_t) T * max_r * 4);
            mla_c_f16       = (__half*) dalloc((size_t) T * max_r * 2);
            mla_kr_raw      = (float*) dalloc((size_t) T * HKV * m->n_rot * 4);
            mla_u_f32       = (float*) dalloc((size_t) HKV * T * nope_dim * 4);
            mla_q_rope      = (float*) dalloc((size_t) T * H * m->n_rot * 4);
            mla_q_nope_f16  = (__half*) dalloc((size_t) H * T * nope_dim * 2);
            mla_q_lat_f32   = (float*) dalloc((size_t) H * T * max_r * 4);
            mla_pacc        = (float*) dalloc((size_t) H * mla_pacc_t * std::max(kQsaAttnSplits, kMlaDecSplits) * max_r * 4);
            mla_out_lat_f16 = (__half*) dalloc((size_t) H * T * max_r * 2);
            mla_ctx_f32     = (float*) dalloc((size_t) H * T * HD * 4);
            mla_tc_c_f16    = (__half*) dalloc((size_t) kMaxAllBlocksL * max_r * 2);
            mla_tc_kr_f16   = (__half*) dalloc((size_t) HKV * kMaxAllBlocksL * 64 * 2);
            mla_tc_qr_f16   = (__half*) dalloc((size_t) H * T * 64 * 2);
            mla_tc_ql_f16   = (__half*) dalloc((size_t) H * T * max_r * 2);
            const bool gen_q8 = mla_kv_q8 || mla_2p_mixed;
            const bool gen_rq8 = mla_2p_mixed ? false : mla_krope_q8;
            std::fprintf(stderr, "%s: QSA-MLA enabled (avg_rank=%.1f, max_rank=%d, base=%s/%s, gen=%s/%s, 2p_gen=%d, slots=%d, ctx=%d -> %.2f GiB KV)\n", prog(),
                         (double) rank_sum / std::max(1, n_slots), max_r,
                         mla_kv_q8 ? "Q8_0" : "Q4_0", mla_krope_q8 ? "Q8_0" : "FP16",
                         gen_q8 ? "Q8_0" : "Q4_0", gen_rq8 ? "Q8_0" : "FP16",
                         mla_2p_gen, n_slots, ctx, (double) total_bytes / (1 << 30));
        } else {
            for (int i = 0; i < n_slots; ++i) {
                kc.push_back((__half*) dalloc((size_t) HKV * ctx * HD * 2));
                vc.push_back((__half*) dalloc((size_t) HKV * ctx * HD * 2));
            }
            pacc = (float*) dalloc((size_t) T * H * kQsaAttnSplits * HD * 4);
        }
        const int pm_t = (qm->is_mla && use_mla_wmma) ? kMaxVerify : T;
        const int pm_splits = qm->is_mla ? std::max(kQsaAttnSplits, kMlaDecSplits) : kQsaAttnSplits;
        pm = (float*) dalloc((size_t) pm_t * H * pm_splits * 4);
        pl = (float*) dalloc((size_t) pm_t * H * pm_splits * 4);
        q_tc_f16 = (__half*) dalloc((size_t) H * T * HD * 2);
        attn_s_f32 = (float*) dalloc((size_t) H * T * kMaxAllBlocksL * 4);
        attn_p_f16 = (__half*) dalloc((size_t) H * T * kMaxAllBlocksL * 2);
        attn_o_f32 = (float*) dalloc((size_t) H * T * HD * 4);

        idx_q_raw = (float*) dalloc((size_t) T * kQsaIdxHeads * kQsaIdxDim * 4);
        idx_k_raw = (float*) dalloc((size_t) T * kQsaIdxDim * 4);
        idx_q = (float*) dalloc((size_t) T * kQsaIdxHeads * kQsaIdxDim * 4);
        idx_scores = (float*) dalloc((size_t) T * max_blks * 4);
        top_blocks = (int32_t*) dalloc((size_t) T * kQsaTopBlocks * sizeof(int32_t));
        n_sel = (int32_t*) dalloc((size_t) T * sizeof(int32_t));
        for (int k = 0; k < kDfly2PairedLayers; ++k) {
            snap_top_blocks[k] = (int32_t*) dalloc((size_t) kQsaTopBlocks * sizeof(int32_t));
            ver_top_blocks[k] = (int32_t*) dalloc((size_t) kMaxVerify * kQsaTopBlocks * sizeof(int32_t));
            d_ver_n_sel[k] = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
        }
        d_tok_emb = (float*) dalloc((size_t) N * 4);
        d_vis_c1_emb = (float*) dalloc((size_t) N * 4);
        d_spec_qrows_b = (int32_t*) dalloc((size_t) kMaxVerify * strata::core::kSpecQStride * sizeof(int32_t));
        return true;
    }

    // ---- the attention of one layer

    void attn_forward(const Layer& L, const ForwardArgs& a, int slot, LayerPatch* patch) override {
        const AttnLayer& A = qm->attn[(size_t) L.attn_idx];
        const int T = a.T, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;

        const int p_qp1 = prof_begin(PB_QSA_PROJ);
        apply(A.gqa.wq, qg, T);
        if (patch) patch->add(*this, Proj::AttnQ, h, x16, qg, T);
        if (qm->is_mla) {
            latent_project(L, A, a, slot, patch);
        } else {
            apply(A.gqa.wk, kx, T);
            apply(A.gqa.wv, vx, T);
            if (patch) {
                patch->add(*this, Proj::AttnK, h, x16, kx, T);
                patch->add(*this, Proj::AttnV, h, x16, vx, T);
            }
            ops::attn_prep_f16(st, qg, kx, vx, A.gqa.q_norm, A.gqa.k_norm, q, gate, kc[slot], vc[slot],
                               H, HKV, HD, m->n_rot, d_pos, T, ctx, m->rope_base, m->eps);
        }
        prof_end(p_qp1);

        select_blocks(A, a, slot);
        snapshot_blocks(a, slot);
        if (qm->is_mla) latent_attend(A, a, slot);
        else            fp16_attend(a, slot);

        const int p_qp2 = prof_begin(PB_QSA_PROJ);
        mm(A.gqa.wo, att, y, T);
        if (patch) patch->add(*this, Proj::AttnO, att, x16, y, T);
        prof_end(p_qp2);
    }

    /// Latent KV: the projections, Q-norm and RoPE, the compressed KV rows written.
    void latent_project(const Layer& L, const AttnLayer& A, const ForwardArgs& a, int slot, LayerPatch* patch) {
        const int T = a.T, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int R = A.mla_rank;
        const int nope_dim = HD - m->n_rot;
        const float one = 1.0f, zero = 0.0f;
        apply(A.w_dkv, mla_c_raw, T);
        apply(A.w_kr, mla_kr_raw, T);
        if (patch && L.attn_idx < kPairedSlot0) {
            patch->add(*this, Proj::AttnKRope, h, x16, mla_kr_raw, T);
        }
        if (a.is_tree) {
            k_mla_q_prep_tree<<<dim3(H, T), kThreads, 0, st>>>(
                qg, A.gqa.q_norm, mla_q_rope, mla_q_nope_f16, gate,
                H, HKV, HD, m->n_rot, d_pos, d_tree_desc, T, m->rope_base, m->eps);
        } else {
            k_mla_q_prep<<<dim3(H, T), kThreads, 0, st>>>(
                qg, A.gqa.q_norm, mla_q_rope, mla_q_nope_f16, gate,
                H, HKV, HD, m->n_rot, d_pos, T, m->rope_base, m->eps);
        }
        ops::to_f16(st, mla_c_raw, mla_c_f16, (int64_t) T * R);
        // Pre-quant u_raw = w_uk_raw_f16 @ c_raw for Exact KNorm inv_rms
        if (T <= kMaxVerify && (R & 1) == 0) {
            k_mla_small_bmm<true><<<dim3(rows8(nope_dim), T, HKV), 256, 0, st>>>(
                A.w_uk_raw_f16, mla_c_f16, mla_u_f32, nope_dim, R, T);
        } else if (cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, nope_dim, T, R,
                &one, A.w_uk_raw_f16, CUDA_R_16F, R, (long long) nope_dim * R,
                mla_c_f16, CUDA_R_16F, R, 0LL,
                &zero, mla_u_f32, CUDA_R_32F, nope_dim, (long long) T * nope_dim,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s: MLA cublas u_raw failed\n", prog());
            std::exit(1);
        }
        const bool two_p = is_2p_slot(slot);
        if (two_p && (a.last_pos() - two_phase_split) >= mla_2p_gen) {
            std::fprintf(stderr, "%s: 2P generation KV capacity (%d) exceeded (last_pos=%d, split=%d); increase --mla-2p-gen\n",
                         prog(), mla_2p_gen, a.last_pos(), two_phase_split);
            std::exit(1);
        }
        const int cap = slot_cap(slot);
        const bool kvq8 = slot_kv_q8(slot);
        const bool krq8 = slot_krope_q8(slot);
        if (a.is_tree) {
            if (two_p) {
                k_mla_kv_write_tree<true><<<T, R, 0, st>>>(
                    mla_c_raw, mla_kr_raw, mla_u_f32, A.gqa.k_norm,
                    mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    d_pos, d_tree_desc, T, cap, HKV, HD, m->n_rot, m->rope_base, m->eps,
                    kvq8, krq8, R, d_2p_split);
            } else {
                k_mla_kv_write_tree<false><<<T, R, 0, st>>>(
                    mla_c_raw, mla_kr_raw, mla_u_f32, A.gqa.k_norm,
                    mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    d_pos, d_tree_desc, T, ctx, HKV, HD, m->n_rot, m->rope_base, m->eps,
                    mla_kv_q8, mla_krope_q8, R);
            }
        } else {
            if (two_p) {
                k_mla_kv_write<true><<<T, R, 0, st>>>(
                    mla_c_raw, mla_kr_raw, mla_u_f32, A.gqa.k_norm,
                    mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    d_pos, T, cap, HKV, HD, m->n_rot, m->rope_base, m->eps,
                    kvq8, krq8, R, d_2p_split);
            } else {
                k_mla_kv_write<false><<<T, R, 0, st>>>(
                    mla_c_raw, mla_kr_raw, mla_u_f32, A.gqa.k_norm,
                    mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    d_pos, T, ctx, HKV, HD, m->n_rot, m->rope_base, m->eps,
                    mla_kv_q8, mla_krope_q8, R);
            }
        }
    }

    /// The QSA v2 indexer: top_blocks / n_sel of every row.
    void select_blocks(const AttnLayer& A, const ForwardArgs& a, int slot) {
        const int T = a.T, N = m->n_embd, p0 = a.p0;
        const bool two_p = is_2p_slot(slot);
        const __half* idx_base = two_p ? idx_pooled[base_attn_slot(slot)] : nullptr;
        const int p_ip = prof_begin(PB_IDX_PREP);
        f32mm(A.idx_k_proj, h, idx_k_raw, N, kQsaIdxDim, T);
        if (a.is_tree) {
            k_qsa_v2_k_append_tree<<<T, kQsaIdxDim, 0, st>>>(
                idx_k_raw, A.idx_k_pre_norm, idx_stage[slot], T, m->eps);
            const int max_completed = (p0 + a.tree_max_depth) / kQsaBlock;
            if (max_completed <= kQsaTopBlocks) {
                prof_end(p_ip);
                const int p_it = prof_begin(PB_IDX_TOPK);
                k_qsa_v2_trivial_topk_tree<<<T, kThreads, 0, st>>>(
                    top_blocks, n_sel, d_pos, d_tree_desc, kQsaTopBlocks);
                prof_end(p_it);
            } else {
                f32mm(A.idx_q_proj, h, idx_q_raw, N, kQsaIdxHeads * kQsaIdxDim, T);
                k_qsa_v2_q_prep_tree<<<dim3(kQsaIdxHeads, T), kQsaIdxDim, 0, st>>>(
                    idx_q_raw, A.idx_q_norm, idx_q, d_pos, d_tree_desc, m->n_rot, m->rope_base, m->eps);
                k_qsa_v2_k_pool_tree<<<dim3(2, 2), kQsaIdxDim, 0, st>>>(
                    idx_k_pre[slot], idx_stage[slot], A.idx_k_norm, idx_pool_tmp,
                    d_pos, d_tree_desc, m->n_rot, m->rope_base, m->eps);
                prof_end(p_ip);
                const int p_is = prof_begin(PB_IDX_SCORE);
                if (two_p) {
                    k_qsa_v2_score_decode_tree<true><<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_pool_tmp, idx_scores, d_pos, d_tree_desc, T, max_blks,
                        idx_base, d_2p_split, gen_blks);
                } else {
                    k_qsa_v2_score_decode_tree<false><<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_pool_tmp, idx_scores, d_pos, d_tree_desc, T, max_blks);
                }
                prof_end(p_is);
                const int p_it = prof_begin(PB_IDX_TOPK);
                k_qsa_v2_select_topk_tree<<<T, 512, 0, st>>>(
                    idx_scores, top_blocks, n_sel, d_pos, d_tree_desc, max_blks, kQsaTopBlocks);
                prof_end(p_it);
            }
            return;
        }
        k_qsa_v2_k_append<<<T, kQsaIdxDim, 0, st>>>(idx_k_raw, A.idx_k_pre_norm, idx_k_pre[slot], d_pos, T, ctx, m->eps);

        if (T <= kMaxVerify) {
            // Fixed grid=2 for T<=6: 100% static for CUDA Graph capture!
            if (two_p) {
                k_qsa_v2_k_pool_dyn<true><<<2, kQsaIdxDim, 0, st>>>(
                    idx_k_pre[slot], A.idx_k_norm, idx_pooled[slot], d_pos, T, max_blks,
                    m->n_rot, m->rope_base, m->eps, d_2p_split, gen_blks);
            } else {
                k_qsa_v2_k_pool_dyn<false><<<2, kQsaIdxDim, 0, st>>>(
                    idx_k_pre[slot], A.idx_k_norm, idx_pooled[slot], d_pos, T, max_blks,
                    m->n_rot, m->rope_base, m->eps);
            }
        } else {
            const int blk_start = p0 / kQsaBlock;
            const int blk_end = (p0 + T) / kQsaBlock;
            if (blk_end > blk_start) {
                if (two_p) {
                    k_qsa_v2_k_pool<true><<<blk_end - blk_start, kQsaIdxDim, 0, st>>>(
                        idx_k_pre[slot], A.idx_k_norm, idx_pooled[slot], blk_start, blk_end - blk_start,
                        m->n_rot, m->rope_base, m->eps, d_2p_split, gen_blks);
                } else {
                    k_qsa_v2_k_pool<false><<<blk_end - blk_start, kQsaIdxDim, 0, st>>>(
                        idx_k_pre[slot], A.idx_k_norm, idx_pooled[slot], blk_start, blk_end - blk_start,
                        m->n_rot, m->rope_base, m->eps);
                }
            }
        }

        const int max_completed = (p0 + T - 1) / kQsaBlock;
        if (max_completed <= kQsaTopBlocks) {
            prof_end(p_ip);
            const int p_it = prof_begin(PB_IDX_TOPK);
            k_qsa_v2_trivial_topk<<<T, kThreads, 0, st>>>(top_blocks, n_sel, d_pos, kQsaTopBlocks);
            prof_end(p_it);
        } else {
            f32mm(A.idx_q_proj, h, idx_q_raw, N, kQsaIdxHeads * kQsaIdxDim, T);
            k_qsa_v2_q_prep<<<dim3(kQsaIdxHeads, T), kQsaIdxDim, 0, st>>>(
                idx_q_raw, A.idx_q_norm, idx_q, d_pos, m->n_rot, m->rope_base, m->eps);
            prof_end(p_ip);
            const int p_is = prof_begin(PB_IDX_SCORE);
            if (!a.verify && !scalar_sparse() && T > gemm_t) {
                if (two_p) {
                    k_qsa_v2_score_wmma<true><<<dim3((max_completed + 63) / 64, (T + 15) / 16), 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, T, max_blks, idx_base, d_2p_split, gen_blks);
                } else {
                    k_qsa_v2_score_wmma<false><<<dim3((max_completed + 63) / 64, (T + 15) / 16), 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, T, max_blks);
                }
            } else if (T <= kMaxVerify) {
                if (two_p) {
                    k_qsa_v2_score_decode<true><<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, T, max_blks, idx_base, d_2p_split, gen_blks);
                } else {
                    k_qsa_v2_score_decode<false><<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, T, max_blks);
                }
            } else {
                if (two_p) {
                    k_qsa_v2_score<true><<<dim3(rows8(max_completed), T), kThreads, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, max_blks, idx_base, d_2p_split, gen_blks);
                } else {
                    k_qsa_v2_score<false><<<dim3(rows8(max_completed), T), kThreads, 0, st>>>(
                        idx_q, idx_pooled[slot], idx_scores, d_pos, max_blks);
                }
            }
            prof_end(p_is);
            const int p_it = prof_begin(PB_IDX_TOPK);
            k_qsa_v2_select_topk<<<T, 512, 0, st>>>(
                idx_scores, top_blocks, n_sel, d_pos, max_blks, kQsaTopBlocks);
            prof_end(p_it);
        }
    }

    /// Snapshot top_blocks for DFly2 paired layers: L51 (slot 12), L55 (slot 13), L59 (slot 14)
    /// Keep DtoD only inside run_layer so CUDA Graph capture has ZERO DtoH edges!
    void snapshot_blocks(const ForwardArgs& a, int slot) {
        const int k = slot - kPairedSlot0;
        if (k < 0 || k >= kDfly2PairedLayers) return;
        const int T = a.T;
        const int p_sn = prof_begin(PB_IDX_TOPK);
        if (a.verify) {
            CK(cudaMemcpyAsync(ver_top_blocks[k], top_blocks, (size_t) T * kQsaTopBlocks * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_ver_n_sel[k], n_sel, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        } else if (a.compute_logits) {
            CK(cudaMemcpyAsync(snap_top_blocks[k], top_blocks + (size_t) (T - 1) * kQsaTopBlocks,
                               (size_t) kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(d_ver_n_sel[k], n_sel + (T - 1), sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        }
        prof_end(p_sn);
    }

    void latent_attend(const AttnLayer& A, const ForwardArgs& a, int slot) {
        const int T = a.T, p0 = a.p0, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int R = A.mla_rank;
        const int G = H / HKV;
        const int nope_dim = HD - m->n_rot;
        const int max_completed_mla = a.last_pos() / kQsaBlock;
        const float one = 1.0f, zero = 0.0f;
        // 1. Query absorption: q_lat = w_kb_f16 @ q_nope_f16
        const int p_mp1 = prof_begin(PB_MLA_PROJ);
        if (T <= kMaxVerify && (nope_dim & 1) == 0) {
            k_mla_small_bmm<false><<<dim3(rows8(R), G * T, HKV), 256, 0, st>>>(
                A.w_kb_f16, mla_q_nope_f16, mla_q_lat_f32, R, nope_dim, G * T);
        } else if (cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, R, G * T, nope_dim,
                &one, A.w_kb_f16, CUDA_R_16F, nope_dim, (long long) R * nope_dim,
                mla_q_nope_f16, CUDA_R_16F, nope_dim, (long long) (G * T) * nope_dim,
                &zero, mla_q_lat_f32, CUDA_R_32F, R, (long long) (G * T) * R,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s: MLA cublas q_lat failed\n", prog());
            std::exit(1);
        }
        prof_end(p_mp1);
        // 2. Absorbed MLA Attention: every block selected (prefill GEMM) or Split-K Sparse / Tree
        const int p_ma = prof_begin(PB_ATTN);
        const bool two_p = is_2p_slot(slot);
        const bool kvq8 = slot_kv_q8(slot);
        const bool krq8 = slot_krope_q8(slot);
        const TwoPhaseKvDesc tp = two_p ? make_2p_desc(slot) : TwoPhaseKvDesc{};
        const bool wmma_ok = !scalar_sparse() && H == 24 && HKV == 4 && wmma_rank(R) &&
                             (!two_p || mla_2p_wmma_supported(mla_kv_q8, mla_krope_q8, kvq8, krq8));
        if (!a.verify && T > gemm_t && max_completed_mla <= kQsaTopBlocks && (p0 + T) <= kMaxAllBlocksL) {
            const int L_cur = p0 + T;
            const float sc = 1.0f / sqrtf((float) HD);
            if (two_p) {
                k_mla_tc_dequant_c<true><<<L_cur, R, 0, st>>>(
                    mla_c_kv[slot], mla_tc_c_f16, L_cur, kvq8, R, tp.base_c_kv, d_2p_split, mla_kv_q8);
                k_mla_tc_dequant_kr<true><<<dim3(L_cur, HKV), 64, 0, st>>>(
                    mla_k_rope[slot], mla_tc_kr_f16, HKV, L_cur, ctx, krq8,
                    tp.base_k_rope, d_2p_split, mla_2p_gen, mla_krope_q8);
            } else {
                k_mla_tc_dequant_c<false><<<L_cur, R, 0, st>>>(mla_c_kv[slot], mla_tc_c_f16, L_cur, mla_kv_q8, R);
                k_mla_tc_dequant_kr<false><<<dim3(L_cur, HKV), 64, 0, st>>>(mla_k_rope[slot], mla_tc_kr_f16, HKV, L_cur, ctx, mla_krope_q8);
            }
            k_mla_tc_pack_qr<<<dim3(H, T), 64, 0, st>>>(mla_q_rope, mla_tc_qr_f16, H, HKV, T);
            ops::to_f16(st, mla_q_lat_f32, mla_tc_ql_f16, (int64_t) H * T * R);
            if (cublasGemmStridedBatchedEx(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, R,
                    &sc, mla_tc_c_f16, CUDA_R_16F, R, 0LL,
                    mla_tc_ql_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                    &zero, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                    HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "%s: MLA TC cublas QK_lat failed\n", prog());
                std::exit(1);
            }
            if (cublasGemmStridedBatchedEx(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, 64,
                    &sc, mla_tc_kr_f16, CUDA_R_16F, 64, (long long) L_cur * 64,
                    mla_tc_qr_f16, CUDA_R_16F, 64, (long long) (G * T) * 64,
                    &one, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                    HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "%s: MLA TC cublas QK_rope failed\n", prog());
                std::exit(1);
            }
            if (two_p) {
                k_mla_tc_causal_softmax<true><<<H * T, 256, 0, st>>>(
                    attn_s_f32, mla_k_inv_rms[slot], attn_p_f16, T, G, L_cur, ctx, p0,
                    tp.base_k_inv_rms, d_2p_split, mla_2p_gen);
            } else {
                k_mla_tc_causal_softmax<false><<<H * T, 256, 0, st>>>(
                    attn_s_f32, mla_k_inv_rms[slot], attn_p_f16, T, G, L_cur, ctx, p0);
            }
            if (cublasGemmStridedBatchedEx(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, R, G * T, L_cur,
                    &one, mla_tc_c_f16, CUDA_R_16F, R, 0LL,
                    attn_p_f16, CUDA_R_16F, L_cur, (long long) (G * T) * L_cur,
                    &zero, mla_out_lat_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                    HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "%s: MLA TC cublas PC failed\n", prog());
                std::exit(1);
            }
        } else if (!a.verify && wmma_ok && T > gemm_t) {
            if (two_p) {
                launch_qsa_mla_sparse_flash_wmma_2p(
                    mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    top_blocks, n_sel, mla_out_lat_f16, d_pos, T, ctx, kQsaTopBlocks,
                    1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, kvq8, krq8, R, tp, st);
            } else {
                launch_qsa_mla_sparse_flash_wmma(
                    mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                    top_blocks, n_sel, mla_out_lat_f16, d_pos, T, ctx, kQsaTopBlocks,
                    1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st);
            }
        } else if (wmma_ok && T <= kMaxVerify) {
            if (a.is_tree) {
                if (two_p) {
                    launch_qsa_mla_decode_splitk_wmma_2p<true>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, kvq8, krq8, R, tp, st);
                } else {
                    launch_qsa_mla_decode_splitk_wmma_tree(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st);
                }
            } else {
                if (two_p) {
                    launch_qsa_mla_decode_splitk_wmma_2p<false>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, nullptr, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, kvq8, krq8, R, tp, st);
                } else {
                    launch_qsa_mla_decode_splitk_wmma<false>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st);
                }
            }
            k_qsa_mla_splitk_merge_lse<<<H * T, R, 0, st>>>(
                mla_pacc, pm, pl, mla_out_lat_f16, nullptr, H, HKV, T, R);
        } else {
            if (a.is_tree) {
                if (two_p) {
                    k_qsa_mla_sparse_attn_part_tree<true><<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc,
                        H, HKV, T, ctx, kQsaTopBlocks, 1.0f / sqrtf((float) HD), kvq8, krq8, R,
                        tp, mla_kv_q8, mla_krope_q8);
                } else {
                    k_qsa_mla_sparse_attn_part_tree<false><<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc,
                        H, HKV, T, ctx, kQsaTopBlocks, 1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R);
                }
            } else {
                if (two_p) {
                    k_qsa_mla_sparse_attn_part<true><<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, H, HKV, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), kvq8, krq8, R, tp, mla_kv_q8, mla_krope_q8);
                } else {
                    k_qsa_mla_sparse_attn_part<false><<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[slot], mla_k_rope[slot], mla_k_inv_rms[slot],
                        top_blocks, n_sel, mla_pacc, pm, pl, d_pos, H, HKV, T, ctx, kQsaTopBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R);
                }
            }
            k_qsa_mla_sparse_attn_merge<<<H * T, R, 0, st>>>(
                mla_pacc, pm, pl, mla_out_lat_f16, H, HKV, T, R);
        }
        prof_end(p_ma);
        // 3. Value reconstruction: ctx = w_vb_f16 @ out_lat_f16
        const int p_mp2 = prof_begin(PB_MLA_PROJ);
        if (T <= kMaxVerify && (R & 1) == 0) {
            k_mla_small_bmm<false><<<dim3(rows8(HD), G * T, HKV), 256, 0, st>>>(
                A.w_vb_f16, mla_out_lat_f16, mla_ctx_f32, HD, R, G * T);
        } else if (cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, HD, G * T, R,
                &one, A.w_vb_f16, CUDA_R_16F, R, (long long) HD * R,
                mla_out_lat_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                &zero, mla_ctx_f32, CUDA_R_32F, HD, (long long) (G * T) * HD,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s: MLA cublas v_proj failed\n", prog());
            std::exit(1);
        }
        // 4. Unpack & apply sigmoid(gate)
        k_mla_v_gate_unpack<<<dim3(H, T), HD, 0, st>>>(mla_ctx_f32, gate, att, H, HKV, T, HD);
        prof_end(p_mp2);
    }

    void fp16_attend(const ForwardArgs& a, int slot) {
        const int T = a.T, p0 = a.p0, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int p_ma = prof_begin(PB_ATTN);
        if (!a.verify && T > gemm_t && a.last_pos() / kQsaBlock <= kQsaTopBlocks && (p0 + T) <= kMaxAllBlocksL) {
            // Every block is selected: Volta HMMA.884 causal prefill attention by GEMM
            const int G = H / HKV;
            const int L_cur = p0 + T;
            const float sc = 1.0f / sqrtf((float) HD);
            const float one = 1.0f, zero = 0.0f;
            k_attn_tc_pack_q<<<dim3(H, T), HD, 0, st>>>(q, q_tc_f16, T, H, HKV, HD);
            if (cublasGemmStridedBatchedEx(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, HD,
                    &sc, kc[slot], CUDA_R_16F, HD, (long long) ctx * HD,
                    q_tc_f16, CUDA_R_16F, HD, (long long) (G * T) * HD,
                    &zero, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                    HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "%s: cublasGemmStridedBatchedEx (QK) failed\n", prog());
                std::exit(1);
            }
            k_attn_tc_causal_softmax<<<H * T, 256, 0, st>>>(attn_s_f32, attn_p_f16, T, G, L_cur, p0);
            if (cublasGemmStridedBatchedEx(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, G * T, L_cur,
                    &one, vc[slot], CUDA_R_16F, HD, (long long) ctx * HD,
                    attn_p_f16, CUDA_R_16F, L_cur, (long long) (G * T) * L_cur,
                    &zero, attn_o_f32, CUDA_R_32F, HD, (long long) (G * T) * HD,
                    HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "%s: cublasGemmStridedBatchedEx (PV) failed\n", prog());
                std::exit(1);
            }
            k_attn_tc_unpack_gate<<<dim3(H, T), HD, 0, st>>>(attn_o_f32, gate, att, T, H, HKV, HD);
        } else if (!a.verify && !scalar_sparse() && T > gemm_t && H == 24 && HKV == 4 && HD == 256) {
            // Volta HMMA.884 GQA-6 Shared-KV Sparse Flash-Attention Prefill (fused gate, 6x less KV HBM!)
            k_qsa_sparse_flash_f16_wmma<false><<<dim3(4, T), 256, 0, st>>>(
                q, kc[slot], vc[slot], top_blocks, n_sel, gate, att, nullptr, nullptr, nullptr,
                d_pos, T, ctx, kQsaTopBlocks, 1.0f / sqrtf((float) HD));
        } else if (!scalar_sparse() && H == 24 && HKV == 4 && HD == 256) {
            // Split-K Volta HMMA.884 GQA-6 Shared-KV Sparse Attention Decode/Verify (6x less KV HBM!)
            k_qsa_sparse_flash_f16_wmma<true><<<dim3(kQsaAttnSplits, 4 * T), 256, 0, st>>>(
                q, kc[slot], vc[slot], top_blocks, n_sel, nullptr, nullptr, pacc, pm, pl,
                d_pos, T, ctx, kQsaTopBlocks, 1.0f / sqrtf((float) HD));
            k_qsa_sparse_attn_merge_f16<<<H * T, HD, 0, st>>>(pacc, pm, pl, gate, att);
        } else {
            // Legacy scalar fallback (STRATA_SCALAR_SPARSE=1 or non-24/4/256 geometry)
            k_qsa_sparse_attn_part_f16<<<dim3(kQsaAttnSplits, H * T), HD, 0, st>>>(
                q, kc[slot], vc[slot], top_blocks, n_sel, pacc, pm, pl, d_pos, H, HKV, ctx, kQsaTopBlocks,
                1.0f / sqrtf((float) HD));
            k_qsa_sparse_attn_merge_f16<<<H * T, HD, 0, st>>>(pacc, pm, pl, gate, att);
        }
        prof_end(p_ma);
    }

    // ---- state

    int attn_graph_key(int last_pos) const override { return last_pos / kQsaBlock > kQsaTopBlocks ? 1 : 0; }

    /// The paired layers' block counts, copied to the host once outside the graph.
    void attn_after_forward(const ForwardArgs& a) override {
        for (int k = 0; k < kDfly2PairedLayers; ++k) {
            if (a.verify) {
                CK(cudaMemcpyAsync(ver_n_sel[k], d_ver_n_sel[k], (size_t) a.T * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            } else if (a.compute_logits) {
                CK(cudaMemcpyAsync(&snap_n_sel[k], d_ver_n_sel[k], sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            }
        }
    }

    /// The paired layers' blocks of the accepted row.
    void attn_after_commit(int row) override {
        for (int k = 0; k < kDfly2PairedLayers; ++k) {
            CK(cudaMemcpyAsync(snap_top_blocks[k], ver_top_blocks[k] + (size_t) row * kQsaTopBlocks,
                               (size_t) kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
            snap_n_sel[k] = ver_n_sel[k][row];
        }
    }

    void attn_reset() override {
        two_phase_split = 0;
        if (d_2p_split) CK(cudaMemsetAsync(d_2p_split, 0, sizeof(int32_t), st));
    }

    void attn_copy_range(int dst, int src, int p0, int p1) override {
        const int HKV = m->n_head_kv, HD = m->head_dim;
        const int n_tok = p1 - p0;
        const int b0 = p0 / kQsaBlock;
        const int b1 = p1 / kQsaBlock;
        const int t0 = std::max(p0, b1 * kQsaBlock);
        const int n_tail = p1 - t0;
        const int tail_ring_off = t0 & (kQsaIdxPreRing - 1);
        const auto copy = [&](void* d, const void* s, size_t bytes) { CK(cudaMemcpyAsync(d, s, bytes, cudaMemcpyDeviceToDevice, st)); };
        const bool two_p = is_2p_slot(dst);
        if (qm->is_mla) {
            if (two_p) {
                if (p0 == 0) {
                    two_phase_split = b1 * kQsaBlock;
                    CK(cudaMemcpyAsync(d_2p_split, &two_phase_split, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                }
                const int copy_from = (p0 == 0) ? two_phase_split : p0;
                const int dst_off = copy_from - two_phase_split;
                const int n_copy = p1 - copy_from;
                if (dst_off < 0 || (p1 - two_phase_split) > mla_2p_gen) {
                    std::fprintf(stderr, "%s: 2P copy_range out of bounds (split=%d, p0=%d, p1=%d, cap=%d)\n",
                                 prog(), two_phase_split, p0, p1, mla_2p_gen);
                    std::exit(1);
                }
                if (n_copy > 0) {
                    const bool same_fmt = (slot_kv_q8(dst) == slot_kv_q8(src)) &&
                                          (slot_krope_q8(dst) == slot_krope_q8(src));
                    if (same_fmt) {
                        const size_t c_row = c_row_bytes(src);
                        const size_t kr_rb = kr_row_bytes(src);
                        copy(mla_c_kv[dst] + (size_t) dst_off * c_row, mla_c_kv[src] + (size_t) copy_from * c_row,
                             (size_t) n_copy * c_row);
                        for (int g = 0; g < HKV; ++g) {
                            copy(mla_k_rope[dst] + ((size_t) g * mla_2p_gen + dst_off) * kr_rb,
                                 mla_k_rope[src] + ((size_t) g * ctx + copy_from) * kr_rb,
                                 (size_t) n_copy * kr_rb);
                            copy(mla_k_inv_rms[dst] + (size_t) g * mla_2p_gen + dst_off,
                                 mla_k_inv_rms[src] + (size_t) g * ctx + copy_from,
                                 (size_t) n_copy * 4);
                        }
                    } else {
                        const int R = qm->attn[(size_t) m->layers[(size_t) attn_layer_for_slot(src)].attn_idx].mla_rank;
                        k_mla_kv_convert_range<<<n_copy, R, 0, st>>>(
                            mla_c_kv[dst], mla_k_rope[dst], mla_k_inv_rms[dst],
                            mla_c_kv[src], mla_k_rope[src], mla_k_inv_rms[src],
                            dst_off, copy_from, mla_2p_gen, ctx, HKV, m->n_rot,
                            slot_kv_q8(dst), slot_krope_q8(dst), slot_kv_q8(src), slot_krope_q8(src), R);
                    }
                }
            } else {
                const size_t c_row = c_row_bytes(src);
                const size_t kr_rb = kr_row_bytes(src);
                copy(mla_c_kv[dst] + (size_t) p0 * c_row, mla_c_kv[src] + (size_t) p0 * c_row, (size_t) n_tok * c_row);
                for (int g = 0; g < HKV; ++g) {
                    const size_t kr_off = ((size_t) g * ctx + p0) * kr_rb;
                    copy(mla_k_rope[dst] + kr_off, mla_k_rope[src] + kr_off, (size_t) n_tok * kr_rb);
                    const size_t ir_off = (size_t) g * ctx + p0;
                    copy(mla_k_inv_rms[dst] + ir_off, mla_k_inv_rms[src] + ir_off, (size_t) n_tok * 4);
                }
            }
        } else {
            for (int kh = 0; kh < HKV; ++kh) {
                const size_t kv_off = ((size_t) kh * ctx + p0) * HD;
                copy(kc[dst] + kv_off, kc[src] + kv_off, (size_t) n_tok * HD * 2);
                copy(vc[dst] + kv_off, vc[src] + kv_off, (size_t) n_tok * HD * 2);
            }
        }
        if (two_p) {
            if (p0 > 0 && b1 > b0) {
                const int lb0 = b0 - (two_phase_split >> 2);
                if (lb0 >= 0 && (b1 - (two_phase_split >> 2)) <= gen_blks) {
                    copy(idx_pooled[dst] + (size_t) lb0 * kQsaIdxDim,
                         idx_pooled[src] + (size_t) b0 * kQsaIdxDim,
                         (size_t) (b1 - b0) * kQsaIdxDim * 2);
                }
            }
        } else if (b1 > b0) {
            copy(idx_pooled[dst] + (size_t) b0 * kQsaIdxDim, idx_pooled[src] + (size_t) b0 * kQsaIdxDim, (size_t) (b1 - b0) * kQsaIdxDim * 2);
        }
        if (n_tail > 0) {
            copy(idx_k_pre[dst] + (size_t) tail_ring_off * kQsaIdxDim, idx_k_pre[src] + (size_t) tail_ring_off * kQsaIdxDim,
                 (size_t) n_tail * kQsaIdxDim * 2);
        }
    }

    // the indexer keys of the block that is not complete yet
    static constexpr size_t kIdxTailBytes = (size_t) kQsaBlock * kQsaIdxDim * 2;
    static size_t idx_tail_off(int p) { return (size_t) (((p / kQsaBlock) * kQsaBlock) & (kQsaIdxPreRing - 1)) * kQsaIdxDim; }
    size_t attn_blob_bytes() const override {
        return (size_t) attn_slots() * kIdxTailBytes + (mla_2p_gen > 0 ? sizeof(int32_t) : 0);
    }
    void attn_save(uint8_t* p, int cur_pos) override {
        for (int i = 0; i < attn_slots(); ++i, p += kIdxTailBytes)
            CK(cudaMemcpyAsync(p, idx_k_pre[i] + idx_tail_off(cur_pos), kIdxTailBytes, cudaMemcpyDeviceToHost, st));
        if (mla_2p_gen > 0) std::memcpy(p, &two_phase_split, sizeof(int32_t));
    }
    void attn_restore(const uint8_t* p, int new_pos) override {
        for (int i = 0; i < attn_slots(); ++i, p += kIdxTailBytes)
            CK(cudaMemcpyAsync(idx_k_pre[i] + idx_tail_off(new_pos), p, kIdxTailBytes, cudaMemcpyHostToDevice, st));
        if (mla_2p_gen > 0) {
            std::memcpy(&two_phase_split, p, sizeof(int32_t));
            const int max_split = (new_pos / kQsaBlock) * kQsaBlock;
            if (two_phase_split < 0 || two_phase_split > max_split) two_phase_split = max_split;
            CK(cudaMemcpyAsync(d_2p_split, &two_phase_split, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }
    }

    void commit_verify_tree(const TreePath& path) {
        bool contiguous = true;
        for (int k = 0; k < path.n_kept; ++k) {
            if (path.node[k] != k) { contiguous = false; break; }
        }
        commit_gdn_tree(path);
        const int HKV = m->n_head_kv;
        const int pos0 = pos;
        for (int s = 0; s < attn_slots() && qm->is_mla; ++s) {
            const AttnLayer& A = qm->attn[(size_t) m->layers[(size_t) attn_layer_for_slot(s)].attn_idx];
            const bool two_p = is_2p_slot(s);
            if (!contiguous) {
                const int c_pos0 = two_p ? (pos0 - two_phase_split) : pos0;
                k_mla_kv_compact_tree<<<1, 256, 0, st>>>(
                    mla_c_kv[s], mla_k_rope[s], mla_k_inv_rms[s],
                    c_pos0, slot_cap(s), HKV, slot_kv_q8(s), slot_krope_q8(s), A.mla_rank, path);
            }
            k_qsa_v2_idx_commit_tree<<<1, kQsaIdxDim, 0, st>>>(
                idx_stage[s], idx_k_pre[s], pos0, ctx, path);
            if (two_p) {
                k_qsa_v2_k_pool_dyn<true><<<2, kQsaIdxDim, 0, st>>>(
                    idx_k_pre[s], A.idx_k_norm, idx_pooled[s], d_pos, path.n_kept, max_blks,
                    m->n_rot, m->rope_base, m->eps, d_2p_split, gen_blks);
            } else {
                k_qsa_v2_k_pool_dyn<false><<<2, kQsaIdxDim, 0, st>>>(
                    idx_k_pre[s], A.idx_k_norm, idx_pooled[s], d_pos, path.n_kept, max_blks,
                    m->n_rot, m->rope_base, m->eps);
            }
        }
        finish_commit(path.node[path.n_kept - 1], path.n_kept);
    }

    // ---- DFly2

    int32_t dfly2_round(DFly2Drafter& df, int32_t anchor_tok, std::vector<int32_t>& out_tokens,
                        int& n_accept_out, int* n_draft_out = nullptr,
                        const SampleParams* sp = nullptr, uint64_t seed = 0,
                        const int32_t* pen_tail = nullptr, int64_t pen_tail_n = 0,
                        int max_drafts_cap = -1) {
        const int N = m->n_embd;
        const bool do_sp = (sp != nullptr && sp->active());
        const bool sampled = (do_sp && sp->is_sampled());
        const int pos0 = pos;
        const int eff_max_drafts = draft_cap(max_drafts_cap);

        if (do_sp && eff_max_drafts > 0) {
            prepare_spec_sampling(*sp, seed, pos0, anchor_tok, pen_tail, pen_tail_n);
        }

        // 1. Upload anchor embedding (GPU gather when in shortlist)
        load_tok_emb_dev(anchor_tok, d_tok_emb, h_embd_pin);

        CK(cudaEventRecord(ev_df_bb0, st));
        df.forward_backbone(blas, st, *dfly2_ctx, d_tok_emb, d_last_h, pos);
        CK(cudaEventRecord(ev_df_bb1, st));

        int32_t cand[kDfly2BlockLen];
        cand[0] = anchor_tok;
        double bb_cur = ema_bb_ms, c_ms = 0, h_ms = 0;
        int slots_run = 0;
        int n_draft = 0;
        double surv = 1.0, exp_acc = 0.0;
        for (int s = 1; s <= eff_max_drafts; ++s) {
            if (s > 1) {
                load_tok_emb_dev(cand[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
            }
            CK(cudaEventRecord(ev_df_sl0, st));
            const float* dh = df.refine_slot(blas, st, *dfly2_ctx, s, d_tok_emb);
            CK(cudaEventRecord(ev_df_sl1, st));
            ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
            const bool use_dh = (m->draft_head.d != nullptr);
            const Mat& dhead = use_dh ? m->draft_head : m->lm_head;
            const int dv = use_dh ? m->draft_head.n_out : m->vocab_size;
            mm_head(dhead, h, logits, 1);
            int32_t d_tok = 0;
            float d_p = 1.0f;
            draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p);
            CK(cudaStreamSynchronize(st));
            float sl_f = 0.0f, hd_f = 0.0f;
            CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
            CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
            c_ms += (double) sl_f;
            h_ms += (double) hd_f;
            ++slots_run;
            if (s == 1) {
                float bb_f = 0.0f;
                CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                bb_cur = (double) bb_f;
            }
            if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
            if (should_stop_after_draft_slot(s, (double) d_p, surv, exp_acc, true, sampled)) {
                break;
            }
            cand[s] = d_tok;
            n_draft = s;
        }
        total_drafted += n_draft;
        const int T_ver = 1 + n_draft;

        const auto tv0 = Clock::now();
        forward_tokens(cand, T_ver, true, true);
        int32_t target_picks[kDfly2BlockLen];
        verify_sample_picks(cand, T_ver, n_draft, pos0, do_sp, sampled, sp, seed, pen_tail, pen_tail_n, target_picks);
        const auto tv1 = Clock::now();

        const int n_acc = accept_prefix(cand, target_picks, n_draft, out_tokens);
        const int32_t next_anchor = target_picks[n_acc];
        n_accept_out = n_acc;
        if (n_draft_out) *n_draft_out = n_draft;
        update_spec_alpha(sampled, n_draft, n_acc);

        const auto tm0 = Clock::now();
        commit_verify(n_acc + 1);
        if (do_profile) CK(cudaStreamSynchronize(st));
        const auto tm1 = Clock::now();

        prof_bb_ms += bb_cur;
        prof_corr_ms += c_ms;
        prof_head_ms += h_ms;
        prof_ver_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        prof_com_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        const double ver_cur = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        ema_bb_ms = 0.8 * ema_bb_ms + 0.2 * bb_cur;
        if (T_ver >= 1 && T_ver <= kMaxVerify) ema_ver_ms[T_ver] = 0.8 * ema_ver_ms[T_ver] + 0.2 * ver_cur;
        if (slots_run > 0) ema_slot_ms = 0.8 * ema_slot_ms + 0.2 * ((c_ms + h_ms) / (double) slots_run);
        ++prof_rounds;
        return next_anchor;
    }

    // ---- FoRE: DFly2 and the MTP block drafting two branches of a tree

    static TreeDesc build_fore_tree(int len_a, int len_b, const int32_t* cand_a, const int32_t* cand_b,
                                    int32_t anchor_tok, int32_t out_toks[kMaxVerify]) {
        TreeDesc td{};
        for (int i = 0; i < 8; ++i) {
            td.parent[i] = -1;
            td.depth[i] = 0;
            for (int d = 0; d < 8; ++d) td.anc_at_depth[i][d] = -1;
        }
        out_toks[0] = anchor_tok;
        td.parent[0] = -1;
        td.depth[0] = 0;
        for (int k = 0; k < len_a; ++k) {
            const int node = 1 + k;
            out_toks[node] = cand_a[k + 1];
            td.parent[node] = (int8_t) (node - 1);
            td.depth[node] = (int8_t) (k + 1);
        }
        td.branch_start = (int8_t) (1 + len_a);
        for (int k = 0; k < len_b; ++k) {
            const int node = (int) td.branch_start + k;
            out_toks[node] = cand_b[k + 1];
            td.parent[node] = (k == 0) ? 0 : (int8_t) (node - 1);
            td.depth[node] = (int8_t) (k + 1);
        }
        td.n = 1 + len_a + len_b;
        td.max_depth = std::max(len_a, len_b);
        for (int t = 0; t < td.n; ++t) {
            int cur = t;
            for (int d = (int) td.depth[t]; d >= 0; --d) {
                td.anc_at_depth[t][d] = (int8_t) cur;
                cur = (cur >= 0) ? (int) td.parent[cur] : -1;
            }
        }
        return td;
    }

    int32_t fore_round(DFly2Drafter& df, int32_t anchor_tok, std::vector<int32_t>& out_tokens,
                       int& n_accept_out, int* n_draft_out = nullptr,
                       const SampleParams* sp = nullptr, uint64_t seed = 0,
                       const int32_t* pen_tail = nullptr, int64_t pen_tail_n = 0,
                       int max_drafts_cap = -1) {
        const int N = m->n_embd;
        const bool do_sp = (sp != nullptr && sp->active());
        const bool sampled = (do_sp && sp->is_sampled());
        const int pos0 = pos;
        const int cap_ctx = std::max(0, ctx - pos0 - 1);
        const int eff_cap = std::clamp(
            (max_drafts_cap >= 0) ? std::min({max_drafts, max_drafts_cap, cap_ctx}) : std::min(max_drafts, cap_ctx),
            0, kMaxVerify - 1);

        if (do_sp && eff_cap > 0) {
            prepare_spec_sampling(*sp, seed, pos0, anchor_tok, pen_tail, pen_tail_n);
        }

        // Stage dedicated d_anchor_emb + d_tok_emb (async GDN commit overlaps drafting; waited in forward_tokens/forward_tree).
        wait_embd_dma();
        m->dequant_embd(anchor_tok, h_embd_pin);
        CK(cudaMemcpyAsync(d_anchor_emb, h_embd_pin, (size_t) N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_tok_emb, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        mark_embd_dma();

        DFly2Context& dctx = *dfly2_ctx;

        const bool use_dh = (m->draft_head.d != nullptr);
        const Mat& dhead = use_dh ? m->draft_head : m->lm_head;
        const int dv = use_dh ? m->draft_head.n_out : m->vocab_size;

        int32_t cand_a[kMaxVerify] = {};
        int32_t cand_b[kMaxVerify] = {};
        cand_a[0] = anchor_tok;
        cand_b[0] = anchor_tok;
        int len_a = 0, len_b = 0;

        double bb_ms = 0.0, c_ms = 0.0, h_ms = 0.0, mtp_ms = 0.0;
        int slots_run = 0;
        bool mtp_ran = false;

        if (eff_cap > 0 && fore_mode == 1) {
            // Mode 1b: MTP-1 replaces slot 1, DFly2 completes s=2..eff_cap (optionally visible-prefix backbone).
            int32_t c1 = 0;
            float p_c1 = 1.0f;
            mtp_step1(pos0, false, do_sp, sampled, d_spec_qrows, fore_mtp_shortlist, &c1, &p_c1, nullptr, nullptr, &mtp_ms, &h_ms);
            mtp_ran = true;
            cand_a[1] = c1;
            len_a = 1;

            const bool stop1 = (draft_thresh > 0.0f && !sampled && (double) p_c1 < std::min((double) draft_thresh, 0.25));
            const int eff_b_cap = std::min(eff_cap, kDfly2Gamma);
            if (!stop1 && eff_b_cap >= 2) {
                CK(cudaEventRecord(ev_df_bb0, st));
                if (fore_vis) {
                    load_tok_emb_dev(c1, d_vis_c1_emb, h_embd_pin + N);
                    df.forward_backbone(blas, st, dctx, d_anchor_emb, d_last_h, pos0, d_vis_c1_emb);
                } else {
                    df.forward_backbone(blas, st, dctx, d_tok_emb, d_last_h, pos0);
                }
                CK(cudaEventRecord(ev_df_bb1, st));

                const double p_slot1 = sampled
                    ? std::max((double) p_c1, std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92))
                    : (double) p_c1;
                double surv = p_slot1, exp_acc = p_slot1;
                for (int s = 2; s <= eff_b_cap; ++s) {
                    load_tok_emb_dev(cand_a[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                    CK(cudaEventRecord(ev_df_sl0, st));
                    const float* dh = df.refine_slot(blas, st, dctx, s, d_tok_emb);
                    CK(cudaEventRecord(ev_df_sl1, st));
                    ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
                    mm_head(dhead, h, logits, 1);
                    int32_t d_tok = 0;
                    float d_p = 1.0f;
                    draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows);
                    CK(cudaStreamSynchronize(st));
                    float sl_f = 0.0f, hd_f = 0.0f;
                    CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                    CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
                    c_ms += (double) sl_f;
                    h_ms += (double) hd_f;
                    ++slots_run;
                    if (s == 2) {
                        float bb_f = 0.0f;
                        CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                        bb_ms += (double) bb_f;
                    }
                    if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
                    if (should_stop_after_draft_slot(s, (double) d_p, surv, exp_acc, true, sampled)) break;
                    cand_a[s] = d_tok;
                    len_a = s;
                }
            }
        } else if (eff_cap > 0 && fore_mode == 3) {
            // Mode 2a-mtp: MTP-1 top-2 fork + DFly2 completion (PR #8 literal 2-branch hybrid tree).
            int32_t m_tok1 = 0, m_tok2 = 0;
            float m_p1 = 0.0f, m_p2 = 0.0f;
            mtp_step1(pos0, true, false, false, nullptr, fore_mtp_shortlist, &m_tok1, &m_p1, &m_tok2, &m_p2, &mtp_ms, &h_ms);
            mtp_ran = true;

            cand_a[1] = m_tok1;
            len_a = 1;
            const bool do_fork = (m_p1 < fore_fork_p1) && (m_p2 >= fore_fork_p2) &&
                                 (m_tok2 >= 0) && (m_tok2 != m_tok1) && (eff_cap >= 1);
            const bool stop1 = !do_fork && (draft_thresh > 0.0f && !sampled &&
                                            (double) m_p1 < std::min((double) draft_thresh, 0.25));
            const int max_a = do_fork ? std::min(eff_cap, 4) : std::min(eff_cap, kDfly2Gamma);

            if ((!stop1 && max_a >= 2) || (do_fork && !fore_vis && std::min({eff_cap, kDfly2Gamma, kMaxVerify - 2}) >= 2)) {
                CK(cudaEventRecord(ev_df_bb0, st));
                if (fore_vis) {
                    load_tok_emb_dev(m_tok1, d_vis_c1_emb, h_embd_pin + N);
                    df.forward_backbone(blas, st, dctx, d_anchor_emb, d_last_h, pos0, d_vis_c1_emb);
                } else {
                    df.forward_backbone(blas, st, dctx, d_tok_emb, d_last_h, pos0);
                }
                CK(cudaEventRecord(ev_df_bb1, st));

                if (!stop1 && max_a >= 2) {
                    if (do_sp) {
                        CK(cudaMemcpyAsync(d_spec_ring + kSpecHistCap, &m_tok1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    }
                    const double emp = std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92);
                    const double p_slot1 = sampled ? std::max((double) m_p1, emp) : (double) m_p1;
                    double surv_a = p_slot1, exp_a = p_slot1;
                    for (int s = 2; s <= max_a; ++s) {
                        load_tok_emb_dev(cand_a[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                        CK(cudaEventRecord(ev_df_sl0, st));
                        const float* dh = df.refine_slot(blas, st, dctx, s, d_tok_emb);
                        CK(cudaEventRecord(ev_df_sl1, st));
                        ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
                        mm_head(dhead, h, logits, 1);
                        int32_t d_tok = 0;
                        float d_p = 1.0f;
                        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows);
                        CK(cudaStreamSynchronize(st));
                        float sl_f = 0.0f, hd_f = 0.0f;
                        CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                        CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
                        c_ms += (double) sl_f;
                        h_ms += (double) hd_f;
                        ++slots_run;
                        if (s == 2) {
                            float bb_f = 0.0f;
                            CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                            bb_ms += (double) bb_f;
                        }
                        if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
                        if (should_stop_after_draft_slot(s, (double) d_p, surv_a, exp_a, true, sampled)) break;
                        cand_a[s] = d_tok;
                        len_a = s;
                    }
                } else if (do_profile) {
                    CK(cudaStreamSynchronize(st));
                    float bb_f = 0.0f;
                    CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                    bb_ms += (double) bb_f;
                }
            }

            const int room_b_mtp = std::min(kMaxVerify - 1 - len_a, std::max(0, ctx - pos0 - 1 - len_a));
            if (do_fork && room_b_mtp >= 1) {
                cand_b[1] = m_tok2;
                len_b = 1;
                const int max_b = std::min({eff_cap, kDfly2Gamma, room_b_mtp});
                if (max_b >= 2) {
                    if (do_sp) {
                        CK(cudaMemcpyAsync(d_spec_ring + kSpecHistCap, &m_tok2, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    }
                    if (fore_vis) {
                        CK(cudaEventRecord(ev_df_bb0, st));
                        load_tok_emb_dev(m_tok2, d_vis_c1_emb, h_embd_pin + N);
                        df.forward_backbone(blas, st, dctx, d_anchor_emb, d_last_h, pos0, d_vis_c1_emb);
                        CK(cudaEventRecord(ev_df_bb1, st));
                        if (do_profile) {
                            CK(cudaStreamSynchronize(st));
                            float bb_f = 0.0f;
                            CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                            bb_ms += (double) bb_f;
                        }
                    }
                    const double emp = std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92);
                    const double p_slot1 = sampled ? std::max((double) m_p2, emp) : (double) m_p2;
                    double surv_b = p_slot1, exp_b = p_slot1;
                    for (int s = 2; s <= max_b; ++s) {
                        load_tok_emb_dev(cand_b[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                        CK(cudaEventRecord(ev_df_sl0, st));
                        const float* dh = df.refine_slot(blas, st, dctx, s, d_tok_emb);
                        CK(cudaEventRecord(ev_df_sl1, st));
                        ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
                        mm_head(dhead, h, logits, 1);
                        int32_t d_tok = 0;
                        float d_p = 1.0f;
                        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows_b);
                        CK(cudaStreamSynchronize(st));
                        float sl_f = 0.0f, hd_f = 0.0f;
                        CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                        CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
                        c_ms += (double) sl_f;
                        h_ms += (double) hd_f;
                        ++slots_run;
                        if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
                        if (should_stop_after_draft_slot(s, (double) d_p, surv_b, exp_b, fore_vis, sampled)) break;
                        cand_b[s] = d_tok;
                        len_b = s;
                    }
                }
            }
        } else if (eff_cap > 0) {
            // Mode 1a (fore_mode == 0) or Mode 2a (fore_mode == 2): DFly2 drafts Branch A first.
            CK(cudaEventRecord(ev_df_bb0, st));
            df.forward_backbone(blas, st, dctx, d_tok_emb, d_last_h, pos0);
            CK(cudaEventRecord(ev_df_bb1, st));

            double surv_a = 1.0, exp_a = 0.0;
            bool want_fork = false;
            int max_a = std::min(eff_cap, kDfly2Gamma);
            for (int s = 1; s <= max_a; ++s) {
                if (s > 1) load_tok_emb_dev(cand_a[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                CK(cudaEventRecord(ev_df_sl0, st));
                const float* dh = df.refine_slot(blas, st, dctx, s, d_tok_emb);
                CK(cudaEventRecord(ev_df_sl1, st));
                ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
                mm_head(dhead, h, logits, 1);
                int32_t d_tok = 0;
                float d_p = 1.0f;
                const bool need_p1 = (fore_mode == 2 && s == 1);
                draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows, need_p1);
                CK(cudaStreamSynchronize(st));
                float sl_f = 0.0f, hd_f = 0.0f;
                CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
                c_ms += (double) sl_f;
                h_ms += (double) hd_f;
                ++slots_run;
                if (s == 1) {
                    float bb_f = 0.0f;
                    CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                    bb_ms += (double) bb_f;
                }
                if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];

                if (fore_mode == 2 && s == 1) {
                    want_fork = ((double) d_p < (double) fore_fork_p1) && (eff_cap >= 1);
                    if (want_fork) {
                        max_a = std::min(eff_cap, 4); // reserve up to 3 nodes for Branch B (1+4+3 <= 8)
                        cand_a[1] = d_tok;
                        len_a = 1;
                        // Record slot-1 confidence without aborting root A_1.
                        const double emp = std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92);
                        const double p_slot = sampled ? std::max((double) d_p, emp) : (double) d_p;
                        surv_a = p_slot;
                        exp_a = p_slot;
                        continue;
                    }
                }
                if (should_stop_after_draft_slot(s, (double) d_p, surv_a, exp_a, true, sampled)) break;
                cand_a[s] = d_tok;
                len_a = s;
            }

            const int room_b_2a = std::min(kMaxVerify - 1 - len_a, std::max(0, ctx - pos0 - 1 - len_a));
            if (fore_mode == 2 && want_fork && len_a >= 1 && room_b_2a >= 1) {
                int32_t m_tok1 = 0, m_tok2 = 0;
                float m_p1 = 0.0f, m_p2 = 0.0f;
                mtp_step1(pos0, true, false, false, nullptr, fore_mtp_shortlist, &m_tok1, &m_p1, &m_tok2, &m_p2, &mtp_ms, &h_ms);
                mtp_ran = true;

                const int32_t b1 = (m_tok1 != cand_a[1]) ? m_tok1 : m_tok2;
                const float p_b1 = (m_tok1 != cand_a[1]) ? m_p1 : m_p2;
                const int max_b = std::min({eff_cap, kDfly2Gamma, room_b_2a});
                if (max_b >= 1 && b1 >= 0 && b1 != cand_a[1] && p_b1 >= fore_fork_p2) {
                    cand_b[1] = b1;
                    len_b = 1;
                    if (max_b >= 2) {
                        if (do_sp) {
                            CK(cudaMemcpyAsync(d_spec_ring + kSpecHistCap, &b1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                        }
                        if (fore_vis) {
                            CK(cudaEventRecord(ev_df_bb0, st));
                            load_tok_emb_dev(b1, d_vis_c1_emb, h_embd_pin + N);
                            df.forward_backbone(blas, st, dctx, d_anchor_emb, d_last_h, pos0, d_vis_c1_emb);
                            CK(cudaEventRecord(ev_df_bb1, st));
                            if (do_profile) {
                                CK(cudaStreamSynchronize(st));
                                float bb_f = 0.0f;
                                CK(cudaEventElapsedTime(&bb_f, ev_df_bb0, ev_df_bb1));
                                bb_ms += (double) bb_f;
                            }
                        }
                        const double p_slot1 = sampled
                            ? std::max((double) p_b1, std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92))
                            : (double) p_b1;
                        double surv_b = p_slot1, exp_b = p_slot1;
                        for (int s = 2; s <= max_b; ++s) {
                            load_tok_emb_dev(cand_b[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                            CK(cudaEventRecord(ev_df_sl0, st));
                            const float* dh = df.refine_slot(blas, st, dctx, s, d_tok_emb);
                            CK(cudaEventRecord(ev_df_sl1, st));
                            ops::rms(st, dh, m->out_norm, h, N, 1, m->eps);
                            mm_head(dhead, h, logits, 1);
                            int32_t d_tok = 0;
                            float d_p = 1.0f;
                            draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows_b);
                            CK(cudaStreamSynchronize(st));
                            float sl_f = 0.0f, hd_f = 0.0f;
                            CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                            CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_draft_head));
                            c_ms += (double) sl_f;
                            h_ms += (double) hd_f;
                            ++slots_run;
                            if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
                            if (should_stop_after_draft_slot(s, (double) d_p, surv_b, exp_b, fore_vis, sampled)) break;
                            cand_b[s] = d_tok;
                            len_b = s;
                        }
                    }
                }
            }
        }

        const int n_draft = len_a + len_b;
        total_drafted += n_draft;
        int32_t next_anchor = 0;
        int n_acc = 0;
        int win_branch = -1; // -1=miss, 0=A, 1=B
        TreePath win_path{};
        int32_t win_cand[kMaxVerify] = {};
        const bool use_tree_ver = (len_b > 0) || (len_a > 0 && fore_mode <= 1) || ((fore_mode == 2 || fore_mode == 3) && sampled && len_a > 0);

        const auto tv0 = Clock::now();
        int T_ver = 1;
        if (!use_tree_ver) {
            T_ver = 1 + len_a;
            forward_tokens(cand_a, T_ver, true, true);
            int32_t target_picks[kMaxVerify] = {};
            verify_sample_picks(cand_a, T_ver, len_a, pos0, do_sp, sampled, sp, seed, pen_tail, pen_tail_n, target_picks);
            while (n_acc < len_a && target_picks[n_acc] == cand_a[n_acc + 1]) {
                out_tokens.push_back(cand_a[n_acc + 1]);
                ++n_acc;
            }
            next_anchor = target_picks[n_acc];
            out_tokens.push_back(next_anchor);
            if (n_acc > 0) {
                win_branch = 0;
                for (int k = 0; k <= n_acc; ++k) win_cand[k] = cand_a[k];
            }
            win_path.n_kept = 1 + n_acc;
            for (int k = 0; k < win_path.n_kept; ++k) win_path.node[k] = k;
        } else {
            int32_t tree_toks[kMaxVerify] = {};
            TreeDesc td = build_fore_tree(len_a, len_b, cand_a, cand_b, anchor_tok, tree_toks);
            T_ver = td.n;
            forward_tree(tree_toks, td, true);

            if (!do_sp) {
                int32_t target_picks[kMaxVerify] = {};
                CK(cudaMemcpyAsync(target_picks, d_pick, (size_t) td.n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (len_a > 0 && target_picks[0] == cand_a[1]) {
                    win_branch = 0;
                    win_path.node[0] = 0;
                    for (int k = 0; k < len_a && target_picks[k] == cand_a[k + 1]; ++k) {
                        out_tokens.push_back(cand_a[k + 1]);
                        win_path.node[k + 1] = 1 + k;
                        ++n_acc;
                    }
                    next_anchor = target_picks[n_acc];
                    win_path.n_kept = 1 + n_acc;
                    for (int k = 0; k <= n_acc; ++k) win_cand[k] = cand_a[k];
                } else if (len_b > 0 && target_picks[0] == cand_b[1]) {
                    win_branch = 1;
                    win_path.node[0] = 0;
                    win_path.node[1] = (int32_t) td.branch_start;
                    out_tokens.push_back(cand_b[1]);
                    n_acc = 1;
                    for (int k = 1; k < len_b; ++k) {
                        const int node_prev = (int) td.branch_start + k - 1;
                        if (target_picks[node_prev] == cand_b[k + 1]) {
                            out_tokens.push_back(cand_b[k + 1]);
                            win_path.node[k + 1] = (int32_t) (td.branch_start + k);
                            ++n_acc;
                        } else {
                            break;
                        }
                    }
                    const int last_node = (int) td.branch_start + n_acc - 1;
                    next_anchor = target_picks[last_node];
                    win_path.n_kept = 1 + n_acc;
                    for (int k = 0; k <= n_acc; ++k) win_cand[k] = cand_b[k];
                } else {
                    win_branch = -1;
                    n_acc = 0;
                    next_anchor = target_picks[0];
                    win_path.node[0] = 0;
                    win_path.n_kept = 1;
                }
                out_tokens.push_back(next_anchor);
            } else if (len_b == 0 && (!sampled || fore_mode <= 1)) {
                // Single-branch in tree buffer (`1a`/`1b`): nodes 0..len_a are contiguous [0 .. len_a].
                int32_t target_picks[kMaxVerify] = {};
                verify_sample_picks(cand_a, td.n, len_a, pos0, true, sampled, sp, seed, pen_tail, pen_tail_n, target_picks);
                while (n_acc < len_a && target_picks[n_acc] == cand_a[n_acc + 1]) {
                    out_tokens.push_back(cand_a[n_acc + 1]);
                    ++n_acc;
                }
                next_anchor = target_picks[n_acc];
                out_tokens.push_back(next_anchor);
                if (n_acc > 0) {
                    win_branch = 0;
                    for (int k = 0; k <= n_acc; ++k) win_cand[k] = cand_a[k];
                }
                win_path.n_kept = 1 + n_acc;
                for (int k = 0; k < win_path.n_kept; ++k) win_path.node[k] = k;
            } else {
                // Two-stage Appendix A.5 tree verify: exact P_target root draw y_0, then coupled branch rows.
                const int V = m->vocab_size;
                const K::SamplerParams ksp_root = to_kernel_sampler(*sp, seed, (uint64_t) pos0);
                const int h_pen = ksp_root.penalty_last_n;
                if (h_pen > 0) {
                    K::penalty_rows(pen_tail, pen_tail_n, &anchor_tok, 1, h_pen, h_spec_hist_buf.data());
                    CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data(), (size_t) h_pen * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st));
                }
                K::sample_tokens(logits, 1, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen, ksp_root, d_pick, st);
                int32_t y0 = 0;
                CK(cudaMemcpyAsync(&y0, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                const bool hit_a = (len_a > 0 && y0 == cand_a[1]);
                const bool hit_b = (!hit_a && len_b > 0 && y0 == cand_b[1]);
                if (!hit_a && !hit_b) {
                    win_branch = -1;
                    n_acc = 0;
                    next_anchor = y0;
                    win_path.node[0] = 0;
                    win_path.n_kept = 1;
                    out_tokens.push_back(next_anchor);
                } else {
                    win_branch = hit_a ? 0 : 1;
                    const int win_off = hit_a ? 1 : (int) td.branch_start;
                    const int win_len = hit_a ? len_a : len_b;
                    const int32_t* br_cand = hit_a ? cand_a : cand_b;
                    const int32_t* br_qrows = hit_a ? d_spec_qrows : d_spec_qrows_b;

                    int32_t br_with_anchor[kMaxVerify + 1];
                    br_with_anchor[0] = anchor_tok;
                    for (int k = 1; k <= win_len; ++k) br_with_anchor[k] = br_cand[k];

                    const K::SamplerParams ksp_br = to_kernel_sampler(*sp, seed, (uint64_t) (pos0 + 1));
                    if (h_pen > 0) {
                        K::penalty_rows(pen_tail, pen_tail_n, br_with_anchor, 1 + win_len, h_pen, h_spec_hist_buf.data());
                        CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data() + h_pen,
                                           (size_t) win_len * h_pen * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                    }
                    const float* br_logits = logits + (size_t) win_off * V;
                    if (sampled && win_len > 1) {
                        CK(cudaMemcpyAsync(d_spec_dtok, br_cand + 2, (size_t) (win_len - 1) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st));
                        const bool ok_spec = K::sample_tokens_spec(
                            br_logits, win_len, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen,
                            ksp_br, d_spec_dtok, br_qrows + strata::core::kSpecQStride, win_len - 1,
                            d_pick + 1, st);
                        if (!ok_spec) {
                            K::sample_tokens(br_logits, win_len, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen,
                                             ksp_br, d_pick + 1, st);
                        }
                    } else {
                        K::sample_tokens(br_logits, win_len, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen,
                                         ksp_br, d_pick + 1, st);
                    }
                    int32_t br_picks[kMaxVerify] = {};
                    CK(cudaMemcpyAsync(br_picks, d_pick + 1, (size_t) win_len * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));

                    out_tokens.push_back(y0);
                    win_path.node[0] = 0;
                    win_path.node[1] = win_off;
                    n_acc = 1;
                    for (int k = 1; k < win_len; ++k) {
                        if (br_picks[k - 1] == br_cand[k + 1]) {
                            out_tokens.push_back(br_picks[k - 1]);
                            win_path.node[k + 1] = win_off + k;
                            ++n_acc;
                        } else {
                            break;
                        }
                    }
                    next_anchor = br_picks[n_acc - 1];
                    out_tokens.push_back(next_anchor);
                    win_path.n_kept = 1 + n_acc;
                    for (int k = 0; k <= n_acc; ++k) win_cand[k] = br_cand[k];
                }
            }
        }
        const auto tv1 = Clock::now();

        n_accept_out = n_acc;
        if (n_draft_out) *n_draft_out = n_draft;
        const int alpha_denom = (win_branch == 1) ? len_b : std::max(len_a, len_b);
        update_spec_alpha(sampled, alpha_denom, n_acc);
        if (len_b > 0) {
            ++fore_forks;
            if (win_branch == 0) ++fore_a_hits;
            else if (win_branch == 1) { ++fore_b_hits; fore_b_bonus_toks += n_acc; }
            else ++fore_misses;
        }

        const auto tm0 = Clock::now();
        // Gather exact target hidden states BEFORE commit overwrites d_last_h, then update MTP KV cleanly after commit.
        int mtp_kv_n = 0;
        int32_t mtp_kv_toks[kMaxVerify] = {};
        int mtp_kv_p0 = pos0;
        if (m->mtp.loaded && (fore_mode != 0 || mtp_ran)) {
            if (!mtp_ran && pos0 >= 1) {
                CK(cudaMemcpyAsync(d_mtp_h_save, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                mtp_kv_toks[0] = anchor_tok;
                for (int k = 0; k < n_acc; ++k) {
                    CK(cudaMemcpyAsync(d_mtp_h_save + (size_t) (1 + k) * N, x + (size_t) win_path.node[k] * N,
                                       (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                    mtp_kv_toks[1 + k] = win_cand[1 + k];
                }
                mtp_kv_n = 1 + n_acc;
                mtp_kv_p0 = pos0 - 1;
            } else if (mtp_ran && n_acc >= 1) {
                for (int k = 0; k < n_acc; ++k) {
                    CK(cudaMemcpyAsync(d_mtp_h_save + (size_t) k * N, x + (size_t) win_path.node[k] * N,
                                       (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                    mtp_kv_toks[k] = win_cand[1 + k];
                }
                mtp_kv_n = n_acc;
                mtp_kv_p0 = pos0;
            }
        }

        if (!use_tree_ver) {
            commit_verify(n_acc + 1);
        } else {
            commit_verify_tree(win_path);
        }
        if (mtp_kv_n > 0) {
            mtp_kv_only(mtp_kv_toks, d_mtp_h_save, mtp_kv_n, mtp_kv_p0);
        }
        if (do_profile) CK(cudaStreamSynchronize(st));
        const auto tm1 = Clock::now();

        prof_bb_ms += bb_ms;
        prof_corr_ms += c_ms;
        prof_head_ms += h_ms;
        prof_fore_mtp_ms += mtp_ms;
        const double ver_cur = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        prof_ver_ms += ver_cur;
        prof_com_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        if (T_ver >= 1 && T_ver <= kMaxVerify) ema_ver_ms[T_ver] = 0.8 * ema_ver_ms[T_ver] + 0.2 * ver_cur;
        if (bb_ms > 0.0) ema_bb_ms = 0.8 * ema_bb_ms + 0.2 * bb_ms;
        if (slots_run > 0) ema_slot_ms = 0.8 * ema_slot_ms + 0.2 * ((c_ms + h_ms) / (double) slots_run);
        ++prof_rounds;
        return next_anchor;
    }

    bool run_fore_self_test() {
        if (!qm->is_mla || !m->mtp.loaded) {
            std::fprintf(stderr, "fore-self-test: requires MLA + MTP model\n");
            return false;
        }
        const int V = m->vocab_size;
        const int N = m->n_embd;
        std::vector<float> h_refA((size_t) 5 * V), h_refB((size_t) 4 * V), h_got((size_t) 8 * V);
        std::vector<int32_t> p_ref(8), p_got(8);
        std::vector<uint8_t> ckpt(state_blob_bytes());

        auto check_logits_row = [&](const float* ref, const float* got, int row_ref, int row_got,
                                    const char* tag, double max_tol) -> bool {
            const float* r = ref + (size_t) row_ref * V;
            const float* g = got + (size_t) row_got * V;
            double mx = 0.0;
            int ar = 0, ag = 0;
            float vr = r[0], vg = g[0];
            for (int v = 0; v < V; ++v) {
                const double d = std::fabs((double) r[v] - (double) g[v]);
                if (d > mx) mx = d;
                if (r[v] > vr) { vr = r[v]; ar = v; }
                if (g[v] > vg) { vg = g[v]; ag = v; }
            }
            if (ar != ag || mx > max_tol) {
                std::fprintf(stderr, "fore-self-test FAIL [%s] row(%d vs %d): argmax=%d vs %d max_diff=%.6f (tol=%.6f)\n",
                             tag, row_ref, row_got, ar, ag, mx, max_tol);
                return false;
            }
            return true;
        };

        const int32_t cand_a[5] = {9707, 320, 499, 1024, 2048};
        const int32_t cand_b[4] = {9707, 456, 789, 1357};
        const int bases[2] = {64, 2046};

        for (int b_idx = 0; b_idx < 2; ++b_idx) {
            const int base_pos = bases[b_idx];
            reset();
            std::vector<int32_t> p((size_t) base_pos);
            for (int i = 0; i < base_pos; ++i) p[(size_t) i] = 1000 + (i % 199);
            int32_t cur_tok = prefill(p.data(), base_pos, 0);

            for (int ph = 0; ph < 4; ++ph) {
                const int pos0 = pos;
                save_state_blob(ckpt.data(), pos0);

                // G2a: 5-node linear tree vs 5-tok linear forward_tokens
                int32_t toks5[5] = {cur_tok, cand_a[1], cand_a[2], cand_a[3], cand_a[4]};
                forward_tokens(toks5, 5, true, true);
                CK(cudaMemcpyAsync(h_refA.data(), logits, (size_t) 5 * V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(p_ref.data(), d_pick, (size_t) 5 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                int32_t tree5_toks[kMaxVerify] = {};
                TreeDesc td5 = build_fore_tree(4, 0, toks5, cand_b, cur_tok, tree5_toks);
                forward_tree(tree5_toks, td5, true);
                CK(cudaMemcpyAsync(h_got.data(), logits, (size_t) 5 * V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(p_got.data(), d_pick, (size_t) 5 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                for (int r = 0; r < 5; ++r) {
                    if (p_ref[r] != p_got[r] || !check_logits_row(h_refA.data(), h_got.data(), r, r, "G2a", 0.05)) {
                        return false;
                    }
                }

                // G2b: 8-node A/B tree vs linear A & linear B + swapped B/A order symmetry
                int32_t toks4[4] = {cur_tok, cand_b[1], cand_b[2], cand_b[3]};
                forward_tokens(toks4, 4, true, true);
                CK(cudaMemcpyAsync(h_refB.data(), logits, (size_t) 4 * V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                int32_t toksAB[kMaxVerify] = {};
                TreeDesc tdAB = build_fore_tree(4, 3, toks5, toks4, cur_tok, toksAB);
                forward_tree(toksAB, tdAB, true);
                CK(cudaMemcpyAsync(h_got.data(), logits, (size_t) 8 * V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                for (int r = 0; r < 5; ++r) {
                    if (!check_logits_row(h_refA.data(), h_got.data(), r, r, "G2b-A", 0.05)) return false;
                }
                if (!check_logits_row(h_refB.data(), h_got.data(), 0, 0, "G2b-B0", 0.05)) return false;
                for (int r = 1; r < 4; ++r) {
                    if (!check_logits_row(h_refB.data(), h_got.data(), r, 4 + r, "G2b-B", 0.05)) return false;
                }

                std::vector<float> h_ba((size_t) 8 * V);
                int32_t toksBA[kMaxVerify] = {};
                TreeDesc tdBA = build_fore_tree(3, 4, toks4, toks5, cur_tok, toksBA);
                forward_tree(toksBA, tdBA, true);
                CK(cudaMemcpyAsync(h_ba.data(), logits, (size_t) 8 * V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                for (int r = 0; r < 4; ++r) {
                    const int ab_idx = (r == 0) ? 0 : (4 + r);
                    if (!check_logits_row(h_got.data(), h_ba.data(), ab_idx, r, "G2b-swapB", 0.05)) return false;
                }
                for (int r = 1; r < 5; ++r) {
                    if (!check_logits_row(h_got.data(), h_ba.data(), r, 3 + r, "G2b-swapA", 0.05)) return false;
                }

                // G2c: Branch B commit ({0, 5, 6}, 3 toks) vs plain sequential decode_one x 3 + 16 plain steps + MTP-1
                restore_state_blob(ckpt.data(), pos0);
                TreeDesc tdB = tdAB;
                forward_tree(toksAB, tdB, true);
                // Stage d_mtp_h_save for committed [cur_tok, B1, B2] BEFORE commit overwrites d_last_h
                CK(cudaMemcpyAsync(d_mtp_h_save, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(d_mtp_h_save + N, x + 0, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(d_mtp_h_save + 2 * N, x + (size_t) 5 * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                TreePath pathB = {{0, 5, 6, 0, 0, 0, 0, 0}, 3};
                commit_verify_tree(pathB);
                int32_t b_seq[3] = {cur_tok, cand_b[1], cand_b[2]};
                mtp_kv_only(b_seq, d_mtp_h_save, 3, pos0 - 1);

                int32_t probe_tok = 9707;
                wait_embd_dma();
                m->dequant_embd(probe_tok, h_embd_pin);
                CK(cudaMemcpyAsync(d_anchor_emb, h_embd_pin, (size_t) N * 4, cudaMemcpyHostToDevice, st));
                mark_embd_dma();
                int32_t tree_m1 = 0, tree_m2 = 0;
                mtp_step1(pos, true, false, false, nullptr, fore_mtp_shortlist, &tree_m1, nullptr, &tree_m2, nullptr);
                std::vector<int32_t> tree16(16);
                std::vector<float> tree_l0((size_t) V);
                int32_t tcur = probe_tok;
                for (int s = 0; s < 16; ++s) {
                    tcur = decode_one(tcur);
                    if (s == 0) {
                        CK(cudaMemcpyAsync(tree_l0.data(), logits, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
                        CK(cudaStreamSynchronize(st));
                    }
                    tree16[(size_t) s] = tcur;
                }

                // Plain reference from the same checkpoint
                restore_state_blob(ckpt.data(), pos0);
                CK(cudaMemcpyAsync(d_mtp_h_save, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                decode_one(cur_tok);
                CK(cudaMemcpyAsync(d_mtp_h_save + N, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                decode_one(cand_b[1]);
                CK(cudaMemcpyAsync(d_mtp_h_save + 2 * N, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                decode_one(cand_b[2]);
                mtp_kv_only(b_seq, d_mtp_h_save, 3, pos0 - 1);

                wait_embd_dma();
                m->dequant_embd(probe_tok, h_embd_pin);
                CK(cudaMemcpyAsync(d_anchor_emb, h_embd_pin, (size_t) N * 4, cudaMemcpyHostToDevice, st));
                mark_embd_dma();
                int32_t ref_m1 = 0, ref_m2 = 0;
                mtp_step1(pos, true, false, false, nullptr, fore_mtp_shortlist, &ref_m1, nullptr, &ref_m2, nullptr);
                std::vector<int32_t> ref16(16);
                std::vector<float> ref_l0((size_t) V);
                tcur = probe_tok;
                for (int s = 0; s < 16; ++s) {
                    tcur = decode_one(tcur);
                    if (s == 0) {
                        CK(cudaMemcpyAsync(ref_l0.data(), logits, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
                        CK(cudaStreamSynchronize(st));
                    }
                    ref16[(size_t) s] = tcur;
                }
                if (!check_logits_row(ref_l0.data(), tree_l0.data(), 0, 0, "G2c-l0", 0.05)) return false;
                for (int s = 0; s < 16; ++s) {
                    if (ref16[(size_t) s] != tree16[(size_t) s]) {
                        std::fprintf(stderr, "fore-self-test FAIL [G2c-16] pos0=%d step=%d ref=%d vs tree=%d\n",
                                     pos0, s, ref16[(size_t) s], tree16[(size_t) s]);
                        return false;
                    }
                }
                if (ref_m1 != tree_m1 || ref_m2 != tree_m2) {
                    std::fprintf(stderr, "fore-self-test FAIL [G2c-mtp] pos0=%d ref=(%d,%d) tree=(%d,%d)\n",
                                 pos0, ref_m1, ref_m2, tree_m1, tree_m2);
                    return false;
                }

                // Restore checkpoint and advance 1 token to next phase pos0 + 1
                restore_state_blob(ckpt.data(), pos0);
                CK(cudaMemcpyAsync(d_mtp_h_save, d_last_h, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                const int32_t adv_next = decode_one(cur_tok);
                mtp_kv_only(&cur_tok, d_mtp_h_save, 1, pos0 - 1);
                cur_tok = adv_next;
                std::printf("PASS pos0=%d (mod4=%d long=%d): G2a=5/5 G2b=8/8+swap G2c=16/16+mtp(%d,%d)\n",
                            pos0, pos0 % 4, ((pos0 + 4) / kQsaBlock > kQsaTopBlocks) ? 1 : 0, tree_m1, tree_m2);
            }
        }
        std::printf("FORE_SELF_TEST PASS (all 8 phases across pos 64..67 & 2046..2049)\n");
        return true;
    }
};

// ---- the DFly2 drafter's context: the KV cache of the paired layers at the blocks the target's indexer picked for the last accepted row

/// Over the FP16 KV cache.
class Fp16Context : public DFly2Context {
public:
    explicit Fp16Context(Engine& engine) : e(engine) {
        const size_t rows = (size_t) kDfly2BlockLen * e.m->n_head * kQsaAttnSplits;
        pacc = (float*) e.dalloc(rows * e.m->head_dim * 4);
        pm = (float*) e.dalloc(rows * 4);
        pl = (float*) e.dalloc(rows * 4);
        d_nsel = (int32_t*) e.dalloc(kDfly2PairedLayers * sizeof(int32_t));
    }
    void begin(cudaStream_t st, int) override {
        CK(cudaMemcpyAsync(d_nsel, e.snap_n_sel, kDfly2PairedLayers * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }
    bool block_capturable() const override { return true; }
    bool slot_capturable() const override { return true; }
    void block_attn(cublasHandle_t, cudaStream_t st, int i, const int32_t* d_anchor, const float* q, const float* gate,
                    const float* k_blk, const float* v_blk, int B, float scale, float* att) override {
        const int H = e.m->n_head, HKV = e.m->n_head_kv, HD = e.m->head_dim, s = Engine::kPairedSlot0 + i;
        k_dfly2_block_attn_part_f16<<<dim3(kQsaAttnSplits, H * B), HD, 0, st>>>(
            q, e.kc[s], e.vc[s], e.snap_top_blocks[i], 0, 0,
            k_blk, v_blk, B, pacc, pm, pl, H, HKV, e.ctx, scale, d_nsel + i, d_anchor);
        k_qsa_sparse_attn_merge_f16<<<H * B, HD, 0, st>>>(pacc, pm, pl, gate, att);
    }
    void slot_attn(cublasHandle_t, cudaStream_t st, int slot, const int32_t* d_anchor, const float* q, const float* k_pre,
                   const float* v_pre, const float* gate_lin, const float* gate_bias, int max_slots, float scale, float* att) override {
        const int H = e.m->n_head, HKV = e.m->n_head_kv, HD = e.m->head_dim;
        const int i = kDfly2PairedLayers - 1, s = Engine::kPairedSlot0 + i;
        k_dfly2_corr_ctx_part_f16<<<dim3(kQsaAttnSplits, H), HD, 0, st>>>(
            q, e.kc[s], e.vc[s], e.snap_top_blocks[i], 0, 0,
            pacc, pm, pl, H, HKV, e.ctx, scale, d_nsel + i, d_anchor);
        k_dfly2_corr_merge_pre<<<H, HD, 0, st>>>(
            pacc, pm, pl, q, k_pre, v_pre, gate_lin, gate_bias, max_slots, slot, H, HKV, scale, att);
    }

private:
    Engine& e;
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;
    int32_t* d_nsel = nullptr;
};

/// Over the latent KV cache (Milestone 14-3: Split-K Shared-KV WMMA, CUDA Graph accelerated).
class LatentContext : public DFly2Context {
public:
    explicit LatentContext(Engine& engine) : e(engine) {
        const size_t B = kDfly2BlockLen, H = (size_t) e.m->n_head, HD = (size_t) e.m->head_dim, n_rot = (size_t) e.m->n_rot;
        const size_t max_rank = (size_t) (e.qm->mla_max_rank > 0 ? e.qm->mla_max_rank : kMlaRank);
        const size_t splits = (size_t) std::max(kQsaAttnSplits, kMlaDecSplits);
        pm = (float*) e.dalloc(B * H * splits * 4);
        pl = (float*) e.dalloc(B * H * splits * 4);
        q_rope = (float*) e.dalloc(B * H * n_rot * 4);
        q_nope_f16 = (__half*) e.dalloc(B * H * (HD - n_rot) * 2);
        q_lat = (float*) e.dalloc(B * H * max_rank * 4);
        pacc = (float*) e.dalloc(B * H * splits * max_rank * 4);
        out_lat_f16 = (__half*) e.dalloc(B * H * max_rank * 2);
        lse = (float*) e.dalloc(B * H * 4);
        ctx_f32 = (float*) e.dalloc(B * H * HD * 4);
        d_nsel = (int32_t*) e.dalloc(kDfly2PairedLayers * sizeof(int32_t));
        preconfigure_mla_wmma_kernels();
        for (int i = 0; i < kDfly2PairedLayers; ++i) block_wmma = block_wmma && wmma(i);
    }
    void begin(cudaStream_t st, int anchor_pos) override {
        anchor = anchor_pos;
        CK(cudaMemcpyAsync(d_nsel, e.snap_n_sel, kDfly2PairedLayers * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }
    bool block_capturable() const override { return block_wmma; }
    bool slot_capturable() const override { return wmma(kDfly2PairedLayers - 1); }
    void block_attn(cublasHandle_t blas, cudaStream_t st, int i, const int32_t* d_anchor, const float* q, const float* gate,
                    const float* k_blk, const float* v_blk, int B, float scale, float* att) override {
        const int H = e.m->n_head, HKV = e.m->n_head_kv, HD = e.m->head_dim;
        context(blas, st, i, d_anchor, q, B, scale, block_wmma, lse);
        // 2-part LSE merge with k_blk/v_blk
        k_dfly2_mla_lse_merge_blk_gate<<<dim3(H, B), HD, 0, st>>>(
            ctx_f32, lse, q, k_blk, v_blk, gate, att, H, HKV, B, scale);
    }
    void slot_attn(cublasHandle_t blas, cudaStream_t st, int slot, const int32_t* d_anchor, const float* q, const float* k_pre,
                   const float* v_pre, const float* gate_lin, const float* gate_bias, int max_slots, float scale, float* att) override {
        const int H = e.m->n_head, HKV = e.m->n_head_kv, HD = e.m->head_dim;
        context(blas, st, kDfly2PairedLayers - 1, d_anchor, q, 1, scale, slot_capturable(), nullptr);
        // independent softmax over the prefix 0..slot + tanh gate add
        k_dfly2_mla_corr_add_pre<<<H, HD, 0, st>>>(
            ctx_f32, q, k_pre, v_pre, gate_lin, gate_bias, max_slots, slot, H, HKV, scale, att);
    }

private:
    const AttnLayer& layer(int i) const { return e.qm->attn[(size_t) (Engine::kPairedSlot0 + i)]; }
    bool wmma(int i) const { return !scalar_sparse() && e.m->n_head == 24 && e.m->n_head_kv == 4 && wmma_rank(layer(i).mla_rank); }

    /// ctx_f32 [HKV, G*B, HD] = the context-only attention of q [B, H, HD] over paired layer i, and its log-sum-exp.
    void context(cublasHandle_t blas, cudaStream_t st, int i, const int32_t* d_anchor, const float* q, int B, float scale, bool use_wmma,
                 float* lse_out) {
        const int H = e.m->n_head, HKV = e.m->n_head_kv, HD = e.m->head_dim, n_rot = e.m->n_rot, s = Engine::kPairedSlot0 + i;
        const int G = H / HKV, nope_dim = HD - n_rot;
        const AttnLayer& A = layer(i);
        const int R = A.mla_rank;
        const float one = 1.0f, zero = 0.0f;
        // 1. Pack Q -> Absorb via target w_kb
        k_dfly2_mla_pack_q<<<dim3(H, B), HD, 0, st>>>(q, q_rope, q_nope_f16, H, HKV, HD, n_rot, B);
        if ((nope_dim & 1) == 0) {
            k_mla_small_bmm<false><<<dim3(rows8(R), G * B, HKV), 256, 0, st>>>(A.w_kb_f16, q_nope_f16, q_lat, R, nope_dim, G * B);
        } else {
            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, R, G * B, nope_dim,
                &one, A.w_kb_f16, CUDA_R_16F, nope_dim, (long long) R * nope_dim,
                q_nope_f16, CUDA_R_16F, nope_dim, (long long) (G * B) * nope_dim,
                &zero, q_lat, CUDA_R_32F, R, (long long) (G * B) * R,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        // 2. Context-only Split-K MLA attention -> out_lat + lse
        if (use_wmma) {
            launch_qsa_mla_decode_splitk_wmma<true>(
                q_rope, q_lat, e.mla_c_kv[s], e.mla_k_rope[s], e.mla_k_inv_rms[s],
                e.snap_top_blocks[i], d_nsel + i, pacc, pm, pl, d_anchor,
                B, e.ctx, kQsaTopBlocks, scale, e.mla_kv_q8, e.mla_krope_q8, R, st);
            k_qsa_mla_splitk_merge_lse<<<H * B, R, 0, st>>>(pacc, pm, pl, out_lat_f16, lse_out, H, HKV, B, R);
        } else {
            k_dfly2_mla_ctx_part<<<dim3(kQsaAttnSplits, H * B), R, 0, st>>>(
                q_rope, q_lat, e.mla_c_kv[s], e.mla_k_rope[s], e.mla_k_inv_rms[s],
                e.snap_top_blocks[i], e.snap_n_sel[i], anchor, B, pacc, pm, pl, H, HKV, e.ctx, scale, e.mla_kv_q8, e.mla_krope_q8, R);
            k_dfly2_mla_ctx_merge_lse<<<H * B, R, 0, st>>>(pacc, pm, pl, out_lat_f16, lse_out, H, HKV, B, R);
        }
        // 3. Reconstruct the 256-dim context values via target w_vb
        if ((R & 1) == 0) {
            k_mla_small_bmm<false><<<dim3(rows8(HD), G * B, HKV), 256, 0, st>>>(A.w_vb_f16, out_lat_f16, ctx_f32, HD, R, G * B);
        } else {
            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, HD, G * B, R,
                &one, A.w_vb_f16, CUDA_R_16F, R, (long long) HD * R,
                out_lat_f16, CUDA_R_16F, R, (long long) (G * B) * R,
                &zero, ctx_f32, CUDA_R_32F, HD, (long long) (G * B) * HD,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    Engine& e;
    bool block_wmma = true;
    int anchor = 0;
    float *q_rope = nullptr, *q_lat = nullptr, *pacc = nullptr, *pm = nullptr, *pl = nullptr, *lse = nullptr, *ctx_f32 = nullptr;
    __half *q_nope_f16 = nullptr, *out_lat_f16 = nullptr;
    int32_t* d_nsel = nullptr;
};

// ---- the program

int run(int argc, char** argv) {
    set_prog("strata-qsa27b");
    RunOptions o;
    strata::adapters::LoopOptions loop;
    std::string dfly2_path;
    int dfly2_qmode = 0; // 0=FP16, 8=Q8_0, 2=Q4_0, 12=Q4_K
    bool use_fore = false, fore_vis = false, fore_mtp_shortlist = false, fore_self_test = false;
    int fore_mode = 2; // 0=1a, 1=1b, 2=2a, 3=2a-mtp
    float fore_fork_p1 = 0.65f, fore_fork_p2 = 0.15f;
    bool mla_kv_q8 = false, mla_krope_q8 = true, mla_2p_mixed = false;
    int mla_2p_gen = 0;

    Args args(argc, argv);
    std::string a;
    while (args.next(a)) {
        if (parse_common_option(a, args, o) || loop.parse(a, args)) continue;
        if (a == "--dfly2") dfly2_path = args.value();
        else if (a == "--dfly2-q8") dfly2_qmode = 8;
        else if (a == "--dfly2-q4") dfly2_qmode = 2;
        else if (a == "--dfly2-q4k") dfly2_qmode = 12;
        else if (a == "--mla-kv-q8") mla_kv_q8 = true;
        else if (a == "--mla-krope-q8") mla_krope_q8 = true;
        else if (a == "--mla-krope-fp16") mla_krope_q8 = false;
        else if (a == "--mla-2p-gen") mla_2p_gen = args.value_int();
        else if (a == "--mla-2p-mixed") mla_2p_mixed = true;
        else if (a == "--fore") use_fore = true;
        else if (a == "--fore-mode") {
            use_fore = true;
            const std::string fm = args.value();
            if (fm == "1a" || fm == "0") fore_mode = 0;
            else if (fm == "1b" || fm == "1") fore_mode = 1;
            else if (fm == "2a" || fm == "2") fore_mode = 2;
            else if (fm == "2a-mtp" || fm == "3") fore_mode = 3;
            else { std::fprintf(stderr, "%s: invalid --fore-mode %s (use 1a|1b|2a|2a-mtp)\n", prog(), fm.c_str()); return 2; }
        }
        else if (a == "--fore-vis") { use_fore = true; fore_vis = true; }
        else if (a == "--fore-mtp-shortlist") { use_fore = true; fore_mtp_shortlist = true; }
        else if (a == "--fore-fork-p1") { use_fore = true; fore_fork_p1 = args.value_float(); }
        else if (a == "--fore-fork-p2") { use_fore = true; fore_fork_p2 = args.value_float(); }
        else if (a == "--fore-self-test") { use_fore = true; fore_self_test = true; }
    }
    if (o.help) {
        std::printf("Usage: strata-qsa27b -m <model.gguf> [--dfly2 <best.safetensors>] [--tokens 1,2,3] [-n 32] [--ctx 32768]\n");
        return 0;
    }
    if (o.model_path.empty()) {
        std::fprintf(stderr, "%s: -m <model.gguf> required\n", prog());
        return 2;
    }
    if (use_fore) o.use_mtp = true;
    o.load.want_mtp = o.use_mtp;

    // what the file is, before any GPU allocation (docs/MODEL_ADDITION_RULES.md, rule 1)
    strata::ModelFamily fam;
    strata::ModelVariant variant;
    std::string err;
    if (strata::classify_model(o.model_path, fam, variant, err) != strata::ModelCheck::Identified) {
        std::fprintf(stderr, "%s: %s\n", prog(), err.c_str());
        return 2;
    }
    if (variant != strata::ModelVariant::Qwen35Qsa && variant != strata::ModelVariant::Qwen35QsaMla) {
        std::fprintf(stderr, "%s: %s holds %s; this program runs %s and %s only (use `strata`%s)\n", prog(), o.model_path.c_str(),
                     fam == strata::ModelFamily::Qwen35 ? strata::model_variant_title(variant) : strata::model_family_title(fam),
                     strata::model_variant_title(strata::ModelVariant::Qwen35Qsa), strata::model_variant_title(strata::ModelVariant::Qwen35QsaMla),
                     variant == strata::ModelVariant::Qwen35Dense ? " or strata-qwen27b" : "");
        return 2;
    }
    Model model;
    model.is_mla = (variant == strata::ModelVariant::Qwen35QsaMla);
    if (use_fore && variant != strata::ModelVariant::Qwen35QsaMla) {
        std::fprintf(stderr, "%s: --fore requires a QSA-MLA model\n", prog());
        return 2;
    }
    if ((mla_2p_gen > 0 || mla_2p_mixed) && variant != strata::ModelVariant::Qwen35QsaMla) {
        std::fprintf(stderr, "%s: --mla-2p-gen / --mla-2p-mixed require a QSA-MLA model\n", prog());
        return 2;
    }
    if (mla_2p_gen < 0) {
        std::fprintf(stderr, "%s: invalid --mla-2p-gen %d\n", prog(), mla_2p_gen);
        return 2;
    }
    if (mla_2p_mixed && mla_2p_gen == 0) mla_2p_gen = std::min(o.ctx, 65536);
    if (mla_2p_gen > 0) mla_2p_gen = std::min(o.ctx, ((mla_2p_gen + 3) / 4) * 4);
    err = loop.check_files();
    if (err.empty() && !dfly2_path.empty() && !std::ifstream(dfly2_path, std::ios::binary)) err = "cannot open " + dfly2_path;
    if (!err.empty()) {
        std::fprintf(stderr, "%s: %s\n", prog(), err.c_str());
        return 2;
    }
    if (!model.open(o.model_path, err) || !model.check_shape(err) ||
        !model.load(o.load, [&](WeightVisitor& v) { model.visit_attn(v); }, err)) {
        std::fprintf(stderr, "%s: load failed: %s\n", prog(), err.c_str());
        return 2;
    }

    strata::adapters::LoopedPlan looped;
    Engine eng(model);
    if (!looped.attach(eng, model, loop, err)) {
        std::fprintf(stderr, "%s: loop adapter load failed: %s\n", prog(), err.c_str());
        return 1;
    }
    if (eng.multi_pass() && variant == strata::ModelVariant::Qwen35QsaMla) {
        std::fprintf(stderr, "%s: info: MLA enabled with --loop-adapter (k_rope=%s, v_proj=skipped)\n",
                     prog(), loop.transfer_k_rope ? "B-kr(no-L51)" : "skipped");
    }
    if ((mla_2p_gen > 0 || mla_2p_mixed) && (!eng.multi_pass() || !eng.single_pass_prefill)) {
        std::fprintf(stderr, "%s: --mla-2p-gen / --mla-2p-mixed require --loop-adapter (T>=2) and --loop-skip-prefill\n", prog());
        return 2;
    }
    apply_options(o, eng);
    eng.mla_kv_q8 = mla_kv_q8;
    eng.mla_krope_q8 = mla_krope_q8;
    eng.mla_2p_gen = mla_2p_gen;
    eng.mla_2p_mixed = mla_2p_mixed;
    eng.fore_mode = fore_mode;
    eng.fore_vis = fore_vis;
    eng.fore_mtp_shortlist = fore_mtp_shortlist;
    eng.fore_fork_p1 = fore_fork_p1;
    eng.fore_fork_p2 = fore_fork_p2;
    int chunk = o.chunk;
    if (!o.chunk_explicit && o.ctx >= 524288 && chunk > 512) {
        std::fprintf(stderr, "%s: auto-clamping --chunk %d -> 512 for ctx=%d\n", prog(), chunk, o.ctx);
        chunk = 512;
    }
    if (!eng.init(model, o.ctx, chunk)) {
        std::fprintf(stderr, "%s: engine init failed\n", prog());
        return 1;
    }

    DFly2Drafter dfly2;
    if (!dfly2_path.empty()) {
        if (o.do_profile_detail) dfly2.use_graph = false;
        if (!dfly2.load(dfly2_path, err, dfly2_qmode)) {
            std::fprintf(stderr, "%s: dfly2 load failed: %s\n", prog(), err.c_str());
            return 1;
        }
        if (model.is_mla) eng.dfly2_ctx = std::make_unique<LatentContext>(eng);
        else              eng.dfly2_ctx = std::make_unique<Fp16Context>(eng);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "%s: post-dfly2 VRAM free = %.2f GiB (%.1f MiB)\n", prog(),
                     (double) free_b / (1024.0 * 1024.0 * 1024.0), (double) free_b / (1024.0 * 1024.0));
    }
    if (fore_self_test) return eng.run_fore_self_test() ? 0 : 1;
    if (o.bench_pp > 0 || o.bench_tg > 0) return run_bench(eng, o);

    // the speculative decoder: FoRE, the MTP block, DFly2, or none
    SpecMode spec;
    const SpecMode* mode = nullptr;
    if (use_fore && model.mtp.loaded && dfly2.loaded) {
        static const char* const kModes[] = {"1a", "1b", "2a", "2a-mtp"};
        spec.label = std::string("FoRE(") + kModes[fore_mode] + (fore_vis ? "+vis" : "") + ")";
        spec.plain_feeds_mtp = (fore_mode != 0);
        spec.round = [&](int32_t anchor, std::vector<int32_t>& out, int& n_acc, int* n_dr, const SampleParams* sp, uint64_t seed,
                         const int32_t* pt, int64_t pn, int cap) {
            return eng.fore_round(dfly2, anchor, out, n_acc, n_dr, sp, seed, pt, pn, cap);
        };
        spec.cli_cap = [&](int remaining) { return std::min(std::max(0, eng.ctx - eng.pos - 1), std::max(0, remaining - 1)); };
        spec.cli_profile = [&] {
            const double R = (double) eng.prof_rounds;
            std::fprintf(stderr,
                         "PROFILE/%s-round: bb=%.2f ms | mtp1=%.2f ms | corr=%.2f ms | head=%.2f ms | verify=%.2f ms | commit=%.2f ms | sum=%.2f ms\n",
                         spec.label.c_str(), eng.prof_bb_ms/R, eng.prof_fore_mtp_ms/R, eng.prof_corr_ms/R, eng.prof_head_ms/R,
                         eng.prof_ver_ms/R, eng.prof_com_ms/R,
                         (eng.prof_bb_ms + eng.prof_fore_mtp_ms + eng.prof_corr_ms + eng.prof_head_ms + eng.prof_ver_ms + eng.prof_com_ms)/R);
        };
        spec.cli_suffix = [&] {
            char buf[160];
            std::snprintf(buf, sizeof buf, " forks=%d a_hits=%d b_hits=%d misses=%d b_bonus=%d",
                          eng.fore_forks, eng.fore_a_hits, eng.fore_b_hits, eng.fore_misses, eng.fore_b_bonus_toks);
            return std::string(buf);
        };
        mode = &spec;
    } else if (o.use_mtp && model.mtp.loaded) {
        spec = mtp_mode(eng);
        mode = &spec;
    } else if (dfly2.loaded) {
        spec.label = "DFly2";
        spec.round = [&](int32_t anchor, std::vector<int32_t>& out, int& n_acc, int* n_dr, const SampleParams* sp, uint64_t seed,
                         const int32_t* pt, int64_t pn, int cap) {
            return eng.dfly2_round(dfly2, anchor, out, n_acc, n_dr, sp, seed, pt, pn, cap);
        };
        spec.cli_profile = [&] {
            const double R = (double) eng.prof_rounds;
            std::fprintf(stderr, "PROFILE/round: backbone=%.2f ms | corr(5x)=%.2f ms | draft_head(5x)=%.2f ms | verify(T=6)=%.2f ms | commit=%.2f ms | sum=%.2f ms\n",
                         eng.prof_bb_ms/R, eng.prof_corr_ms/R, eng.prof_head_ms/R, eng.prof_ver_ms/R, eng.prof_com_ms/R,
                         (eng.prof_bb_ms + eng.prof_corr_ms + eng.prof_head_ms + eng.prof_ver_ms + eng.prof_com_ms)/R);
        };
        mode = &spec;
    }
    if (o.serve) {
        char info[160];
        std::snprintf(info, sizeof info, "INFO engine=0.2.17-qsa27b-mla context=%d kv=%s kv_resident=%d",
                      o.ctx, mla_kv_q8 ? "int8" : "int4", o.ctx);
        return run_serve(eng, mode, info);
    }
    return run_cli(eng, mode, o);
}

}  // namespace strata::qsa27b

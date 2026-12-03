// src/qwen35_common/qwen35_trunk.cu - the qwen35 trunk engine (see qwen35_trunk.hpp).  The one translation unit that holds the trunk's
// device kernels.
#include "qwen35_trunk.hpp"

#include "qwen35_common_kernels.cuh"
#include "qwen35_hmma.cuh"
#include "qwen35_ops.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <csignal>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::qwen35_common {

namespace K = strata::kernels;
#define CK(x) QWEN35_CK(x)

// ---- launchers for other translation units

namespace ops {

void rms(cudaStream_t st, const float* x, const float* w, float* y, int n, int rows, float eps) {
    k_rms<<<rows, kThreads, 0, st>>>(x, w, y, n, eps);
}
void add_rms(cudaStream_t st, float* x, const float* y, const float* w, float* h, int n, int rows, float eps) {
    k_add_rms<<<rows, kThreads, 0, st>>>(x, y, w, h, n, eps);
}
void add(cudaStream_t st, float* x, const float* y, int64_t n) {
    k_add<<<grid1(n), kThreads, 0, st>>>(x, y, n);
}
void add_gated(cudaStream_t st, float* dst, const float* base, const float* gate, const float* delta, int n) {
    k_add_gated<<<grid1(n), kThreads, 0, st>>>(dst, base, gate, delta, n);
}
void swiglu(cudaStream_t st, const float* g, const float* u, float* h, int64_t n) {
    k_swiglu<<<grid1(n), kThreads, 0, st>>>(g, u, h, n);
}
void to_f16(cudaStream_t st, const float* x, __half* y, int64_t n) {
    k_to_f16<<<grid1(n), kThreads, 0, st>>>(x, y, n);
}
void gemv_f32(cudaStream_t st, const float* W, const float* x, float* y, int n_in, int n_out, int rows) {
    k_gemv_f32<<<dim3(rows8(n_out), rows), kThreads, 0, st>>>(W, x, y, n_in, n_out);
}
void attn_prep_f16(cudaStream_t st, const float* qg, const float* kx, const float* vx, const float* q_norm, const float* k_norm,
                   float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot, const int32_t* d_pos,
                   int T, int ctx, float rope_base, float eps) {
    k_attn_prep_f16<<<dim3(H + HKV, T), kThreads, 0, st>>>(
        qg, kx, vx, q_norm, k_norm, q, gate, kc, vc, H, HKV, HD, n_rot, d_pos, ctx, rope_base, eps, true);
}
void log_softmax_f32(cudaStream_t st, const float* logits, float* logp, int32_t* top1_out, int rows, int vocab) {
    k_log_softmax_f32<<<rows, kThreads, 0, st>>>(logits, logp, top1_out, vocab);
}
void eval_kl_f32(cudaStream_t st, const float* lp_t, const float* lp_s, const int32_t* targets, int rows, int vocab,
                 int special_id, float* out_metrics) {
    k_eval_kl_f32<<<rows, kThreads, 0, st>>>(lp_t, lp_s, targets, vocab, special_id, out_metrics);
}

}  // namespace ops

// ---- setup

void* TrunkEngine::dalloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

bool TrunkEngine::init(const TrunkModel& model, int max_ctx, int chunk) {
    m = &model;
    ctx = max_ctx;
    max_chunk = chunk;
    if (ctx < 2 || max_chunk < 1) {
        std::fprintf(stderr, "%s: --ctx %d / --chunk %d are too small\n", prog(), ctx, max_chunk);
        return false;
    }

    CK(cudaStreamCreate(&st));
    CK(cudaStreamCreateWithFlags(&st_gdn, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_ver_done, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_gdn_done, cudaEventDisableTiming));
    CK(cudaEventCreate(&ev_draft_head));
    CK(cudaEventCreateWithFlags(&ev_embd_dma, cudaEventDisableTiming));
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return false;
    cublasSetStream(blas, st);
    std::string gerr;
    const int64_t gemm_elems = (int64_t) m->n_ff * m->n_embd;
    gemm_scratch_elems = gemm_elems;
    if (!gemm.init(st, gemm_elems, gerr)) {
        std::fprintf(stderr, "%s: gemm.init failed: %s\n", prog(), gerr.c_str());
        return false;
    }

    const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
    const int C = m->ssm_conv_channels, HV = m->ssm_v_heads, Sdim = m->ssm_state_size;
    const int T = std::max(max_chunk, kMaxVerify);

    const int n_gdn_slots = gdn_slots();
    S.resize((size_t) n_gdn_slots);
    conv.resize((size_t) n_gdn_slots);
    v_qkv.resize((size_t) n_gdn_slots);
    v_hc.resize((size_t) n_gdn_slots);
    v_alpha.resize((size_t) n_gdn_slots);
    v_beta.resize((size_t) n_gdn_slots);
    for (int i = 0; i < n_gdn_slots; ++i) {
        S[i] = (uint16_t*) dalloc((size_t) Sdim * HV * Sdim * 2);
        conv[i] = (float*) dalloc((size_t) C * 3 * 4);
        v_qkv[i] = (float*) dalloc((size_t) kMaxVerify * C * 4);
        v_hc[i] = (float*) dalloc((size_t) kMaxVerify * C * 4);
        v_alpha[i] = (float*) dalloc((size_t) kMaxVerify * HV * 4);
        v_beta[i] = (float*) dalloc((size_t) kMaxVerify * HV * 4);
    }

    d_pos = (int32_t*) dalloc(sizeof(int32_t));
    d_last_h = (float*) dalloc((size_t) N * 4);
    d_anchor_emb = (float*) dalloc((size_t) N * 4);
    d_tree_desc = (TreeDesc*) dalloc(sizeof(TreeDesc));

    x = (float*) dalloc((size_t) T * N * 4);
    h = (float*) dalloc((size_t) T * N * 4);
    y = (float*) dalloc((size_t) T * N * 4);

    qkv = (float*) dalloc((size_t) T * C * 4);
    hc = (float*) dalloc((size_t) T * C * 4);
    z = (float*) dalloc((size_t) T * HV * Sdim * 4);
    alpha = (float*) dalloc((size_t) T * HV * 4);
    beta = (float*) dalloc((size_t) T * HV * 4);
    gdn_y = (float*) dalloc((size_t) T * HV * Sdim * 4);
    const int max_gdn_chunks = (T + kGdnChunk - 1) / kGdnChunk;
    gdn_W    = (__half*) dalloc((size_t) HV * max_gdn_chunks * kGdnChunk * Sdim * 2);
    gdn_U    = (float*) dalloc((size_t) HV * max_gdn_chunks * kGdnChunk * Sdim * 4);
    gdn_Qsc  = (__half*) dalloc((size_t) HV * max_gdn_chunks * kGdnChunk * Sdim * 2);
    gdn_Ksc  = (__half*) dalloc((size_t) HV * max_gdn_chunks * kGdnChunk * Sdim * 2);
    gdn_L    = (float*) dalloc((size_t) HV * max_gdn_chunks * kGdnChunk * kGdnChunk * 4);
    gdn_Gend = (float*) dalloc((size_t) HV * max_gdn_chunks * 4);
    gdn_oraw = (float*) dalloc((size_t) T * HV * Sdim * 4);

    qg = (float*) dalloc((size_t) T * H * 2 * HD * 4);
    kx = (float*) dalloc((size_t) T * HKV * HD * 4);
    vx = (float*) dalloc((size_t) T * HKV * HD * 4);
    q = (float*) dalloc((size_t) T * H * HD * 4);
    gate = (float*) dalloc((size_t) T * H * HD * 4);
    att = (float*) dalloc((size_t) T * H * HD * 4);

    ff_g = (float*) dalloc((size_t) T * FF * 4);
    ff_u = (float*) dalloc((size_t) T * FF * 4);

    if (!attn_init(attn_slots())) return false;

    if (m->mtp.loaded) {
        const size_t mtp_k_row_b = mtp_kv_row_bytes(mtp_k_fmt, HD);
        const size_t mtp_v_row_b = mtp_kv_row_bytes(mtp_v_fmt, HD);
        kc_mtp = (uint8_t*) dalloc((size_t) HKV * ctx * mtp_k_row_b);
        vc_mtp = (uint8_t*) dalloc((size_t) HKV * ctx * mtp_v_row_b);
        CK(cudaMemset(kc_mtp, 0, (size_t) HKV * ctx * mtp_k_row_b));
        CK(cudaMemset(vc_mtp, 0, (size_t) HKV * ctx * mtp_v_row_b));
        mtp_pacc = (float*) dalloc((size_t) H * kMtpAttnSplits * HD * 4);
        mtp_pm = (float*) dalloc((size_t) H * kMtpAttnSplits * 4);
        mtp_pl = (float*) dalloc((size_t) H * kMtpAttnSplits * 4);
        d_mtp_emb = (float*) dalloc((size_t) T * N * 4);
        d_mtp_cat = (float*) dalloc((size_t) T * 2 * N * 4);
        d_mtp_x = (float*) dalloc((size_t) T * N * 4);
        d_mtp_h_save = (float*) dalloc((size_t) kMaxVerify * N * 4);
    }
    if (plan) plan->alloc(*this);

    logits = (float*) dalloc((size_t) kMaxVerify * m->vocab_size * 4);
    d_pick = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
    d_pick2 = (int32_t*) dalloc(sizeof(int32_t));
    d_prob = (float*) dalloc((size_t) kMaxVerify * sizeof(float));
    d_prob2 = (float*) dalloc(sizeof(float));
    d_am_pmax = (float*) dalloc((size_t) kMaxVerify * kArgmaxSplits * sizeof(float));
    d_am_pidx = (int32_t*) dalloc((size_t) kMaxVerify * kArgmaxSplits * sizeof(int32_t));
    d_am_max = (float*) dalloc((size_t) kMaxVerify * sizeof(float));
    d_am_pmax2 = (float*) dalloc((size_t) kArgmaxSplits * sizeof(float));
    d_am_pidx2 = (int32_t*) dalloc((size_t) kArgmaxSplits * sizeof(int32_t));
    d_am_max2 = (float*) dalloc(sizeof(float));

    d_spec_params = (K::SamplerParams*) dalloc(sizeof(K::SamplerParams));
    d_spec_ring = (int32_t*) dalloc((size_t) (kSpecHistCap + kMaxVerify) * sizeof(int32_t));
    d_spec_step_rec = (int32_t*) dalloc(sizeof(int32_t));
    d_spec_qrows = (int32_t*) dalloc((size_t) kMaxVerify * strata::core::kSpecQStride * sizeof(int32_t));
    d_spec_dtok = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
    d_spec_hist = (int32_t*) dalloc((size_t) kMaxVerify * kSpecHistCap * sizeof(int32_t));
    const size_t spec_scratch_bytes = K::coupled_draft_scratch_bytes(m->vocab_size);
    if (spec_scratch_bytes > 0) d_spec_scratch = dalloc(spec_scratch_bytes);
    h_spec_hist_buf.resize((size_t) kMaxVerify * kSpecHistCap, -1);

    const int max_in = std::max({N, FF, H * HD, plan || m->mtp.loaded ? 2 * N : 0});
    x16 = (__half*) dalloc((size_t) T * max_in * 2);
    q8 = dalloc(K::native_q8_1_bytes(max_in, kMaxMmvqT));
    q8_il = dalloc(K::native_q8_1_il_bytes(max_in, kMaxMmvqT));

    CK(cudaHostAlloc(&h_embd_pin, (size_t) T * N * sizeof(float), cudaHostAllocDefault));
    reset();

    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::fprintf(stderr, "%s: engine ready (ctx=%d, chunk=%d, %.2f GiB VRAM free)\n", prog(), ctx, max_chunk, (double) fr / (1 << 30));
    return true;
}

TrunkEngine::~TrunkEngine() {
    for (void* p : allocs) cudaFree(p);
    for (auto& sp : prof_pool) {
        if (sp.a) cudaEventDestroy(sp.a);
        if (sp.b) cudaEventDestroy(sp.b);
    }
    if (blas) cublasDestroy(blas);
    for (int k = 0; k < kGraphKeys; ++k) {
        if (graph_dec[k]) cudaGraphExecDestroy(graph_dec[k]);
        for (int i = 0; i <= kMaxVerify; ++i) {
            if (graph_ver[k][i]) cudaGraphExecDestroy(graph_ver[k][i]);
            if (graph_tree[k][i]) cudaGraphExecDestroy(graph_tree[k][i]);
        }
    }
    if (h_embd_pin) cudaFreeHost(h_embd_pin);
    for (cudaEvent_t e : {ev_ver_done, ev_gdn_done, ev_draft_head, ev_embd_dma})
        if (e) cudaEventDestroy(e);
    if (st_gdn) cudaStreamDestroy(st_gdn);
    if (st) cudaStreamDestroy(st);
}

// ---- profiling

int TrunkEngine::prof_begin(int bucket) {
    if (!do_profile_detail) return -1;
    if (prof_used >= prof_pool.size()) {
        ProfSpan sp;
        CK(cudaEventCreate(&sp.a));
        CK(cudaEventCreate(&sp.b));
        prof_pool.push_back(sp);
    }
    const int idx = (int) prof_used++;
    prof_pool[(size_t) idx].bucket = bucket;
    CK(cudaEventRecord(prof_pool[(size_t) idx].a, st));
    return idx;
}

void TrunkEngine::prof_end(int idx) {
    if (idx < 0) return;
    CK(cudaEventRecord(prof_pool[(size_t) idx].b, st));
}

void TrunkEngine::prof_flush(double* acc) {
    if (!do_profile_detail || prof_used == 0) return;
    CK(cudaStreamSynchronize(st));
    for (size_t i = 0; i < prof_used; ++i) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, prof_pool[i].a, prof_pool[i].b));
        acc[prof_pool[i].bucket] += (double) ms;
    }
    prof_used = 0;
}

void TrunkEngine::print_profile() const {
    if (!do_profile && !do_profile_detail) return;
    if (do_profile_detail) {
        const int n = (int) std::min<size_t>(prof_names.size(), kMaxProfBuckets);
        auto dump_tbl = [&](const char* title, const double* arr, int calls, int toks) {
            if (calls == 0) return;
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += arr[i];
            std::fprintf(stderr, "\n=== PROFILE_DETAIL [%s] calls=%d toks=%d total_gpu=%.2f ms (%.3f ms/call, %.2f tok/s) ===\n",
                         title, calls, toks, sum, sum / calls,
                         (toks > 0 && sum > 0.0) ? ((double) toks / (sum * 1e-3)) : 0.0);
            for (int i = 0; i < n; ++i) {
                if (arr[i] <= 0.0) continue;
                std::fprintf(stderr, "  %-12s: %9.2f ms (%5.1f%%) | %.3f ms/call\n",
                             prof_names[(size_t) i], arr[i], sum > 0.0 ? (100.0 * arr[i] / sum) : 0.0, arr[i] / calls);
            }
        };
        dump_tbl("PREFILL", prof_pp_ms, prof_pp_calls, prof_pp_toks);
        dump_tbl("DECODE_T1", prof_dec_ms, prof_dec_calls, prof_dec_calls);
        dump_tbl("VERIFY_TN", prof_ver_bms, prof_ver_calls, prof_ver_calls);
    }
    std::fprintf(stderr, "=== GRAPH_STATS dec_hits=%d ver_hits=%d eager_misses=%d ===\n", graph_hits_dec, graph_hits_ver, graph_misses);
}

void TrunkEngine::reset_spec_stats() {
    const double scale = ver_cost_scale();
    ema_bb_ms = kInitBbMs;
    ema_slot_ms = kInitSlotMs;
    for (int i = 0; i <= kMaxVerify; ++i) ema_ver_ms[i] = kInitVerMs[i] * scale;
    reset_spec_alpha();
    prof_bb_ms = prof_corr_ms = prof_head_ms = prof_ver_ms = prof_com_ms = 0.0;
    prof_rounds = 0;
    total_drafted = 0;
    on_reset_stats();
}

// ---- products

void TrunkEngine::wait_embd_dma() {
    if (embd_dma_pending) {
        CK(cudaEventSynchronize(ev_embd_dma));
        embd_dma_pending = false;
    }
}

void TrunkEngine::mark_embd_dma() {
    CK(cudaEventRecord(ev_embd_dma, st));
    embd_dma_pending = true;
}

void TrunkEngine::wait_async_gdn() {
    if (gdn_async_pending) {
        CK(cudaStreamWaitEvent(st, ev_gdn_done, 0));
        gdn_async_pending = false;
    }
}

void TrunkEngine::reset() {
    wait_async_gdn();
    wait_embd_dma();
    pos = 0;
    attn_reset();
    reset_spec_stats();
    const int C = m->ssm_conv_channels, HV = m->ssm_v_heads, Sdim = m->ssm_state_size;
    for (int i = 0; i < gdn_slots(); ++i) {
        CK(cudaMemsetAsync(S[i], 0, (size_t) Sdim * HV * Sdim * 2, st));
        CK(cudaMemsetAsync(conv[i], 0, (size_t) C * 3 * 4, st));
    }
}

void TrunkEngine::prep(const float* xin, int n_in, int T) {
    if (T > gemm_t) {
        k_to_f16<<<grid1((int64_t) n_in * T), kThreads, 0, st>>>(xin, x16, (int64_t) n_in * T);
        q8_il_cols = 0;
    } else {
        if (use_hmma_verify && T >= 2 && T <= kMaxVerify) {
            k_to_f16<<<grid1((int64_t) n_in * T), kThreads, 0, st>>>(xin, x16, (int64_t) n_in * T);
        }
        const bool any_il = (T >= 2 && T <= kMaxMmvqT) &&
                            (K::native_mmvq_il_supported(12, T, 5120) ||
                             K::native_mmvq_il_supported(13, T, 5120) ||
                             K::native_mmvq_il_supported(14, T, 5120));
        if (any_il && T <= 4) {
            K::native_quantize_q8_1_il(xin, q8, q8_il, n_in, T, st);
            q8_il_cols = T;
        } else if (any_il) {
            K::native_quantize_q8_1(xin, q8, n_in * T, 1, st);
            K::native_q8_1_interleave(q8, q8_il, n_in, T, st);
            q8_il_cols = T;
        } else {
            K::native_quantize_q8_1(xin, q8, n_in * T, 1, st);
            q8_il_cols = 0;
        }
    }
}

void TrunkEngine::apply(const Mat& w, float* out, int T) {
    if (T > gemm_t) {
        const int64_t weight_elems = (int64_t) w.n_out * w.n_in;
        if (weight_elems > gemm_scratch_elems) {
            std::fprintf(stderr, "%s: gemm.native scratch overflow (%dx%d = %lld > %lld); use mm_head\n", prog(),
                         w.n_out, w.n_in, (long long) weight_elems, (long long) gemm_scratch_elems);
            std::abort();
        }
        gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
    } else if (use_hmma_verify && T >= 2 && T <= kMaxVerify && hmma_verify_supported(w.type, w.n_in)) {
        launch_hmma_verify_gemm(w.type, w.d, x16, out, w.n_in, w.n_out, T, st);
    } else if (T >= 2 && T <= kMaxMmvqT && q8_il_cols == T && K::native_mmvq_il_supported(w.type, T, w.n_out)) {
        K::native_mmvq_il(w.type, w.d, q8, q8_il, out, w.n_in, w.n_out, T, st);
    } else {
        K::native_mmvq(w.type, w.d, q8, out, w.n_in, w.n_out, T, st);
    }
}

// Dedicated decode/verify head GEMM/GEMV that never dispatches to gemm.native even if --gemm-t < T_ver.
void TrunkEngine::mm_head(const Mat& w, const float* xin, float* out, int T) {
    if (T < 1 || T > kMaxVerify) {
        std::fprintf(stderr, "%s: mm_head called with invalid T=%d (max %d)\n", prog(), T, kMaxVerify);
        std::abort();
    }
    q8_il_cols = 0;
    if (use_hmma_verify && T >= 2 && T <= kMaxVerify && hmma_verify_supported(w.type, w.n_in)) {
        k_to_f16<<<grid1((int64_t) w.n_in * T), kThreads, 0, st>>>(xin, x16, (int64_t) w.n_in * T);
        launch_hmma_verify_gemm(w.type, w.d, x16, out, w.n_in, w.n_out, T, st);
        return;
    }
    const bool il_ok = (T >= 2 && T <= kMaxMmvqT && K::native_mmvq_il_supported(w.type, T, w.n_out));
    if (il_ok && T <= 4) {
        K::native_quantize_q8_1_il(xin, q8, q8_il, w.n_in, T, st);
        K::native_mmvq_il(w.type, w.d, q8, q8_il, out, w.n_in, w.n_out, T, st);
    } else if (il_ok) {
        K::native_quantize_q8_1(xin, q8, w.n_in * T, 1, st);
        K::native_q8_1_interleave(q8, q8_il, w.n_in, T, st);
        K::native_mmvq_il(w.type, w.d, q8, q8_il, out, w.n_in, w.n_out, T, st);
    } else {
        K::native_quantize_q8_1(xin, q8, w.n_in * T, 1, st);
        K::native_mmvq(w.type, w.d, q8, out, w.n_in, w.n_out, T, st);
    }
}

void TrunkEngine::f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
    if (T <= gemm_t) {
        k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
        return;
    }
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
        CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: cublasSgemm failed\n", prog());
        std::exit(1);
    }
}

// ---- one layer

void TrunkEngine::run_layer(const Layer& L, const ForwardArgs& a, bool fuse_prev_y, int gdn_slot, int attn_slot, LayerPatch* patch) {
    const int T = a.T;
    const bool verify = a.verify;
    const int N = m->n_embd, FF = m->n_ff;
    const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;

    const int p_top = prof_begin(PB_OTHER);
    if (fuse_prev_y) {
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.attn_norm, h, N, m->eps);
    } else {
        k_rms<<<T, kThreads, 0, st>>>(x, L.attn_norm, h, N, m->eps);
    }
    prep(h, N, T);
    prof_end(p_top);

    if (L.full_attn) {
        attn_forward(L, a, attn_slot, patch);
    } else {
        const int gi = gdn_slot;
        float* qkv_b = verify ? v_qkv[gi] : qkv;
        float* hc_b = verify ? v_hc[gi] : hc;
        float* al_b = verify ? v_alpha[gi] : alpha;
        float* be_b = verify ? v_beta[gi] : beta;

        const int p_gp1 = prof_begin(PB_GDN_PROJ);
        apply(L.qkv, qkv_b, T);
        if (patch) patch->add(*this, Proj::GdnQkv, h, x16, qkv_b, T);
        apply(L.zg, z, T);
        const float* w_al = patch ? patch->gdn_alpha(L.alpha) : L.alpha;
        const float* w_be = patch ? patch->gdn_beta(L.beta) : L.beta;
        if (T <= gemm_t) {
            k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(w_al, w_be, h, L.dt, L.ssm_a, al_b, be_b, N, HV);
        } else {
            f32mm(w_al, h, al_b, N, HV, T);
            f32mm(w_be, h, be_b, N, HV, T);
            k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
        }
        prof_end(p_gp1);

        const int p_gr = prof_begin(PB_GDN_RECUR);
        if (a.is_tree) {
            k_conv_tree_verify<<<dim3(C / 128, T), 128, 0, st>>>(
                conv[gi], qkv_b, L.conv, hc_b, d_tree_desc, C, 2 * HK, m->eps);
            k_gdn_tree_verify<<<dim3(HV, 2), dim3(128, 4), 0, st>>>(
                S[gi], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, d_tree_desc, HK, HV);
        } else {
            if (T > gemm_t && !verify && T >= 3) {
                k_conv_prefill<<<dim3(C / 128, T), 128, 0, st>>>(conv[gi], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T);
                k_conv_hist_update<<<C / 128, 128, 0, st>>>(conv[gi], qkv_b, C, T);
            } else {
                k_conv_seq<<<C / 128, 128, 0, st>>>(conv[gi], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
            }
            if (T >= kGdnChunk && !verify) {
                const int n_chk = T / kGdnChunk;
                const int t_chk = n_chk * kGdnChunk;
                k_gdn_wy_prep<<<dim3(HV, n_chk), 128, 0, st>>>(
                    hc_b, al_b, be_b, gdn_W, gdn_U, gdn_Qsc, gdn_Ksc, gdn_L, gdn_Gend, C, HK, HV, n_chk);
                k_gdn_wy_recur<<<dim3(HV, 4), 128, 0, st>>>(
                    S[gi], gdn_W, gdn_U, gdn_Qsc, gdn_Ksc, gdn_L, gdn_Gend, gdn_oraw, HV, n_chk);
                k_gdn_rmsnorm_gate<<<dim3(HV, t_chk), 128, 0, st>>>(
                    gdn_oraw, z, L.ssm_norm, gdn_y, HV, m->eps);
                if (t_chk < T) {
                    const int rem = T - t_chk;
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(
                        S[gi], hc_b + (size_t) t_chk * C, C,
                        al_b + (size_t) t_chk * HV, be_b + (size_t) t_chk * HV,
                        z + (size_t) t_chk * HV * 128, L.ssm_norm, m->eps,
                        gdn_y + (size_t) t_chk * HV * 128, HK, HV, rem, true);
                }
            } else {
                k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[gi], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV, T, !verify);
            }
        }
        prof_end(p_gr);

        const int p_gp2 = prof_begin(PB_GDN_PROJ);
        mm(L.ssm_out, gdn_y, y, T);
        if (patch) patch->add(*this, Proj::GdnOut, gdn_y, x16, y, T);
        prof_end(p_gp2);
    }

    // Residual + Post-Norm + SwiGLU FFN
    const int p_ffn = prof_begin(PB_FFN);
    k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    prep(h, N, T);
    apply(L.ffn_gate, ff_g, T);
    apply(L.ffn_up, ff_u, T);
    if (patch) patch->add(*this, Proj::FfnUp, h, x16, ff_u, T);
    if (use_hmma_verify && T >= 2 && T <= kMaxVerify && hmma_verify_supported(L.ffn_down.type, FF)) {
        k_swiglu_f16<<<grid1((int64_t) T * FF), kThreads, 0, st>>>(ff_g, ff_u, x16, (int64_t) T * FF);
        launch_hmma_verify_gemm(L.ffn_down.type, L.ffn_down.d, x16, y, FF, N, T, st);
    } else if (T <= gemm_t) {
        K::native_swiglu_quantize_q8_1(ff_g, ff_u, q8, FF, T, st);
        if (T >= 2 && T <= kMaxMmvqT && K::native_mmvq_il_supported(L.ffn_down.type, T, L.ffn_down.n_out)) {
            K::native_q8_1_interleave(q8, q8_il, FF, T, st);
            q8_il_cols = T;
        } else {
            q8_il_cols = 0;
        }
        apply(L.ffn_down, y, T);
    } else {
        k_swiglu_f16<<<grid1((int64_t) T * FF), kThreads, 0, st>>>(ff_g, ff_u, x16, (int64_t) T * FF);
        apply(L.ffn_down, y, T);
    }
    if (patch) {
        if (T <= gemm_t) patch->add_ffn_down(*this, ff_g, ff_u, y, T);
        else             patch->add(*this, Proj::FfnDown, nullptr, x16, y, T);
    }
    prof_end(p_ffn);
    // Residual x += y is fused into next layer k_add_rms (or done once after last layer)!
}

void TrunkEngine::add_residual(int T) {
    k_add<<<grid1((int64_t) T * m->n_embd), kThreads, 0, st>>>(x, y, (int64_t) T * m->n_embd);
}

void TrunkEngine::copy_gdn_slot(int dst_slot, int src_slot) {
    const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 2;
    const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
    CK(cudaMemcpyAsync(S[dst_slot], S[src_slot], s_bytes, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(conv[dst_slot], conv[src_slot], c_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- forward passes

void TrunkEngine::run_body(const ForwardArgs& a) {
    const int T = a.T, N = m->n_embd;
    if (!plan || a.single_pass) {
        for (int l = 0; l < m->n_layers; ++l) run_layer(m->layers[(size_t) l], a, l > 0);
        const int p_end = prof_begin(PB_OTHER);
        add_residual(T);
        prof_end(p_end);
    } else {
        plan->run_layers(*this, a);
    }
    if (!a.verify) {
        CK(cudaMemcpyAsync(d_last_h, x + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
    }
    if (a.compute_logits) {
        const int p_hd = prof_begin(PB_HEAD);
        const int n_log = a.verify ? T : 1;
        const float* x_last = a.verify ? x : (x + (size_t) (T - 1) * N);
        k_rms<<<n_log, kThreads, 0, st>>>(x_last, m->out_norm, h, N, m->eps);
        mm_head(m->lm_head, h, logits, n_log);
        k_argmax_part<<<dim3(kArgmaxSplits, n_log), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, m->vocab_size);
        k_argmax_merge<<<n_log, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, nullptr);
        prof_end(p_hd);
    }
}

void TrunkEngine::launch(const ForwardArgs& a, cudaGraphExec_t& slot, bool can_graph) {
    if (can_graph) {
        if (!slot) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            run_body(a);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(slot, st));
        if (a.verify) ++graph_hits_ver; else ++graph_hits_dec;
        return;
    }
    if (a.compute_logits && a.T <= kMaxVerify && (a.verify || a.T == 1)) ++graph_misses;
    run_body(a);
    if (!do_profile_detail) return;
    if (a.verify) {
        prof_flush(prof_ver_bms);
        ++prof_ver_calls;
    } else if (a.T > gemm_t || !a.compute_logits) {
        prof_flush(prof_pp_ms);
        ++prof_pp_calls;
        prof_pp_toks += a.T;
    } else {
        prof_flush(prof_dec_ms);
        ++prof_dec_calls;
    }
}

void TrunkEngine::load_tok_emb_dev(int32_t tok, float* dst_dev, float* pin_slot) {
    const int N = m->n_embd;
    if (m->draft_embd_q8 != nullptr && tok >= 0 && tok < m->vocab_size) {
        const int32_t sidx = m->draft_t2d[(size_t) tok];
        if (sidx >= 0) {
            k_gather_embd_q8_0<<<N / 32, 32, 0, st>>>(m->draft_embd_q8, sidx, dst_dev, N);
            return;
        }
    }
    wait_embd_dma();
    m->dequant_embd(tok, pin_slot);
    CK(cudaMemcpyAsync(dst_dev, pin_slot, (size_t) N * 4, cudaMemcpyHostToDevice, st));
    mark_embd_dma();
}

void TrunkEngine::forward_tokens(const int32_t* toks, int T, bool compute_logits, bool verify, bool single_pass) {
    wait_async_gdn();
    wait_embd_dma();
    const int N = m->n_embd;
    for (int t = 0; t < T; ++t) m->dequant_embd(toks[t], h_embd_pin + (size_t) t * N);
    CK(cudaMemcpyAsync(x, h_embd_pin, (size_t) T * N * 4, cudaMemcpyHostToDevice, st));
    mark_embd_dma();
    const int32_t p0_val = (int32_t) pos;
    CK(cudaMemcpyAsync(d_pos, &p0_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    ForwardArgs a;
    a.T = T;
    a.p0 = pos;
    a.compute_logits = compute_logits;
    a.verify = verify;
    a.single_pass = single_pass;
    const bool can_graph = !do_profile_detail && use_cuda_graph && compute_logits && !single_pass &&
                           (T <= kMaxVerify) && (T <= gemm_t) && (verify || T == 1);
    cudaGraphExec_t none = nullptr;
    const int key = attn_graph_key(a.last_pos());
    launch(a, can_graph ? (verify ? graph_ver[key][T] : graph_dec[key]) : none, can_graph);
    attn_after_forward(a);
    if (!verify) pos += T;
}

void TrunkEngine::forward_tree(const int32_t* toks, const TreeDesc& td, bool compute_logits) {
    wait_async_gdn();
    wait_embd_dma();
    const int T = td.n;
    const int N = m->n_embd;
    for (int t = 0; t < T; ++t) m->dequant_embd(toks[t], h_embd_pin + (size_t) t * N);
    CK(cudaMemcpyAsync(x, h_embd_pin, (size_t) T * N * 4, cudaMemcpyHostToDevice, st));
    mark_embd_dma();
    const int32_t p0_val = (int32_t) pos;
    CK(cudaMemcpyAsync(d_pos, &p0_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_tree_desc, &td, sizeof(TreeDesc), cudaMemcpyHostToDevice, st));

    ForwardArgs a;
    a.T = T;
    a.p0 = pos;
    a.compute_logits = compute_logits;
    a.verify = true;
    a.is_tree = true;
    a.tree_max_depth = td.max_depth;
    const bool can_graph = !do_profile_detail && use_cuda_graph && compute_logits && (T <= kMaxVerify) && (T <= gemm_t);
    cudaGraphExec_t none = nullptr;
    launch(a, can_graph ? graph_tree[attn_graph_key(a.last_pos())][T] : none, can_graph);
    attn_after_forward(a);
}

void TrunkEngine::commit_verify(int n_kept) {
    const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;
    // Overlap 48-layer GDN state commit asynchronously on st_gdn behind the next round's drafting (ninfer-volta pattern)!
    CK(cudaEventRecord(ev_ver_done, st));
    CK(cudaStreamWaitEvent(st_gdn, ev_ver_done, 0));
    for (int i = 0; i < gdn_slots(); ++i) {
        const Layer* lp = &m->layers[(size_t) gdn_layer_for_slot(i)];
        k_conv_seq<<<C / 128, 128, 0, st_gdn>>>(conv[i], v_qkv[i], lp->conv, v_hc[i], C, 2 * HK, m->eps, n_kept, true);
        k_gdn_seq<<<HV, dim3(128, 4), 0, st_gdn>>>(S[i], v_hc[i], C, v_alpha[i], v_beta[i], z, lp->ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_kept, true);
    }
    CK(cudaEventRecord(ev_gdn_done, st_gdn));
    gdn_async_pending = true;
    finish_commit(n_kept - 1, n_kept);
}

void TrunkEngine::commit_gdn_tree(const TreePath& path) {
    const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;
    CK(cudaEventRecord(ev_ver_done, st));
    CK(cudaStreamWaitEvent(st_gdn, ev_ver_done, 0));
    for (int i = 0; i < gdn_slots(); ++i) {
        const Layer* lp = &m->layers[(size_t) gdn_layer_for_slot(i)];
        k_conv_seq_indexed<<<C / 128, 128, 0, st_gdn>>>(conv[i], v_qkv[i], lp->conv, v_hc[i], C, 2 * HK, m->eps, path);
        k_gdn_seq_indexed<<<HV, dim3(128, 4), 0, st_gdn>>>(S[i], v_hc[i], C, v_alpha[i], v_beta[i], HK, HV, path);
    }
    CK(cudaEventRecord(ev_gdn_done, st_gdn));
    gdn_async_pending = true;
}

void TrunkEngine::finish_commit(int row, int n_kept) {
    CK(cudaMemcpyAsync(d_last_h, x + (size_t) row * m->n_embd, (size_t) m->n_embd * 4, cudaMemcpyDeviceToDevice, st));
    attn_after_commit(row);
    pos += n_kept;
}

int32_t TrunkEngine::read_pick() {
    int32_t pick = 0;
    CK(cudaMemcpyAsync(&pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return pick;
}

int32_t TrunkEngine::prefill(const int32_t* prompt, int n, int start_pos, const std::function<void(int)>& progress) {
    if (single_pass_prefill && multi_pass() && n > 1) {
        prefill_silent(prompt, n - 1, start_pos, progress);
        forward_tokens(prompt + n - 1, 1, true, false, false);
        if (progress) progress(n);
        return read_pick();
    }
    for (int i = 0; i < n; i += max_chunk) {
        const int nt = std::min(max_chunk, n - i);
        const bool last = (i + nt == n);
        forward_tokens(prompt + i, nt, last, false);
        if (m->mtp.loaded) {
            const int n_pairs = std::min(nt, n - 1 - i);
            if (n_pairs > 0) mtp_kv_only(prompt + i + 1, x, n_pairs, start_pos + i);
        }
        if (progress) progress(i + nt);
    }
    return read_pick();
}

void TrunkEngine::prefill_silent(const int32_t* prompt, int n, int start_pos, const std::function<void(int)>& progress) {
    const bool single = single_pass_prefill && multi_pass();
    for (int i = 0; i < n; i += max_chunk) {
        const int nt = std::min(max_chunk, n - i);
        forward_tokens(prompt + i, nt, false, false, single);
        if (m->mtp.loaded) mtp_kv_only(prompt + i + 1, x, nt, start_pos + i);
        if (progress) progress(i + nt);
    }
    if (single && n > 0) {
        wait_async_gdn();
        plan->sync_prefill_state(*this, start_pos, start_pos + n);
    }
}

int32_t TrunkEngine::decode_one(int32_t tok) {
    forward_tokens(&tok, 1, true, false);
    return read_pick();
}

// ---- the MTP block

void TrunkEngine::mtp_kv_only(const int32_t* toks, const float* h_in_dev, int T_mtp, int p0) {
    if (!m->mtp.loaded || T_mtp <= 0) return;
    if (T_mtp > std::max(max_chunk, kMaxVerify)) {
        std::fprintf(stderr, "%s: mtp_kv_only T_mtp=%d > max_chunk=%d\n", prog(), T_mtp, max_chunk);
        std::abort();
    }
    const int N = m->n_embd, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
    wait_embd_dma();
    for (int t = 0; t < T_mtp; ++t) m->dequant_embd(toks[t], h_embd_pin + (size_t) t * N);
    CK(cudaMemcpyAsync(d_mtp_emb, h_embd_pin, (size_t) T_mtp * N * 4, cudaMemcpyHostToDevice, st));
    mark_embd_dma();
    const int32_t p0_val = (int32_t) p0;
    CK(cudaMemcpyAsync(d_pos, &p0_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k_mtp_eh_concat_rms<<<dim3(2, T_mtp), kThreads, 0, st>>>(
        d_mtp_emb, h_in_dev, m->mtp.enorm, m->mtp.hnorm, d_mtp_cat, N, m->eps);
    mm(m->mtp.eh_proj, d_mtp_cat, d_mtp_x, T_mtp);
    k_rms<<<T_mtp, kThreads, 0, st>>>(d_mtp_x, m->mtp.attn_norm, h, N, m->eps);
    prep(h, N, T_mtp);
    apply(m->mtp.attn.wk, kx, T_mtp);
    apply(m->mtp.attn.wv, vx, T_mtp);
    k_attn_prep_mtp_quant<<<dim3(HKV, T_mtp), kThreads, 0, st>>>(
        nullptr, kx, vx, m->mtp.attn.q_norm, m->mtp.attn.k_norm, nullptr, nullptr,
        kc_mtp, vc_mtp, H, HKV, HD, m->n_rot, d_pos, ctx, m->rope_base, m->eps,
        true, true, mtp_k_fmt, mtp_v_fmt);
}

void TrunkEngine::mtp_block(const float* h_in, int32_t mtp_pos) {
    const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
    const MtpLayer& M = m->mtp;
    CK(cudaMemcpyAsync(d_pos, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k_mtp_eh_concat_rms<<<dim3(2, 1), kThreads, 0, st>>>(d_mtp_emb, h_in, M.enorm, M.hnorm, d_mtp_cat, N, m->eps);
    mm(M.eh_proj, d_mtp_cat, d_mtp_x, 1);

    k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, M.attn_norm, h, N, m->eps);
    prep(h, N, 1);
    apply(M.attn.wq, qg, 1);
    apply(M.attn.wk, kx, 1);
    apply(M.attn.wv, vx, 1);
    k_attn_prep_mtp_quant<<<dim3(H + HKV, 1), kThreads, 0, st>>>(
        qg, kx, vx, M.attn.q_norm, M.attn.k_norm, q, gate, kc_mtp, vc_mtp,
        H, HKV, HD, m->n_rot, d_pos, ctx, m->rope_base, m->eps,
        true, false, mtp_k_fmt, mtp_v_fmt);
    launch_mtp_flash_decode_part(
        q, kc_mtp, vc_mtp, mtp_pacc, mtp_pm, mtp_pl, d_pos,
        H, HKV, HD, ctx, 1.0f / sqrtf((float) HD), mtp_k_fmt, mtp_v_fmt, st);
    k_mtp_attn_merge_f16<<<H, HD, 0, st>>>(mtp_pacc, mtp_pm, mtp_pl, gate, att, kMtpAttnSplits);
    mm(M.attn.wo, att, y, 1);

    k_add_rms<<<1, kThreads, 0, st>>>(d_mtp_x, y, M.post_norm, h, N, m->eps);
    prep(h, N, 1);
    apply(M.ffn_gate, ff_g, 1);
    apply(M.ffn_up, ff_u, 1);
    K::native_swiglu_quantize_q8_1(ff_g, ff_u, q8, FF, 1, st);
    q8_il_cols = 0;
    apply(M.ffn_down, y, 1);
    k_add<<<grid1(N), kThreads, 0, st>>>(d_mtp_x, y, N);
}

// One round: 1..max_drafts tokens drafted by chaining the MTP block, a batched verify by the trunk, and the commit.
int32_t TrunkEngine::mtp_round(int32_t anchor_tok, std::vector<int32_t>& out_tokens, int& n_accept_out, int* n_draft_out,
                               const SampleParams* sp, uint64_t seed, const int32_t* pen_tail, int64_t pen_tail_n,
                               int max_drafts_cap) {
    const int N = m->n_embd;
    const bool do_sp = (sp != nullptr && sp->active());
    const bool sampled = (do_sp && sp->is_sampled());
    const int pos0 = pos;
    const int eff_max_drafts = draft_cap(max_drafts_cap);
    if (do_sp && eff_max_drafts > 0) prepare_spec_sampling(*sp, seed, pos0, anchor_tok, pen_tail, pen_tail_n);

    int32_t cand[kSpecBlockLen];
    cand[0] = anchor_tok;
    double d_ms = 0.0, h_ms = 0.0;
    int n_draft = 0;
    double surv = 1.0, exp_acc = 0.0;

    for (int s = 1; s <= eff_max_drafts; ++s) {
        const auto td0 = Clock::now();
        wait_embd_dma();
        m->dequant_embd(cand[s - 1], h_embd_pin);
        CK(cudaMemcpyAsync(d_mtp_emb, h_embd_pin, (size_t) N * 4, cudaMemcpyHostToDevice, st));
        mark_embd_dma();
        mtp_block((s == 1) ? d_last_h : d_mtp_x, (int32_t) (pos - 1 + (s - 1)));
        if (do_profile) CK(cudaStreamSynchronize(st));
        const auto td1 = Clock::now();

        k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, m->mtp.shared_head_norm, h, N, m->eps);
        const bool use_dh = (m->draft_head.d != nullptr);
        const Mat& dhead = use_dh ? m->draft_head : m->lm_head;
        const int dv = use_dh ? m->draft_head.n_out : m->vocab_size;
        mm_head(dhead, h, logits, 1);
        int32_t d_tok = 0;
        float d_p = 1.0f;
        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p);
        CK(cudaStreamSynchronize(st));
        if (!do_sp && use_dh && d_tok >= 0 && d_tok < dv) d_tok = m->draft_d2t[(size_t) d_tok];
        const auto td2 = Clock::now();
        d_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
        h_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();

        if (should_stop_after_draft_slot(s, (double) d_p, surv, exp_acc, false, sampled)) break;
        cand[s] = d_tok;
        n_draft = s;
    }
    total_drafted += n_draft;
    const int T_ver = 1 + n_draft;
    const int pos_before = pos;

    const auto tv0 = Clock::now();
    forward_tokens(cand, T_ver, true, true);
    int32_t target_picks[kSpecBlockLen];
    verify_sample_picks(cand, T_ver, n_draft, pos0, do_sp, sampled, sp, seed, pen_tail, pen_tail_n, target_picks);
    const auto tv1 = Clock::now();

    const int n_acc = accept_prefix(cand, target_picks, n_draft, out_tokens);
    const int32_t next_anchor = target_picks[n_acc];
    n_accept_out = n_acc;
    if (n_draft_out) *n_draft_out = n_draft;
    update_spec_alpha(sampled, n_draft, n_acc);

    const auto tm0 = Clock::now();
    if (n_acc >= 1) {
        CK(cudaMemcpyAsync(d_mtp_h_save, x, (size_t) n_acc * N * 4, cudaMemcpyDeviceToDevice, st));
    }
    commit_verify(n_acc + 1);
    if (n_acc >= 1) mtp_kv_only(cand + 1, d_mtp_h_save, n_acc, pos_before);
    if (do_profile) CK(cudaStreamSynchronize(st));
    const auto tm1 = Clock::now();

    prof_bb_ms += d_ms;
    prof_head_ms += h_ms;
    const double ver_cur = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
    prof_ver_ms += ver_cur;
    prof_com_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
    if (T_ver >= 1 && T_ver <= kMaxVerify) ema_ver_ms[T_ver] = 0.8 * ema_ver_ms[T_ver] + 0.2 * ver_cur;
    if (n_draft > 0) ema_slot_ms = 0.8 * ema_slot_ms + 0.2 * ((d_ms + h_ms) / (double) n_draft);
    ++prof_rounds;
    return next_anchor;
}

void TrunkEngine::mtp_step1(int pos0, bool top2_mode, bool do_sp, bool sampled, int32_t* qrows_dst, bool use_shortlist,
                            int32_t* tok1_out, float* p1_out, int32_t* tok2_out, float* p2_out,
                            double* mtp_ms_out, double* hd_ms_out) {
    const int N = m->n_embd;
    const auto t0 = Clock::now();
    CK(cudaMemcpyAsync(d_mtp_emb, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
    mtp_block(d_last_h, (int32_t) (pos0 - 1));
    if (do_profile) CK(cudaStreamSynchronize(st));
    const auto t1 = Clock::now();

    k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, m->mtp.shared_head_norm, h, N, m->eps);
    const bool use_dh = use_shortlist && (m->draft_head.d != nullptr);
    const Mat& dhead = use_dh ? m->draft_head : m->lm_head;
    const int dv = use_dh ? m->draft_head.n_out : m->vocab_size;
    mm_head(dhead, h, logits, 1);

    int32_t t1_id = 0, t2_id = 0;
    float pr1 = 1.0f, pr2 = 0.0f;
    if (top2_mode) {
        k_argmax_top2_part<<<kArgmaxSplits, kThreads, 0, st>>>(
            logits, d_am_pmax, d_am_pidx, d_am_pmax2, d_am_pidx2, dv);
        k_argmax_top2_merge<<<1, 64, 0, st>>>(
            d_am_pmax, d_am_pidx, d_am_pmax2, d_am_pidx2, d_pick, d_am_max, d_pick2, d_am_max2);
        k_softmax_sum_part<<<kArgmaxSplits, kThreads, 0, st>>>(logits, d_am_max, d_am_pmax, dv);
        k_softmax_top2_prob_merge<<<1, 64, 0, st>>>(d_am_pmax, d_am_max, d_am_max2, d_prob, d_prob2);
        CK(cudaMemcpyAsync(&t1_id, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&t2_id, d_pick2, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&pr1, d_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&pr2, d_prob2, sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (use_dh) {
            if (t1_id >= 0 && t1_id < dv) t1_id = m->draft_d2t[(size_t) t1_id];
            if (t2_id >= 0 && t2_id < dv) t2_id = m->draft_d2t[(size_t) t2_id];
        }
    } else {
        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, 0, &t1_id, &pr1, qrows_dst, true);
        CK(cudaStreamSynchronize(st));
        if (!do_sp && use_dh && t1_id >= 0 && t1_id < dv) t1_id = m->draft_d2t[(size_t) t1_id];
    }
    const auto t2 = Clock::now();
    if (mtp_ms_out) *mtp_ms_out += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (hd_ms_out)  *hd_ms_out  += std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (tok1_out) *tok1_out = t1_id;
    if (p1_out)   *p1_out   = pr1;
    if (tok2_out) *tok2_out = t2_id;
    if (p2_out)   *p2_out   = pr2;
}

// ---- sampling and speculation

K::SamplerParams TrunkEngine::to_kernel_sampler(const SampleParams& sp, uint64_t seed, uint64_t counter) const {
    K::SamplerParams ksp;
    ksp.top_k = (sp.top_k > 0) ? std::min(sp.top_k, 64) : 64;
    ksp.top_p = sp.top_p;
    ksp.min_p = sp.min_p;
    ksp.temperature = sp.temperature;
    ksp.min_keep = 1;
    ksp.penalty_last_n = sp.has_penalties()
        ? (sp.penalty_last_n > 0 ? std::min(sp.penalty_last_n, kSpecHistCap) : 64)
        : 0;
    ksp.penalty_repeat = sp.penalty_repeat;
    ksp.penalty_freq = sp.penalty_freq;
    ksp.penalty_present = sp.penalty_present;
    ksp.seed = seed;
    ksp.counter = counter;
    ksp.greedy = !sp.is_sampled();
    return ksp;
}

int32_t TrunkEngine::sample_logits_gpu(const SampleParams& sp, uint64_t seed, uint64_t counter, const int32_t* pen_tail,
                                       int64_t pen_tail_n, int32_t cur_tok, bool has_cur_tok) {
    const K::SamplerParams ksp = to_kernel_sampler(sp, seed, counter);
    const int hn = ksp.penalty_last_n;
    if (hn > 0) {
        if (has_cur_tok) {
            K::penalty_rows(pen_tail, pen_tail_n, &cur_tok, 1, hn, h_spec_hist_buf.data());
        } else {
            const int64_t avail = std::max<int64_t>(0, pen_tail_n);
            const int take = (int) std::min<int64_t>(hn, avail);
            std::fill(h_spec_hist_buf.data(), h_spec_hist_buf.data() + (hn - take), -1);
            if (take > 0 && pen_tail != nullptr) {
                std::memcpy(h_spec_hist_buf.data() + (hn - take), pen_tail + (avail - take), (size_t) take * sizeof(int32_t));
            }
        }
        CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data(), (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    }
    K::sample_tokens(logits, 1, m->vocab_size, hn > 0 ? d_spec_hist : nullptr, hn, ksp, d_pick, st);
    return read_pick();
}

int32_t TrunkEngine::decode_one_sampled(int32_t tok, const SampleParams& sp, uint64_t seed, const int32_t* pen_tail, int64_t pen_tail_n) {
    const uint64_t ctr = (uint64_t) pos;
    forward_tokens(&tok, 1, true, false);
    return sample_logits_gpu(sp, seed, ctr, pen_tail, pen_tail_n, tok, true);
}

void TrunkEngine::prepare_spec_sampling(const SampleParams& sp, uint64_t seed, int pos0, int32_t anchor_tok, const int32_t* pen_tail,
                                        int64_t pen_tail_n) {
    const K::SamplerParams ksp = to_kernel_sampler(sp, seed, (uint64_t) pos0);
    CK(cudaMemcpyAsync(d_spec_params, &ksp, sizeof(ksp), cudaMemcpyHostToDevice, st));
    if (ksp.penalty_last_n > 0) {
        const int hn = ksp.penalty_last_n;
        strata::core::coupled_hist_base(pen_tail, pen_tail_n, anchor_tok, hn, h_spec_hist_buf.data());
        CK(cudaMemcpyAsync(d_spec_ring + (kSpecHistCap - hn), h_spec_hist_buf.data(), (size_t) hn * sizeof(int32_t),
                           cudaMemcpyHostToDevice, st));
    }
}

void TrunkEngine::draft_slot_pick(int dv, bool use_dh, bool do_sp, bool sampled, int pos0, int j, int32_t* out_tok, float* out_p,
                                  int32_t* qrows_dst, bool force_prob) {
    if (!do_sp) {
        if (draft_thresh > 0.0f || force_prob) {
            k_argmax_part<<<dim3(kArgmaxSplits, 1), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, dv);
            k_argmax_merge<<<1, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, d_am_max);
            k_softmax_sum_part<<<kArgmaxSplits, kThreads, 0, st>>>(logits, d_am_max, d_am_pmax, dv);
            k_softmax_prob_merge<<<1, 64, 0, st>>>(d_am_pmax, d_prob);
            CK(cudaEventRecord(ev_draft_head, st));
            CK(cudaMemcpyAsync(out_tok, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(out_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
        } else {
            k_argmax_part<<<dim3(kArgmaxSplits, 1), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, dv);
            k_argmax_merge<<<1, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, nullptr);
            CK(cudaEventRecord(ev_draft_head, st));
            CK(cudaMemcpyAsync(out_tok, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        }
        return;
    }
    const int32_t step_cell = (int32_t) (pos0 + j - 1);
    CK(cudaMemcpyAsync(d_spec_step_rec, &step_cell, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    const int32_t* sub_to_id = use_dh ? m->d_draft_d2t : nullptr;
    const int32_t* id_to_sub = use_dh ? m->d_draft_t2d : nullptr;
    int32_t* qdst = qrows_dst ? qrows_dst : d_spec_qrows;
    if (sampled) {
        // gate_pick=0 writes q_max (independent of the realized draw) so target rejection sampling stays exact.
        K::spec_draft_sample(logits, dv, sub_to_id, id_to_sub, m->vocab_size,
                             d_spec_params, d_spec_ring, kSpecHistCap, j, d_spec_step_rec,
                             d_spec_scratch, d_pick, d_prob, qdst,
                             0, strata::core::spec_draft_temp_scale(), st);
    } else {
        K::coupled_draft_sample(logits, dv, sub_to_id, id_to_sub, m->vocab_size,
                                d_spec_params, d_spec_ring, kSpecHistCap, j, d_spec_step_rec,
                                d_spec_scratch, d_pick, d_prob, st);
    }
    CK(cudaEventRecord(ev_draft_head, st));
    CK(cudaMemcpyAsync(out_tok, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
}

bool TrunkEngine::should_stop_after_draft_slot(int s, double d_p, double& surv, double& exp_acc, bool do_bb, bool sampled) const {
    if (sampled) {
        // Do not hard-break on s==1 so sampled rounds always propose >=1 token; gate s>1 using max(q_max, emp_alpha).
        const double emp_alpha = std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92);
        const double p_slot = std::max(d_p, emp_alpha);
        if (adaptive_spec) {
            const double surv_next = surv * p_slot;
            const double E_cur = 1.0 + exp_acc;
            const double E_nxt = 1.0 + exp_acc + surv_next;
            const double bb = do_bb ? ema_bb_ms : 0.0;
            const double cost_cur = bb + (double) (s - 1) * ema_slot_ms + ema_ver_ms[s];
            const double cost_nxt = bb + (double) s * ema_slot_ms + ema_ver_ms[s + 1];
            if (s > 1 && (cost_nxt / E_nxt) > (cost_cur / E_cur)) return true;
            surv = surv_next;
            exp_acc += surv_next;
        }
        return false;
    }
    const float eff_thresh = (s == 1 && do_bb) ? std::min(draft_thresh, 0.25f) : draft_thresh;
    if (draft_thresh > 0.0f && d_p < (double) eff_thresh) return true;
    if (adaptive_spec) {
        const double surv_next = surv * d_p;
        const double E_cur = 1.0 + exp_acc;
        const double E_nxt = 1.0 + exp_acc + surv_next;
        const double bb = do_bb ? ema_bb_ms : 0.0;
        const double cost_cur = bb + (double) (s - 1) * ema_slot_ms + ema_ver_ms[s];
        const double cost_nxt = bb + (double) s * ema_slot_ms + ema_ver_ms[s + 1];
        if (s > 1 && (cost_nxt / E_nxt) > (cost_cur / E_cur)) return true;
        surv = surv_next;
        exp_acc += surv_next;
    }
    return false;
}

void TrunkEngine::verify_sample_picks(const int32_t* cand, int T_ver, int n_draft, int pos0, bool do_sp, bool sampled,
                                      const SampleParams* sp, uint64_t seed, const int32_t* pen_tail, int64_t pen_tail_n,
                                      int32_t* target_picks) {
    if (do_sp) {
        const K::SamplerParams ksp_ver = to_kernel_sampler(*sp, seed, (uint64_t) pos0);
        const int hn = ksp_ver.penalty_last_n;
        if (hn > 0) {
            K::penalty_rows(pen_tail, pen_tail_n, cand, T_ver, hn, h_spec_hist_buf.data());
            CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data(), (size_t) T_ver * hn * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }
        if (sampled && n_draft > 0) {
            CK(cudaMemcpyAsync(d_spec_dtok, cand + 1, (size_t) n_draft * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            const bool ok_spec = K::sample_tokens_spec(
                logits, T_ver, m->vocab_size, hn > 0 ? d_spec_hist : nullptr, hn,
                ksp_ver, d_spec_dtok, d_spec_qrows, n_draft, d_pick, st);
            if (!ok_spec) {
                K::sample_tokens(logits, T_ver, m->vocab_size, hn > 0 ? d_spec_hist : nullptr, hn, ksp_ver, d_pick, st);
            }
        } else {
            K::sample_tokens(logits, T_ver, m->vocab_size, hn > 0 ? d_spec_hist : nullptr, hn, ksp_ver, d_pick, st);
        }
    }
    CK(cudaMemcpyAsync(target_picks, d_pick, (size_t) T_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void TrunkEngine::update_spec_alpha(bool sampled, int n_draft, int n_acc) {
    if (!sampled || n_draft <= 0) return;
    const int trials = std::min(n_draft, n_acc + 1);
    sample_alpha_num = 0.85 * sample_alpha_num + (double) n_acc;
    sample_alpha_den = 0.85 * sample_alpha_den + (double) trials;
}

int TrunkEngine::draft_cap(int max_drafts_cap) const {
    const int cap_ctx = std::max(0, ctx - pos - 1);
    const int eff_cap = (max_drafts_cap >= 0) ? std::min({max_drafts, max_drafts_cap, cap_ctx}) : std::min(max_drafts, cap_ctx);
    return std::clamp(eff_cap, 0, kSpecMaxDrafts);
}

int TrunkEngine::accept_prefix(const int32_t* cand, const int32_t* target_picks, int n_draft, std::vector<int32_t>& out) const {
    int n_acc = 0;
    while (n_acc < n_draft && target_picks[n_acc] == cand[n_acc + 1]) {
        out.push_back(cand[n_acc + 1]);
        ++n_acc;
    }
    out.push_back(target_picks[n_acc]);
    return n_acc;
}

// ---- checkpoints

size_t TrunkEngine::state_blob_bytes() const {
    const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 2;
    const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
    return (size_t) gdn_slots() * (s_bytes + c_bytes) + attn_blob_bytes() + (size_t) m->n_embd * 4;
}

void TrunkEngine::save_state_blob(uint8_t* dst, int cur_pos) {
    wait_async_gdn();
    wait_embd_dma();
    const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 2;
    const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
    uint8_t* p = dst;
    for (int i = 0; i < gdn_slots(); ++i) {
        CK(cudaMemcpyAsync(p, S[i], s_bytes, cudaMemcpyDeviceToHost, st)); p += s_bytes;
        CK(cudaMemcpyAsync(p, conv[i], c_bytes, cudaMemcpyDeviceToHost, st)); p += c_bytes;
    }
    attn_save(p, cur_pos);
    p += attn_blob_bytes();
    CK(cudaMemcpyAsync(p, d_last_h, (size_t) m->n_embd * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void TrunkEngine::restore_state_blob(const uint8_t* src, int new_pos) {
    wait_async_gdn();
    wait_embd_dma();
    const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 2;
    const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
    const uint8_t* p = src;
    for (int i = 0; i < gdn_slots(); ++i) {
        CK(cudaMemcpyAsync(S[i], p, s_bytes, cudaMemcpyHostToDevice, st)); p += s_bytes;
        CK(cudaMemcpyAsync(conv[i], p, c_bytes, cudaMemcpyHostToDevice, st)); p += c_bytes;
    }
    attn_restore(p, new_pos);
    p += attn_blob_bytes();
    CK(cudaMemcpyAsync(d_last_h, p, (size_t) m->n_embd * 4, cudaMemcpyHostToDevice, st));
    pos = new_pos;
    reset_spec_stats();
    CK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

// ---- teacher-forced native CUDA evaluation (TEACH / SCORE)

namespace {

static constexpr int32_t kPassHMagic = 0x484C3339;  // "HL39"

struct FdGuard {
    int fd = -1;
    ~FdGuard() { close_now(); }
    void close_now() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

struct PassExitGuard {
    TrunkEngine& eng;
    explicit PassExitGuard(TrunkEngine& e) : eng(e) {}
    ~PassExitGuard() { eng.on_core_pass_exit = nullptr; }
};

int open_eval_write(const std::string& path, std::string& err) {
    struct stat st{};
    const bool is_fifo = (::stat(path.c_str(), &st) == 0 && S_ISFIFO(st.st_mode));
    const int flags = is_fifo ? O_WRONLY : (O_WRONLY | O_CREAT | O_TRUNC);
    const int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) err = "open write failed for " + path + ": " + std::strerror(errno);
    return fd;
}

int open_eval_read(const std::string& path, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) err = "open read failed for " + path + ": " + std::strerror(errno);
    return fd;
}

bool write_exact(int fd, const void* buf, size_t bytes, std::string& err) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < bytes) {
        const ssize_t w = ::write(fd, p + sent, bytes - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("write_exact failed: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) {
            err = "write_exact wrote 0 bytes";
            return false;
        }
        sent += (size_t) w;
    }
    return true;
}

bool read_exact(int fd, void* buf, size_t bytes, std::string& err) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < bytes) {
        const ssize_t r = ::read(fd, p + got, bytes - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("read_exact failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "unexpected EOF in read_exact (got " + std::to_string(got) + " / " + std::to_string(bytes) + ")";
            return false;
        }
        got += (size_t) r;
    }
    return true;
}

template <typename OnBatch>
bool run_eval_loop(TrunkEngine& eng, const int32_t* toks, int n_toks, int eval_start,
                   const std::string& pass_h_path, __half* eval_h16,
                   std::vector<std::vector<__half>>& host_pass_h, OnBatch&& on_batch, std::string& err) {
    if (n_toks < 2) { err = "need at least 2 tokens"; return false; }
    if (n_toks > eng.ctx) { err = "n_toks exceeds ctx"; return false; }
    if (eval_start < 0 || eval_start >= n_toks - 1) { err = "invalid eval_start"; return false; }
    const bool want_pass_h = (pass_h_path != "-");
    if (want_pass_h && !eng.multi_pass()) {
        err = "pass_h requires multi-pass loop adapter (--loop-passes >= 2)";
        return false;
    }

    eng.reset();
    if (eval_start > 0) {
        eng.prefill_silent(toks, eval_start, 0, nullptr);
    }

    PassExitGuard cb_guard(eng);
    if (want_pass_h) {
        const int n_scored = n_toks - 1 - eval_start;
        eng.on_core_pass_exit = [&](int pass, const float* d_x, int nt, int N) {
            if ((int) host_pass_h.size() <= pass) host_pass_h.resize((size_t) pass + 1);
            std::vector<__half>& dst = host_pass_h[(size_t) pass];
            if (dst.empty()) dst.reserve((size_t) n_scored * (size_t) N);
            const size_t elems = (size_t) nt * (size_t) N;
            k_to_f16<<<grid1((int64_t) elems), kThreads, 0, eng.st>>>(d_x, eval_h16, (int64_t) elems);
            const size_t old_sz = dst.size();
            dst.resize(old_sz + elems);
            CK(cudaMemcpyAsync(dst.data() + old_sz, eval_h16, elems * sizeof(__half), cudaMemcpyDeviceToHost, eng.st));
            CK(cudaStreamSynchronize(eng.st));
        };
    }

    const int N = eng.m->n_embd;
    const int V = eng.m->vocab_size;
    for (int cur = eval_start; cur < n_toks - 1;) {
        const int nt = std::min(eng.max_chunk, (n_toks - 1) - cur);
        eng.forward_tokens(toks + cur, nt, /*compute_logits=*/false, /*verify=*/false, /*single_pass=*/false);
        for (int off = 0; off < nt; off += TrunkEngine::kMaxVerify) {
            const int B = std::min(TrunkEngine::kMaxVerify, nt - off);
            k_rms<<<B, kThreads, 0, eng.st>>>(eng.x + (size_t) off * (size_t) N, eng.m->out_norm, eng.h, N, eng.m->eps);
            eng.mm_head(eng.m->lm_head, eng.h, eng.logits, B);
            if (!on_batch(cur + off, B, V)) return false;
        }
        cur += nt;
    }
    return true;
}

}  // namespace

void TrunkEngine::ensure_eval_buffers() {
    if (eval_lp_s) return;
    static const bool sig_ignored = ([]() { std::signal(SIGPIPE, SIG_IGN); return true; })();
    (void) sig_ignored;
    eval_lp_s    = (float*) dalloc((size_t) kMaxVerify * (size_t) m->vocab_size * sizeof(float));
    eval_lp_t    = (float*) dalloc((size_t) kMaxVerify * (size_t) m->vocab_size * sizeof(float));
    eval_targets = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
    eval_metrics = (float*) dalloc((size_t) kMaxVerify * 8 * sizeof(float));
    eval_h16     = (__half*) dalloc((size_t) std::max(max_chunk, kMaxVerify) * (size_t) m->n_embd * sizeof(__half));
    eval_host_lp.resize((size_t) kMaxVerify * (size_t) m->vocab_size);
}

bool TrunkEngine::eval_teach(const int32_t* toks, int n_toks, int eval_start, int special_id,
                             const std::string& logp_path, const std::string& pass_h_path,
                             EvalTeachStats& out, std::string& err) {
    out = EvalTeachStats{};
    ensure_eval_buffers();

    FdGuard lp_fd;
    if (logp_path != "-") {
        lp_fd.fd = open_eval_write(logp_path, err);
        if (lp_fd.fd < 0) return false;
    }

    const int n_scored = n_toks - 1 - eval_start;
    std::vector<std::vector<__half>> host_pass_h;
    std::vector<int32_t> h_pick((size_t) kMaxVerify);
    double nll_sum = 0.0, spec_sum = 0.0;
    int hits = 0;

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_eval_loop(
        *this, toks, n_toks, eval_start, pass_h_path, eval_h16, host_pass_h,
        [&](int pos0, int B, int V) -> bool {
            ops::log_softmax_f32(st, logits, eval_lp_s, d_pick, B, V);
            CK(cudaMemcpyAsync(eval_host_lp.data(), eval_lp_s, (size_t) B * (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_pick.data(), d_pick, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lp_fd.fd >= 0 && !write_exact(lp_fd.fd, eval_host_lp.data(), (size_t) B * (size_t) V * sizeof(float), err)) {
                return false;
            }
            for (int r = 0; r < B; ++r) {
                const int tgt = (int) toks[pos0 + r + 1];
                const float* row = eval_host_lp.data() + (size_t) r * (size_t) V;
                if (tgt >= 0 && tgt < V) nll_sum += -(double) row[tgt];
                if ((int) h_pick[(size_t) r] == tgt) ++hits;
                if (special_id >= 0 && special_id < V) spec_sum += (double) row[special_id];
            }
            return true;
        },
        err);
    lp_fd.close_now();
    if (!ok) return false;

    if (pass_h_path != "-") {
        FdGuard ph_fd;
        ph_fd.fd = open_eval_write(pass_h_path, err);
        if (ph_fd.fd < 0) return false;
        const int32_t hdr[4] = {kPassHMagic, (int32_t) host_pass_h.size(), n_scored, m->n_embd};
        if (!write_exact(ph_fd.fd, hdr, sizeof(hdr), err)) return false;
        for (size_t p = 0; p < host_pass_h.size(); ++p) {
            const size_t expected = (size_t) n_scored * (size_t) m->n_embd;
            if (host_pass_h[p].size() != expected) {
                err = "pass_h row count mismatch";
                return false;
            }
            if (!write_exact(ph_fd.fd, host_pass_h[p].data(), expected * sizeof(__half), err)) return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.n_scored = n_scored;
    out.nll_mean = nll_sum / (double) n_scored;
    out.tgt_acc = (double) hits / (double) n_scored;
    out.spec_logp_mean = spec_sum / (double) n_scored;
    out.eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool TrunkEngine::eval_score(const int32_t* toks, int n_toks, int eval_start, int special_id,
                             const std::string& teacher_logp_path, const std::string& teacher_pass_h_path,
                             EvalScoreStats& out, std::string& err) {
    out = EvalScoreStats{};
    ensure_eval_buffers();

    FdGuard lp_fd;
    if (teacher_logp_path != "-") {
        lp_fd.fd = open_eval_read(teacher_logp_path, err);
        if (lp_fd.fd < 0) return false;
    }

    const int n_scored = n_toks - 1 - eval_start;
    std::vector<std::vector<__half>> host_pass_h;
    std::vector<float> h_met((size_t) kMaxVerify * 8);
    std::vector<int32_t> h_pick((size_t) kMaxVerify);
    double fkl_sum = 0.0, rkl_sum = 0.0, top1_sum = 0.0;
    double nll_s_sum = 0.0, nll_t_sum = 0.0, dspec_sum = 0.0, abs_dspec_sum = 0.0, tgt_hit_sum = 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_eval_loop(
        *this, toks, n_toks, eval_start, teacher_pass_h_path, eval_h16, host_pass_h,
        [&](int pos0, int B, int V) -> bool {
            ops::log_softmax_f32(st, logits, eval_lp_s, d_pick, B, V);
            if (lp_fd.fd >= 0) {
                if (!read_exact(lp_fd.fd, eval_host_lp.data(), (size_t) B * (size_t) V * sizeof(float), err)) {
                    return false;
                }
                CK(cudaMemcpyAsync(eval_lp_t, eval_host_lp.data(), (size_t) B * (size_t) V * sizeof(float), cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(eval_targets, toks + pos0 + 1, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                ops::eval_kl_f32(st, eval_lp_t, eval_lp_s, eval_targets, B, V, special_id, eval_metrics);
                CK(cudaMemcpyAsync(h_met.data(), eval_metrics, (size_t) B * 8 * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                for (int r = 0; r < B; ++r) {
                    const float* mr = h_met.data() + (size_t) r * 8;
                    fkl_sum += (double) mr[0];
                    rkl_sum += (double) mr[1];
                    top1_sum += (double) mr[2];
                    nll_s_sum += (double) mr[3];
                    nll_t_sum += (double) mr[4];
                    const double ds = (double) mr[5] - (double) mr[6];
                    dspec_sum += ds;
                    abs_dspec_sum += std::fabs(ds);
                    tgt_hit_sum += (double) mr[7];
                }
            } else {
                CK(cudaMemcpyAsync(eval_host_lp.data(), eval_lp_s, (size_t) B * (size_t) V * sizeof(float), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_pick.data(), d_pick, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                for (int r = 0; r < B; ++r) {
                    const int tgt = (int) toks[pos0 + r + 1];
                    const float* row = eval_host_lp.data() + (size_t) r * (size_t) V;
                    if (tgt >= 0 && tgt < V) nll_s_sum += -(double) row[tgt];
                    if ((int) h_pick[(size_t) r] == tgt) tgt_hit_sum += 1.0;
                }
            }
            return true;
        },
        err);
    lp_fd.close_now();
    if (!ok) return false;

    if (teacher_pass_h_path != "-") {
        FdGuard ph_fd;
        ph_fd.fd = open_eval_read(teacher_pass_h_path, err);
        if (ph_fd.fd < 0) return false;
        int32_t hdr[4] = {};
        if (!read_exact(ph_fd.fd, hdr, sizeof(hdr), err)) return false;
        if (hdr[0] != kPassHMagic || hdr[1] < 1 || hdr[2] != n_scored || hdr[3] != m->n_embd) {
            err = "teacher pass_h header mismatch";
            return false;
        }
        const size_t elems = (size_t) n_scored * (size_t) m->n_embd;
        std::vector<__half> buf_t(elems);
        for (int p = 0; p < hdr[1]; ++p) {
            if (!read_exact(ph_fd.fd, buf_t.data(), elems * sizeof(__half), err)) return false;
            if ((size_t) p >= host_pass_h.size()) continue;
            const std::vector<__half>& buf_s = host_pass_h[(size_t) p];
            double num = 0.0, den_t = 0.0, den_s = 0.0, dot = 0.0;
            for (size_t i = 0; i < elems; ++i) {
                const double vt = (double) __half2float(buf_t[i]);
                const double vs = (double) __half2float(buf_s[i]);
                const double d = vs - vt;
                num += d * d;
                den_t += vt * vt;
                den_s += vs * vs;
                dot += vs * vt;
            }
            out.pass_rel_l2.push_back(std::sqrt(num / std::max(1e-12, den_t)));
            const double norm = std::sqrt(den_s) * std::sqrt(den_t);
            out.pass_cos.push_back(norm > 1e-12 ? (dot / norm) : 0.0);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.n_scored = n_scored;
    out.fkl_mean = fkl_sum / (double) n_scored;
    out.rkl_mean = rkl_sum / (double) n_scored;
    out.top1_agree = top1_sum / (double) n_scored;
    out.nll_s_mean = nll_s_sum / (double) n_scored;
    out.nll_t_mean = nll_t_sum / (double) n_scored;
    out.d_spec_mean = dspec_sum / (double) n_scored;
    out.abs_d_spec_mean = abs_dspec_sum / (double) n_scored;
    out.tgt_acc_s = tgt_hit_sum / (double) n_scored;
    out.eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

}  // namespace strata::qwen35_common

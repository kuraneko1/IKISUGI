#pragma once
// src/qwen35_common/qwen35_trunk.hpp - the engine of the qwen35 trunk (Qwen3.8-27B): the layer loop, gated-delta-net layers, SwiGLU
// FFNs, the head, CUDA graph capture, the MTP block's drafting, sampling, speculative verify / commit and state checkpoints.
//
// What a full-attention layer does is not here.  A family derives from TrunkEngine and implements the attn_* hooks (its KV cache, its
// prefill and decode attention).  What an optional adapter does is not here either: PassPlan (more passes over the layers, with state
// slots of their own) and LayerPatch (additions to a layer's projections) are the interfaces adapters implement.
#include "qwen35_model.hpp"
#include "qwen35_types.hpp"

#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::qwen35_common {

class TrunkEngine;

/// What one forward pass is asked to do.
struct ForwardArgs {
    int T = 0;
    int p0 = 0;
    bool compute_logits = false;
    bool verify = false;         // T candidate tokens: every row's logits; the recurrent state is left as it was
    bool is_tree = false;        // the T tokens are a TreeDesc (d_tree_desc)
    int tree_max_depth = 0;
    bool single_pass = false;    // without the pass plan

    /// The last position a row of this pass stands at.
    int last_pos() const { return p0 + (is_tree ? tree_max_depth : T - 1); }
};

/// The projections an adapter may add to.
enum class Proj { GdnQkv, GdnOut, AttnQ, AttnK, AttnV, AttnO, AttnKRope, FfnUp, FfnDown };

/// Additions to one layer's projections in one pass.
class LayerPatch {
public:
    virtual ~LayerPatch() = default;
    /// out[T, n_out] += the addition for `p`; xin is the projection's input (fp32), xin_f16 the same in fp16 (the prefill path).
    virtual void add(TrunkEngine& e, Proj p, const float* xin, const __half* xin_f16, float* out, int T) = 0;
    /// FfnDown on the input silu(g) * u, which the decode path never writes in fp32.
    virtual void add_ffn_down(TrunkEngine& e, const float* g, const float* u, float* out, int T) = 0;
    /// The gated-delta-net alpha / beta projections, with the additions folded in.
    virtual const float* gdn_alpha(const float* base) const = 0;
    virtual const float* gdn_beta(const float* base) const = 0;
};

/// More than one pass over some of the layers, with gated-delta-net states and KV caches ("slots") of their own.
class PassPlan {
public:
    virtual ~PassPlan() = default;
    virtual int gdn_slots() const = 0;
    virtual int attn_slots() const = 0;
    virtual int gdn_layer_for_slot(int slot) const = 0;
    virtual int attn_layer_for_slot(int slot) const = 0;
    /// Scratch buffers, taken from the engine (TrunkEngine::dalloc).
    virtual void alloc(TrunkEngine& e) = 0;
    /// Replaces the plain loop over the layers: e.x holds the embeddings, and the last hidden states when it returns.
    virtual void run_layers(TrunkEngine& e, const ForwardArgs& a) = 0;
    /// The states of positions [p0, p1), computed by a single pass, copied to the slots of the other passes.
    virtual void sync_prefill_state(TrunkEngine& e, int p0, int p1) = 0;
    /// What a verify costs, relative to a single pass.
    virtual double verify_cost_scale() const = 0;
};

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    int pen_from = -1;
    uint64_t seed = 0;
    bool has_seed = false;
    bool is_sampled() const { return temperature > 0.0f; }
    bool has_penalties() const {
        return penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f;
    }
    bool active() const { return is_sampled() || has_penalties(); }
};

class TrunkEngine {
public:
    static constexpr int kMaxMmvqT = 8;
    static constexpr int kMaxVerify = 8;
    static constexpr int kGraphKeys = 2;
    static constexpr int kMaxProfBuckets = 16;
    static constexpr int kSpecHistCap = strata::core::kCoupledHistCap;
    static constexpr double kInitBbMs = 3.2;
    static constexpr double kInitSlotMs = 0.45;
    static constexpr double kInitVerMs[kMaxVerify + 1] = {0.0, 26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5};

    // ---- options, set before init
    int gemm_t = 8;                  // more tokens than this go through the prefill GEMM
    bool do_profile = false;
    bool do_profile_detail = false;
    bool use_cuda_graph = true;
    bool use_hmma_verify = false;
    bool single_pass_prefill = false;   // prompts run a single pass, and the pass plan's slots are synced from it
    bool adaptive_spec = true;
    int max_drafts = kSpecMaxDrafts;
    float draft_thresh = 0.30f;
    int mtp_k_fmt = kMtpKvQ8_0;
    int mtp_v_fmt = kMtpKvQ8_0;
    PassPlan* plan = nullptr;        // not owned; nullptr: one pass, no extra slot, no extra launch

    // ---- state
    const TrunkModel* m = nullptr;
    int ctx = 32768;
    int max_chunk = 512;
    int pos = 0;

    cudaStream_t st = nullptr;
    cudaStream_t st_gdn = nullptr;
    cublasHandle_t blas = nullptr;
    strata::prefill::Gemm gemm;
    int64_t gemm_scratch_elems = 0;

    // gated-delta-net state, per slot
    std::vector<uint16_t*> S;
    std::vector<float*> conv;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;

    // MTP block: its one-layer KV cache and split-K scratch (allocated only when the block is loaded)
    uint8_t* kc_mtp = nullptr;
    uint8_t* vc_mtp = nullptr;
    float *mtp_pacc = nullptr, *mtp_pm = nullptr, *mtp_pl = nullptr;
    float *d_mtp_emb = nullptr, *d_mtp_cat = nullptr, *d_mtp_x = nullptr, *d_mtp_h_save = nullptr;

    // device cells and scratch
    int32_t* d_pos = nullptr;
    TreeDesc* d_tree_desc = nullptr;
    float* d_last_h = nullptr;       // [N] final hidden state at pos - 1
    float* d_anchor_emb = nullptr;   // [N] mtp_step1's anchor embedding
    float *x = nullptr, *h = nullptr, *y = nullptr;
    float *qkv = nullptr, *hc = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr, *gdn_y = nullptr;
    __half *gdn_W = nullptr, *gdn_Qsc = nullptr, *gdn_Ksc = nullptr;
    float *gdn_U = nullptr, *gdn_L = nullptr, *gdn_Gend = nullptr, *gdn_oraw = nullptr;
    float *qg = nullptr, *kx = nullptr, *vx = nullptr, *q = nullptr, *gate = nullptr, *att = nullptr;
    float *ff_g = nullptr, *ff_u = nullptr;
    float* logits = nullptr;
    int32_t *d_pick = nullptr, *d_pick2 = nullptr;
    float *d_prob = nullptr, *d_prob2 = nullptr;
    float *d_am_pmax = nullptr, *d_am_pmax2 = nullptr, *d_am_max = nullptr, *d_am_max2 = nullptr;
    int32_t *d_am_pidx = nullptr, *d_am_pidx2 = nullptr;
    strata::kernels::SamplerParams* d_spec_params = nullptr;
    int32_t *d_spec_ring = nullptr, *d_spec_step_rec = nullptr, *d_spec_qrows = nullptr, *d_spec_dtok = nullptr, *d_spec_hist = nullptr;
    void* d_spec_scratch = nullptr;
    std::vector<int32_t> h_spec_hist_buf;
    __half* x16 = nullptr;
    void* q8 = nullptr;
    void* q8_il = nullptr;
    int q8_il_cols = 0;
    float* h_embd_pin = nullptr;

    // ---- speculative decoding: cost model (ms, calibrated on a V100) and statistics
    double ema_bb_ms = kInitBbMs;
    double ema_slot_ms = kInitSlotMs;
    double ema_ver_ms[kMaxVerify + 1] = {0.0, 26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5};
    double sample_alpha_num = 3.0;
    double sample_alpha_den = 5.0;
    double prof_bb_ms = 0, prof_corr_ms = 0, prof_head_ms = 0, prof_ver_ms = 0, prof_com_ms = 0;
    int prof_rounds = 0;
    int total_drafted = 0;

    // ---- profiling: buckets of GPU time.  A family adds its own behind kProfFamily (prof_names).
    enum ProfBucket { PB_GDN_PROJ = 0, PB_GDN_RECUR, PB_FFN, PB_HEAD, PB_OTHER, kProfFamily };
    std::vector<const char*> prof_names = {"gdn_proj", "gdn_recur", "ffn", "lm_head", "other"};

    TrunkEngine() = default;
    TrunkEngine(const TrunkEngine&) = delete;
    TrunkEngine& operator=(const TrunkEngine&) = delete;
    virtual ~TrunkEngine();

    bool init(const TrunkModel& model, int max_ctx, int chunk);

    // ---- what a family implements
    /// KV caches for `n_slots` full-attention slots (slot s belongs to layer attn_layer_for_slot(s)) and the attention's scratch.
    virtual bool attn_init(int n_slots) = 0;
    /// The attention of layer L: h [T, N] (normed, prep() done) -> y [T, N], KV slot `slot`, positions *d_pos + t.
    virtual void attn_forward(const Layer& L, const ForwardArgs& a, int slot, LayerPatch* patch) = 0;
    /// The KV cache of positions [p0, p1) copied from one slot to another.
    virtual void attn_copy_range(int dst_slot, int src_slot, int p0, int p1) = 0;
    /// Which captured graph a pass whose last position is `last_pos` replays: less than kGraphKeys.
    virtual int attn_graph_key(int last_pos) const { (void) last_pos; return 0; }
    /// After a pass was launched (outside the graph).
    virtual void attn_after_forward(const ForwardArgs& a) { (void) a; }
    /// After a verify: row `row` is the last accepted one.
    virtual void attn_after_commit(int row) { (void) row; }
    /// The attention's part of a checkpoint (the KV cache itself is append-only and stays on the GPU).
    virtual size_t attn_blob_bytes() const { return 0; }
    virtual void attn_save(uint8_t* dst, int cur_pos) { (void) dst; (void) cur_pos; }
    virtual void attn_restore(const uint8_t* src, int new_pos) { (void) src; (void) new_pos; }
    virtual void attn_reset() {}
    virtual void on_reset_stats() {}

    // ---- slots
    int gdn_slots() const { return plan ? plan->gdn_slots() : m->n_gdn; }
    int attn_slots() const { return plan ? plan->attn_slots() : m->n_attn; }
    int gdn_layer_for_slot(int s) const { return plan ? plan->gdn_layer_for_slot(s) : m->gdn_slot_to_layer[(size_t) s]; }
    int attn_layer_for_slot(int s) const { return plan ? plan->attn_layer_for_slot(s) : m->attn_slot_to_layer[(size_t) s]; }
    void copy_gdn_slot(int dst_slot, int src_slot);

    // ---- building blocks for families and adapters
    void* dalloc(size_t bytes);
    void prep(const float* xin, int n_in, int T);              // xin in the form apply() reads (fp16, or Q8 blocks for MMVQ)
    void apply(const Mat& w, float* out, int T);               // out[T, n_out] = prepared input . w^T
    void mm(const Mat& w, const float* xin, float* out, int T) { prep(xin, w.n_in, T); apply(w, out, T); }
    void mm_head(const Mat& w, const float* xin, float* out, int T);   // T <= kMaxVerify, never the prefill GEMM
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T);
    int prof_begin(int bucket);
    void prof_end(int idx);
    void run_layer(const Layer& L, const ForwardArgs& a, bool fuse_prev_y, int gdn_slot, int attn_slot, LayerPatch* patch);
    void run_layer(const Layer& L, const ForwardArgs& a, bool fuse_prev_y) { run_layer(L, a, fuse_prev_y, L.gdn_idx, L.attn_idx, nullptr); }
    void add_residual(int T);                                  // x += y
    void load_tok_emb_dev(int32_t tok, float* dst_dev, float* pin_slot);
    void wait_async_gdn();
    void wait_embd_dma();
    void mark_embd_dma();

    // ---- forward passes
    void reset();
    void forward_tokens(const int32_t* toks, int T, bool compute_logits, bool verify, bool single_pass = false);
    void forward_tree(const int32_t* toks, const TreeDesc& td, bool compute_logits);
    void commit_verify(int n_kept);
    void commit_gdn_tree(const TreePath& path);                // the recurrent half of a tree commit
    void finish_commit(int row, int n_kept);                   // last hidden state, attn_after_commit, pos
    bool multi_pass() const { return plan != nullptr; }
    /// prompt[0 .. n) from `start_pos`, then the greedy pick; `progress` is called after every chunk with the tokens done.
    int32_t prefill(const int32_t* prompt, int n, int start_pos, const std::function<void(int)>& progress = nullptr);
    /// prompt[0 .. n) without logits (the caller continues with more of the prompt; `next` is the token behind the last).
    void prefill_silent(const int32_t* prompt, int n, int start_pos, const std::function<void(int)>& progress);
    int32_t read_pick();
    int32_t decode_one(int32_t tok);

    // ---- MTP
    void mtp_kv_only(const int32_t* toks, const float* h_in_dev, int T_mtp, int p0);
    /// The MTP block on the token embedding d_mtp_emb and the hidden state h_in at position mtp_pos -> d_mtp_x [N].
    void mtp_block(const float* h_in, int32_t mtp_pos);
    int32_t mtp_round(int32_t anchor_tok, std::vector<int32_t>& out_tokens, int& n_accept_out, int* n_draft_out = nullptr,
                      const SampleParams* sp = nullptr, uint64_t seed = 0, const int32_t* pen_tail = nullptr,
                      int64_t pen_tail_n = 0, int max_drafts_cap = -1);
    /// One MTP prediction at pos0 from d_anchor_emb and d_last_h, with the two best tokens when top2_mode.
    void mtp_step1(int pos0, bool top2_mode, bool do_sp, bool sampled, int32_t* qrows_dst, bool use_shortlist,
                   int32_t* tok1_out, float* p1_out, int32_t* tok2_out, float* p2_out,
                   double* mtp_ms_out = nullptr, double* hd_ms_out = nullptr);

    // ---- sampling and speculation
    strata::kernels::SamplerParams to_kernel_sampler(const SampleParams& sp, uint64_t seed, uint64_t counter) const;
    int32_t sample_logits_gpu(const SampleParams& sp, uint64_t seed, uint64_t counter, const int32_t* pen_tail, int64_t pen_tail_n,
                              int32_t cur_tok, bool has_cur_tok);
    int32_t decode_one_sampled(int32_t tok, const SampleParams& sp, uint64_t seed, const int32_t* pen_tail, int64_t pen_tail_n);
    void prepare_spec_sampling(const SampleParams& sp, uint64_t seed, int pos0, int32_t anchor_tok, const int32_t* pen_tail,
                               int64_t pen_tail_n);
    void draft_slot_pick(int dv, bool use_dh, bool do_sp, bool sampled, int pos0, int j, int32_t* out_tok, float* out_p,
                         int32_t* qrows_dst = nullptr, bool force_prob = false);
    bool should_stop_after_draft_slot(int s, double d_p, double& surv, double& exp_acc, bool do_bb, bool sampled) const;
    void verify_sample_picks(const int32_t* cand, int T_ver, int n_draft, int pos0, bool do_sp, bool sampled, const SampleParams* sp,
                             uint64_t seed, const int32_t* pen_tail, int64_t pen_tail_n, int32_t* target_picks);
    void update_spec_alpha(bool sampled, int n_draft, int n_acc);
    int draft_cap(int max_drafts_cap) const;                   // how many drafts a round at `pos` may propose
    /// The accepted prefix of cand[1..n_draft]; appends it and the next anchor to `out`.
    int accept_prefix(const int32_t* cand, const int32_t* target_picks, int n_draft, std::vector<int32_t>& out) const;
    double ver_cost_scale() const { return plan ? plan->verify_cost_scale() : 1.0; }
    void reset_spec_alpha() { sample_alpha_num = 3.0; sample_alpha_den = 5.0; }
    void reset_spec_stats();

    // ---- teacher-forced native evaluation (TEACH / SCORE)
    struct EvalTeachStats {
        int n_scored = 0;
        double nll_mean = 0.0;
        double tgt_acc = 0.0;
        double spec_logp_mean = 0.0;
        double eval_ms = 0.0;
    };
    struct EvalScoreStats {
        int n_scored = 0;
        double fkl_mean = 0.0;
        double rkl_mean = 0.0;
        double top1_agree = 0.0;
        double nll_s_mean = 0.0;
        double nll_t_mean = 0.0;
        double d_spec_mean = 0.0;
        double abs_d_spec_mean = 0.0;
        double tgt_acc_s = 0.0;
        double eval_ms = 0.0;
        std::vector<double> pass_rel_l2;
        std::vector<double> pass_cos;
    };
    std::function<void(int pass, const float* d_x, int T, int N)> on_core_pass_exit;
    bool eval_teach(const int32_t* toks, int n_toks, int eval_start, int special_id,
                    const std::string& logp_path, const std::string& pass_h_path,
                    EvalTeachStats& out, std::string& err);
    bool eval_score(const int32_t* toks, int n_toks, int eval_start, int special_id,
                    const std::string& teacher_logp_path, const std::string& teacher_pass_h_path,
                    EvalScoreStats& out, std::string& err);

    // ---- checkpoints
    size_t state_blob_bytes() const;
    void save_state_blob(uint8_t* dst, int cur_pos);
    void restore_state_blob(const uint8_t* src, int new_pos);

    void print_profile() const;

    /// The event behind the last draft head of draft_slot_pick (a round's timing).
    cudaEvent_t ev_draft_head = nullptr;

private:
    void run_body(const ForwardArgs& a);
    void launch(const ForwardArgs& a, cudaGraphExec_t& slot, bool can_graph);
    void prof_flush(double* acc);

    struct ProfSpan {
        cudaEvent_t a = nullptr;
        cudaEvent_t b = nullptr;
        int bucket = 0;
    };
    std::vector<ProfSpan> prof_pool;
    size_t prof_used = 0;
    double prof_pp_ms[kMaxProfBuckets] = {};
    double prof_dec_ms[kMaxProfBuckets] = {};
    double prof_ver_bms[kMaxProfBuckets] = {};
    int prof_pp_calls = 0, prof_pp_toks = 0, prof_dec_calls = 0, prof_ver_calls = 0;
    int graph_hits_dec = 0, graph_hits_ver = 0, graph_misses = 0;

    cudaGraphExec_t graph_dec[kGraphKeys] = {};
    cudaGraphExec_t graph_ver[kGraphKeys][kMaxVerify + 1] = {};
    cudaGraphExec_t graph_tree[kGraphKeys][kMaxVerify + 1] = {};

    cudaEvent_t ev_ver_done = nullptr;
    cudaEvent_t ev_gdn_done = nullptr;
    cudaEvent_t ev_embd_dma = nullptr;
    bool gdn_async_pending = false;
    bool embd_dma_pending = false;

    void ensure_eval_buffers();
    float* eval_lp_s = nullptr;
    float* eval_lp_t = nullptr;
    int32_t* eval_targets = nullptr;
    float* eval_metrics = nullptr;
    __half* eval_h16 = nullptr;
    std::vector<float> eval_host_lp;

    std::vector<void*> allocs;
};

}  // namespace strata::qwen35_common

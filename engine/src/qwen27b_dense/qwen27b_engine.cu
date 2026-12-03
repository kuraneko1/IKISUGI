// src/qwen27b_dense/qwen27b_engine.cu - strata-qwen27b: Qwen3.8-27B with full attention on attn_k / attn_v over a contiguous FP16 KV
// cache.  Built on the qwen35 trunk (../qwen35_common/); the attention is qwen27b_dense_attn.cuh.
#include "strata/qwen27b_dense/engine.hpp"

#include "qwen27b_dense_attn.cuh"

#include "../adapters/looped_adapter.cuh"
#include "../qwen35_common/qwen35_driver.hpp"
#include "../qwen35_common/qwen35_ops.hpp"
#include "../qwen35_common/qwen35_trunk.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace strata::qwen27b_dense {

using namespace strata::qwen35_common;
#define CK(x) QWEN35_CK(x)

struct Model : TrunkModel {
    std::vector<GqaWeights> attn;   // per full-attention layer

    bool check_shape(std::string& err) const {
        if (n_head == n_head_kv * kDenseG && head_dim == kDenseHD) return true;
        err = "unsupported attention shape: " + std::to_string(n_head) + " heads, " + std::to_string(n_head_kv) + " KV heads of " +
              std::to_string(head_dim) + " (this engine: " + std::to_string(kDenseG) + " heads per KV head of " + std::to_string(kDenseHD) + ")";
        return false;
    }

    void visit_attn(WeightVisitor& v) {
        const int64_t N = n_embd, H = n_head, HKV = n_head_kv, HD = head_dim;
        attn.resize((size_t) n_attn);
        for (int i = 0; i < n_attn; ++i) {
            GqaWeights& y = attn[(size_t) i];
            const std::string b = "blk." + std::to_string(attn_slot_to_layer[(size_t) i]) + ".";
            v.mat(y.wq, b + "attn_q.weight", N, H * 2 * HD);
            v.mat(y.wk, b + "attn_k.weight", N, HKV * HD);
            v.mat(y.wv, b + "attn_v.weight", N, HKV * HD);
            v.mat(y.wo, b + "attn_output.weight", H * HD, N);
            v.vec(y.q_norm, b + "attn_q_norm.weight", HD);
            v.vec(y.k_norm, b + "attn_k_norm.weight", HD);
        }
    }
};

class Engine : public TrunkEngine {
public:
    enum { PB_ATTN_PROJ = kProfFamily, PB_ATTN };

    const Model& model;
    std::vector<__half*> kc, vc;   // per slot: [HKV, ctx, HD]
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;

    explicit Engine(const Model& mm) : model(mm) {
        for (const char* n : {"attn_proj", "attn"}) prof_names.push_back(n);
    }

    bool attn_init(int n_slots) override {
        const size_t kv_bytes = (size_t) m->n_head_kv * ctx * kDenseHD * 2;
        for (int i = 0; i < n_slots; ++i) {
            kc.push_back((__half*) dalloc(kv_bytes));
            vc.push_back((__half*) dalloc(kv_bytes));
        }
        const size_t rows = dense_flash_decode_scratch_rows(m->n_head, kMaxVerify);
        pacc = (float*) dalloc(rows * kDenseHD * 4);
        pm = (float*) dalloc(rows * 4);
        pl = (float*) dalloc(rows * 4);
        std::fprintf(stderr, "%s: FP16 KV cache: %d slots x %d tokens, %.2f GiB\n", prog(), n_slots, ctx,
                     (double) n_slots * 2.0 * (double) kv_bytes / (1 << 30));
        return true;
    }

    void attn_forward(const Layer& L, const ForwardArgs& a, int slot, LayerPatch* patch) override {
        const GqaWeights& A = model.attn[(size_t) L.attn_idx];
        const int T = a.T, H = m->n_head, HKV = m->n_head_kv;

        const int p_proj = prof_begin(PB_ATTN_PROJ);
        apply(A.wq, qg, T);
        apply(A.wk, kx, T);
        apply(A.wv, vx, T);
        if (patch) {
            patch->add(*this, Proj::AttnQ, h, x16, qg, T);
            patch->add(*this, Proj::AttnK, h, x16, kx, T);
            patch->add(*this, Proj::AttnV, h, x16, vx, T);
        }
        ops::attn_prep_f16(st, qg, kx, vx, A.q_norm, A.k_norm, q, gate, kc[slot], vc[slot],
                           H, HKV, kDenseHD, m->n_rot, d_pos, T, ctx, m->rope_base, m->eps);
        prof_end(p_proj);

        const int p_attn = prof_begin(PB_ATTN);
        if (T <= kMaxVerify && (a.verify || T <= gemm_t)) {
            launch_dense_flash_decode(q, kc[slot], vc[slot], gate, pacc, pm, pl, att, d_pos, T, H, HKV, ctx, st);
        } else {
            launch_dense_flash_prefill(q, kc[slot], vc[slot], gate, att, d_pos, T, H, HKV, ctx, st);
        }
        prof_end(p_attn);

        const int p_out = prof_begin(PB_ATTN_PROJ);
        mm(A.wo, att, y, T);
        if (patch) patch->add(*this, Proj::AttnO, att, x16, y, T);
        prof_end(p_out);
    }

    void attn_copy_range(int dst, int src, int p0, int p1) override {
        for (int kh = 0; kh < m->n_head_kv; ++kh) {
            const size_t off = ((size_t) kh * ctx + p0) * kDenseHD;
            const size_t bytes = (size_t) (p1 - p0) * kDenseHD * 2;
            CK(cudaMemcpyAsync(kc[dst] + off, kc[src] + off, bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(vc[dst] + off, vc[src] + off, bytes, cudaMemcpyDeviceToDevice, st));
        }
    }
};

/// Options of other engines that would change what this one is asked to do.
static bool foreign_option(const std::string& a) {
    for (const char* p : {"--dfly2", "--fore", "--mla-"})
        if (a.rfind(p, 0) == 0) return true;
    return false;
}

int run(int argc, char** argv) {
    set_prog("strata-qwen27b");
    RunOptions o;
    strata::adapters::LoopOptions loop;
    Args args(argc, argv);
    std::string a;
    while (args.next(a)) {
        if (parse_common_option(a, args, o) || loop.parse(a, args)) continue;
        if (foreign_option(a)) {
            std::fprintf(stderr, "%s: %s needs a QSA model (strata-qsa27b)\n", prog(), a.c_str());
            return 2;
        }
        if (a == "--gpu") (void) args.value();   // applied by `strata` before any CUDA call
        else std::fprintf(stderr, "%s: warning: ignoring unknown option %s\n", prog(), a.c_str());
    }
    if (o.help) {
        std::printf("Usage: strata-qwen27b -m <model.gguf> [--tokens 1,2,3] [-n 32] [--ctx 32768] [--chunk 1024]\n"
                    "         [--mtp | --mtp-k K] [--draft-vocab-file FILE]\n"
                    "         [--loop-adapter FILE] [--loop-passes T] [--loop-cd-omega W] [--loop-skip-prefill]\n"
                    "         [--bench-pp N] [--bench-tg N] [--profile] [--serve]\n");
        return 0;
    }
    if (o.model_path.empty()) {
        std::fprintf(stderr, "%s: -m <model.gguf> required\n", prog());
        return 2;
    }
    o.load.want_mtp = o.use_mtp;

    // what the file is, before any GPU allocation (docs/MODEL_ADDITION_RULES.md, rule 1)
    strata::ModelFamily fam;
    strata::ModelVariant variant;
    std::string err;
    if (strata::classify_model(o.model_path, fam, variant, err) != strata::ModelCheck::Identified) {
        std::fprintf(stderr, "%s: %s\n", prog(), err.c_str());
        return 2;
    }
    if (variant != strata::ModelVariant::Qwen35Dense) {
        std::fprintf(stderr, "%s: %s holds %s; this program runs %s only (use `strata`%s)\n", prog(), o.model_path.c_str(),
                     fam == strata::ModelFamily::Qwen35 ? strata::model_variant_title(variant) : strata::model_family_title(fam),
                     strata::model_variant_title(strata::ModelVariant::Qwen35Dense),
                     fam == strata::ModelFamily::Qwen35 ? " or strata-qsa27b" : "");
        return 2;
    }
    err = loop.check_files();
    if (!err.empty()) {
        std::fprintf(stderr, "%s: %s\n", prog(), err.c_str());
        return 2;
    }
    Model model;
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
    apply_options(o, eng);
    if (!eng.init(model, o.ctx, o.chunk)) {
        std::fprintf(stderr, "%s: engine init failed\n", prog());
        return 1;
    }
    if (o.bench_pp > 0 || o.bench_tg > 0) return run_bench(eng, o);

    SpecMode spec;
    if (o.use_mtp && model.mtp.loaded) spec = mtp_mode(eng);
    const SpecMode* mode = spec.round ? &spec : nullptr;
    if (o.serve) {
        char info[160];
        std::snprintf(info, sizeof info, "INFO engine=0.2.17-qwen27b-dense context=%d kv=fp16 kv_resident=%d", o.ctx, o.ctx);
        return run_serve(eng, mode, info);
    }
    return run_cli(eng, mode, o);
}

}  // namespace strata::qwen27b_dense

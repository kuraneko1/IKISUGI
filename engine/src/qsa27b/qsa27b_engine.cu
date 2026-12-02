// src/qsa27b/qsa27b_engine.cu - strata-qsa27b: Qwen3.8-27B QSA v2 + DFly2 native CUDA engine.
// Built on Strata's sm_70 native MMVQ & prefill GEMM primitives.
#include "strata/qsa27b/engine.hpp"
#include "dfly2_drafter.cuh"
#include "qsa27b_hmma.cuh"
#include "qsa27b_kernels.cuh"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <deque>
#include <random>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace strata::qsa27b {

namespace K = strata::kernels;
using Clock = std::chrono::steady_clock;

static void ck_cuda(cudaError_t e, const char* expr, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata-qsa27b: CUDA error %s at line %d: %s\n", expr, line, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) ck_cuda((x), #x, __LINE__)

struct Mat {
    const uint8_t* d = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

struct Layer {
    bool is_qsa = false;
    bool is_mla = false;
    bool force_dense = false;
    int qsa_idx = -1;
    int gdn_idx = -1;

    const float* attn_norm = nullptr;
    const float* post_norm = nullptr;

    // GDN weights
    Mat qkv, zg, ssm_out;
    const float* alpha = nullptr;   // [HV, N] f32
    const float* beta = nullptr;    // [HV, N] f32
    const float* conv = nullptr;    // [C, 4] f32
    const float* dt = nullptr;      // [HV] f32
    const float* ssm_a = nullptr;   // [HV] f32
    const float* ssm_norm = nullptr;// [128] f32

    // QSA weights
    Mat wq, wk, wv, wo;
    const float* q_norm = nullptr;  // [256] f32
    const float* k_norm = nullptr;  // [256] f32

    // QSA-MLA weights (Milestone 14)
    Mat w_dkv, w_kr;                       // [5120, R], [5120, 256]
    const __half* w_kb_f16 = nullptr;      // [4, R, 192] fused w_uk_gamma^T
    const __half* w_uk_raw_f16 = nullptr;  // [4, 192, R] unfused w_uk (for pre-quant inv_rms)
    const __half* w_vb_f16 = nullptr;      // [4, 256, R] w_uv
    int mla_rank = 0;

    // QSA v2 Indexer weights (f32)
    const float* idx_q_proj = nullptr;      // [512, N]
    const float* idx_k_proj = nullptr;      // [128, N]
    const float* idx_q_norm = nullptr;      // [128]
    const float* idx_k_pre_norm = nullptr;  // [128]
    const float* idx_k_norm = nullptr;      // [128]

    // Dense SwiGLU FFN
    Mat ffn_gate, ffn_up, ffn_down;
};

struct Model {
    std::shared_ptr<strata::GgufModel> file;
    std::shared_ptr<strata::GgufModel> teacher_file;

    int n_layers = 64;
    int n_qsa = 16;
    int n_gdn = 48;
    int n_embd = 5120;
    int n_ff = 17408;
    int n_head = 24;
    int n_head_kv = 4;
    int head_dim = 256;
    int n_rot = 64;
    int vocab_size = 248320;
    int full_attn_interval = 4;

    int ssm_k_heads = 16;
    int ssm_v_heads = 48;
    int ssm_state_size = 128;
    int ssm_conv_channels = 10240;

    int idx_heads = 4;
    int idx_dim = 128;
    int idx_top_k = 2048;

    bool is_mla = false;
    bool has_mla = false;
    bool has_gqa = false;
    bool dfly2_paired_mla = false;
    int mla_rank = 0;
    int mla_max_rank = 0;
    int mla_rope_heads = 0;

    float eps = 1e-6f;
    float rope_base = 1e7f;

    const uint8_t* embd_host = nullptr;
    int embd_type = 0;
    size_t embd_row_bytes = 0;

    const float* out_norm = nullptr;
    Mat lm_head;
    Mat draft_head;
    std::vector<int32_t> draft_d2t;
    std::vector<int32_t> draft_t2d;      // [vocab_size] -> shortlist idx or -1
    int32_t* d_draft_d2t = nullptr;      // [draft_vocab] on GPU
    int32_t* d_draft_t2d = nullptr;      // [vocab_size] on GPU
    const uint8_t* draft_embd_q8 = nullptr; // [draft_vocab, n_embd/32 * 34] on GPU

    struct MtpLayer {
        bool loaded = false;
        const float* enorm = nullptr;            // [N] f32
        const float* hnorm = nullptr;            // [N] f32
        const float* shared_head_norm = nullptr; // [N] f32
        const float* attn_norm = nullptr;        // [N] f32
        const float* post_norm = nullptr;        // [N] f32
        const float* q_norm = nullptr;           // [256] f32
        const float* k_norm = nullptr;           // [256] f32
        Mat eh_proj;                             // [2*N, N]
        Mat wq, wk, wv, wo;
        Mat ffn_gate, ffn_up, ffn_down;
    } mtp;

    std::vector<Layer> layers;
    std::vector<void*> device_allocs;

    ~Model() {
        for (void* p : device_allocs) cudaFree(p);
    }

    void dequant_embd(int32_t tok, float* dst) const {
        if (tok < 0 || tok >= vocab_size) {
            std::memset(dst, 0, (size_t) n_embd * sizeof(float));
            return;
        }
        const uint8_t* row = embd_host + (size_t) tok * embd_row_bytes;
        if (embd_type == 0) {
            std::memcpy(dst, row, (size_t) n_embd * sizeof(float));
        } else if (embd_type == 1) {
            for (int i = 0; i < n_embd; ++i) dst[i] = strata::fp16_to_fp32(strata::read_u16(row + 2 * i));
        } else if (embd_type == 30) {
            for (int i = 0; i < n_embd; ++i) dst[i] = strata::bf16_to_fp32(strata::read_u16(row + 2 * i));
        } else if (embd_type == 8) {
            for (int b = 0; b < n_embd / 32; ++b) strata::dequantize_q8_0(row + b * 34, dst + b * 32);
        } else if (embd_type == 12) {
            for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q4_K(row + b * 144, dst + b * 256);
        } else if (embd_type == 13) {
            for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q5_K(row + b * 176, dst + b * 256);
        } else if (embd_type == 14) {
            for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q6_K(row + b * 210, dst + b * 256);
        } else {
            std::fprintf(stderr, "strata-qsa27b: unsupported token_embd type %d\n", embd_type);
            std::exit(1);
        }
    }
};

static std::vector<float> dequant_to_host_f32(const strata::TensorInfo& t, const uint8_t* src) {
    const size_t n = (size_t) t.elements();
    std::vector<float> h(n);
    if (t.type == 0) {
        std::memcpy(h.data(), src, n * 4);
    } else if (t.type == 1) {
        for (size_t i = 0; i < n; ++i) h[i] = strata::fp16_to_fp32(strata::read_u16(src + 2 * i));
    } else if (t.type == 30) {
        for (size_t i = 0; i < n; ++i) h[i] = strata::bf16_to_fp32(strata::read_u16(src + 2 * i));
    } else if (t.type == 8 && n % 32 == 0) {
        for (size_t b = 0; b < n / 32; ++b) strata::dequantize_q8_0(src + b * 34, h.data() + b * 32);
    } else {
        std::fprintf(stderr, "strata-qsa27b: unsupported dequant type %u for %s\n", t.type, t.name.c_str());
        std::exit(1);
    }
    return h;
}

static __half* upload_f16_vec(Model& m, const std::vector<float>& h) {
    std::vector<__half> h16(h.size());
    for (size_t i = 0; i < h.size(); ++i) h16[i] = __float2half(h[i]);
    __half* d = nullptr;
    CK(cudaMalloc(&d, h16.size() * 2));
    CK(cudaMemcpy(d, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice));
    m.device_allocs.push_back(d);
    return d;
}

static float* upload_f32(Model& m, const strata::TensorInfo& t, const uint8_t* src) {
    const size_t n = (size_t) t.elements();
    std::vector<float> h(n);
    if (t.type == 0) {
        std::memcpy(h.data(), src, n * 4);
    } else if (t.type == 1) {
        for (size_t i = 0; i < n; ++i) h[i] = strata::fp16_to_fp32(strata::read_u16(src + 2 * i));
    } else if (t.type == 30) {
        for (size_t i = 0; i < n; ++i) h[i] = strata::bf16_to_fp32(strata::read_u16(src + 2 * i));
    } else if (t.type == 8 && n % 32 == 0) {
        for (size_t b = 0; b < n / 32; ++b) strata::dequantize_q8_0(src + b * 34, h.data() + b * 32);
    } else if (t.type == 11 && n % 256 == 0) {
        for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q3_K(src + b * 110, h.data() + b * 256);
    } else if (t.type == 12 && n % 256 == 0) {
        for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q4_K(src + b * 144, h.data() + b * 256);
    } else if (t.type == 13 && n % 256 == 0) {
        for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q5_K(src + b * 176, h.data() + b * 256);
    } else if (t.type == 14 && n % 256 == 0) {
        for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q6_K(src + b * 210, h.data() + b * 256);
    } else if (t.type == 23 && n % 256 == 0) {
        for (size_t b = 0; b < n / 256; ++b) strata::dequantize_iq4_xs(src + b * 136, h.data() + b * 256);
    } else {
        std::fprintf(stderr, "strata-qsa27b: unsupported f32 upload type %u for %s\n", t.type, t.name.c_str());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, n * 4));
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    m.device_allocs.push_back(d);
    return d;
}

__global__ void k_gather_embd_q8_0(const uint8_t* __restrict__ table_q8, int row_idx,
                                   float* __restrict__ dst, int n_embd) {
    const int b = blockIdx.x;
    const int i = threadIdx.x; // 0..31
    const int nb = n_embd >> 5;
    if (b >= nb) return;
    const uint8_t* blk = table_q8 + ((size_t) row_idx * (size_t) nb + (size_t) b) * 34;
    const uint16_t d16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(d16));
    const int8_t q = (int8_t) blk[2 + i];
    dst[(b << 5) + i] = d * (float) q;
}

static bool parse_qsa_layer_spec(const std::string& spec_in, int n_layers, int interval,
                                 std::vector<bool>& out_mask, std::string& err) {
    out_mask.assign((size_t) n_layers, false);
    if (spec_in.empty() || spec_in == "none") return true;
    std::string spec = spec_in;
    if (spec == "top3") spec = "27,47,35";
    else if (spec == "top5") spec = "27,47,35,43,31";
    else if (spec == "top6") spec = "27,47,35,43,31,63";
    else if (spec == "top8") spec = "27,47,35,43,31,39,63,23";
    else if (spec == "top13" || spec == "non-dfly2") spec = "3,7,11,15,19,23,27,31,35,39,43,47,63";
    else if (spec == "all") {
        for (int l = 0; l < n_layers; ++l) {
            if ((l + 1) % interval == 0) out_mask[(size_t) l] = true;
        }
        return true;
    }
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int l = -1;
        try {
            l = std::stoi(item);
        } catch (...) {
            err = "invalid QSA layer id '" + item + "' in spec '" + spec_in + "'";
            return false;
        }
        if (l < 0 || l >= n_layers || ((l + 1) % interval != 0)) {
            err = "layer " + std::to_string(l) + " is not a valid QSA layer (interval=" + std::to_string(interval) + ")";
            return false;
        }
        out_mask[(size_t) l] = true;
    }
    return true;
}

static bool load_model(const std::string& path, Model& m, std::string& err, bool want_mtp = false,
                       int draft_vocab = 0, const std::string& draft_vocab_file = "",
                       const std::string& teacher_path = "", const std::string& gqa_layers_spec = "",
                       const std::string& dense_layers_spec = "") {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    const auto& meta = gm.meta();

    const std::string p = "qwen35.";
    auto get_u = [&](const std::string& k, int def) -> int {
        if (const auto* v = meta.get(p + k)) return (int) v->u;
        return def;
    };
    auto get_f = [&](const std::string& k, float def) -> float {
        if (const auto* v = meta.get(p + k)) return (float) v->num();
        return def;
    };

    const int block_count = get_u("block_count", 65);
    const int n_mtp = get_u("nextn_predict_layers", 1);
    m.n_layers = block_count - n_mtp;
    m.n_embd = get_u("embedding_length", 5120);
    m.n_ff = get_u("feed_forward_length", 17408);
    m.n_head = get_u("attention.head_count", 24);
    m.n_head_kv = get_u("attention.head_count_kv", 4);
    m.head_dim = get_u("attention.key_length", 256);
    m.n_rot = get_u("rope.dimension_count", 64);
    m.full_attn_interval = get_u("full_attention_interval", 4);
    m.ssm_k_heads = get_u("ssm.group_count", 16);
    m.ssm_v_heads = get_u("ssm.time_step_rank", 48);
    m.ssm_state_size = get_u("ssm.state_size", 128);
    m.ssm_conv_channels = 2 * m.ssm_k_heads * m.ssm_state_size + m.ssm_v_heads * m.ssm_state_size;
    m.idx_heads = get_u("attention.indexer.head_count", 4);
    m.idx_dim = get_u("attention.indexer.key_length", 128);
    m.idx_top_k = get_u("attention.indexer.top_k", 2048);
    m.eps = get_f("attention.layer_norm_rms_epsilon", 1e-6f);
    m.rope_base = get_f("rope.freq_base", 1e7f);
    m.mla_rank = get_u("attention.mla_kv_lora_rank", 0);
    const bool file_is_mla = (m.mla_rank > 0);
    if (file_is_mla) {
        m.mla_rope_heads = get_u("attention.mla_num_rope_heads", m.n_head_kv);
        if (m.mla_rope_heads != m.n_head_kv) {
            err = "unsupported MLA config (expected rope_heads=n_head_kv)";
            return false;
        }
    }

    std::vector<bool> gqa_mask, dense_mask;
    if (!parse_qsa_layer_spec(gqa_layers_spec, m.n_layers, m.full_attn_interval, gqa_mask, err)) return false;
    if (!parse_qsa_layer_spec(dense_layers_spec, m.n_layers, m.full_attn_interval, dense_mask, err)) return false;
    int n_gqa_swap = 0;
    for (int l = 0; l < m.n_layers; ++l) if (gqa_mask[(size_t) l]) ++n_gqa_swap;
    if (file_is_mla && n_gqa_swap > 0) {
        if (teacher_path.empty()) {
            err = "--teacher-gguf <path> required when --gqa-layers selects MLA layers";
            return false;
        }
        m.teacher_file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(teacher_path));
    }

    uint64_t vram_bytes = 0;
    auto find_in = [&](const strata::GgufModel& src_gm, const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const auto* t = src_gm.find(name, &s);
        if (!t) {
            err = "missing tensor: " + name;
            return nullptr;
        }
        return t;
    };
    auto f32_in = [&](const strata::GgufModel& src_gm, const std::string& name) -> const float* {
        size_t s = 0;
        const auto* t = find_in(src_gm, name, s);
        if (!t) { std::fprintf(stderr, "strata-qsa27b: %s\n", err.c_str()); std::exit(1); }
        vram_bytes += t->elements() * 4;
        return upload_f32(m, *t, src_gm.shard(s).tensor_data(*t));
    };
    auto mat_in = [&](const strata::GgufModel& src_gm, const std::string& name) -> Mat {
        size_t s = 0;
        const auto* t = find_in(src_gm, name, s);
        if (!t) { std::fprintf(stderr, "strata-qsa27b: %s\n", err.c_str()); std::exit(1); }
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-qsa27b: %s type %u unsupported by native_mmvq\n", name.c_str(), t->type);
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, src_gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.device_allocs.push_back(d);
        vram_bytes += nb;
        w.d = d;
        return w;
    };
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* { return find_in(gm, name, s); };
    auto f32 = [&](const std::string& name) -> const float* { return f32_in(gm, name); };
    auto mat = [&](const std::string& name) -> Mat { return mat_in(gm, name); };

    {
        size_t s = 0;
        const auto* t = find("token_embd.weight", s);
        if (!t) return false;
        m.embd_host = gm.shard(s).tensor_data(*t);
        m.embd_type = (int) t->type;
        m.vocab_size = (int) t->shape[1];
        int be = 0, bb = 0;
        strata::block_geometry((uint32_t) m.embd_type, be, bb);
        m.embd_row_bytes = (size_t) (m.n_embd / be) * (size_t) bb;
    }

    m.out_norm = f32("output_norm.weight");
    m.lm_head = mat("output.weight");
    if (m.lm_head.type == 14 && K::native_q6_k_packed_enabled()) K::native_q6_k_pack(m.lm_head.d, m.lm_head.n_in, m.lm_head.n_out, "lm_head");

    if ((!draft_vocab_file.empty()) || (draft_vocab > 0 && draft_vocab < m.vocab_size)) {
        const auto td0 = Clock::now();
        std::vector<uint8_t> picked((size_t) m.vocab_size, 0);
        int n_spec = 0; (void) n_spec;
        if (!draft_vocab_file.empty()) {
            std::ifstream ifs(draft_vocab_file);
            if (!ifs) {
                err = "cannot open --draft-vocab-file: " + draft_vocab_file;
                return false;
            }
            int32_t id = 0;
            while (ifs >> id) {
                if (id >= 0 && id < m.vocab_size && !picked[(size_t) id]) {
                    picked[(size_t) id] = 1;
                    m.draft_d2t.push_back(id);
                }
            }
            // Pad up to multiple of 256 if needed
            const int target_v = std::min(m.vocab_size, std::max(256, (((int) m.draft_d2t.size() + 255) / 256) * 256));
            for (int32_t fid = 0; fid < m.vocab_size && (int) m.draft_d2t.size() < target_v; ++fid) {
                if (!picked[(size_t) fid]) { picked[(size_t) fid] = 1; m.draft_d2t.push_back(fid); }
            }
        } else {
            const int target_v = std::min(m.vocab_size, std::max(256, (draft_vocab / 256) * 256));
            m.draft_d2t.reserve((size_t) target_v);
            auto add_id = [&](int32_t id) {
                if (id >= 0 && id < m.vocab_size && !picked[(size_t) id] && (int) m.draft_d2t.size() < target_v) {
                    picked[(size_t) id] = 1;
                    m.draft_d2t.push_back(id);
                }
            };
            for (int32_t id = std::max(0, m.vocab_size - 512); id < m.vocab_size; ++id) { add_id(id); ++n_spec; }
            for (int32_t id = 0; id < m.vocab_size && (int) m.draft_d2t.size() < target_v; ++id) { add_id(id); }
        }
        std::sort(m.draft_d2t.begin(), m.draft_d2t.end());
        const int actual_v = (int) m.draft_d2t.size();

        size_t s_out = 0;
        const auto* t_out = find("output.weight", s_out);
        if (t_out) {
            const uint8_t* raw_out = gm.shard(s_out).tensor_data(*t_out);
            int be = 0, bb = 0;
            strata::block_geometry((uint32_t) t_out->type, be, bb);
            const size_t src_row_bytes = (size_t) (m.n_embd / be) * (size_t) bb;
            const size_t nb_row = (size_t) m.n_embd / 32;
            const size_t dst_row_bytes = nb_row * 18;
            std::vector<uint8_t> q4_host((size_t) actual_v * dst_row_bytes);
            std::vector<float> row_f32((size_t) m.n_embd);
            for (int r = 0; r < actual_v; ++r) {
                const uint8_t* src_r = raw_out + (size_t) m.draft_d2t[(size_t) r] * src_row_bytes;
                if (t_out->type == 14) {
                    for (int b = 0; b < m.n_embd / 256; ++b) strata::dequantize_q6_K(src_r + b * 210, row_f32.data() + b * 256);
                } else if (t_out->type == 8) {
                    for (int b = 0; b < m.n_embd / 32; ++b) strata::dequantize_q8_0(src_r + b * 34, row_f32.data() + b * 32);
                } else if (t_out->type == 12) {
                    for (int b = 0; b < m.n_embd / 256; ++b) strata::dequantize_q4_K(src_r + b * 144, row_f32.data() + b * 256);
                } else if (t_out->type == 13) {
                    for (int b = 0; b < m.n_embd / 256; ++b) strata::dequantize_q5_K(src_r + b * 176, row_f32.data() + b * 256);
                } else if (t_out->type == 1) {
                    for (int i = 0; i < m.n_embd; ++i) row_f32[(size_t) i] = strata::fp16_to_fp32(strata::read_u16(src_r + 2 * i));
                } else if (t_out->type == 30) {
                    for (int i = 0; i < m.n_embd; ++i) row_f32[(size_t) i] = strata::bf16_to_fp32(strata::read_u16(src_r + 2 * i));
                } else {
                    std::memcpy(row_f32.data(), src_r, (size_t) m.n_embd * 4);
                }
                uint8_t* dst_r = q4_host.data() + (size_t) r * dst_row_bytes;
                for (size_t b = 0; b < nb_row; ++b) {
                    const float* v = row_f32.data() + b * 32;
                    float amax = 0.0f, max_val = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float av = fabsf(v[j]);
                        if (av > amax) { amax = av; max_val = v[j]; }
                    }
                    const float d = max_val / -8.0f;
                    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    const uint16_t d16 = __half_as_ushort(__float2half(d));
                    uint8_t* blk = dst_r + b * 18;
                    blk[0] = (uint8_t) (d16 & 0xFF);
                    blk[1] = (uint8_t) (d16 >> 8);
                    for (int j = 0; j < 16; ++j) {
                        int x0 = (int) (v[j] * id + 8.5f);
                        int x1 = (int) (v[j + 16] * id + 8.5f);
                        if (x0 < 0) x0 = 0; else if (x0 > 15) x0 = 15;
                        if (x1 < 0) x1 = 0; else if (x1 > 15) x1 = 15;
                        blk[2 + j] = (uint8_t) ((x0 & 0x0F) | ((x1 & 0x0F) << 4));
                    }
                }
            }
            uint8_t* d_dh = nullptr;
            CK(cudaMalloc(&d_dh, q4_host.size()));
            CK(cudaMemcpy(d_dh, q4_host.data(), q4_host.size(), cudaMemcpyHostToDevice));
            m.device_allocs.push_back(d_dh);
            vram_bytes += q4_host.size();
            m.draft_head.d = d_dh;
            m.draft_head.type = 2;
            m.draft_head.n_in = m.n_embd;
            m.draft_head.n_out = actual_v;
            // Also build GPU Q8_0 embedding table for the same shortlist (eliminates CPU dequant + H2D per draft slot)
            m.draft_t2d.assign((size_t) m.vocab_size, -1);
            for (int r = 0; r < actual_v; ++r) m.draft_t2d[(size_t) m.draft_d2t[(size_t) r]] = r;
            const size_t emb_row_q8 = nb_row * 34;
            std::vector<uint8_t> emb_q8_host((size_t) actual_v * emb_row_q8);
            for (int r = 0; r < actual_v; ++r) {
                m.dequant_embd(m.draft_d2t[(size_t) r], row_f32.data());
                uint8_t* dst_r = emb_q8_host.data() + (size_t) r * emb_row_q8;
                for (size_t b = 0; b < nb_row; ++b) {
                    const float* v = row_f32.data() + b * 32;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float av = fabsf(v[j]); if (av > amax) amax = av; }
                    const float d = amax / 127.0f;
                    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    const uint16_t d16 = __half_as_ushort(__float2half(d));
                    uint8_t* blk = dst_r + b * 34;
                    blk[0] = (uint8_t) (d16 & 0xFF);
                    blk[1] = (uint8_t) (d16 >> 8);
                    int8_t* qs = (int8_t*) (blk + 2);
                    for (int j = 0; j < 32; ++j) {
                        int qi = (int) lrintf(v[j] * inv_d);
                        if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
                        qs[j] = (int8_t) qi;
                    }
                }
            }
            uint8_t* d_emb = nullptr;
            CK(cudaMalloc(&d_emb, emb_q8_host.size()));
            CK(cudaMemcpy(d_emb, emb_q8_host.data(), emb_q8_host.size(), cudaMemcpyHostToDevice));
            m.device_allocs.push_back(d_emb);
            m.draft_embd_q8 = d_emb;
            vram_bytes += emb_q8_host.size();

            int32_t* dd2t = nullptr;
            int32_t* dt2d = nullptr;
            const size_t d2t_bytes = (size_t) actual_v * sizeof(int32_t);
            const size_t t2d_bytes = (size_t) m.vocab_size * sizeof(int32_t);
            CK(cudaMalloc(&dd2t, d2t_bytes));
            CK(cudaMalloc(&dt2d, t2d_bytes));
            CK(cudaMemcpy(dd2t, m.draft_d2t.data(), d2t_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dt2d, m.draft_t2d.data(), t2d_bytes, cudaMemcpyHostToDevice));
            m.device_allocs.push_back(dd2t);
            m.device_allocs.push_back(dt2d);
            m.d_draft_d2t = dd2t;
            m.d_draft_t2d = dt2d;
            vram_bytes += d2t_bytes + t2d_bytes;

            const double dms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            std::fprintf(stderr, "strata-qsa27b: built Q4_0 draft_head (%.1f MiB) + Q8_0 gpu_embd (%.1f MiB) for %d/%d vocab in %.0f ms\n",
                         (double) q4_host.size() / (1 << 20), (double) emb_q8_host.size() / (1 << 20),
                         actual_v, m.vocab_size, dms);
        }
    }

    m.layers.resize((size_t) m.n_layers);
    int qi = 0, gi = 0;
    for (int l = 0; l < m.n_layers; ++l) {
        Layer& y = m.layers[(size_t) l];
        auto L = [&](const char* suf) { return "blk." + std::to_string(l) + "." + suf; };
        y.is_qsa = ((l + 1) % m.full_attn_interval == 0);
        y.attn_norm = f32(L("attn_norm.weight"));
        y.post_norm = f32(L("post_attention_norm.weight"));

        if (!y.is_qsa) {
            y.gdn_idx = gi++;
            y.qkv = mat(L("attn_qkv.weight"));
            y.zg = mat(L("attn_gate.weight"));
            y.ssm_out = mat(L("ssm_out.weight"));
            y.alpha = f32(L("ssm_alpha.weight"));
            y.beta = f32(L("ssm_beta.weight"));
            y.conv = f32(L("ssm_conv1d.weight"));
            y.dt = f32(L("ssm_dt.bias"));
            y.ssm_a = f32(L("ssm_a"));
            y.ssm_norm = f32(L("ssm_norm.weight"));
        } else {
            y.qsa_idx = qi++;
            y.is_mla = file_is_mla && !gqa_mask[(size_t) l];
            y.force_dense = dense_mask[(size_t) l];
            y.wq = mat(L("attn_q.weight"));
            y.q_norm = f32(L("attn_q_norm.weight"));
            if (!y.is_mla) {
                m.has_gqa = true;
                const strata::GgufModel& kvo_gm = (file_is_mla && m.teacher_file) ? *m.teacher_file : gm;
                y.wk = mat_in(kvo_gm, L("attn_k.weight"));
                y.wv = mat_in(kvo_gm, L("attn_v.weight"));
                y.k_norm = f32_in(kvo_gm, L("attn_k_norm.weight"));
                y.wo = mat_in(kvo_gm, L("attn_output.weight"));
            } else {
                m.has_mla = true;
                y.wo = mat(L("attn_output.weight"));
                y.k_norm = f32(L("attn_k_norm.weight"));
                y.w_dkv = mat(L("attn_kv_a_mqa.weight"));
                y.mla_rank = y.w_dkv.n_out;
                if (y.mla_rank <= 0 || (y.mla_rank % 32) != 0 || y.mla_rank > 1024) {
                    err = "unsupported per-layer MLA rank at layer " + std::to_string(l) + ": " + std::to_string(y.mla_rank);
                    return false;
                }
                if (y.mla_rank > m.mla_max_rank) m.mla_max_rank = y.mla_rank;
                y.w_kr = mat(L("attn_k_rope.weight"));
                size_t skb = 0, svb = 0, skn = 0;
                const auto* tkb = find(L("attn_k_b.weight"), skb);
                const auto* tvb = find(L("attn_v_b.weight"), svb);
                const auto* tkn = find(L("attn_k_norm.weight"), skn);
                if (!tkb || !tvb || !tkn) return false;
                auto h_kb = dequant_to_host_f32(*tkb, gm.shard(skb).tensor_data(*tkb));
                auto h_vb = dequant_to_host_f32(*tvb, gm.shard(svb).tensor_data(*tvb));
                auto h_kn = dequant_to_host_f32(*tkn, gm.shard(skn).tensor_data(*tkn));
                const int nope_dim = m.head_dim - m.n_rot;
                if (h_kb.size() != (size_t) m.n_head_kv * nope_dim * y.mla_rank ||
                    h_vb.size() != (size_t) m.n_head_kv * m.head_dim * y.mla_rank) {
                    err = "MLA projection shape mismatch at layer " + std::to_string(l);
                    return false;
                }
                y.w_kb_f16 = upload_f16_vec(m, h_kb);
                y.w_vb_f16 = upload_f16_vec(m, h_vb);
                // Reconstruct unfused w_uk_raw [4, 192, R] from fused w_kb [4, R, 192] / gamma_nope
                std::vector<float> h_uk_raw((size_t) m.n_head_kv * nope_dim * y.mla_rank);
                for (int g = 0; g < m.n_head_kv; ++g) {
                    for (int c = 0; c < y.mla_rank; ++c) {
                        for (int d = 0; d < nope_dim; ++d) {
                            const float gn = h_kn[m.n_rot + d];
                            h_uk_raw[((size_t) g * nope_dim + d) * y.mla_rank + c] =
                                h_kb[((size_t) g * y.mla_rank + c) * nope_dim + d] / gn;
                        }
                    }
                }
                y.w_uk_raw_f16 = upload_f16_vec(m, h_uk_raw);
                vram_bytes += (h_kb.size() + h_vb.size() + h_uk_raw.size()) * 2;
            }
            y.idx_q_proj = f32(L("indexer.q_proj.weight"));
            y.idx_k_proj = f32(L("indexer.k_proj.weight"));
            y.idx_q_norm = f32(L("indexer.q_norm.weight"));
            y.idx_k_pre_norm = f32(L("indexer.k_norm.pre_weight"));
            y.idx_k_norm = f32(L("indexer.k_norm.weight"));
        }
        y.ffn_gate = mat(L("ffn_gate.weight"));
        y.ffn_up = mat(L("ffn_up.weight"));
        y.ffn_down = mat(L("ffn_down.weight"));
    }
    m.n_qsa = qi;
    m.n_gdn = gi;
    m.is_mla = m.has_mla;
    m.dfly2_paired_mla = (m.n_layers > 59 && m.layers[51].is_mla && m.layers[55].is_mla && m.layers[59].is_mla);
    if (file_is_mla && m.has_gqa) {
        std::string swapped_list;
        for (int l = 0; l < m.n_layers; ++l) {
            if (m.layers[(size_t) l].is_qsa && !m.layers[(size_t) l].is_mla) {
                if (!swapped_list.empty()) swapped_list += ",";
                swapped_list += std::to_string(l);
            }
        }
        std::fprintf(stderr, "strata-qsa27b: swapped QSA layers to teacher GQA (%s) from %s\n",
                     swapped_list.c_str(), teacher_path.c_str());
    }
    if (!dense_layers_spec.empty() && dense_layers_spec != "none") {
        std::string dlist;
        for (int l = 0; l < m.n_layers; ++l) {
            if (m.layers[(size_t) l].force_dense) {
                if (!dlist.empty()) dlist += ",";
                dlist += std::to_string(l);
            }
        }
        if (!dlist.empty()) {
            std::fprintf(stderr, "strata-qsa27b: forced dense attention on QSA layers (%s)\n", dlist.c_str());
        }
    }

    if (want_mtp && n_mtp > 0) {
        size_t s_chk = 0;
        const std::string mp = "blk." + std::to_string(m.n_layers) + ".";
        if (gm.find(mp + "nextn.eh_proj.weight", &s_chk)) {
            auto ML = [&](const char* suf) { return mp + suf; };
            m.mtp.enorm = f32(ML("nextn.enorm.weight"));
            m.mtp.hnorm = f32(ML("nextn.hnorm.weight"));
            m.mtp.shared_head_norm = f32(ML("nextn.shared_head_norm.weight"));
            m.mtp.eh_proj = mat(ML("nextn.eh_proj.weight"));
            m.mtp.attn_norm = f32(ML("attn_norm.weight"));
            m.mtp.post_norm = f32(ML("post_attention_norm.weight"));
            m.mtp.wq = mat(ML("attn_q.weight"));
            m.mtp.wk = mat(ML("attn_k.weight"));
            m.mtp.wv = mat(ML("attn_v.weight"));
            m.mtp.wo = mat(ML("attn_output.weight"));
            m.mtp.q_norm = f32(ML("attn_q_norm.weight"));
            m.mtp.k_norm = f32(ML("attn_k_norm.weight"));
            m.mtp.ffn_gate = mat(ML("ffn_gate.weight"));
            m.mtp.ffn_up = mat(ML("ffn_up.weight"));
            m.mtp.ffn_down = mat(ML("ffn_down.weight"));
            m.mtp.loaded = true;
            std::fprintf(stderr, "strata-qsa27b: loaded native MTP layer blk.%d (Q6_K/Q8_0)\n", m.n_layers);
        } else {
            std::fprintf(stderr, "strata-qsa27b: WARNING --mtp requested but blk.%d.nextn.eh_proj.weight not found in GGUF\n", m.n_layers);
        }
    }

    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::fprintf(stderr,
                 "strata-qsa27b: loaded %d layers (%d GDN + %d QSA v2), %.2f GiB weights in %.2fs (%.2f GiB VRAM free)\n",
                 m.n_layers, m.n_gdn, m.n_qsa, (double) vram_bytes / (1 << 30), sec, (double) fr / (1 << 30));
    return true;
}

static float host_splitmix_uniform(uint64_t seed, uint64_t ctr) {
    uint64_t z = (seed ^ 0x9e3779b97f4a7c15ULL) + ctr * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (float) (z >> 40) * (1.0f / 16777216.0f);
}

static void qrow_top2_stats(const int32_t* qrow, float& p1, float& p2, int& count) {
    p1 = 0.0f;
    p2 = 0.0f;
    count = 0;
    const float* qp = reinterpret_cast<const float*>(qrow + strata::core::kSpecQEntries);
    for (int i = 0; i < strata::core::kSpecQEntries && qrow[i] >= 0; ++i) {
        const float pr = qp[i];
        ++count;
        if (pr > p1) {
            p2 = p1;
            p1 = pr;
        } else if (pr > p2) {
            p2 = pr;
        }
    }
}

static bool build_masked_q2_and_draw(const int32_t* h_q_raw, int32_t forbid_tok,
                                     uint64_t seed, uint64_t ctr, int32_t* h_q2_out,
                                     int32_t& out_tok, float& out_pmax, float& out_rem_mass) {
    const float* q_pr = reinterpret_cast<const float*>(h_q_raw + strata::core::kSpecQEntries);
    int32_t ids[strata::core::kSpecQEntries];
    double prs[strata::core::kSpecQEntries];
    int cnt = 0;
    double rem_mass = 0.0;
    for (int i = 0; i < strata::core::kSpecQEntries && h_q_raw[i] >= 0; ++i) {
        const int32_t id = h_q_raw[i];
        const float pr = q_pr[i];
        if (id == forbid_tok || !(pr > 0.0f)) continue;
        ids[cnt] = id;
        prs[cnt] = (double) pr;
        rem_mass += (double) pr;
        ++cnt;
    }
    out_rem_mass = (float) rem_mass;
    float* q2_pr = reinterpret_cast<float*>(h_q2_out + strata::core::kSpecQEntries);
    if (cnt == 0 || rem_mass <= 1e-7) {
        for (int i = 0; i < strata::core::kSpecQEntries; ++i) {
            h_q2_out[i] = -1;
            q2_pr[i] = 0.0f;
        }
        out_pmax = 0.0f;
        return false;
    }
    double pmax = 0.0;
    for (int i = 0; i < cnt; ++i) {
        prs[i] /= rem_mass;
        if (prs[i] > pmax) pmax = prs[i];
        h_q2_out[i] = ids[i];
        q2_pr[i] = (float) prs[i];
    }
    for (int i = cnt; i < strata::core::kSpecQEntries; ++i) {
        h_q2_out[i] = -1;
        q2_pr[i] = 0.0f;
    }
    const float u = host_splitmix_uniform(seed, ctr);
    double cum = 0.0;
    int pick = cnt - 1;
    for (int i = 0; i < cnt; ++i) {
        cum += prs[i];
        if ((double) u < cum) { pick = i; break; }
    }
    out_tok = ids[pick];
    out_pmax = (float) pmax;
    return true;
}

class Engine {
public:
    int gemm_t = 8;
    bool do_profile = false;
    bool do_profile_detail = false;
    enum ProfBucket {
        PB_GDN_PROJ = 0, PB_GDN_RECUR, PB_QSA_PROJ, PB_IDX_PREP, PB_IDX_SCORE,
        PB_IDX_TOPK, PB_MLA_PROJ, PB_MLA_ATTN, PB_FFN, PB_HEAD, PB_OTHER, PB_COUNT
    };
    struct ProfSpan {
        cudaEvent_t a = nullptr;
        cudaEvent_t b = nullptr;
        int bucket = 0;
    };
    std::vector<ProfSpan> prof_pool;
    size_t prof_used = 0;
    double prof_pp_ms[PB_COUNT] = {};
    double prof_dec_ms[PB_COUNT] = {};
    double prof_ver_bms[PB_COUNT] = {};
    int prof_pp_calls = 0, prof_pp_toks = 0, prof_dec_calls = 0, prof_ver_calls = 0;
    int graph_hits_dec = 0, graph_hits_ver = 0, graph_misses = 0;
    bool adaptive_spec = true;
    // Strata hy4_spec.hip.h-style online cost model (ms), calibrated to V100 post-Phase-4 + sm_70 table
    static constexpr int kMaxMmvqT = 8;
    static constexpr int kMaxVerify = 8;
    static constexpr double kInitBbMs = 3.2;
    static constexpr double kInitSlotMs = 0.45;
    static constexpr double kInitVerMs[kMaxVerify + 1] = {0.0, 26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5};
    double ema_bb_ms = kInitBbMs;
    double ema_slot_ms = kInitSlotMs;
    double ema_ver_ms[kMaxVerify + 1] = {0.0, 26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5};
    double sample_alpha_num = 3.0;
    double sample_alpha_den = 5.0;
    static constexpr int kSpecHistCap = strata::core::kCoupledHistCap;

    const Model* m = nullptr;
    int ctx = 32768;
    int max_chunk = 512;
    int max_blks = 0;
    int pos = 0;

    cudaStream_t st = nullptr;
    cudaStream_t st_gdn = nullptr;
    cudaEvent_t ev_ver_done = nullptr;
    cudaEvent_t ev_gdn_done = nullptr;
    cudaEvent_t ev_df_bb0 = nullptr;
    cudaEvent_t ev_df_bb1 = nullptr;
    cudaEvent_t ev_df_sl0 = nullptr;
    cudaEvent_t ev_df_sl1 = nullptr;
    cudaEvent_t ev_df_hd1 = nullptr;
    cudaEvent_t ev_embd_dma = nullptr;
    bool gdn_async_pending = false;
    bool embd_dma_pending = false;
    cublasHandle_t blas = nullptr;
    strata::prefill::Gemm gemm;

    // GDN states
    std::vector<float*> S;
    std::vector<float*> conv;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;

    // QSA KV cache (per-layer GQA quantized or FP16) + Indexer state
    int gqa_k_fmt = kMtpKvFp16;
    int gqa_v_fmt = kMtpKvFp16;
    std::vector<uint8_t*> kc, vc;
    // QSA-MLA compressed 3-buffer KV cache (Milestone 14: 744 B/tok/layer Q4_0, 936 B Q8_0)
    bool mla_kv_q8 = false;
    bool mla_krope_q8 = true;
    std::vector<uint8_t*> mla_c_kv;
    std::vector<uint8_t*> mla_k_rope;
    std::vector<float*> mla_k_inv_rms;
    float *mla_c_raw = nullptr, *mla_kr_raw = nullptr, *mla_u_f32 = nullptr;
    float *mla_q_rope = nullptr, *mla_q_lat_f32 = nullptr, *mla_pacc = nullptr, *mla_ctx_f32 = nullptr;
    __half *mla_c_f16 = nullptr, *mla_q_nope_f16 = nullptr, *mla_out_lat_f16 = nullptr;
    __half *mla_tc_c_f16 = nullptr, *mla_tc_kr_f16 = nullptr, *mla_tc_qr_f16 = nullptr, *mla_tc_ql_f16 = nullptr;
    std::vector<__half*> idx_k_pre;
    std::vector<__half*> idx_pooled;

    // DFly2 Index Share snapshots for paired layers L51 (qi=12), L55 (qi=13), L59 (qi=14)
    int32_t* snap_top_blocks[3] = {nullptr, nullptr, nullptr};
    int32_t snap_n_sel[3] = {0, 0, 0};
    // Per-row verify snapshots (up to kMaxVerify rows) so we pick row `n_accept` after verify!
    int32_t* ver_top_blocks[3] = {nullptr, nullptr, nullptr};
    int32_t ver_n_sel[3][kMaxVerify] = {};
    int32_t* d_ver_n_sel[3] = {nullptr, nullptr, nullptr};
    int32_t* d_pos = nullptr;
    bool use_cuda_graph = true;
    bool use_hmma_verify = false;
    cudaGraphExec_t graph_dec = nullptr;
    cudaGraphExec_t graph_ver[kMaxVerify + 1] = {};
    cudaGraphExec_t graph_dec_long = nullptr;
    cudaGraphExec_t graph_ver_long[kMaxVerify + 1] = {};
    cudaGraphExec_t graph_ver_tree[kMaxVerify + 1] = {};
    cudaGraphExec_t graph_ver_tree_long[kMaxVerify + 1] = {};
    float* d_last_h = nullptr;    // [N] target final hidden state at pos - 1
    float* d_tok_emb = nullptr;   // [N] single token embedding staging for DFly2
    float* d_anchor_emb = nullptr; // [N] dedicated anchor embedding for FoRE (isolated from d_tok_emb)
    float* d_vis_c1_emb = nullptr; // [N] visible slot-1 embedding staging for FoRE 1b/2a
    TreeDesc* d_tree_desc = nullptr;
    std::vector<__half*> idx_stage;
    __half* idx_pool_tmp = nullptr;
    int32_t* d_spec_qrows_b = nullptr;
    int32_t* d_pick2 = nullptr;
    float* d_prob2 = nullptr;
    float* d_am_pmax2 = nullptr;
    int32_t* d_am_pidx2 = nullptr;
    float* d_am_max2 = nullptr;
    int fore_mode = 2; // 0=1a, 1=1b, 2=2a
    bool fore_vis = false;
    bool fore_mtp_shortlist = false;
    float fore_fork_p1 = 0.65f;
    float fore_sampled_fork_p1 = 0.0f;
    float fore_fork_p2 = 0.15f;
    double prof_fore_mtp_ms = 0.0;
    int fore_forks = 0, fore_a_hits = 0, fore_b_hits = 0, fore_misses = 0, fore_b_bonus_toks = 0;
    // Indexer pinning (Phase 1B): sink + recent disjoint additive pinning, top-512 interior
    bool idx_pin_enable = true;
    int idx_pin_sink = kQsaPinSinkDefault;
    int idx_pin_recent = kQsaPinRecentDefault;
    int eff_pin_sink() const { return idx_pin_enable ? idx_pin_sink : 0; }
    int eff_pin_recent() const { return idx_pin_enable ? idx_pin_recent : 0; }
    int eff_max_sel_blocks() const {
        return std::min(kQsaMaxSelBlocks, kQsaTopBlocks + eff_pin_sink() + eff_pin_recent());
    }

    // Native MTP (blk.64) 1-layer quantized KV cache + Sink+Window Ring (Phase 1C)
    uint8_t* kc_mtp = nullptr;
    uint8_t* vc_mtp = nullptr;
    int mtp_k_fmt = kMtpKvQ8_0;
    int mtp_v_fmt = kMtpKvQ8_0;
    bool mtp_ring_enable = true;
    int mtp_ring_sink = kMtpRingSinkDefault;
    int mtp_ring_win = kMtpRingWinDefault;
    int mtp_ring_cap() const { return mtp_ring_enable ? (mtp_ring_sink + mtp_ring_win) : 0; }
    int mtp_kv_slots() const { return mtp_ring_enable ? (mtp_ring_sink + mtp_ring_win + kMtpSpecScratchSlots) : ctx; }
    float *mtp_pacc = nullptr, *mtp_pm = nullptr, *mtp_pl = nullptr;
    float* d_mtp_emb = nullptr;
    float* d_mtp_cat = nullptr;
    float* d_mtp_x = nullptr;
    float* d_mtp_h_save = nullptr;
    int64_t gemm_scratch_elems = 0;

    // Scratch buffers
    float *x = nullptr, *h = nullptr, *y = nullptr;
    float *qkv = nullptr, *hc = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr, *gdn_y = nullptr;
    __half *gdn_W = nullptr, *gdn_Qsc = nullptr, *gdn_Ksc = nullptr;
    float *gdn_U = nullptr, *gdn_L = nullptr, *gdn_Gend = nullptr, *gdn_oraw = nullptr;
    float *qg = nullptr, *kx = nullptr, *vx = nullptr, *q = nullptr, *gate = nullptr, *att = nullptr;
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;
    static constexpr int kMaxDenseL = (kQsaTopBlocks + 1) * kQsaBlock;
    __half *q_tc_f16 = nullptr, *attn_p_f16 = nullptr;
    float *attn_s_f32 = nullptr, *attn_o_f32 = nullptr;
    float *idx_q_raw = nullptr, *idx_k_raw = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
    int32_t *top_blocks = nullptr, *n_sel = nullptr;
    float *ff_g = nullptr, *ff_u = nullptr, *ff_h = nullptr;
    float *logits = nullptr;
    int32_t* d_pick = nullptr;
    float* d_prob = nullptr;
    float* d_am_pmax = nullptr;
    int32_t* d_am_pidx = nullptr;
    float* d_am_max = nullptr;
    K::SamplerParams* d_spec_params = nullptr;
    int32_t* d_spec_ring = nullptr;
    int32_t* d_spec_step_rec = nullptr;
    int32_t* d_spec_qrows = nullptr;
    int32_t* d_spec_dtok = nullptr;
    int32_t* d_spec_hist = nullptr;
    void* d_spec_scratch = nullptr;
    std::vector<int32_t> h_spec_hist_buf;
    __half* x16 = nullptr;
    void* q8 = nullptr;
    void* q8_il = nullptr;
    int q8_il_cols = 0;

    float* h_embd_pin = nullptr;
    std::vector<void*> allocs;

    void* dalloc(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        allocs.push_back(p);
        return p;
    }

    bool init(const Model& model, int max_ctx, int chunk) {
        m = &model;
        ctx = max_ctx;
        max_chunk = chunk;
        max_blks = (ctx + kQsaBlock - 1) / kQsaBlock;

        CK(cudaStreamCreate(&st));
        CK(cudaStreamCreateWithFlags(&st_gdn, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_ver_done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_gdn_done, cudaEventDisableTiming));
        CK(cudaEventCreate(&ev_df_bb0));
        CK(cudaEventCreate(&ev_df_bb1));
        CK(cudaEventCreate(&ev_df_sl0));
        CK(cudaEventCreate(&ev_df_sl1));
        CK(cudaEventCreate(&ev_df_hd1));
        CK(cudaEventCreateWithFlags(&ev_embd_dma, cudaEventDisableTiming));
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return false;
        cublasSetStream(blas, st);
        std::string gerr;
        const int64_t gemm_elems = (int64_t) m->n_ff * m->n_embd;
        gemm_scratch_elems = gemm_elems;
        if (!gemm.init(st, gemm_elems, gerr)) {
            std::fprintf(stderr, "strata-qsa27b: gemm.init failed: %s\n", gerr.c_str());
            return false;
        }

        const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int C = m->ssm_conv_channels, HV = m->ssm_v_heads, Sdim = m->ssm_state_size;
        const int T = max_chunk;

        S.resize((size_t) m->n_gdn);
        conv.resize((size_t) m->n_gdn);
        v_qkv.resize((size_t) m->n_gdn);
        v_hc.resize((size_t) m->n_gdn);
        v_alpha.resize((size_t) m->n_gdn);
        v_beta.resize((size_t) m->n_gdn);
        for (int i = 0; i < m->n_gdn; ++i) {
            S[i] = (float*) dalloc((size_t) Sdim * HV * Sdim * 4);
            conv[i] = (float*) dalloc((size_t) C * 3 * 4);
            v_qkv[i] = (float*) dalloc((size_t) kMaxVerify * C * 4);
            v_hc[i] = (float*) dalloc((size_t) kMaxVerify * C * 4);
            v_alpha[i] = (float*) dalloc((size_t) kMaxVerify * HV * 4);
            v_beta[i] = (float*) dalloc((size_t) kMaxVerify * HV * 4);
        }

        kc.assign((size_t) m->n_qsa, nullptr);
        vc.assign((size_t) m->n_qsa, nullptr);
        idx_k_pre.resize((size_t) m->n_qsa);
        idx_pooled.resize((size_t) m->n_qsa);
        idx_stage.resize((size_t) m->n_qsa);
        for (int i = 0; i < m->n_qsa; ++i) {
            idx_k_pre[i] = (__half*) dalloc((size_t) kQsaIdxPreRing * kQsaIdxDim * 2);
            idx_pooled[i] = (__half*) dalloc((size_t) max_blks * kQsaIdxDim * 2);
            idx_stage[i] = (__half*) dalloc((size_t) kMaxVerify * kQsaIdxDim * 2);
        }
        idx_pool_tmp = (__half*) dalloc((size_t) 4 * kQsaIdxDim * 2);

        const bool scalar_sparse_env = (std::getenv("STRATA_SCALAR_SPARSE") != nullptr);
        bool all_wmma_ranks = m->has_mla && (H == 24 && HKV == 4);
        if (all_wmma_ranks) {
            for (const Layer& ly : m->layers) {
                if (ly.is_qsa && ly.is_mla && ly.mla_rank != 256 && ly.mla_rank != 384 && ly.mla_rank != 512) {
                    all_wmma_ranks = false;
                    break;
                }
            }
        }
        const int mla_splits_alloc = std::max(kQsaAttnSplits, kMlaDecSplits);

        if (m->has_mla) {
            preconfigure_mla_wmma_kernels();
            mla_c_kv.assign((size_t) m->n_qsa, nullptr);
            mla_k_rope.assign((size_t) m->n_qsa, nullptr);
            mla_k_inv_rms.assign((size_t) m->n_qsa, nullptr);
            const size_t kr_row_bytes = mla_krope_q8 ? (size_t) kMlaKRopeQ8RowBytes : (size_t) (m->n_rot * 2);
            size_t total_c_bytes = 0;
            int rank_sum = 0, n_mla_layers = 0;
            for (const Layer& ly : m->layers) {
                if (!ly.is_qsa || !ly.is_mla) continue;
                const int i = ly.qsa_idx;
                const size_t c_row_bytes = mla_kv_q8 ? (size_t) (ly.mla_rank / 32) * 34 : (size_t) (ly.mla_rank / 32) * 18;
                total_c_bytes += (size_t) ctx * c_row_bytes;
                rank_sum += ly.mla_rank;
                ++n_mla_layers;
                mla_c_kv[i] = (uint8_t*) dalloc((size_t) ctx * c_row_bytes);
                mla_k_rope[i] = (uint8_t*) dalloc((size_t) HKV * ctx * kr_row_bytes);
                mla_k_inv_rms[i] = (float*) dalloc((size_t) HKV * ctx * 4);
            }
            const int nope_dim = HD - m->n_rot;
            const int max_r = m->mla_max_rank > 0 ? m->mla_max_rank : kMlaRank;
            const int mla_pacc_t = (!scalar_sparse_env && all_wmma_ranks) ? kMaxVerify : T;
            mla_c_raw       = (float*) dalloc((size_t) T * max_r * 4);
            mla_c_f16       = (__half*) dalloc((size_t) T * max_r * 2);
            mla_kr_raw      = (float*) dalloc((size_t) T * HKV * m->n_rot * 4);
            mla_u_f32       = (float*) dalloc((size_t) HKV * T * nope_dim * 4);
            mla_q_rope      = (float*) dalloc((size_t) T * H * m->n_rot * 4);
            mla_q_nope_f16  = (__half*) dalloc((size_t) H * T * nope_dim * 2);
            mla_q_lat_f32   = (float*) dalloc((size_t) H * T * max_r * 4);
            mla_pacc        = (float*) dalloc((size_t) H * mla_pacc_t * mla_splits_alloc * max_r * 4);
            mla_out_lat_f16 = (__half*) dalloc((size_t) H * T * max_r * 2);
            mla_ctx_f32     = (float*) dalloc((size_t) H * T * HD * 4);
            mla_tc_c_f16    = (__half*) dalloc((size_t) kMaxDenseL * max_r * 2);
            mla_tc_kr_f16   = (__half*) dalloc((size_t) HKV * kMaxDenseL * 64 * 2);
            mla_tc_qr_f16   = (__half*) dalloc((size_t) H * T * 64 * 2);
            mla_tc_ql_f16   = (__half*) dalloc((size_t) H * T * max_r * 2);
            const double kv_gib = ((double) total_c_bytes + (double) n_mla_layers * ctx * (HKV * kr_row_bytes + HKV * 4)) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr, "strata-qsa27b: QSA-MLA enabled (layers=%d, avg_rank=%.1f, max_rank=%d, dr=%d, kv=%s, krope=%s, ctx=%d -> %.2f GiB KV)\n",
                         n_mla_layers, (double) rank_sum / std::max(1, n_mla_layers), max_r, m->mla_rope_heads,
                         mla_kv_q8 ? "Q8_0" : "Q4_0", mla_krope_q8 ? "Q8_0" : "FP16", ctx, kv_gib);
        }
        if (m->has_gqa) {
            const size_t gqa_k_rb = mtp_kv_row_bytes(gqa_k_fmt, HD);
            const size_t gqa_v_rb = mtp_kv_row_bytes(gqa_v_fmt, HD);
            size_t total_gqa_bytes = 0;
            int n_gqa_layers = 0;
            for (const Layer& ly : m->layers) {
                if (!ly.is_qsa || ly.is_mla) continue;
                const int i = ly.qsa_idx;
                kc[i] = (uint8_t*) dalloc((size_t) HKV * ctx * gqa_k_rb);
                vc[i] = (uint8_t*) dalloc((size_t) HKV * ctx * gqa_v_rb);
                total_gqa_bytes += (size_t) HKV * ctx * (gqa_k_rb + gqa_v_rb);
                ++n_gqa_layers;
            }
            auto fmt_name = [](int fmt) -> const char* {
                return (fmt == kMtpKvFp16) ? "FP16" : ((fmt == kMtpKvQ8_0) ? "Q8_0" : "Q4_0");
            };
            std::fprintf(stderr, "strata-qsa27b: QSA-GQA enabled (layers=%d, kv=%s/%s, ctx=%d -> %.2f GiB KV)\n",
                         n_gqa_layers, fmt_name(gqa_k_fmt), fmt_name(gqa_v_fmt), ctx,
                         (double) total_gqa_bytes / (1024.0 * 1024.0 * 1024.0));
        }
        for (int k = 0; k < 3; ++k) {
            snap_top_blocks[k] = (int32_t*) dalloc((size_t) kQsaMaxSelBlocks * sizeof(int32_t));
            ver_top_blocks[k] = (int32_t*) dalloc((size_t) kMaxVerify * kQsaMaxSelBlocks * sizeof(int32_t));
        }
        d_last_h = (float*) dalloc((size_t) N * 4);
        d_tok_emb = (float*) dalloc((size_t) N * 4);
        d_anchor_emb = (float*) dalloc((size_t) N * 4);
        d_vis_c1_emb = (float*) dalloc((size_t) N * 4);
        d_tree_desc = (TreeDesc*) dalloc(sizeof(TreeDesc));
        if (m->mtp.loaded) {
            if (H != HKV * 6 || HD != 256) {
                std::fprintf(stderr, "strata-qsa27b: MTP Flash-Decode requires G=6 and HD=256 (got H=%d HKV=%d HD=%d)\n",
                             H, HKV, HD);
                return false;
            }
            const size_t mtp_k_row_b = mtp_kv_row_bytes(mtp_k_fmt, HD);
            const size_t mtp_v_row_b = mtp_kv_row_bytes(mtp_v_fmt, HD);
            const int mtp_slots = mtp_kv_slots();
            kc_mtp = (uint8_t*) dalloc((size_t) HKV * mtp_slots * mtp_k_row_b);
            vc_mtp = (uint8_t*) dalloc((size_t) HKV * mtp_slots * mtp_v_row_b);
            CK(cudaMemset(kc_mtp, 0, (size_t) HKV * mtp_slots * mtp_k_row_b));
            CK(cudaMemset(vc_mtp, 0, (size_t) HKV * mtp_slots * mtp_v_row_b));
            const double mtp_mib = (double) HKV * mtp_slots * (mtp_k_row_b + mtp_v_row_b) / (1024.0 * 1024.0);
            if (mtp_ring_enable) {
                std::fprintf(stderr, "strata-qsa27b: blk.64 MTP Sink+Window Ring enabled (S=%d, W=%d, slots=%d -> %.2f MiB KV)\n",
                             mtp_ring_sink, mtp_ring_win, mtp_slots, mtp_mib);
            } else {
                std::fprintf(stderr, "strata-qsa27b: blk.64 MTP linear KV (slots=%d -> %.2f MiB KV)\n", mtp_slots, mtp_mib);
            }
            mtp_pacc = (float*) dalloc((size_t) H * kMtpAttnSplits * HD * 4);
            mtp_pm = (float*) dalloc((size_t) H * kMtpAttnSplits * 4);
            mtp_pl = (float*) dalloc((size_t) H * kMtpAttnSplits * 4);
            d_mtp_emb = (float*) dalloc((size_t) T * N * 4);
            d_mtp_cat = (float*) dalloc((size_t) T * 2 * N * 4);
            d_mtp_x = (float*) dalloc((size_t) T * N * 4);
            d_mtp_h_save = (float*) dalloc((size_t) kMaxVerify * N * 4);
        }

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

        const int gqa_n_splits_dec = 32;
        if (m->has_gqa) {
            const size_t gqa_pacc_slices = std::max((size_t) T, (size_t) kMaxVerify * gqa_n_splits_dec);
            pacc = (float*) dalloc(gqa_pacc_slices * (size_t) H * (size_t) HD * 4);
        }
        const size_t mla_pm_slices = m->has_mla
            ? ((size_t) ((!scalar_sparse_env && all_wmma_ranks) ? kMaxVerify : T) * (size_t) mla_splits_alloc)
            : 0;
        const size_t gqa_pm_slices = m->has_gqa
            ? std::max((size_t) T, (size_t) kMaxVerify * gqa_n_splits_dec)
            : 0;
        const size_t pm_slices = std::max(mla_pm_slices, gqa_pm_slices);
        pm = (float*) dalloc(pm_slices * (size_t) H * 4);
        pl = (float*) dalloc(pm_slices * (size_t) H * 4);
        q_tc_f16 = (__half*) dalloc((size_t) H * T * HD * 2);
        attn_s_f32 = (float*) dalloc((size_t) H * T * kMaxDenseL * 4);
        attn_p_f16 = (__half*) dalloc((size_t) H * T * kMaxDenseL * 2);
        attn_o_f32 = (float*) dalloc((size_t) H * T * HD * 4);

        idx_q_raw = (float*) dalloc((size_t) T * kQsaIdxHeads * kQsaIdxDim * 4);
        idx_k_raw = (float*) dalloc((size_t) T * kQsaIdxDim * 4);
        idx_q = (float*) dalloc((size_t) T * kQsaIdxHeads * kQsaIdxDim * 4);
        idx_scores = (float*) dalloc((size_t) T * max_blks * 4);
        top_blocks = (int32_t*) dalloc((size_t) T * kQsaMaxSelBlocks * sizeof(int32_t));
        n_sel = (int32_t*) dalloc((size_t) T * sizeof(int32_t));

        ff_g = (float*) dalloc((size_t) T * FF * 4);
        ff_u = (float*) dalloc((size_t) T * FF * 4);
        ff_h = (float*) dalloc((size_t) T * FF * 4);

        logits = (float*) dalloc((size_t) kMaxVerify * m->vocab_size * 4);
        d_pick = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
        d_pick2 = (int32_t*) dalloc(sizeof(int32_t));
        d_pos = (int32_t*) dalloc(sizeof(int32_t));
        for (int k = 0; k < 3; ++k) d_ver_n_sel[k] = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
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
        d_spec_qrows_b = (int32_t*) dalloc((size_t) kMaxVerify * strata::core::kSpecQStride * sizeof(int32_t));
        d_spec_dtok = (int32_t*) dalloc((size_t) kMaxVerify * sizeof(int32_t));
        d_spec_hist = (int32_t*) dalloc((size_t) kMaxVerify * kSpecHistCap * sizeof(int32_t));
        const size_t spec_scratch_bytes = K::coupled_draft_scratch_bytes(m->vocab_size);
        if (spec_scratch_bytes > 0) d_spec_scratch = dalloc(spec_scratch_bytes);
        h_spec_hist_buf.resize((size_t) kMaxVerify * kSpecHistCap, -1);

        const int max_in = std::max({N, FF, H * HD});
        x16 = (__half*) dalloc((size_t) T * max_in * 2);
        q8 = dalloc(K::native_q8_1_bytes(max_in, kMaxMmvqT));
        q8_il = dalloc(K::native_q8_1_il_bytes(max_in, kMaxMmvqT));

        CK(cudaHostAlloc(&h_embd_pin, (size_t) T * N * sizeof(float), cudaHostAllocDefault));
        reset();

        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "strata-qsa27b: engine ready (ctx=%d, chunk=%d, %.2f GiB VRAM free)\n",
                     ctx, max_chunk, (double) fr / (1 << 30));
        return true;
    }

    ~Engine() {
        for (void* p : allocs) cudaFree(p);
        for (auto& sp : prof_pool) {
            if (sp.a) cudaEventDestroy(sp.a);
            if (sp.b) cudaEventDestroy(sp.b);
        }
        if (blas) cublasDestroy(blas);
        if (graph_dec) cudaGraphExecDestroy(graph_dec);
        for (int i = 0; i <= kMaxVerify; ++i) if (graph_ver[i]) cudaGraphExecDestroy(graph_ver[i]);
        if (graph_dec_long) cudaGraphExecDestroy(graph_dec_long);
        for (int i = 0; i <= kMaxVerify; ++i) if (graph_ver_long[i]) cudaGraphExecDestroy(graph_ver_long[i]);
        for (int i = 0; i <= kMaxVerify; ++i) if (graph_ver_tree[i]) cudaGraphExecDestroy(graph_ver_tree[i]);
        for (int i = 0; i <= kMaxVerify; ++i) if (graph_ver_tree_long[i]) cudaGraphExecDestroy(graph_ver_tree_long[i]);
        if (h_embd_pin) cudaFreeHost(h_embd_pin);
        if (ev_ver_done) cudaEventDestroy(ev_ver_done);
        if (ev_gdn_done) cudaEventDestroy(ev_gdn_done);
        if (ev_df_bb0) cudaEventDestroy(ev_df_bb0);
        if (ev_df_bb1) cudaEventDestroy(ev_df_bb1);
        if (ev_df_sl0) cudaEventDestroy(ev_df_sl0);
        if (ev_df_sl1) cudaEventDestroy(ev_df_sl1);
        if (ev_df_hd1) cudaEventDestroy(ev_df_hd1);
        if (ev_embd_dma) cudaEventDestroy(ev_embd_dma);
        if (st_gdn) cudaStreamDestroy(st_gdn);
        if (st) cudaStreamDestroy(st);
    }

    int prof_begin(int bucket) {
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

    void prof_end(int idx) {
        if (idx < 0) return;
        CK(cudaEventRecord(prof_pool[(size_t) idx].b, st));
    }

    void prof_flush(double* acc) {
        if (!do_profile_detail || prof_used == 0) return;
        CK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < prof_used; ++i) {
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, prof_pool[i].a, prof_pool[i].b));
            acc[prof_pool[i].bucket] += (double) ms;
        }
        prof_used = 0;
    }

    void print_profile_detail() const {
        if (!do_profile && !do_profile_detail) return;
        if (do_profile_detail) {
            static const char* kNames[PB_COUNT] = {
                "gdn_proj", "gdn_recur", "qsa_proj", "idx_prep", "idx_score",
                "idx_topk", "mla_proj", "mla_attn", "ffn", "lm_head", "other"
            };
            auto dump_tbl = [&](const char* title, const double* arr, int calls, int toks) {
                if (calls == 0) return;
                double sum = 0.0;
                for (int i = 0; i < PB_COUNT; ++i) sum += arr[i];
                std::fprintf(stderr, "\n=== PROFILE_DETAIL [%s] calls=%d toks=%d total_gpu=%.2f ms (%.3f ms/call, %.2f tok/s) ===\n",
                             title, calls, toks, sum, sum / calls,
                             (toks > 0 && sum > 0.0) ? ((double) toks / (sum * 1e-3)) : 0.0);
                for (int i = 0; i < PB_COUNT; ++i) {
                    if (arr[i] <= 0.0) continue;
                    std::fprintf(stderr, "  %-12s: %9.2f ms (%5.1f%%) | %.3f ms/call\n",
                                 kNames[i], arr[i], sum > 0.0 ? (100.0 * arr[i] / sum) : 0.0, arr[i] / calls);
                }
            };
            dump_tbl("PREFILL", prof_pp_ms, prof_pp_calls, prof_pp_toks);
            dump_tbl("DECODE_T1", prof_dec_ms, prof_dec_calls, prof_dec_calls);
            dump_tbl("VERIFY_TN", prof_ver_bms, prof_ver_calls, prof_ver_calls);
        }
        std::fprintf(stderr, "=== GRAPH_STATS dec_hits=%d ver_hits=%d eager_misses=%d ===\n",
                     graph_hits_dec, graph_hits_ver, graph_misses);
    }

    void reset_spec_alpha() {
        sample_alpha_num = 3.0;
        sample_alpha_den = 5.0;
    }

    void reset_spec_stats() {
        ema_bb_ms = kInitBbMs;
        ema_slot_ms = kInitSlotMs;
        for (int i = 0; i <= kMaxVerify; ++i) ema_ver_ms[i] = kInitVerMs[i];
        reset_spec_alpha();
        prof_bb_ms = 0.0;
        prof_corr_ms = 0.0;
        prof_head_ms = 0.0;
        prof_ver_ms = 0.0;
        prof_com_ms = 0.0;
        prof_fore_mtp_ms = 0.0;
        prof_rounds = 0;
        total_drafted = 0;
        fore_forks = 0;
        fore_a_hits = 0;
        fore_b_hits = 0;
        fore_misses = 0;
        fore_b_bonus_toks = 0;
    }

    void wait_embd_dma() {
        if (embd_dma_pending) {
            CK(cudaEventSynchronize(ev_embd_dma));
            embd_dma_pending = false;
        }
    }

    void mark_embd_dma() {
        CK(cudaEventRecord(ev_embd_dma, st));
        embd_dma_pending = true;
    }

    void reset() {
        wait_async_gdn();
        wait_embd_dma();
        pos = 0;
        reset_spec_stats();
        const int C = m->ssm_conv_channels, HV = m->ssm_v_heads, Sdim = m->ssm_state_size;
        for (int i = 0; i < m->n_gdn; ++i) {
            CK(cudaMemsetAsync(S[i], 0, (size_t) Sdim * HV * Sdim * 4, st));
            CK(cudaMemsetAsync(conv[i], 0, (size_t) C * 3 * 4, st));
        }
        if (m->mtp.loaded) {
            const int mtp_slots = mtp_kv_slots();
            CK(cudaMemsetAsync(kc_mtp, 0, (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_k_fmt, m->head_dim), st));
            CK(cudaMemsetAsync(vc_mtp, 0, (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_v_fmt, m->head_dim), st));
        }
    }

    void prep(const float* xin, int n_in, int T) {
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

    void apply(const Mat& w, float* out, int T) {
        if (T > gemm_t) {
            const int64_t weight_elems = (int64_t) w.n_out * w.n_in;
            if (weight_elems > gemm_scratch_elems) {
                std::fprintf(stderr, "strata-qsa27b: gemm.native scratch overflow (%dx%d = %lld > %lld); use mm_head\n",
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

    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T);
        apply(w, out, T);
    }

    // Dedicated decode/verify head GEMM/GEMV that never dispatches to gemm.native even if --gemm-t < T_ver.
    void mm_head(const Mat& w, const float* xin, float* out, int T) {
        if (T < 1 || T > kMaxVerify) {
            std::fprintf(stderr, "strata-qsa27b: mm_head called with invalid T=%d (max %d)\n", T, kMaxVerify);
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

    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= gemm_t) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-qsa27b: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    void run_layer(const Layer& L, int T, int p0, bool verify, bool capture_last_snap, bool fuse_prev_y,
                   bool is_tree = false, int tree_max_depth = 0) {
        const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;

        const int p_top = prof_begin(PB_OTHER);
        if (fuse_prev_y) {
            k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.attn_norm, h, N, m->eps);
        } else {
            k_rms<<<T, kThreads, 0, st>>>(x, L.attn_norm, h, N, m->eps);
        }
        prep(h, N, T);
        prof_end(p_top);

        if (!L.is_qsa) {
            const int gi = L.gdn_idx;
            float* qkv_b = verify ? v_qkv[gi] : qkv;
            float* hc_b = verify ? v_hc[gi] : hc;
            float* al_b = verify ? v_alpha[gi] : alpha;
            float* be_b = verify ? v_beta[gi] : beta;

            const int p_gp1 = prof_begin(PB_GDN_PROJ);
            apply(L.qkv, qkv_b, T);
            apply(L.zg, z, T);
            if (T <= gemm_t) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N, HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            prof_end(p_gp1);

            const int p_gr = prof_begin(PB_GDN_RECUR);
            if (is_tree) {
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
            prof_end(p_gp2);
        } else {
            const int qi = L.qsa_idx;
            const int p_qp1 = prof_begin(PB_QSA_PROJ);
            apply(L.wq, qg, T);
            if (!L.is_mla) {
                apply(L.wk, kx, T);
                apply(L.wv, vx, T);
                k_gqa_prep_quant<<<dim3(H + HKV, T), kThreads, 0, st>>>(
                    qg, kx, vx, L.q_norm, L.k_norm, q, gate, kc[qi], vc[qi],
                    H, HKV, HD, m->n_rot, d_pos, is_tree ? d_tree_desc : nullptr, ctx,
                    m->rope_base, m->eps, gqa_k_fmt, gqa_v_fmt);
            } else {
                const int R = L.mla_rank;
                const int nope_dim = HD - m->n_rot;
                const float one = 1.0f, zero = 0.0f;
                apply(L.w_dkv, mla_c_raw, T);
                apply(L.w_kr, mla_kr_raw, T);
                if (is_tree) {
                    k_mla_q_prep_tree<<<dim3(H, T), kThreads, 0, st>>>(
                        qg, L.q_norm, mla_q_rope, mla_q_nope_f16, gate,
                        H, HKV, HD, m->n_rot, d_pos, d_tree_desc, T, m->rope_base, m->eps);
                } else {
                    k_mla_q_prep<<<dim3(H, T), kThreads, 0, st>>>(
                        qg, L.q_norm, mla_q_rope, mla_q_nope_f16, gate,
                        H, HKV, HD, m->n_rot, d_pos, T, m->rope_base, m->eps);
                }
                k_f32_to_f16_flat<<<grid1((int64_t) T * R), kThreads, 0, st>>>(
                    mla_c_raw, mla_c_f16, (int64_t) T * R);
                // Pre-quant u_raw = w_uk_raw_f16 @ c_raw for Exact KNorm inv_rms
                if (T <= kMaxVerify && (R & 1) == 0) {
                    k_mla_small_bmm<true><<<dim3(rows8(nope_dim), T, HKV), 256, 0, st>>>(
                        L.w_uk_raw_f16, mla_c_f16, mla_u_f32, nope_dim, R, T);
                } else if (cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N, nope_dim, T, R,
                        &one, L.w_uk_raw_f16, CUDA_R_16F, R, (long long) nope_dim * R,
                        mla_c_f16, CUDA_R_16F, R, 0LL,
                        &zero, mla_u_f32, CUDA_R_32F, nope_dim, (long long) T * nope_dim,
                        HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "strata-qsa27b: MLA cublas u_raw failed\n");
                    std::exit(1);
                }
                if (is_tree) {
                    k_mla_kv_write_tree<<<T, R, 0, st>>>(
                        mla_c_raw, mla_kr_raw, mla_u_f32, L.k_norm,
                        mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                        d_pos, d_tree_desc, T, ctx, HKV, HD, m->n_rot, m->rope_base, m->eps,
                        mla_kv_q8, mla_krope_q8, R);
                } else {
                    k_mla_kv_write<<<T, R, 0, st>>>(
                        mla_c_raw, mla_kr_raw, mla_u_f32, L.k_norm,
                        mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                        d_pos, T, ctx, HKV, HD, m->n_rot, m->rope_base, m->eps, mla_kv_q8, mla_krope_q8, R);
                }
            }
            prof_end(p_qp1);

            // QSA v2 Indexer (skipped on non-paired layers forced dense)
            const bool skip_idx = L.force_dense && !(qi >= 12 && qi <= 14);
            if (!skip_idx) {
            const int p_ip = prof_begin(PB_IDX_PREP);
            f32mm(L.idx_k_proj, h, idx_k_raw, N, kQsaIdxDim, T);
            static const bool scalar_sparse = (std::getenv("STRATA_SCALAR_SPARSE") != nullptr);
            if (is_tree) {
                k_qsa_v2_k_append_tree<<<T, kQsaIdxDim, 0, st>>>(
                    idx_k_raw, L.idx_k_pre_norm, idx_stage[qi], T, m->eps);
                const int max_completed = (p0 + tree_max_depth) / kQsaBlock;
                const int eff_top_k = eff_max_sel_blocks();
                if (max_completed <= eff_top_k) {
                    prof_end(p_ip);
                    const int p_it = prof_begin(PB_IDX_TOPK);
                    k_qsa_v2_trivial_topk_tree<<<T, kThreads, 0, st>>>(
                        top_blocks, n_sel, d_pos, d_tree_desc, eff_top_k, kQsaMaxSelBlocks);
                    prof_end(p_it);
                } else {
                    f32mm(L.idx_q_proj, h, idx_q_raw, N, kQsaIdxHeads * kQsaIdxDim, T);
                    k_qsa_v2_q_prep_tree<<<dim3(kQsaIdxHeads, T), kQsaIdxDim, 0, st>>>(
                        idx_q_raw, L.idx_q_norm, idx_q, d_pos, d_tree_desc, m->n_rot, m->rope_base, m->eps);
                    k_qsa_v2_k_pool_tree<<<dim3(2, 2), kQsaIdxDim, 0, st>>>(
                        idx_k_pre[qi], idx_stage[qi], L.idx_k_norm, idx_pool_tmp,
                        d_pos, d_tree_desc, m->n_rot, m->rope_base, m->eps);
                    prof_end(p_ip);
                    const int p_is = prof_begin(PB_IDX_SCORE);
                    k_qsa_v2_score_decode_tree<<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                        idx_q, idx_pooled[qi], idx_pool_tmp, idx_scores, d_pos, d_tree_desc, T, max_blks);
                    prof_end(p_is);
                    const int p_it = prof_begin(PB_IDX_TOPK);
                    k_qsa_v2_select_topk_tree<<<T, 512, 0, st>>>(
                        idx_scores, top_blocks, n_sel, d_pos, d_tree_desc, max_blks,
                        kQsaTopBlocks, eff_pin_sink(), eff_pin_recent(), kQsaMaxSelBlocks);
                    prof_end(p_it);
                }
            } else {
                k_qsa_v2_k_append<<<T, kQsaIdxDim, 0, st>>>(idx_k_raw, L.idx_k_pre_norm, idx_k_pre[qi], d_pos, T, ctx, m->eps);

                if (T <= kMaxVerify) {
                    // Fixed grid=2 for T<=6: 100% static for CUDA Graph capture!
                    k_qsa_v2_k_pool_dyn<<<2, kQsaIdxDim, 0, st>>>(
                        idx_k_pre[qi], L.idx_k_norm, idx_pooled[qi], d_pos, T, max_blks,
                        m->n_rot, m->rope_base, m->eps);
                } else {
                    const int blk_start = p0 / kQsaBlock;
                    const int blk_end = (p0 + T) / kQsaBlock;
                    if (blk_end > blk_start) {
                        k_qsa_v2_k_pool<<<blk_end - blk_start, kQsaIdxDim, 0, st>>>(
                            idx_k_pre[qi], L.idx_k_norm, idx_pooled[qi], blk_start, blk_end - blk_start,
                            m->n_rot, m->rope_base, m->eps);
                    }
                }

                const int max_completed = (p0 + T - 1) / kQsaBlock;
                const int eff_top_k = eff_max_sel_blocks();
                if (max_completed <= eff_top_k) {
                    prof_end(p_ip);
                    const int p_it = prof_begin(PB_IDX_TOPK);
                    k_qsa_v2_trivial_topk<<<T, kThreads, 0, st>>>(
                        top_blocks, n_sel, d_pos, eff_top_k, kQsaMaxSelBlocks);
                    prof_end(p_it);
                } else {
                    f32mm(L.idx_q_proj, h, idx_q_raw, N, kQsaIdxHeads * kQsaIdxDim, T);
                    k_qsa_v2_q_prep<<<dim3(kQsaIdxHeads, T), kQsaIdxDim, 0, st>>>(
                        idx_q_raw, L.idx_q_norm, idx_q, d_pos, m->n_rot, m->rope_base, m->eps);
                    prof_end(p_ip);
                    const int p_is = prof_begin(PB_IDX_SCORE);
                    if (!verify && !scalar_sparse && T > gemm_t) {
                        k_qsa_v2_score_wmma<<<dim3((max_completed + 63) / 64, (T + 15) / 16), 256, 0, st>>>(
                            idx_q, idx_pooled[qi], idx_scores, d_pos, T, max_blks);
                    } else if (T <= kMaxVerify) {
                        k_qsa_v2_score_decode<<<kIdxScoreDecodeCTAs, 256, 0, st>>>(
                            idx_q, idx_pooled[qi], idx_scores, d_pos, T, max_blks);
                    } else {
                        k_qsa_v2_score<<<dim3(rows8(max_completed), T), kThreads, 0, st>>>(
                            idx_q, idx_pooled[qi], idx_scores, d_pos, max_blks);
                    }
                    prof_end(p_is);
                    const int p_it = prof_begin(PB_IDX_TOPK);
                    k_qsa_v2_select_topk<<<T, 512, 0, st>>>(
                        idx_scores, top_blocks, n_sel, d_pos, max_blks,
                        kQsaTopBlocks, eff_pin_sink(), eff_pin_recent(), kQsaMaxSelBlocks);
                    prof_end(p_it);
                }
            }

            // Snapshot top_blocks for DFly2 paired layers: L51 (qi=12), L55 (qi=13), L59 (qi=14)
            // Keep DtoD only inside run_layer so CUDA Graph capture has ZERO DtoH edges!
            if (qi >= 12 && qi <= 14) {
                const int p_sn = prof_begin(PB_IDX_TOPK);
                const int k = qi - 12;
                if (verify) {
                    CK(cudaMemcpyAsync(ver_top_blocks[k], top_blocks, (size_t) T * kQsaMaxSelBlocks * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(d_ver_n_sel[k], n_sel, (size_t) T * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, st));
                } else if (capture_last_snap) {
                    CK(cudaMemcpyAsync(snap_top_blocks[k], top_blocks + (size_t) (T - 1) * kQsaMaxSelBlocks,
                                       (size_t) kQsaMaxSelBlocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(d_ver_n_sel[k], n_sel + (T - 1), sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, st));
                }
                prof_end(p_sn);
            }
            }

            if (L.is_mla) {
                const int R = L.mla_rank;
                const int G = H / HKV;
                const int nope_dim = HD - m->n_rot;
                const int max_completed_mla = (p0 + (is_tree ? tree_max_depth : (T - 1))) / kQsaBlock;
                const float one = 1.0f, zero = 0.0f;
                static const bool scalar_sparse_mla = (std::getenv("STRATA_SCALAR_SPARSE") != nullptr);
                // 1. Query absorption: q_lat = w_kb_f16 @ q_nope_f16
                const int p_mp1 = prof_begin(PB_MLA_PROJ);
                if (T <= kMaxVerify && (nope_dim & 1) == 0) {
                    k_mla_small_bmm<false><<<dim3(rows8(R), G * T, HKV), 256, 0, st>>>(
                        L.w_kb_f16, mla_q_nope_f16, mla_q_lat_f32, R, nope_dim, G * T);
                } else if (cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N, R, G * T, nope_dim,
                        &one, L.w_kb_f16, CUDA_R_16F, nope_dim, (long long) R * nope_dim,
                        mla_q_nope_f16, CUDA_R_16F, nope_dim, (long long) (G * T) * nope_dim,
                        &zero, mla_q_lat_f32, CUDA_R_32F, R, (long long) (G * T) * R,
                        HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "strata-qsa27b: MLA cublas q_lat failed\n");
                    std::exit(1);
                }
                prof_end(p_mp1);
                // 2. Absorbed MLA Attention: Tensor-Core Dense Prefill or Split-K Sparse / Tree
                const int p_ma = prof_begin(PB_MLA_ATTN);
                if (!verify && T > gemm_t && (L.force_dense || max_completed_mla <= eff_max_sel_blocks()) && (p0 + T) <= kMaxDenseL) {
                    const int L_cur = p0 + T;
                    const float sc = 1.0f / sqrtf((float) HD);
                    k_mla_tc_dequant_c<<<L_cur, R, 0, st>>>(mla_c_kv[qi], mla_tc_c_f16, L_cur, mla_kv_q8, R);
                    k_mla_tc_dequant_kr<<<dim3(L_cur, HKV), 64, 0, st>>>(mla_k_rope[qi], mla_tc_kr_f16, HKV, L_cur, ctx, mla_krope_q8);
                    k_mla_tc_pack_qr<<<dim3(H, T), 64, 0, st>>>(mla_q_rope, mla_tc_qr_f16, H, HKV, T);
                    k_f32_to_f16_flat<<<grid1((int64_t) H * T * R), kThreads, 0, st>>>(
                        mla_q_lat_f32, mla_tc_ql_f16, (int64_t) H * T * R);
                    if (cublasGemmStridedBatchedEx(
                            blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, R,
                            &sc, mla_tc_c_f16, CUDA_R_16F, R, 0LL,
                            mla_tc_ql_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                            &zero, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                            HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "strata-qsa27b: MLA TC cublas QK_lat failed\n");
                        std::exit(1);
                    }
                    if (cublasGemmStridedBatchedEx(
                            blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, 64,
                            &sc, mla_tc_kr_f16, CUDA_R_16F, 64, (long long) L_cur * 64,
                            mla_tc_qr_f16, CUDA_R_16F, 64, (long long) (G * T) * 64,
                            &one, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                            HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "strata-qsa27b: MLA TC cublas QK_rope failed\n");
                        std::exit(1);
                    }
                    k_mla_tc_causal_softmax<<<H * T, 256, 0, st>>>(
                        attn_s_f32, mla_k_inv_rms[qi], attn_p_f16, T, G, L_cur, ctx, p0);
                    if (cublasGemmStridedBatchedEx(
                            blas, CUBLAS_OP_N, CUBLAS_OP_N, R, G * T, L_cur,
                            &one, mla_tc_c_f16, CUDA_R_16F, R, 0LL,
                            attn_p_f16, CUDA_R_16F, L_cur, (long long) (G * T) * L_cur,
                            &zero, mla_out_lat_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                            HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "strata-qsa27b: MLA TC cublas PC failed\n");
                        std::exit(1);
                    }
                } else if (!verify && !scalar_sparse_mla && T > gemm_t && H == 24 && HKV == 4 && (R == 256 || R == 384 || R == 512)) {
                    launch_qsa_mla_sparse_flash_wmma(
                        mla_q_rope, mla_q_lat_f32, mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                        top_blocks, n_sel, mla_out_lat_f16, d_pos, T, ctx, kQsaMaxSelBlocks,
                        1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st, L.force_dense);
                } else if (!scalar_sparse_mla && T <= kMaxVerify && H == 24 && HKV == 4 && (R == 256 || R == 384 || R == 512)) {
                    if (is_tree) {
                        launch_qsa_mla_decode_splitk_wmma_tree(
                            mla_q_rope, mla_q_lat_f32, mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                            top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc, T, ctx, kQsaMaxSelBlocks,
                            1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st, L.force_dense);
                    } else {
                        launch_qsa_mla_decode_splitk_wmma<false>(
                            mla_q_rope, mla_q_lat_f32, mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                            top_blocks, n_sel, mla_pacc, pm, pl, d_pos, T, ctx, kQsaMaxSelBlocks,
                            1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, st, L.force_dense);
                    }
                    k_qsa_mla_splitk_merge_lse<<<H * T, R, 0, st>>>(
                        mla_pacc, pm, pl, mla_out_lat_f16, nullptr, H, HKV, T, R);
                } else {
                    if (is_tree) {
                        k_qsa_mla_sparse_attn_part_tree<<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                            mla_q_rope, mla_q_lat_f32, mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                            top_blocks, n_sel, mla_pacc, pm, pl, d_pos, d_tree_desc,
                            H, HKV, T, ctx, kQsaMaxSelBlocks, 1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, L.force_dense);
                    } else {
                        k_qsa_mla_sparse_attn_part<<<dim3(kQsaAttnSplits, H * T), R, 0, st>>>(
                            mla_q_rope, mla_q_lat_f32, mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                            top_blocks, n_sel, mla_pacc, pm, pl, d_pos, H, HKV, T, ctx, kQsaMaxSelBlocks,
                            1.0f / sqrtf((float) HD), mla_kv_q8, mla_krope_q8, R, L.force_dense);
                    }
                    k_qsa_mla_sparse_attn_merge<<<H * T, R, 0, st>>>(
                        mla_pacc, pm, pl, mla_out_lat_f16, H, HKV, T, R);
                }
                prof_end(p_ma);
                // 3. Value reconstruction: ctx = w_vb_f16 @ out_lat_f16
                const int p_mp2 = prof_begin(PB_MLA_PROJ);
                if (T <= kMaxVerify && (R & 1) == 0) {
                    k_mla_small_bmm<false><<<dim3(rows8(HD), G * T, HKV), 256, 0, st>>>(
                        L.w_vb_f16, mla_out_lat_f16, mla_ctx_f32, HD, R, G * T);
                } else if (cublasGemmStridedBatchedEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N, HD, G * T, R,
                        &one, L.w_vb_f16, CUDA_R_16F, R, (long long) HD * R,
                        mla_out_lat_f16, CUDA_R_16F, R, (long long) (G * T) * R,
                        &zero, mla_ctx_f32, CUDA_R_32F, HD, (long long) (G * T) * HD,
                        HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "strata-qsa27b: MLA cublas v_proj failed\n");
                    std::exit(1);
                }
                // 4. Unpack & apply sigmoid(gate)
                k_mla_v_gate_unpack<<<dim3(H, T), HD, 0, st>>>(mla_ctx_f32, gate, att, H, HKV, T, HD);
                prof_end(p_mp2);
            } else {
                const int p_ma = prof_begin(PB_MLA_ATTN);
                const int max_completed_qsa = (p0 + (is_tree ? tree_max_depth : (T - 1))) / kQsaBlock;
                if (!verify && T > gemm_t && gqa_k_fmt == kMtpKvFp16 && gqa_v_fmt == kMtpKvFp16 &&
                    (L.force_dense || max_completed_qsa <= eff_max_sel_blocks()) && (p0 + T) <= kMaxDenseL) {
                    // Milestone 9: Volta HMMA.884 Tensor Core Dense Causal Prefill Attention
                    const int G = H / HKV;
                    const int L_cur = p0 + T;
                    const float sc = 1.0f / sqrtf((float) HD);
                    const float one = 1.0f, zero = 0.0f;
                    k_attn_tc_pack_q<<<dim3(H, T), HD, 0, st>>>(q, q_tc_f16, T, H, HKV, HD);
                    if (cublasGemmStridedBatchedEx(
                            blas, CUBLAS_OP_T, CUBLAS_OP_N, L_cur, G * T, HD,
                            &sc, (const __half*) kc[qi], CUDA_R_16F, HD, (long long) ctx * HD,
                            q_tc_f16, CUDA_R_16F, HD, (long long) (G * T) * HD,
                            &zero, attn_s_f32, CUDA_R_32F, L_cur, (long long) (G * T) * L_cur,
                            HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "strata-qsa27b: cublasGemmStridedBatchedEx (QK) failed\n");
                        std::exit(1);
                    }
                    k_attn_tc_causal_softmax<<<H * T, 256, 0, st>>>(attn_s_f32, attn_p_f16, T, G, L_cur, p0);
                    if (cublasGemmStridedBatchedEx(
                            blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, G * T, L_cur,
                            &one, (const __half*) vc[qi], CUDA_R_16F, HD, (long long) ctx * HD,
                            attn_p_f16, CUDA_R_16F, L_cur, (long long) (G * T) * L_cur,
                            &zero, attn_o_f32, CUDA_R_32F, HD, (long long) (G * T) * HD,
                            HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "strata-qsa27b: cublasGemmStridedBatchedEx (PV) failed\n");
                        std::exit(1);
                    }
                    k_attn_tc_unpack_gate<<<dim3(H, T), HD, 0, st>>>(attn_o_f32, gate, att, T, H, HKV, HD);
                } else {
                    const int n_splits = (T > kMaxVerify) ? 1 : (L.force_dense ? 32 : kQsaAttnSplits);
                    launch_gqa_attn_quant(
                        q, kc[qi], vc[qi], top_blocks, n_sel, pacc, pm, pl, gate, att,
                        d_pos, is_tree ? d_tree_desc : nullptr, H, HKV, HD, T, ctx, kQsaMaxSelBlocks,
                        n_splits, 1.0f / sqrtf((float) HD), gqa_k_fmt, gqa_v_fmt, is_tree, L.force_dense, st);
                }
                prof_end(p_ma);
            }

            const int p_qp2 = prof_begin(PB_QSA_PROJ);
            mm(L.wo, att, y, T);
            prof_end(p_qp2);
        }

        // Residual + Post-Norm + Dense SwiGLU FFN
        const int p_ffn = prof_begin(PB_FFN);
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
        prep(h, N, T);
        apply(L.ffn_gate, ff_g, T);
        apply(L.ffn_up, ff_u, T);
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
        prof_end(p_ffn);
        // Residual x += y is fused into next layer k_add_rms (or done once after last layer)!
    }

    void wait_async_gdn() {
        if (gdn_async_pending) {
            CK(cudaStreamWaitEvent(st, ev_gdn_done, 0));
            gdn_async_pending = false;
        }
    }

    void run_forward_body(int T, int p0, bool compute_logits, bool verify,
                          bool is_tree = false, int tree_max_depth = 0) {
        const int N = m->n_embd;
        for (int l = 0; l < m->n_layers; ++l) {
            run_layer(m->layers[(size_t) l], T, p0, verify, compute_logits, l > 0, is_tree, tree_max_depth);
        }
        const int p_end = prof_begin(PB_OTHER);
        k_add<<<grid1((int64_t) T * N), kThreads, 0, st>>>(x, y, (int64_t) T * N);
        prof_end(p_end);
        if (!verify) {
            CK(cudaMemcpyAsync(d_last_h, x + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        if (compute_logits) {
            const int p_hd = prof_begin(PB_HEAD);
            const int n_log = verify ? T : 1;
            const float* x_last = verify ? x : (x + (size_t) (T - 1) * N);
            k_rms<<<n_log, kThreads, 0, st>>>(x_last, m->out_norm, h, N, m->eps);
            mm_head(m->lm_head, h, logits, n_log);
            k_argmax_part<<<dim3(kArgmaxSplits, n_log), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, m->vocab_size);
            k_argmax_merge<<<n_log, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, nullptr);
            prof_end(p_hd);
        }
    }

    void load_tok_emb_dev(int32_t tok, float* dst_dev, float* pin_slot) {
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

    void forward_tokens(const int32_t* toks, int T, bool compute_logits, bool verify) {
        wait_async_gdn();
        wait_embd_dma();
        const int N = m->n_embd;
        for (int t = 0; t < T; ++t) m->dequant_embd(toks[t], h_embd_pin + (size_t) t * N);
        CK(cudaMemcpyAsync(x, h_embd_pin, (size_t) T * N * 4, cudaMemcpyHostToDevice, st));
        mark_embd_dma();
        const int32_t p0_val = (int32_t) pos;
        CK(cudaMemcpyAsync(d_pos, &p0_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        const bool is_long_idx = ((pos + T - 1) / kQsaBlock > eff_max_sel_blocks());
        const bool can_graph = !do_profile_detail && use_cuda_graph && compute_logits &&
                               (T <= kMaxVerify) && (T <= gemm_t) && (verify || T == 1);
        if (can_graph) {
            cudaGraphExec_t& slot = is_long_idx
                ? (verify ? graph_ver_long[T] : graph_dec_long)
                : (verify ? graph_ver[T] : graph_dec);
            if (!slot) {
                cudaGraph_t g = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                run_forward_body(T, pos, compute_logits, verify);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(slot, st));
            if (verify) ++graph_hits_ver; else ++graph_hits_dec;
        } else {
            if (compute_logits && T <= kMaxVerify && (verify || T == 1)) ++graph_misses;
            run_forward_body(T, pos, compute_logits, verify);
            if (do_profile_detail) {
                if (verify) {
                    prof_flush(prof_ver_bms);
                    ++prof_ver_calls;
                } else if (T > gemm_t || !compute_logits) {
                    prof_flush(prof_pp_ms);
                    ++prof_pp_calls;
                    prof_pp_toks += T;
                } else {
                    prof_flush(prof_dec_ms);
                    ++prof_dec_calls;
                }
            }
        }

        // Copy paired n_sel scalars to host once outside graph
        if (verify) {
            for (int k = 0; k < 3; ++k) {
                CK(cudaMemcpyAsync(ver_n_sel[k], d_ver_n_sel[k], (size_t) T * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st));
            }
        } else if (compute_logits) {
            for (int k = 0; k < 3; ++k) {
                CK(cudaMemcpyAsync(&snap_n_sel[k], d_ver_n_sel[k], sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st));
            }
        }
        if (!verify) pos += T;
    }

    void commit_verify(int n_kept) {
        const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;
        // Overlap 48-layer GDN state commit asynchronously on st_gdn behind next round DFly2 drafting (ninfer-volta pattern)!
        CK(cudaEventRecord(ev_ver_done, st));
        CK(cudaStreamWaitEvent(st_gdn, ev_ver_done, 0));
        for (int i = 0; i < m->n_gdn; ++i) {
            const Layer* lp = nullptr;
            for (const auto& L : m->layers) {
                if (!L.is_qsa && L.gdn_idx == i) { lp = &L; break; }
            }
            k_conv_seq<<<C / 128, 128, 0, st_gdn>>>(conv[i], v_qkv[i], lp->conv, v_hc[i], C, 2 * HK, m->eps, n_kept, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st_gdn>>>(S[i], v_hc[i], C, v_alpha[i], v_beta[i], z, lp->ssm_norm, m->eps,
                                                       nullptr, HK, HV, n_kept, true);
        }
        CK(cudaEventRecord(ev_gdn_done, st_gdn));
        gdn_async_pending = true;
        // Save last_hidden & paired top_blocks from accepted row (n_kept - 1)
        const int row = n_kept - 1;
        CK(cudaMemcpyAsync(d_last_h, x + (size_t) row * m->n_embd, (size_t) m->n_embd * 4, cudaMemcpyDeviceToDevice, st));
        for (int k = 0; k < 3; ++k) {
            CK(cudaMemcpyAsync(snap_top_blocks[k], ver_top_blocks[k] + (size_t) row * kQsaMaxSelBlocks,
                               (size_t) kQsaMaxSelBlocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
            snap_n_sel[k] = ver_n_sel[k][row];
        }
        pos += n_kept;
    }

    void mtp_kv_only(const int32_t* toks, const float* h_in_dev, int T_mtp, int p0) {
        if (!m->mtp.loaded || T_mtp <= 0) return;
        if (T_mtp > max_chunk) {
            std::fprintf(stderr, "strata-qsa27b: mtp_kv_only T_mtp=%d > max_chunk=%d\n", T_mtp, max_chunk);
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
        apply(m->mtp.wk, kx, T_mtp);
        apply(m->mtp.wv, vx, T_mtp);
        const int step = (mtp_ring_enable && mtp_ring_win > 0) ? mtp_ring_win : T_mtp;
        const int mtp_slots = mtp_kv_slots();
        for (int off = 0; off < T_mtp; off += step) {
            const int cur_n = std::min(step, T_mtp - off);
            if (off > 0 || step < T_mtp) {
                const int32_t cur_p0 = (int32_t) (p0 + off);
                CK(cudaMemcpyAsync(d_pos, &cur_p0, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            }
            k_attn_prep_mtp_quant<<<dim3(HKV, cur_n), kThreads, 0, st>>>(
                nullptr, kx + (size_t) off * HKV * HD, vx + (size_t) off * HKV * HD,
                m->mtp.q_norm, m->mtp.k_norm, nullptr, nullptr,
                kc_mtp, vc_mtp, H, HKV, HD, m->n_rot, d_pos, mtp_slots, m->rope_base, m->eps,
                true, true, mtp_k_fmt, mtp_v_fmt,
                mtp_ring_enable ? mtp_ring_sink : 0, mtp_ring_enable ? mtp_ring_win : 0, -1);
        }
    }

    size_t state_blob_bytes() const {
        const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 4;
        const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
        const size_t idx_tail = (size_t) kQsaBlock * kQsaIdxDim * 2;
        size_t mtp_bytes = 0;
        if (m->mtp.loaded && mtp_ring_enable) {
            const size_t mtp_slots = (size_t) mtp_kv_slots();
            mtp_bytes = (size_t) m->n_head_kv * mtp_slots *
                        (mtp_kv_row_bytes(mtp_k_fmt, m->head_dim) + mtp_kv_row_bytes(mtp_v_fmt, m->head_dim));
        }
        return (size_t) m->n_gdn * (s_bytes + c_bytes) + (size_t) m->n_qsa * idx_tail + (size_t) m->n_embd * 4 + mtp_bytes;
    }

    void save_state_blob(uint8_t* dst, int cur_pos) {
        wait_async_gdn();
        wait_embd_dma();
        const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 4;
        const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
        const size_t idx_tail = (size_t) kQsaBlock * kQsaIdxDim * 2;
        const int tail_off = ((cur_pos / kQsaBlock) * kQsaBlock) & (kQsaIdxPreRing - 1);
        uint8_t* p = dst;
        for (int i = 0; i < m->n_gdn; ++i) {
            CK(cudaMemcpyAsync(p, S[i], s_bytes, cudaMemcpyDeviceToHost, st)); p += s_bytes;
            CK(cudaMemcpyAsync(p, conv[i], c_bytes, cudaMemcpyDeviceToHost, st)); p += c_bytes;
        }
        for (int i = 0; i < m->n_qsa; ++i) {
            CK(cudaMemcpyAsync(p, idx_k_pre[i] + (size_t) tail_off * kQsaIdxDim, idx_tail, cudaMemcpyDeviceToHost, st));
            p += idx_tail;
        }
        CK(cudaMemcpyAsync(p, d_last_h, (size_t) m->n_embd * 4, cudaMemcpyDeviceToHost, st));
        p += (size_t) m->n_embd * 4;
        if (m->mtp.loaded && mtp_ring_enable) {
            const size_t mtp_slots = (size_t) mtp_kv_slots();
            const size_t mk_b = (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_k_fmt, m->head_dim);
            const size_t mv_b = (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_v_fmt, m->head_dim);
            CK(cudaMemcpyAsync(p, kc_mtp, mk_b, cudaMemcpyDeviceToHost, st)); p += mk_b;
            CK(cudaMemcpyAsync(p, vc_mtp, mv_b, cudaMemcpyDeviceToHost, st)); p += mv_b;
        }
        CK(cudaStreamSynchronize(st));
    }

    void restore_state_blob(const uint8_t* src, int new_pos) {
        wait_async_gdn();
        wait_embd_dma();
        const size_t s_bytes = (size_t) m->ssm_state_size * m->ssm_v_heads * m->ssm_state_size * 4;
        const size_t c_bytes = (size_t) m->ssm_conv_channels * 3 * 4;
        const size_t idx_tail = (size_t) kQsaBlock * kQsaIdxDim * 2;
        const int tail_off = ((new_pos / kQsaBlock) * kQsaBlock) & (kQsaIdxPreRing - 1);
        const uint8_t* p = src;
        for (int i = 0; i < m->n_gdn; ++i) {
            CK(cudaMemcpyAsync(S[i], p, s_bytes, cudaMemcpyHostToDevice, st)); p += s_bytes;
            CK(cudaMemcpyAsync(conv[i], p, c_bytes, cudaMemcpyHostToDevice, st)); p += c_bytes;
        }
        for (int i = 0; i < m->n_qsa; ++i) {
            CK(cudaMemcpyAsync(idx_k_pre[i] + (size_t) tail_off * kQsaIdxDim, p, idx_tail, cudaMemcpyHostToDevice, st));
            p += idx_tail;
        }
        CK(cudaMemcpyAsync(d_last_h, p, (size_t) m->n_embd * 4, cudaMemcpyHostToDevice, st));
        p += (size_t) m->n_embd * 4;
        if (m->mtp.loaded && mtp_ring_enable) {
            const size_t mtp_slots = (size_t) mtp_kv_slots();
            const size_t mk_b = (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_k_fmt, m->head_dim);
            const size_t mv_b = (size_t) m->n_head_kv * mtp_slots * mtp_kv_row_bytes(mtp_v_fmt, m->head_dim);
            CK(cudaMemcpyAsync(kc_mtp, p, mk_b, cudaMemcpyHostToDevice, st)); p += mk_b;
            CK(cudaMemcpyAsync(vc_mtp, p, mv_b, cudaMemcpyHostToDevice, st)); p += mv_b;
        }
        pos = new_pos;
        reset_spec_stats();
        CK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }

    int32_t prefill_slice_and_sample(const int32_t* ptr, int n_fresh, int start_pos, int total_p,
                                     const Clock::time_point& t_pp0) {
        for (int i = 0; i < n_fresh; i += max_chunk) {
            const int nt = std::min(max_chunk, n_fresh - i);
            const bool last = (i + nt == n_fresh);
            forward_tokens(ptr + i, nt, last, false);
            if (m->mtp.loaded) {
                const int n_pairs = std::min(nt, n_fresh - 1 - i);
                if (n_pairs > 0) mtp_kv_only(ptr + i + 1, x, n_pairs, start_pos + i);
            }
            const double el_ms = std::chrono::duration<double>(Clock::now() - t_pp0).count() * 1e3;
            const double tps = (double) (i + nt) / std::max(1e-6, el_ms * 1e-3);
            std::printf("PP %d %d %.0f %.1f\n", start_pos + i + nt, total_p, el_ms, tps);
            std::fflush(stdout);
        }
        int32_t pick = 0;
        CK(cudaMemcpyAsync(&pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return pick;
    }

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

    K::SamplerParams to_kernel_sampler(const SampleParams& sp, uint64_t seed, uint64_t counter) const {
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

    int32_t sample_logits_gpu(const SampleParams& sp, uint64_t seed, uint64_t counter,
                              const int32_t* pen_tail, int64_t pen_tail_n,
                              int32_t cur_tok, bool has_cur_tok) {
        const K::SamplerParams ksp = to_kernel_sampler(sp, seed, counter);
        const int h = ksp.penalty_last_n;
        if (h > 0) {
            if (has_cur_tok) {
                K::penalty_rows(pen_tail, pen_tail_n, &cur_tok, 1, h, h_spec_hist_buf.data());
            } else {
                const int64_t avail = std::max<int64_t>(0, pen_tail_n);
                const int take = (int) std::min<int64_t>(h, avail);
                std::fill(h_spec_hist_buf.data(), h_spec_hist_buf.data() + (h - take), -1);
                if (take > 0 && pen_tail != nullptr) {
                    std::memcpy(h_spec_hist_buf.data() + (h - take), pen_tail + (avail - take),
                                (size_t) take * sizeof(int32_t));
                }
            }
            CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data(), (size_t) h * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
        }
        K::sample_tokens(logits, 1, m->vocab_size, h > 0 ? d_spec_hist : nullptr, h, ksp, d_pick, st);
        int32_t pick = 0;
        CK(cudaMemcpyAsync(&pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return pick;
    }

    int32_t decode_one_sampled(int32_t tok, const SampleParams& sp, uint64_t seed,
                               const int32_t* pen_tail, int64_t pen_tail_n) {
        const uint64_t ctr = (uint64_t) pos;
        forward_tokens(&tok, 1, true, false);
        return sample_logits_gpu(sp, seed, ctr, pen_tail, pen_tail_n, tok, true);
    }

    void prepare_spec_sampling(const SampleParams& sp, uint64_t seed, int pos0, int32_t anchor_tok,
                               const int32_t* pen_tail, int64_t pen_tail_n) {
        const K::SamplerParams ksp = to_kernel_sampler(sp, seed, (uint64_t) pos0);
        CK(cudaMemcpyAsync(d_spec_params, &ksp, sizeof(ksp), cudaMemcpyHostToDevice, st));
        if (ksp.penalty_last_n > 0) {
            const int h = ksp.penalty_last_n;
            strata::core::coupled_hist_base(pen_tail, pen_tail_n, anchor_tok, h, h_spec_hist_buf.data());
            CK(cudaMemcpyAsync(d_spec_ring + (kSpecHistCap - h), h_spec_hist_buf.data(),
                               (size_t) h * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }
    }

    void draft_slot_pick(int dv, bool use_dh, bool do_sp, bool sampled, int pos0, int j,
                         int32_t* out_tok, float* out_p, int32_t* qrows_dst = nullptr,
                         bool force_prob = false) {
        if (!do_sp) {
            if (draft_thresh > 0.0f || force_prob) {
                k_argmax_part<<<dim3(kArgmaxSplits, 1), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, dv);
                k_argmax_merge<<<1, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, d_am_max);
                k_softmax_sum_part<<<kArgmaxSplits, kThreads, 0, st>>>(logits, d_am_max, d_am_pmax, dv);
                k_softmax_prob_merge<<<1, 64, 0, st>>>(d_am_pmax, d_prob);
                CK(cudaEventRecord(ev_df_hd1, st));
                CK(cudaMemcpyAsync(out_tok, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(out_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
            } else {
                k_argmax_part<<<dim3(kArgmaxSplits, 1), kThreads, 0, st>>>(logits, d_am_pmax, d_am_pidx, dv);
                k_argmax_merge<<<1, 64, 0, st>>>(d_am_pmax, d_am_pidx, d_pick, nullptr);
                CK(cudaEventRecord(ev_df_hd1, st));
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
        CK(cudaEventRecord(ev_df_hd1, st));
        CK(cudaMemcpyAsync(out_tok, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(out_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost, st));
    }

    bool should_stop_after_draft_slot(int s, double d_p, double& surv, double& exp_acc,
                                      bool do_bb, bool sampled) const {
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

    void verify_sample_picks(const int32_t* cand, int T_ver, int n_draft, int pos0,
                             bool do_sp, bool sampled, const SampleParams* sp, uint64_t seed,
                             const int32_t* pen_tail, int64_t pen_tail_n, int32_t* target_picks) {
        if (do_sp) {
            const K::SamplerParams ksp_ver = to_kernel_sampler(*sp, seed, (uint64_t) pos0);
            const int h = ksp_ver.penalty_last_n;
            if (h > 0) {
                K::penalty_rows(pen_tail, pen_tail_n, cand, T_ver, h, h_spec_hist_buf.data());
                CK(cudaMemcpyAsync(d_spec_hist, h_spec_hist_buf.data(), (size_t) T_ver * h * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st));
            }
            if (sampled && n_draft > 0) {
                CK(cudaMemcpyAsync(d_spec_dtok, cand + 1, (size_t) n_draft * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st));
                const bool ok_spec = K::sample_tokens_spec(
                    logits, T_ver, m->vocab_size, h > 0 ? d_spec_hist : nullptr, h,
                    ksp_ver, d_spec_dtok, d_spec_qrows, n_draft, d_pick, st);
                if (!ok_spec) {
                    K::sample_tokens(logits, T_ver, m->vocab_size, h > 0 ? d_spec_hist : nullptr, h,
                                     ksp_ver, d_pick, st);
                }
            } else {
                K::sample_tokens(logits, T_ver, m->vocab_size, h > 0 ? d_spec_hist : nullptr, h,
                                 ksp_ver, d_pick, st);
            }
        }
        CK(cudaMemcpyAsync(target_picks, d_pick, (size_t) T_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    void update_spec_alpha(bool sampled, int n_draft, int n_acc) {
        if (!sampled || n_draft <= 0) return;
        const int trials = std::min(n_draft, n_acc + 1);
        sample_alpha_num = 0.85 * sample_alpha_num + (double) n_acc;
        sample_alpha_den = 0.85 * sample_alpha_den + (double) trials;
    }

    int32_t prefill_and_sample(const std::vector<int32_t>& prompt) {
        const int n = (int) prompt.size();
        for (int i = 0; i < n; i += max_chunk) {
            const int nt = std::min(max_chunk, n - i);
            const bool last = (i + nt == n);
            forward_tokens(prompt.data() + i, nt, last, false);
            if (m->mtp.loaded) {
                const int n_pairs = std::min(nt, n - 1 - i);
                if (n_pairs > 0) mtp_kv_only(prompt.data() + i + 1, x, n_pairs, i);
            }
        }
        int32_t pick = 0;
        CK(cudaMemcpyAsync(&pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return pick;
    }

    int32_t decode_one(int32_t tok) {
        forward_tokens(&tok, 1, true, false);
        int32_t pick = 0;
        CK(cudaMemcpyAsync(&pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return pick;
    }

    // Run 1 DFly2 speculative round (draft 5 tokens + batched 6-token target verify + commit).
    // Appends 1..6 newly accepted tokens to `out_tokens`, returns next anchor token.
    double prof_bb_ms = 0, prof_corr_ms = 0, prof_head_ms = 0, prof_ver_ms = 0, prof_com_ms = 0;
    int prof_rounds = 0;
    int max_drafts = kDfly2Gamma;
    float draft_thresh = 0.30f;
    int total_drafted = 0;

    int32_t dfly2_round(DFly2Runtime& df, int32_t anchor_tok, std::vector<int32_t>& out_tokens,
                        int& n_accept_out, int* n_draft_out = nullptr,
                        const SampleParams* sp = nullptr, uint64_t seed = 0,
                        const int32_t* pen_tail = nullptr, int64_t pen_tail_n = 0,
                        int max_drafts_cap = -1) {
        const int N = m->n_embd;
        const bool do_sp = (sp != nullptr && sp->active());
        const bool sampled = (do_sp && sp->is_sampled());
        const int pos0 = pos;
        const int cap_ctx = std::max(0, ctx - pos0 - 1);
        const int eff_cap = (max_drafts_cap >= 0) ? std::min({max_drafts, max_drafts_cap, cap_ctx}) : std::min(max_drafts, cap_ctx);
        const int eff_max_drafts = std::clamp(eff_cap, 0, kDfly2Gamma);

        if (do_sp && eff_max_drafts > 0) {
            prepare_spec_sampling(*sp, seed, pos0, anchor_tok, pen_tail, pen_tail_n);
        }

        // 1. Upload anchor embedding (GPU gather when in shortlist)
        load_tok_emb_dev(anchor_tok, d_tok_emb, h_embd_pin);

        CK(cudaEventRecord(ev_df_bb0, st));
        if (m->dfly2_paired_mla) {
            uint8_t* c_p[3] = {mla_c_kv[12], mla_c_kv[13], mla_c_kv[14]};
            uint8_t* kr_p[3] = {mla_k_rope[12], mla_k_rope[13], mla_k_rope[14]};
            float* ir_p[3]  = {mla_k_inv_rms[12], mla_k_inv_rms[13], mla_k_inv_rms[14]};
            const __half* wkb_p[3] = {m->layers[51].w_kb_f16, m->layers[55].w_kb_f16, m->layers[59].w_kb_f16};
            const __half* wvb_p[3] = {m->layers[51].w_vb_f16, m->layers[55].w_vb_f16, m->layers[59].w_vb_f16};
            const int paired_ranks[3] = {m->layers[51].mla_rank, m->layers[55].mla_rank, m->layers[59].mla_rank};
            df.forward_backbone_mla(blas, st, d_tok_emb, d_last_h, c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                    snap_top_blocks, snap_n_sel, pos, ctx, mla_kv_q8, mla_krope_q8);
        } else {
            __half* kc_p[3] = {( __half*) kc[12], (__half*) kc[13], (__half*) kc[14]};
            __half* vc_p[3] = {( __half*) vc[12], (__half*) vc[13], (__half*) vc[14]};
            df.forward_backbone(blas, st, d_tok_emb, d_last_h, kc_p, vc_p, snap_top_blocks, snap_n_sel, pos, ctx);
        }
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
            const float* dh = m->dfly2_paired_mla
                ? df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                     m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                     snap_top_blocks[2], snap_n_sel[2], pos, ctx, mla_kv_q8, mla_krope_q8)
                : df.refine_slot(blas, st, s, d_tok_emb, (__half*) kc[14], (__half*) vc[14],
                                 snap_top_blocks[2], snap_n_sel[2], pos, ctx);
            CK(cudaEventRecord(ev_df_sl1, st));
            k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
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
            CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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

        int n_acc = 0;
        while (n_acc < n_draft && target_picks[n_acc] == cand[n_acc + 1]) {
            out_tokens.push_back(cand[n_acc + 1]);
            ++n_acc;
        }
        const int32_t next_anchor = target_picks[n_acc];
        out_tokens.push_back(next_anchor);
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

    // Run 1 native Qwen3.8 MTP speculative round (draft 1..max_drafts via chained blk.64 + batched target verify + commit).
    int32_t mtp_round(int32_t anchor_tok, std::vector<int32_t>& out_tokens, int& n_accept_out,
                      int* n_draft_out = nullptr, const SampleParams* sp = nullptr, uint64_t seed = 0,
                      const int32_t* pen_tail = nullptr, int64_t pen_tail_n = 0,
                      int max_drafts_cap = -1) {
        const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const auto& M = m->mtp;
        const bool do_sp = (sp != nullptr && sp->active());
        const bool sampled = (do_sp && sp->is_sampled());
        const int pos0 = pos;
        const int cap_ctx = std::max(0, ctx - pos0 - 1);
        const int eff_cap = (max_drafts_cap >= 0) ? std::min({max_drafts, max_drafts_cap, cap_ctx}) : std::min(max_drafts, cap_ctx);
        const int eff_max_drafts = std::clamp(eff_cap, 0, kDfly2Gamma);

        if (do_sp && eff_max_drafts > 0) {
            prepare_spec_sampling(*sp, seed, pos0, anchor_tok, pen_tail, pen_tail_n);
        }

        int32_t cand[kDfly2BlockLen];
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
            const int32_t mtp_p = (int32_t) (pos - 1 + (s - 1));
            CK(cudaMemcpyAsync(d_pos, &mtp_p, sizeof(int32_t), cudaMemcpyHostToDevice, st));

            const float* h_in = (s == 1) ? d_last_h : d_mtp_x;
            k_mtp_eh_concat_rms<<<dim3(2, 1), kThreads, 0, st>>>(
                d_mtp_emb, h_in, M.enorm, M.hnorm, d_mtp_cat, N, m->eps);
            mm(M.eh_proj, d_mtp_cat, d_mtp_x, 1);

            k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, M.attn_norm, h, N, m->eps);
            prep(h, N, 1);
            apply(M.wq, qg, 1);
            apply(M.wk, kx, 1);
            apply(M.wv, vx, 1);
            const int ring_cap = mtp_ring_cap();
            const int mtp_slots = mtp_kv_slots();
            const int force_slot = (mtp_ring_enable && s >= 2) ? (ring_cap + s - 2) : -1;
            const int n_extra = (mtp_ring_enable && s >= 2) ? (s - 1) : 0;
            k_attn_prep_mtp_quant<<<dim3(H + HKV, 1), kThreads, 0, st>>>(
                qg, kx, vx, M.q_norm, M.k_norm, q, gate, kc_mtp, vc_mtp,
                H, HKV, HD, m->n_rot, d_pos, mtp_slots, m->rope_base, m->eps,
                true, false, mtp_k_fmt, mtp_v_fmt,
                mtp_ring_enable ? mtp_ring_sink : 0, mtp_ring_enable ? mtp_ring_win : 0, force_slot);
            launch_mtp_flash_decode_part(
                q, kc_mtp, vc_mtp, mtp_pacc, mtp_pm, mtp_pl, d_pos,
                H, HKV, HD, mtp_slots, ring_cap, n_extra, 1.0f / sqrtf((float) HD), mtp_k_fmt, mtp_v_fmt, st);
            k_mtp_dense_attn_merge_f16<<<H, HD, 0, st>>>(
                mtp_pacc, mtp_pm, mtp_pl, gate, att, kMtpAttnSplits);
            mm(M.wo, att, y, 1);

            k_add_rms<<<1, kThreads, 0, st>>>(d_mtp_x, y, M.post_norm, h, N, m->eps);
            prep(h, N, 1);
            apply(M.ffn_gate, ff_g, 1);
            apply(M.ffn_up, ff_u, 1);
            K::native_swiglu_quantize_q8_1(ff_g, ff_u, q8, FF, 1, st);
            q8_il_cols = 0;
            apply(M.ffn_down, y, 1);
            k_add<<<grid1(N), kThreads, 0, st>>>(d_mtp_x, y, N);

            if (do_profile) CK(cudaStreamSynchronize(st));
            const auto td1 = Clock::now();

            k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, M.shared_head_norm, h, N, m->eps);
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

            if (should_stop_after_draft_slot(s, (double) d_p, surv, exp_acc, false, sampled)) {
                break;
            }
            cand[s] = d_tok;
            n_draft = s;
        }
        total_drafted += n_draft;
        const int T_ver = 1 + n_draft;
        const int pos_before = pos;

        const auto tv0 = Clock::now();
        forward_tokens(cand, T_ver, true, true);
        int32_t target_picks[kDfly2BlockLen];
        verify_sample_picks(cand, T_ver, n_draft, pos0, do_sp, sampled, sp, seed, pen_tail, pen_tail_n, target_picks);
        const auto tv1 = Clock::now();

        int n_acc = 0;
        while (n_acc < n_draft && target_picks[n_acc] == cand[n_acc + 1]) {
            out_tokens.push_back(cand[n_acc + 1]);
            ++n_acc;
        }
        const int32_t next_anchor = target_picks[n_acc];
        out_tokens.push_back(next_anchor);
        n_accept_out = n_acc;
        if (n_draft_out) *n_draft_out = n_draft;
        update_spec_alpha(sampled, n_draft, n_acc);

        const auto tm0 = Clock::now();
        if (n_acc >= 1) {
            CK(cudaMemcpyAsync(d_mtp_h_save, x, (size_t) n_acc * N * 4, cudaMemcpyDeviceToDevice, st));
        }
        commit_verify(n_acc + 1);
        if (n_acc >= 1) {
            mtp_kv_only(cand + 1, d_mtp_h_save, n_acc, pos_before);
        }
        if (do_profile) CK(cudaStreamSynchronize(st));
        const auto tm1 = Clock::now();

        prof_bb_ms += d_ms;
        prof_head_ms += h_ms;
        prof_ver_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        prof_com_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
        const double ver_cur = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        if (T_ver >= 1 && T_ver <= kMaxVerify) ema_ver_ms[T_ver] = 0.8 * ema_ver_ms[T_ver] + 0.2 * ver_cur;
        if (n_draft > 0) ema_slot_ms = 0.8 * ema_slot_ms + 0.2 * ((d_ms + h_ms) / (double) n_draft);
        ++prof_rounds;
        return next_anchor;
    }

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

    void forward_tree(const int32_t* toks, const TreeDesc& td, bool compute_logits) {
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

        const bool is_long_idx = ((pos + td.max_depth) / kQsaBlock > eff_max_sel_blocks());
        const bool can_graph = !do_profile_detail && use_cuda_graph && compute_logits &&
                               (T <= kMaxVerify) && (T <= gemm_t);
        if (can_graph) {
            cudaGraphExec_t& slot = is_long_idx ? graph_ver_tree_long[T] : graph_ver_tree[T];
            if (!slot) {
                cudaGraph_t g = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                run_forward_body(T, pos, compute_logits, true, true, td.max_depth);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(slot, st));
            ++graph_hits_ver;
        } else {
            if (compute_logits && T <= kMaxVerify) ++graph_misses;
            run_forward_body(T, pos, compute_logits, true, true, td.max_depth);
            if (do_profile_detail) {
                prof_flush(prof_ver_bms);
                ++prof_ver_calls;
            }
        }
        for (int k = 0; k < 3; ++k) {
            CK(cudaMemcpyAsync(ver_n_sel[k], d_ver_n_sel[k], (size_t) T * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, st));
        }
    }

    void commit_verify_tree(const TreePath& path) {
        bool contiguous = true;
        for (int k = 0; k < path.n_kept; ++k) {
            if (path.node[k] != k) { contiguous = false; break; }
        }
        const int C = m->ssm_conv_channels, HK = m->ssm_k_heads, HV = m->ssm_v_heads;
        CK(cudaEventRecord(ev_ver_done, st));
        CK(cudaStreamWaitEvent(st_gdn, ev_ver_done, 0));
        for (int i = 0; i < m->n_gdn; ++i) {
            const Layer* lp = nullptr;
            for (const auto& L : m->layers) {
                if (!L.is_qsa && L.gdn_idx == i) { lp = &L; break; }
            }
            k_conv_seq_indexed<<<C / 128, 128, 0, st_gdn>>>(conv[i], v_qkv[i], lp->conv, v_hc[i], C, 2 * HK, m->eps, path);
            k_gdn_seq_indexed<<<HV, dim3(128, 4), 0, st_gdn>>>(S[i], v_hc[i], C, v_alpha[i], v_beta[i], HK, HV, path);
        }
        CK(cudaEventRecord(ev_gdn_done, st_gdn));
        gdn_async_pending = true;

        const int HKV = m->n_head_kv;
        const int HD = m->head_dim;
        const int pos0 = pos;
        for (const auto& L : m->layers) {
            if (!L.is_qsa) continue;
            const int qi = L.qsa_idx;
            if (!contiguous) {
                if (L.is_mla) {
                    k_mla_kv_compact_tree<<<1, 256, 0, st>>>(
                        mla_c_kv[qi], mla_k_rope[qi], mla_k_inv_rms[qi],
                        pos0, ctx, HKV, mla_kv_q8, mla_krope_q8, L.mla_rank, path);
                } else {
                    k_gqa_kv_compact_tree<<<HKV, 256, 0, st>>>(
                        kc[qi], vc[qi], pos0, ctx, HKV, HD, gqa_k_fmt, gqa_v_fmt, path);
                }
            }
            if (!(L.force_dense && !(qi >= 12 && qi <= 14))) {
                k_qsa_v2_idx_commit_tree<<<1, kQsaIdxDim, 0, st>>>(
                    idx_stage[qi], idx_k_pre[qi], pos0, ctx, path);
                k_qsa_v2_k_pool_dyn<<<2, kQsaIdxDim, 0, st>>>(
                    idx_k_pre[qi], L.idx_k_norm, idx_pooled[qi], d_pos, path.n_kept, max_blks,
                    m->n_rot, m->rope_base, m->eps);
            }
        }

        const int row = path.node[path.n_kept - 1];
        CK(cudaMemcpyAsync(d_last_h, x + (size_t) row * m->n_embd, (size_t) m->n_embd * 4, cudaMemcpyDeviceToDevice, st));
        for (int k = 0; k < 3; ++k) {
            CK(cudaMemcpyAsync(snap_top_blocks[k], ver_top_blocks[k] + (size_t) row * kQsaMaxSelBlocks,
                               (size_t) kQsaMaxSelBlocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
            snap_n_sel[k] = ver_n_sel[k][row];
        }
        pos += path.n_kept;
    }

    // Run single-step blk.64 MTP prediction at pos0 using d_anchor_emb & d_last_h (populates kc_mtp[pos0 - 1]).
    void mtp_step1(int pos0, bool top2_mode, bool do_sp, bool sampled, int32_t* qrows_dst,
                   int32_t* tok1_out, float* p1_out, int32_t* tok2_out, float* p2_out,
                   double* mtp_ms_out = nullptr, double* hd_ms_out = nullptr) {
        const int N = m->n_embd, FF = m->n_ff, H = m->n_head, HKV = m->n_head_kv, HD = m->head_dim;
        const auto& M = m->mtp;
        const auto t0 = Clock::now();
        CK(cudaMemcpyAsync(d_mtp_emb, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        const int32_t mtp_p = (int32_t) (pos0 - 1);
        CK(cudaMemcpyAsync(d_pos, &mtp_p, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        k_mtp_eh_concat_rms<<<dim3(2, 1), kThreads, 0, st>>>(
            d_mtp_emb, d_last_h, M.enorm, M.hnorm, d_mtp_cat, N, m->eps);
        mm(M.eh_proj, d_mtp_cat, d_mtp_x, 1);

        k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, M.attn_norm, h, N, m->eps);
        prep(h, N, 1);
        apply(M.wq, qg, 1);
        apply(M.wk, kx, 1);
        apply(M.wv, vx, 1);
        const int ring_cap = mtp_ring_cap();
        const int mtp_slots = mtp_kv_slots();
        k_attn_prep_mtp_quant<<<dim3(H + HKV, 1), kThreads, 0, st>>>(
            qg, kx, vx, M.q_norm, M.k_norm, q, gate, kc_mtp, vc_mtp,
            H, HKV, HD, m->n_rot, d_pos, mtp_slots, m->rope_base, m->eps,
            true, false, mtp_k_fmt, mtp_v_fmt,
            mtp_ring_enable ? mtp_ring_sink : 0, mtp_ring_enable ? mtp_ring_win : 0, -1);
        launch_mtp_flash_decode_part(
            q, kc_mtp, vc_mtp, mtp_pacc, mtp_pm, mtp_pl, d_pos,
            H, HKV, HD, mtp_slots, ring_cap, 0, 1.0f / sqrtf((float) HD), mtp_k_fmt, mtp_v_fmt, st);
        k_mtp_dense_attn_merge_f16<<<H, HD, 0, st>>>(
            mtp_pacc, mtp_pm, mtp_pl, gate, att, kMtpAttnSplits);
        mm(M.wo, att, y, 1);

        k_add_rms<<<1, kThreads, 0, st>>>(d_mtp_x, y, M.post_norm, h, N, m->eps);
        prep(h, N, 1);
        apply(M.ffn_gate, ff_g, 1);
        apply(M.ffn_up, ff_u, 1);
        K::native_swiglu_quantize_q8_1(ff_g, ff_u, q8, FF, 1, st);
        q8_il_cols = 0;
        apply(M.ffn_down, y, 1);
        k_add<<<grid1(N), kThreads, 0, st>>>(d_mtp_x, y, N);
        if (do_profile) CK(cudaStreamSynchronize(st));
        const auto t1 = Clock::now();

        k_rms<<<1, kThreads, 0, st>>>(d_mtp_x, M.shared_head_norm, h, N, m->eps);
        const bool use_dh = fore_mtp_shortlist && (m->draft_head.d != nullptr);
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

    int32_t fore_round(DFly2Runtime& df, int32_t anchor_tok, std::vector<int32_t>& out_tokens,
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

        uint8_t* c_p[3] = {mla_c_kv[12], mla_c_kv[13], mla_c_kv[14]};
        uint8_t* kr_p[3] = {mla_k_rope[12], mla_k_rope[13], mla_k_rope[14]};
        float* ir_p[3]  = {mla_k_inv_rms[12], mla_k_inv_rms[13], mla_k_inv_rms[14]};
        const __half* wkb_p[3] = {m->layers[51].w_kb_f16, m->layers[55].w_kb_f16, m->layers[59].w_kb_f16};
        const __half* wvb_p[3] = {m->layers[51].w_vb_f16, m->layers[55].w_vb_f16, m->layers[59].w_vb_f16};
        const int paired_ranks[3] = {m->layers[51].mla_rank, m->layers[55].mla_rank, m->layers[59].mla_rank};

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
            mtp_step1(pos0, false, do_sp, sampled, d_spec_qrows, &c1, &p_c1, nullptr, nullptr, &mtp_ms, &h_ms);
            mtp_ran = true;
            cand_a[1] = c1;
            len_a = 1;

            const bool stop1 = (draft_thresh > 0.0f && !sampled && (double) p_c1 < std::min((double) draft_thresh, 0.25));
            const int eff_b_cap = std::min(eff_cap, kDfly2Gamma);
            if (!stop1 && eff_b_cap >= 2) {
                CK(cudaEventRecord(ev_df_bb0, st));
                if (fore_vis) {
                    load_tok_emb_dev(c1, d_vis_c1_emb, h_embd_pin + N);
                    df.forward_backbone_mla_vis(blas, st, d_anchor_emb, d_vis_c1_emb, d_last_h,
                                                c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                                snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
                } else {
                    df.forward_backbone_mla(blas, st, d_tok_emb, d_last_h, c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                            snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
                }
                CK(cudaEventRecord(ev_df_bb1, st));

                const double p_slot1 = sampled
                    ? std::max((double) p_c1, std::clamp(sample_alpha_num / std::max(1e-3, sample_alpha_den), 0.15, 0.92))
                    : (double) p_c1;
                double surv = p_slot1, exp_acc = p_slot1;
                for (int s = 2; s <= eff_b_cap; ++s) {
                    load_tok_emb_dev(cand_a[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                    CK(cudaEventRecord(ev_df_sl0, st));
                    const float* dh = df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                                         m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                                         snap_top_blocks[2], snap_n_sel[2], pos0, ctx, mla_kv_q8, mla_krope_q8);
                    CK(cudaEventRecord(ev_df_sl1, st));
                    k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
                    mm_head(dhead, h, logits, 1);
                    int32_t d_tok = 0;
                    float d_p = 1.0f;
                    draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows);
                    CK(cudaStreamSynchronize(st));
                    float sl_f = 0.0f, hd_f = 0.0f;
                    CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                    CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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
            // Mode 2a-mtp: MTP-1 top-2 fork + DFly2 completion (PR #8 literal 2-branch hybrid tree, RRSw2 when sampled).
            int32_t m_tok1 = 0, m_tok2 = 0;
            float m_p1 = 0.0f, m_p2 = 0.0f;
            bool do_fork = false;
            if (sampled) {
                mtp_step1(pos0, false, do_sp, true, d_spec_qrows, &m_tok1, &m_p1, nullptr, nullptr, &mtp_ms, &h_ms);
                mtp_ran = true;
                if (fore_sampled_fork_p1 > 0.0f && eff_cap >= 1) {
                    int32_t h_q1[strata::core::kSpecQStride] = {};
                    CK(cudaMemcpyAsync(h_q1, d_spec_qrows, sizeof(h_q1), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    float q1_p1 = 0.0f, q1_p2 = 0.0f;
                    int n_q1 = 0;
                    qrow_top2_stats(h_q1, q1_p1, q1_p2, n_q1);
                    m_p1 = q1_p1;
                    do_fork = (q1_p1 < fore_sampled_fork_p1) && (q1_p2 >= fore_fork_p2) && (n_q1 >= 2);
                    if (do_fork) {
                        int32_t h_q2[strata::core::kSpecQStride] = {};
                        float rem_mass = 0.0f;
                        if (build_masked_q2_and_draw(h_q1, m_tok1, seed, (uint64_t) pos0 | strata::core::kSpecCtrDraft2,
                                                     h_q2, m_tok2, m_p2, rem_mass) &&
                            rem_mass >= fore_fork_p2) {
                            CK(cudaMemcpyAsync(d_spec_qrows_b, h_q2, sizeof(h_q2), cudaMemcpyHostToDevice, st));
                        } else {
                            do_fork = false;
                        }
                    }
                }
            } else {
                mtp_step1(pos0, true, false, false, nullptr, &m_tok1, &m_p1, &m_tok2, &m_p2, &mtp_ms, &h_ms);
                mtp_ran = true;
                do_fork = (m_p1 < fore_fork_p1) && (m_p2 >= fore_fork_p2) &&
                          (m_tok2 >= 0) && (m_tok2 != m_tok1) && (eff_cap >= 1);
            }

            cand_a[1] = m_tok1;
            len_a = 1;
            const bool stop1 = !do_fork && (draft_thresh > 0.0f && !sampled &&
                                            (double) m_p1 < std::min((double) draft_thresh, 0.25));
            const int max_a = do_fork ? std::min(eff_cap, 4) : std::min(eff_cap, kDfly2Gamma);

            if ((!stop1 && max_a >= 2) || (do_fork && !fore_vis && std::min({eff_cap, kDfly2Gamma, kMaxVerify - 2}) >= 2)) {
                CK(cudaEventRecord(ev_df_bb0, st));
                if (fore_vis) {
                    load_tok_emb_dev(m_tok1, d_vis_c1_emb, h_embd_pin + N);
                    df.forward_backbone_mla_vis(blas, st, d_anchor_emb, d_vis_c1_emb, d_last_h,
                                                c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                                snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
                } else {
                    df.forward_backbone_mla(blas, st, d_tok_emb, d_last_h, c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                            snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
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
                        const float* dh = df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                                             m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                                             snap_top_blocks[2], snap_n_sel[2], pos0, ctx, mla_kv_q8, mla_krope_q8);
                        CK(cudaEventRecord(ev_df_sl1, st));
                        k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
                        mm_head(dhead, h, logits, 1);
                        int32_t d_tok = 0;
                        float d_p = 1.0f;
                        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows);
                        CK(cudaStreamSynchronize(st));
                        float sl_f = 0.0f, hd_f = 0.0f;
                        CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                        CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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
                        df.forward_backbone_mla_vis(blas, st, d_anchor_emb, d_vis_c1_emb, d_last_h,
                                                    c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                                    snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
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
                        const float* dh = df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                                             m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                                             snap_top_blocks[2], snap_n_sel[2], pos0, ctx, mla_kv_q8, mla_krope_q8);
                        CK(cudaEventRecord(ev_df_sl1, st));
                        k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
                        mm_head(dhead, h, logits, 1);
                        int32_t d_tok = 0;
                        float d_p = 1.0f;
                        draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows_b);
                        CK(cudaStreamSynchronize(st));
                        float sl_f = 0.0f, hd_f = 0.0f;
                        CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                        CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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
            df.forward_backbone_mla(blas, st, d_tok_emb, d_last_h, c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                    snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
            CK(cudaEventRecord(ev_df_bb1, st));

            double surv_a = 1.0, exp_a = 0.0;
            bool want_fork = false;
            int max_a = std::min(eff_cap, kDfly2Gamma);
            for (int s = 1; s <= max_a; ++s) {
                if (s > 1) load_tok_emb_dev(cand_a[s - 1], d_tok_emb, h_embd_pin + (size_t) s * N);
                CK(cudaEventRecord(ev_df_sl0, st));
                const float* dh = df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                                     m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                                     snap_top_blocks[2], snap_n_sel[2], pos0, ctx, mla_kv_q8, mla_krope_q8);
                CK(cudaEventRecord(ev_df_sl1, st));
                k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
                mm_head(dhead, h, logits, 1);
                int32_t d_tok = 0;
                float d_p = 1.0f;
                const bool need_p1 = (fore_mode == 2 && s == 1);
                draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows, need_p1);
                CK(cudaStreamSynchronize(st));
                float sl_f = 0.0f, hd_f = 0.0f;
                CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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
                    if (sampled) {
                        int32_t h_q1[strata::core::kSpecQStride] = {};
                        CK(cudaMemcpyAsync(h_q1, d_spec_qrows, sizeof(h_q1), cudaMemcpyDeviceToHost, st));
                        CK(cudaStreamSynchronize(st));
                        float q1_p1 = 0.0f, q1_p2 = 0.0f;
                        int n_q1 = 0;
                        qrow_top2_stats(h_q1, q1_p1, q1_p2, n_q1);
                        d_p = q1_p1;
                        want_fork = (q1_p1 < fore_fork_p1) && (q1_p2 >= fore_fork_p2) && (n_q1 >= 2) && (eff_cap >= 1);
                    } else {
                        want_fork = ((double) d_p < (double) fore_fork_p1) && (eff_cap >= 1);
                    }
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
                int32_t b1 = 0;
                float p_b1 = 0.0f;
                bool ok_b1 = false;
                const int max_b = std::min({eff_cap, kDfly2Gamma, room_b_2a});
                if (sampled) {
                    int32_t m_tok_unused = 0;
                    float m_p_unused = 0.0f;
                    mtp_step1(pos0, false, do_sp, true, d_spec_qrows_b, &m_tok_unused, &m_p_unused, nullptr, nullptr, &mtp_ms, &h_ms);
                    mtp_ran = true;
                    int32_t h_q2_raw[strata::core::kSpecQStride] = {};
                    int32_t h_q2[strata::core::kSpecQStride] = {};
                    CK(cudaMemcpyAsync(h_q2_raw, d_spec_qrows_b, sizeof(h_q2_raw), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    float rem_mass = 0.0f;
                    if (max_b >= 1 &&
                        build_masked_q2_and_draw(h_q2_raw, cand_a[1], seed, (uint64_t) pos0 | strata::core::kSpecCtrDraft2,
                                                 h_q2, b1, p_b1, rem_mass) &&
                        rem_mass >= fore_fork_p2) {
                        CK(cudaMemcpyAsync(d_spec_qrows_b, h_q2, sizeof(h_q2), cudaMemcpyHostToDevice, st));
                        ok_b1 = true;
                    }
                } else {
                    int32_t m_tok1 = 0, m_tok2 = 0;
                    float m_p1 = 0.0f, m_p2 = 0.0f;
                    mtp_step1(pos0, true, false, false, nullptr, &m_tok1, &m_p1, &m_tok2, &m_p2, &mtp_ms, &h_ms);
                    mtp_ran = true;
                    b1 = (m_tok1 != cand_a[1]) ? m_tok1 : m_tok2;
                    p_b1 = (m_tok1 != cand_a[1]) ? m_p1 : m_p2;
                    ok_b1 = (max_b >= 1 && b1 >= 0 && b1 != cand_a[1] && p_b1 >= fore_fork_p2);
                }
                if (ok_b1) {
                    cand_b[1] = b1;
                    len_b = 1;
                    if (max_b >= 2) {
                        if (do_sp) {
                            CK(cudaMemcpyAsync(d_spec_ring + kSpecHistCap, &b1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                        }
                        if (fore_vis) {
                            CK(cudaEventRecord(ev_df_bb0, st));
                            load_tok_emb_dev(b1, d_vis_c1_emb, h_embd_pin + N);
                            df.forward_backbone_mla_vis(blas, st, d_anchor_emb, d_vis_c1_emb, d_last_h,
                                                        c_p, kr_p, ir_p, wkb_p, wvb_p, paired_ranks,
                                                        snap_top_blocks, snap_n_sel, pos0, ctx, mla_kv_q8, mla_krope_q8);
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
                            const float* dh = df.refine_slot_mla(blas, st, s, d_tok_emb, mla_c_kv[14], mla_k_rope[14], mla_k_inv_rms[14],
                                                                 m->layers[59].w_kb_f16, m->layers[59].w_vb_f16, m->layers[59].mla_rank,
                                                                 snap_top_blocks[2], snap_n_sel[2], pos0, ctx, mla_kv_q8, mla_krope_q8);
                            CK(cudaEventRecord(ev_df_sl1, st));
                            k_rms<<<1, kThreads, 0, st>>>(dh, m->out_norm, h, N, m->eps);
                            mm_head(dhead, h, logits, 1);
                            int32_t d_tok = 0;
                            float d_p = 1.0f;
                            draft_slot_pick(dv, use_dh, do_sp, sampled, pos0, s - 1, &d_tok, &d_p, d_spec_qrows_b);
                            CK(cudaStreamSynchronize(st));
                            float sl_f = 0.0f, hd_f = 0.0f;
                            CK(cudaEventElapsedTime(&sl_f, ev_df_sl0, ev_df_sl1));
                            CK(cudaEventElapsedTime(&hd_f, ev_df_sl1, ev_df_hd1));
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
        const bool use_tree_ver = (len_b > 0);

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
                if (sampled && len_b > 0) {
                    const bool ok_rrsw2 = K::sample_token_rrsw2(
                        logits, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen, ksp_root,
                        cand_a[1], d_spec_qrows, cand_b[1], d_spec_qrows_b, d_pick, st);
                    if (!ok_rrsw2) {
                        K::sample_tokens(logits, 1, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen, ksp_root, d_pick, st);
                    }
                } else {
                    K::sample_tokens(logits, 1, V, h_pen > 0 ? d_spec_hist : nullptr, h_pen, ksp_root, d_pick, st);
                }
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
        if (!m->mtp.loaded) {
            std::fprintf(stderr, "fore-self-test: requires MTP model (--mtp)\n");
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
        const int bases[4] = {64, 2046, 2190, 2192};

        for (int b_idx = 0; b_idx < 4; ++b_idx) {
            const int base_pos = bases[b_idx];
            reset();
            std::vector<int32_t> p((size_t) base_pos);
            for (int i = 0; i < base_pos; ++i) p[(size_t) i] = 1000 + (i % 199);
            int32_t cur_tok = prefill_and_sample(p);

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
                mtp_step1(pos, true, false, false, nullptr, &tree_m1, nullptr, &tree_m2, nullptr);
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
                mtp_step1(pos, true, false, false, nullptr, &ref_m1, nullptr, &ref_m2, nullptr);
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
                            pos0, pos0 % 4, ((pos0 + 4) / kQsaBlock > eff_max_sel_blocks()) ? 1 : 0, tree_m1, tree_m2);
            }
        }
        std::printf("FORE_SELF_TEST PASS (all 16 phases across pos 64..67, 2046..2049, 2190..2193, 2192..2195)\n");
        return true;
    }
};

struct SpecBackoff {
    double plain_ms_tok = 0.0;
    bool plain_calibrated = false;
    int bad_streak = 0;
    int backoff_steps = 8;
    int plain_rem = 0;
    int plain_fallback_toks = 0;

    void record_plain(double pms) {
        plain_ms_tok = plain_calibrated ? (0.85 * plain_ms_tok + 0.15 * pms) : pms;
        plain_calibrated = true;
        ++plain_fallback_toks;
        --plain_rem;
    }

    void record_spec(double round_ms, int n_emitted, double est_ver_ms) {
        const double ref = plain_calibrated ? plain_ms_tok : std::max(25.0, est_ver_ms * 0.78);
        const double spec_ms_tok = round_ms / (double) std::max(1, n_emitted);
        if (spec_ms_tok > ref * 1.03) {
            if (++bad_streak >= 3) {
                plain_rem = backoff_steps;
                backoff_steps = std::min(backoff_steps * 2, 256);
                bad_streak = 0;
            }
        } else {
            bad_streak = 0;
            backoff_steps = 8;
        }
    }
};

static bool run_rrsw_self_test() {
    struct Regime {
        const char* name;
        int V;
        int K;
        std::vector<int32_t> ids;
        std::vector<float> logits;
        std::vector<float> q1;
        bool use_q2_mask_q1;
        std::vector<float> q2_fixed;
        int top_k;
        float top_p;
        float min_p;
        float temp;
    };

    auto make_chain_p = [&](const std::vector<float>& logits, const std::vector<int32_t>& ids,
                            int top_k, float top_p, float min_p, float temp, std::vector<double>& p_out) {
        const int K = (int) logits.size();
        std::vector<int> ord(K);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (logits[(size_t) a] != logits[(size_t) b]) return logits[(size_t) a] > logits[(size_t) b];
            return ids[(size_t) a] < ids[(size_t) b];
        });
        int k_cut = std::min(K, (top_k > 0) ? std::min(top_k, 64) : 64);
        ord.resize((size_t) k_cut);
        double mx = logits[(size_t) ord[0]];
        int n_keep = k_cut;
        if (top_p < 1.0f) {
            std::vector<double> ex(k_cut);
            double s = 0.0;
            for (int i = 0; i < k_cut; ++i) {
                ex[i] = std::exp((double) logits[(size_t) ord[i]] - mx);
                s += ex[i];
            }
            double cum = 0.0;
            for (int i = 0; i < k_cut; ++i) {
                cum += ex[i] / s;
                if (cum >= (double) top_p) { n_keep = i + 1; break; }
            }
        }
        if (min_p > 0.0f) {
            const float thresh = logits[(size_t) ord[0]] + std::log(min_p);
            for (int i = 0; i < n_keep; ++i) {
                if (logits[(size_t) ord[i]] < thresh) { n_keep = i; break; }
            }
        }
        if (n_keep < 1) n_keep = 1;
        const double inv_t = 1.0 / (double) temp;
        const double smx = (double) logits[(size_t) ord[0]] * inv_t;
        std::vector<double> w((size_t) n_keep);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            w[(size_t) i] = std::exp((double) logits[(size_t) ord[i]] * inv_t - smx);
            sum += w[(size_t) i];
        }
        p_out.assign((size_t) K, 0.0);
        for (int i = 0; i < n_keep; ++i) p_out[(size_t) ord[(size_t) i]] = w[(size_t) i] / sum;
    };

    std::vector<Regime> regimes = {
        {"1_peaked_masked", 8192, 10,
         {13, 107, 421, 902, 1500, 2300, 3400, 4800, 5900, 7700},
         {4.20f, 3.60f, 3.10f, 2.75f, 2.40f, 2.00f, 1.50f, 1.10f, 0.70f, 0.20f},
         {0.42f, 0.24f, 0.14f, 0.08f, 0.05f, 0.03f, 0.02f, 0.01f, 0.005f, 0.005f},
         true, {}, 20, 0.95f, 0.0f, 1.0f},
        {"2_uncertain_fork_masked", 8192, 12,
         {5, 88, 256, 700, 1200, 1999, 2500, 3100, 4100, 5200, 6100, 7900},
         {3.20f, 2.95f, 2.65f, 2.30f, 1.95f, 1.60f, 1.25f, 0.90f, 0.60f, 0.30f, 0.0f, -0.4f},
         {0.34f, 0.26f, 0.16f, 0.09f, 0.05f, 0.03f, 0.025f, 0.02f, 0.01f, 0.008f, 0.004f, 0.003f},
         true, {}, 20, 0.95f, 0.0f, 1.0f},
        {"3_mismatched_2a_separate_q2", 8192, 10,
         {42, 310, 888, 1777, 2400, 3333, 4444, 5555, 6666, 7777},
         {3.50f, 3.20f, 2.90f, 2.50f, 2.10f, 1.70f, 1.30f, 0.80f, 0.30f, -0.2f},
         {0.10f, 0.35f, 0.25f, 0.05f, 0.12f, 0.05f, 0.04f, 0.02f, 0.01f, 0.01f},
         false, {0.30f, 0.10f, 0.15f, 0.20f, 0.08f, 0.07f, 0.04f, 0.03f, 0.02f, 0.01f}, 20, 0.95f, 0.0f, 1.0f},
        {"4_chain_cut_topk_topp_minp_temp", 8192, 14,
         {11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 222, 333, 444, 555},
         {4.00f, 3.60f, 3.20f, 2.85f, 2.50f, 2.15f, 1.80f, 1.10f, 0.70f, 0.30f, 0.10f, -0.2f, -0.6f, -1.0f},
         {0.28f, 0.22f, 0.18f, 0.12f, 0.08f, 0.05f, 0.04f, 0.03f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
         true, {}, 8, 0.85f, 0.05f, 0.8f},
        {"5_qwen248k_near_exact_q1", 248320, 8,
         {19, 198, 220, 760, 48120, 96026, 150869, 248046},
         {4.00f, 3.30f, 2.70f, 2.20f, 1.80f, 1.30f, 0.80f, 0.20f},
         {}, true, {}, 20, 0.95f, 0.0f, 1.0f},
    };

    const int max_V = 248320;
    const int N_MC = 200000;
    float* d_logits = nullptr;
    int32_t* d_q1 = nullptr;
    int32_t* d_q2_table = nullptr;
    int32_t* d_out = nullptr;
    CK(cudaMalloc(&d_logits, (size_t) max_V * sizeof(float)));
    CK(cudaMalloc(&d_q1, (size_t) strata::core::kSpecQStride * sizeof(int32_t)));
    CK(cudaMalloc(&d_q2_table, (size_t) 32 * strata::core::kSpecQStride * sizeof(int32_t)));
    CK(cudaMalloc(&d_out, (size_t) N_MC * sizeof(int32_t)));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    auto pack_qrow = [](const std::vector<int32_t>& ids, const std::vector<double>& probs, int32_t* dst) {
        float* qp = reinterpret_cast<float*>(dst + strata::core::kSpecQEntries);
        int w = 0;
        for (size_t i = 0; i < ids.size() && w < strata::core::kSpecQEntries; ++i) {
            if (probs[i] > 0.0) {
                dst[w] = ids[i];
                qp[w] = (float) probs[i];
                ++w;
            }
        }
        for (int i = w; i < strata::core::kSpecQEntries; ++i) {
            dst[i] = -1;
            qp[i] = 0.0f;
        }
    };

    std::vector<float> h_logits((size_t) max_V);
    std::vector<int32_t> h_out((size_t) N_MC);
    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        auto& reg = regimes[ri];
        std::vector<double> P;
        make_chain_p(reg.logits, reg.ids, reg.top_k, reg.top_p, reg.min_p, reg.temp, P);
        std::vector<double> Q1((size_t) reg.K);
        if (reg.q1.empty()) {
            Q1 = P;
        } else {
            double qs = 0.0;
            for (int i = 0; i < reg.K; ++i) { Q1[(size_t) i] = reg.q1[(size_t) i]; qs += Q1[(size_t) i]; }
            for (int i = 0; i < reg.K; ++i) Q1[(size_t) i] /= qs;
        }

        // Build Q2(. | d1_idx) for every possible d1_idx in [0..K)
        std::vector<std::vector<double>> Q2_cond((size_t) reg.K, std::vector<double>((size_t) reg.K, 0.0));
        std::vector<int32_t> h_q1(strata::core::kSpecQStride);
        pack_qrow(reg.ids, Q1, h_q1.data());
        std::vector<int32_t> h_q2_tbl((size_t) reg.K * strata::core::kSpecQStride, 0);
        for (int a = 0; a < reg.K; ++a) {
            int32_t* q2r = h_q2_tbl.data() + (size_t) a * strata::core::kSpecQStride;
            const std::vector<double>* src = &Q1;
            std::vector<double> q2_raw((size_t) reg.K, 0.0);
            if (!reg.use_q2_mask_q1) {
                double s2 = 0.0;
                for (int i = 0; i < reg.K; ++i) { q2_raw[(size_t) i] = reg.q2_fixed[(size_t) i]; s2 += q2_raw[(size_t) i]; }
                for (int i = 0; i < reg.K; ++i) q2_raw[(size_t) i] /= s2;
                src = &q2_raw;
            }
            double rem = 0.0;
            for (int i = 0; i < reg.K; ++i) if (i != a) rem += (*src)[(size_t) i];
            for (int i = 0; i < reg.K; ++i) Q2_cond[(size_t) a][(size_t) i] = (i != a && rem > 0.0) ? ((*src)[(size_t) i] / rem) : 0.0;
            pack_qrow(reg.ids, Q2_cond[(size_t) a], q2r);
        }

        // 1. Exact analytical TV check across all (d1, d2) outcomes
        std::vector<double> r1((size_t) reg.K, 0.0);
        double Z1 = 0.0;
        for (int i = 0; i < reg.K; ++i) {
            r1[(size_t) i] = std::max(0.0, P[(size_t) i] - (double) (float) Q1[(size_t) i]);
            Z1 += r1[(size_t) i];
        }
        std::vector<double> R1((size_t) reg.K, 0.0);
        if (Z1 > 0.0) for (int i = 0; i < reg.K; ++i) R1[(size_t) i] = r1[(size_t) i] / Z1;

        std::vector<double> P_ana((size_t) reg.K, 0.0);
        for (int a = 0; a < reg.K; ++a) {
            const double qa = Q1[(size_t) a];
            if (!(qa > 0.0)) continue;
            const double q1f = (double) (float) qa;
            const double alpha1 = (P[(size_t) a] > 0.0) ? std::min(1.0, P[(size_t) a] / q1f) : 0.0;
            P_ana[(size_t) a] += qa * alpha1;
            const double w_rej1 = qa * (1.0 - alpha1);
            if (!(w_rej1 > 0.0)) continue;
            if (!(Z1 > 0.0)) {
                for (int x = 0; x < reg.K; ++x) P_ana[(size_t) x] += w_rej1 * P[(size_t) x];
                continue;
            }
            std::vector<double> r2((size_t) reg.K, 0.0);
            double Z2 = 0.0;
            for (int i = 0; i < reg.K; ++i) {
                r2[(size_t) i] = std::max(0.0, R1[(size_t) i] - (double) (float) Q2_cond[(size_t) a][(size_t) i]);
                Z2 += r2[(size_t) i];
            }
            for (int b = 0; b < reg.K; ++b) {
                const double qb = Q2_cond[(size_t) a][(size_t) b];
                if (!(qb > 0.0)) continue;
                const double q2f = (double) (float) qb;
                const double alpha2 = (R1[(size_t) b] > 0.0) ? std::min(1.0, R1[(size_t) b] / q2f) : 0.0;
                P_ana[(size_t) b] += w_rej1 * qb * alpha2;
                const double w_rej2 = w_rej1 * qb * (1.0 - alpha2);
                for (int x = 0; x < reg.K; ++x) {
                    const double rx = (Z2 > 0.0) ? (r2[(size_t) x] / Z2) : R1[(size_t) x];
                    P_ana[(size_t) x] += w_rej2 * rx;
                }
            }
        }
        double tv_ana = 0.0;
        for (int i = 0; i < reg.K; ++i) tv_ana += 0.5 * std::fabs(P_ana[(size_t) i] - P[(size_t) i]);

        // 2. GPU Monte Carlo across real sample_token_rrsw2 kernel
        std::fill(h_logits.begin(), h_logits.begin() + reg.V, -1e9f);
        for (int i = 0; i < reg.K; ++i) h_logits[(size_t) reg.ids[(size_t) i]] = reg.logits[(size_t) i];
        CK(cudaMemcpyAsync(d_logits, h_logits.data(), (size_t) reg.V * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_q1, h_q1.data(), sizeof(int32_t) * strata::core::kSpecQStride, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_q2_table, h_q2_tbl.data(), (size_t) reg.K * strata::core::kSpecQStride * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        K::SamplerParams sp;
        sp.top_k = reg.top_k;
        sp.top_p = reg.top_p;
        sp.min_p = reg.min_p;
        sp.temperature = reg.temp;
        sp.min_keep = 1;
        sp.seed = 0x517cc1b727220a95ULL + (uint64_t) ri * 10007ULL;

        for (int t = 0; t < N_MC; ++t) {
            const float u_d1 = host_splitmix_uniform(sp.seed, (uint64_t) t | strata::core::kSpecCtrDraft);
            double c1 = 0.0;
            int a_idx = reg.K - 1;
            for (int i = 0; i < reg.K; ++i) { c1 += Q1[(size_t) i]; if ((double) u_d1 < c1) { a_idx = i; break; } }
            const float u_d2 = host_splitmix_uniform(sp.seed, (uint64_t) t | strata::core::kSpecCtrDraft2);
            double c2 = 0.0;
            int b_idx = 0;
            for (int i = 0; i < reg.K; ++i) {
                if (Q2_cond[(size_t) a_idx][(size_t) i] > 0.0) b_idx = i;
            }
            for (int i = 0; i < reg.K; ++i) {
                c2 += Q2_cond[(size_t) a_idx][(size_t) i];
                if ((double) u_d2 < c2) { b_idx = i; break; }
            }
            sp.counter = (uint64_t) t;
            const bool ok = K::sample_token_rrsw2(
                d_logits, reg.V, nullptr, 0, sp,
                reg.ids[(size_t) a_idx], d_q1,
                reg.ids[(size_t) b_idx], d_q2_table + (size_t) a_idx * strata::core::kSpecQStride,
                d_out + t, st);
            if (!ok) {
                std::fprintf(stderr, "rrsw-self-test FAIL: sample_token_rrsw2 returned false at regime %s\n", reg.name);
                return false;
            }
        }
        CK(cudaMemcpyAsync(h_out.data(), d_out, (size_t) N_MC * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        std::vector<double> counts((size_t) reg.K, 0.0);
        int oob = 0;
        for (int t = 0; t < N_MC; ++t) {
            const int32_t tok = h_out[(size_t) t];
            bool found = false;
            for (int i = 0; i < reg.K; ++i) {
                if (reg.ids[(size_t) i] == tok) { counts[(size_t) i] += 1.0; found = true; break; }
            }
            if (!found) ++oob;
        }
        double tv_emp = 0.5 * (double) oob / (double) N_MC;
        for (int i = 0; i < reg.K; ++i) tv_emp += 0.5 * std::fabs((counts[(size_t) i] / (double) N_MC) - P[(size_t) i]);

        std::printf("PASS regime=%-32s V=%6d tv_ana=%.2e tv_emp=%.5f oob=%d\n",
                    reg.name, reg.V, tv_ana, tv_emp, oob);
        if (oob != 0 || tv_ana > 1e-6 || tv_emp > 0.005) {
            std::fprintf(stderr, "rrsw-self-test FAIL at regime %s: tv_ana=%.3e tv_emp=%.6f oob=%d\n",
                         reg.name, tv_ana, tv_emp, oob);
            return false;
        }
    }

    CK(cudaFree(d_logits));
    CK(cudaFree(d_q1));
    CK(cudaFree(d_q2_table));
    CK(cudaFree(d_out));
    CK(cudaStreamDestroy(st));
    std::printf("RRSW_SELF_TEST PASS (all 5 regimes: tv_ana < 1e-6, tv_emp < 0.005 over N=%d trials)\n", N_MC);
    return true;
}

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static std::vector<int32_t> parse_ids_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "strata-qsa27b: cannot open --tokens-file %s\n", path.c_str());
        std::exit(1);
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    for (char& c : content) {
        if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    std::vector<int32_t> out;
    std::istringstream iss(content);
    int32_t id = 0;
    while (iss >> id) out.push_back(id);
    return out;
}

int run(int argc, char** argv) {
    std::string model_path;
    std::string teacher_path;
    std::string gqa_layers_spec;
    std::string dense_layers_spec;
    std::string dfly2_path;
    std::string tokens_str = "9707";
    std::string tokens_file;
    std::string dump_logits;
    int n_gen = 16;
    int ctx = 32768;
    int chunk = 1024;
    bool chunk_explicit = false;
    int bench_pp = 0;
    int bench_tg = 0;
    int gemm_t = 8;
    bool do_profile = false;
    bool do_profile_detail = false;
    bool fast_multi = false;
    int max_drafts = kDfly2Gamma;
    float draft_thresh = 0.30f;
    bool use_hmma = false;
    bool adaptive_spec = true;
    bool use_mtp = false;
    bool use_fore = false;
    int fore_mode = 2; // 0=1a, 1=1b, 2=2a
    bool fore_vis = false;
    bool fore_mtp_shortlist = false;
    float fore_fork_p1 = 0.65f;
    float fore_sampled_fork_p1 = 0.0f;
    float fore_fork_p2 = 0.15f;
    bool fore_self_test = false;
    bool rrsw_self_test = false;
    int mtp_k_fmt = kMtpKvQ8_0;
    int mtp_v_fmt = kMtpKvQ8_0;
    bool idx_pin_enable = true;
    int idx_pin_sink = kQsaPinSinkDefault;
    int idx_pin_recent = kQsaPinRecentDefault;
    bool mtp_ring_enable = true;
    int mtp_ring_sink = kMtpRingSinkDefault;
    int mtp_ring_win = kMtpRingWinDefault;
    int dfly2_qmode = 0; // 0=FP16, 8=Q8_0, 2=Q4_0, 12=Q4_K
    int draft_vocab = 0; // 0=full lm_head, >0=Q4_0 shortlist
    std::string draft_vocab_file;
    bool mla_kv_q8 = false;
    bool mla_krope_q8 = true;
    int gqa_k_fmt = kMtpKvFp16;
    int gqa_v_fmt = kMtpKvFp16;
    bool gqa_kv_explicit = false;
    Engine::SampleParams cli_sp;

    bool serve_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing arg for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need();
        else if (a == "--dfly2") dfly2_path = need();
        else if (a == "--dfly2-q8") dfly2_qmode = 8;
        else if (a == "--dfly2-q4") dfly2_qmode = 2;
        else if (a == "--dfly2-q4k") dfly2_qmode = 12;
        else if (a == "--draft-vocab") draft_vocab = std::stoi(need());
        else if (a == "--draft-vocab-file") draft_vocab_file = need();
        else if (a == "--mla-kv-q8") mla_kv_q8 = true;
        else if (a == "--mla-krope-q8") mla_krope_q8 = true;
        else if (a == "--mla-krope-fp16") mla_krope_q8 = false;
        else if (a == "--teacher-gguf") teacher_path = need();
        else if (a == "--gqa-layers") gqa_layers_spec = need();
        else if (a == "--dense-layers") dense_layers_spec = need();
        else if (a == "--gqa-kv-fp16") { gqa_k_fmt = kMtpKvFp16; gqa_v_fmt = kMtpKvFp16; gqa_kv_explicit = true; }
        else if (a == "--gqa-kv-q8") { gqa_k_fmt = kMtpKvQ8_0; gqa_v_fmt = kMtpKvQ8_0; gqa_kv_explicit = true; }
        else if (a == "--gqa-kv-k8v4") { gqa_k_fmt = kMtpKvQ8_0; gqa_v_fmt = kMtpKvQ4_0; gqa_kv_explicit = true; }
        else if (a == "--gqa-kv-q4") { gqa_k_fmt = kMtpKvQ4_0; gqa_v_fmt = kMtpKvQ4_0; gqa_kv_explicit = true; }
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--fore") { use_fore = true; use_mtp = true; }
        else if (a == "--fore-mode") {
            use_fore = true; use_mtp = true;
            std::string fm = need();
            if (fm == "1a" || fm == "0") fore_mode = 0;
            else if (fm == "1b" || fm == "1") fore_mode = 1;
            else if (fm == "2a" || fm == "2") fore_mode = 2;
            else if (fm == "2a-mtp" || fm == "3") fore_mode = 3;
            else { std::fprintf(stderr, "invalid --fore-mode %s (use 1a|1b|2a|2a-mtp)\n", fm.c_str()); return 1; }
        }
        else if (a == "--fore-vis") { use_fore = true; use_mtp = true; fore_vis = true; }
        else if (a == "--fore-mtp-shortlist") { use_fore = true; use_mtp = true; fore_mtp_shortlist = true; }
        else if (a == "--fore-fork-p1") { use_fore = true; use_mtp = true; fore_fork_p1 = std::stof(need()); }
        else if (a == "--fore-sampled-fork-p1") { use_fore = true; use_mtp = true; fore_sampled_fork_p1 = std::stof(need()); }
        else if (a == "--fore-fork-p2") { use_fore = true; use_mtp = true; fore_fork_p2 = std::stof(need()); }
        else if (a == "--fore-self-test") { use_fore = true; use_mtp = true; fore_self_test = true; }
        else if (a == "--rrsw-self-test") { rrsw_self_test = true; }
        else if (a == "--mtp-k") { use_mtp = true; max_drafts = std::clamp(std::stoi(need()), 1, kDfly2Gamma); }
        else if (a == "--mtp-kv-q8") { mtp_k_fmt = kMtpKvQ8_0; mtp_v_fmt = kMtpKvQ8_0; }
        else if (a == "--mtp-kv-k8v4") { mtp_k_fmt = kMtpKvQ8_0; mtp_v_fmt = kMtpKvQ4_0; }
        else if (a == "--mtp-kv-q4") { mtp_k_fmt = kMtpKvQ4_0; mtp_v_fmt = kMtpKvQ4_0; }
        else if (a == "--mtp-kv-fp16") { mtp_k_fmt = kMtpKvFp16; mtp_v_fmt = kMtpKvFp16; }
        else if (a == "--no-idx-pin") { idx_pin_enable = false; }
        else if (a == "--idx-pin-sink") { idx_pin_sink = std::max(0, std::stoi(need())); }
        else if (a == "--idx-pin-recent") { idx_pin_recent = std::max(0, std::stoi(need())); }
        else if (a == "--no-mtp-ring") { mtp_ring_enable = false; }
        else if (a == "--mtp-ring-sink") { mtp_ring_sink = std::max(0, std::stoi(need())); }
        else if (a == "--mtp-ring-win") { mtp_ring_win = std::stoi(need()); }
        else if (a == "--tokens") tokens_str = need();
        else if (a == "--tokens-file") tokens_file = need();
        else if (a == "-n" || a == "--n") n_gen = std::stoi(need());
        else if (a == "--ctx" || a == "--max-context") ctx = std::stoi(need());
        else if (a == "--serve") serve_mode = true;
        else if (a == "--chunk") { chunk = std::stoi(need()); chunk_explicit = true; }
        else if (a == "--bench-pp") bench_pp = std::stoi(need());
        else if (a == "--bench-tg") bench_tg = std::stoi(need());
        else if (a == "--gemm-t") gemm_t = std::stoi(need());
        else if (a == "--profile") do_profile = true;
        else if (a == "--profile-detail") { do_profile_detail = true; do_profile = true; }
        else if (a == "--hmma") use_hmma = true;
        else if (a == "--no-adaptive-spec") adaptive_spec = false;
        else if (a == "--fast-multi") fast_multi = true;
        else if (a == "--max-drafts") max_drafts = std::clamp(std::stoi(need()), 1, kDfly2Gamma);
        else if (a == "--draft-thresh") draft_thresh = std::stof(need());
        else if (a == "--temperature" || a == "--temp") cli_sp.temperature = std::stof(need());
        else if (a == "--top-p") cli_sp.top_p = std::stof(need());
        else if (a == "--top-k") cli_sp.top_k = std::stoi(need());
        else if (a == "--min-p") cli_sp.min_p = std::stof(need());
        else if (a == "--penalty-repeat" || a == "--repeat-penalty") cli_sp.penalty_repeat = std::stof(need());
        else if (a == "--penalty-freq") cli_sp.penalty_freq = std::stof(need());
        else if (a == "--penalty-present") cli_sp.penalty_present = std::stof(need());
        else if (a == "--penalty-last-n") cli_sp.penalty_last_n = std::stoi(need());
        else if (a == "--seed") { cli_sp.seed = std::stoull(need()); cli_sp.has_seed = true; }
        else if (a == "--dump-logits") dump_logits = need();
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: strata-qsa27b -m <model.gguf> [--dfly2 <best.safetensors>] [--tokens 1,2,3] [-n 32] [--ctx 32768]\n");
            return 0;
        }
    }
    if (rrsw_self_test) {
        return run_rrsw_self_test() ? 0 : 1;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata-qsa27b: -m <model.gguf> required\n");
        return 1;
    }

    Model model;
    std::string err;
    if (!load_model(model_path, model, err, use_mtp, draft_vocab, draft_vocab_file,
                    teacher_path, gqa_layers_spec, dense_layers_spec)) {
        std::fprintf(stderr, "strata-qsa27b: load failed: %s\n", err.c_str());
        return 1;
    }
    if (!gqa_kv_explicit) {
        if (!gqa_layers_spec.empty() && model.has_gqa) {
            gqa_k_fmt = kMtpKvQ8_0;
            gqa_v_fmt = kMtpKvQ8_0;
        } else {
            gqa_k_fmt = kMtpKvFp16;
            gqa_v_fmt = kMtpKvFp16;
        }
    }

    // Enable Volta (sm_70) interleaved MMVQ lookup tables by default (-4% to -5.4% verify latency, bit-exact);
    // overwrite=0 preserves explicit user overrides such as STRATA_SM70_TABLE=0.
    setenv("STRATA_SM70_TABLE", "1", 0);

    Engine eng;
    if (const char* v = std::getenv("STRATA_B6_MMVQ_ROWS")) K::native_mmvq_set_b6_rows(std::atoi(v));
    else K::native_mmvq_set_b6_rows(1);
    if (fast_multi) K::native_mmvq_set_multi_exact(false);
    eng.gemm_t = std::min(gemm_t, Engine::kMaxMmvqT); eng.do_profile = do_profile; eng.do_profile_detail = do_profile_detail;
    eng.mla_kv_q8 = mla_kv_q8; eng.mla_krope_q8 = mla_krope_q8;
    eng.use_hmma_verify = use_hmma; eng.max_drafts = max_drafts; eng.draft_thresh = draft_thresh; eng.adaptive_spec = adaptive_spec;
    eng.fore_mode = fore_mode;
    eng.fore_vis = fore_vis;
    eng.fore_mtp_shortlist = fore_mtp_shortlist;
    eng.fore_fork_p1 = fore_fork_p1;
    eng.fore_sampled_fork_p1 = fore_sampled_fork_p1;
    eng.fore_fork_p2 = fore_fork_p2;
    if (!chunk_explicit && ctx >= 524288 && chunk > 512) {
        std::fprintf(stderr, "strata-qsa27b: auto-clamping --chunk %d -> 512 for ctx=%d\n", chunk, ctx);
        chunk = 512;
    }
    eng.mtp_k_fmt = mtp_k_fmt;
    eng.mtp_v_fmt = mtp_v_fmt;
    if (kQsaTopBlocks + idx_pin_sink + idx_pin_recent > kQsaMaxSelBlocks) {
        std::fprintf(stderr, "strata-qsa27b: --idx-pin-sink (%d) + --idx-pin-recent (%d) + 512 exceeds kQsaMaxSelBlocks (%d)\n",
                     idx_pin_sink, idx_pin_recent, kQsaMaxSelBlocks);
        return 1;
    }
    if (mtp_ring_enable && mtp_ring_win < 256) {
        std::fprintf(stderr, "strata-qsa27b: --mtp-ring-win (%d) must be >= 256\n", mtp_ring_win);
        return 1;
    }
    eng.idx_pin_enable = idx_pin_enable;
    eng.idx_pin_sink = idx_pin_sink;
    eng.idx_pin_recent = idx_pin_recent;
    eng.mtp_ring_enable = mtp_ring_enable;
    eng.mtp_ring_sink = mtp_ring_sink;
    eng.mtp_ring_win = mtp_ring_win;
    eng.gqa_k_fmt = gqa_k_fmt;
    eng.gqa_v_fmt = gqa_v_fmt;
    if (!dfly2_path.empty()) {
        if (model.has_mla && !model.dfly2_paired_mla) {
            std::fprintf(stderr, "strata-qsa27b: --dfly2 on hybrid MLA requires layers 51, 55, 59 to remain MLA\n");
            return 1;
        }
        if (!model.has_mla && (gqa_k_fmt != kMtpKvFp16 || gqa_v_fmt != kMtpKvFp16)) {
            std::fprintf(stderr, "strata-qsa27b: --dfly2 on pure GQA requires FP16 KV (--gqa-kv-fp16)\n");
            return 1;
        }
    }
    if (use_fore && !fore_self_test && !model.dfly2_paired_mla) {
        std::fprintf(stderr, "strata-qsa27b: --fore requires paired layers 51, 55, 59 to be MLA\n");
        return 1;
    }
    if (do_profile_detail) eng.use_cuda_graph = false;
    if (!eng.init(model, ctx, chunk)) {
        std::fprintf(stderr, "strata-qsa27b: engine init failed\n");
        return 1;
    }

    DFly2Runtime dfly2;
    if (!dfly2_path.empty()) {
        if (do_profile_detail) dfly2.use_graph = false;
        if (!dfly2.load(dfly2_path, err, dfly2_qmode, model.dfly2_paired_mla ? model.mla_max_rank : strata::qsa27b::kMlaRank)) {
            std::fprintf(stderr, "strata-qsa27b: dfly2 load failed: %s\n", err.c_str());
            return 1;
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata-qsa27b: post-dfly2 VRAM free = %.2f GiB (%.1f MiB)\n",
                     (double) free_b / (1024.0 * 1024.0 * 1024.0), (double) free_b / (1024.0 * 1024.0));
    }

    if (fore_self_test) {
        return eng.run_fore_self_test() ? 0 : 1;
    }

    if (bench_pp > 0 || bench_tg > 0) {
        if (bench_pp > 0) {
            std::vector<int32_t> p((size_t) bench_pp, 9707);
            const auto t0 = Clock::now();
            eng.prefill_and_sample(p);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("PP %d: %.2f ms (%.1f tok/s)\n", bench_pp, sec * 1e3, (double) bench_pp / sec);
        }
        if (bench_tg == 999) {
            // Measure forward_tokens(verify=true) latency for T = 1, 2, 3, 4, 5, 6
            std::vector<int32_t> p(32, 9707);
            eng.prefill_and_sample(p);
            std::vector<int32_t> cand(6, 9707);
            for (int T : {1, 2, 3, 4, 5, 6}) {
                eng.forward_tokens(cand.data(), T, true, true);
                CK(cudaStreamSynchronize(eng.st));
                const auto t0 = Clock::now();
                for (int r = 0; r < 10; ++r) eng.forward_tokens(cand.data(), T, true, true);
                CK(cudaStreamSynchronize(eng.st));
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10.0;
                std::printf("VERIFY_T=%d: %.2f ms (%.2f ms/tok if all accepted)\n", T, ms, ms / T);
            }
            return 0;
        }
        if (bench_tg > 0) {
            int32_t tok = 9707;
            if (eng.pos == 0) tok = eng.decode_one(tok);
            const auto t0 = Clock::now();
            for (int i = 0; i < bench_tg; ++i) tok = eng.decode_one(tok);
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("TG %d (at pos %d): %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
                        bench_tg, eng.pos, sec * 1e3, (double) bench_tg / sec, sec * 1e3 / bench_tg);
        }
        eng.print_profile_detail();
        return 0;
    }

    std::vector<int32_t> prompt = tokens_file.empty() ? parse_ids(tokens_str) : parse_ids_file(tokens_file);
    if (serve_mode) {
        std::printf("INFO engine=0.2.17-qsa27b-mla context=%d kv=%s kv_resident=%d\n",
                    ctx, mla_kv_q8 ? "int8" : "int4", ctx);
        std::printf("READY %d\n", ctx);
        std::fflush(stdout);

        auto is_eos_tok = [](int32_t t) -> bool {
            return t == 248046 || t == 248044 || t == 151645 || t == 151643;
        };

        struct StateCheckpoint {
            std::vector<int32_t> tokens;
            std::vector<uint8_t> blob;
        };
        std::vector<int32_t> live_tokens;
        std::deque<StateCheckpoint> snaps;
        constexpr size_t kMaxSnaps = 8;
        const size_t blob_sz = eng.state_blob_bytes();
        auto save_ckpt = [&](const std::vector<int32_t>& toks) {
            if (toks.empty()) return;
            if (!snaps.empty() && snaps.back().tokens.size() == toks.size() && snaps.back().tokens == toks) return;
            if (snaps.size() >= kMaxSnaps) snaps.pop_front();
            snaps.emplace_back();
            snaps.back().tokens = toks;
            snaps.back().blob.resize(blob_sz);
            eng.save_state_blob(snaps.back().blob.data(), (int) toks.size());
        };

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT" || line == "EXIT") break;
            if (line.rfind("LOGITS ", 0) == 0) {
                std::istringstream iss_l(line.substr(7));
                std::string out_path, tok_str;
                iss_l >> out_path >> tok_str;
                std::vector<int32_t> lprompt;
                if (!tok_str.empty()) {
                    std::stringstream sss(tok_str);
                    std::string item;
                    while (std::getline(sss, item, ',')) {
                        if (!item.empty()) lprompt.push_back(std::atoi(item.c_str()));
                    }
                }
                if (out_path.empty() || lprompt.empty() || (int) lprompt.size() >= ctx) {
                    std::printf("ERR invalid LOGITS args\n");
                    std::fflush(stdout);
                    continue;
                }
                eng.reset();
                live_tokens.clear();
                snaps.clear();
                const int32_t top1 = eng.prefill_and_sample(lprompt);
                std::vector<float> hl((size_t) model.vocab_size);
                CK(cudaMemcpy(hl.data(), eng.logits, hl.size() * 4, cudaMemcpyDeviceToHost));
                FILE* fp = std::fopen(out_path.c_str(), "wb");
                if (!fp) {
                    std::printf("ERR cannot open %s\n", out_path.c_str());
                    std::fflush(stdout);
                    continue;
                }
                std::fwrite(hl.data(), 4, hl.size(), fp);
                std::fclose(fp);
                std::printf("LOGITS_OK %zu %d\n", lprompt.size(), top1);
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("GEN ", 0) != 0 && line != "GEN") {
                std::printf("ERR unsupported command\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.size() > 4 ? line.substr(4) : "");
            int req_new = 0;
            iss >> req_new;
            Engine::SampleParams sp;
            std::vector<int32_t> sprompt;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") sp.temperature = std::stof(v);
                    else if (k == "top_p") sp.top_p = std::stof(v);
                    else if (k == "top_k") sp.top_k = std::stoi(v);
                    else if (k == "min_p") sp.min_p = std::stof(v);
                    else if (k == "penalty_repeat" || k == "repeat_penalty") sp.penalty_repeat = std::stof(v);
                    else if (k == "penalty_freq") sp.penalty_freq = std::stof(v);
                    else if (k == "penalty_present") sp.penalty_present = std::stof(v);
                    else if (k == "penalty_last_n") sp.penalty_last_n = std::stoi(v);
                    else if (k == "pen_from") sp.pen_from = std::stoi(v);
                    else if (k == "seed") { sp.seed = std::stoull(v); sp.has_seed = true; }
                    continue;
                }
                std::stringstream ss(tok);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) sprompt.push_back(std::atoi(item.c_str()));
                }
            }
            std::random_device rd;
            uint64_t req_seed = sp.has_seed ? sp.seed : (((uint64_t) rd() << 32) ^ (uint64_t) rd());
            if (req_seed == 0) req_seed = 0x9e3779b97f4a7c15ULL;
            const bool do_sample = sp.active();
            if (sprompt.empty()) {
                std::printf("DONE 0 0 0 0 stop\n");
                std::fflush(stdout);
                continue;
            }
            if ((int) sprompt.size() >= ctx) {
                std::printf("ERR prompt (%zu) exceeds max_context (%d)\n", sprompt.size(), ctx);
                std::fflush(stdout);
                continue;
            }
            const int n_p = (int) sprompt.size();
            const int room = ctx - n_p - 1;
            const int limit = (req_new > 0) ? std::min(req_new, room) : room;

            int reuse = 0;
            const StateCheckpoint* best_cp = nullptr;
            for (const auto& cp : snaps) {
                const size_t cl = cp.tokens.size();
                if (cl == 0 || cl >= sprompt.size() || cl > live_tokens.size()) continue;
                if ((int) cl <= reuse) continue;
                if (std::memcmp(cp.tokens.data(), sprompt.data(), cl * sizeof(int32_t)) == 0 &&
                    std::memcmp(cp.tokens.data(), live_tokens.data(), cl * sizeof(int32_t)) == 0) {
                    reuse = (int) cl;
                    best_cp = &cp;
                }
            }
            if (best_cp) {
                eng.restore_state_blob(best_cp->blob.data(), reuse);
                live_tokens.resize((size_t) reuse);
                if (model.mtp.loaded && reuse > 0 && reuse < n_p) {
                    eng.mtp_kv_only(sprompt.data() + reuse, eng.d_last_h, 1, reuse - 1);
                }
                std::printf("RESUME %d\n", reuse);
                std::fflush(stdout);
            } else {
                eng.reset();
                live_tokens.clear();
                snaps.clear();
            }
            eng.reset_spec_alpha();
            const int fresh = n_p - reuse;
            const auto t_pp0 = Clock::now();
            int split_pre = -1;
            for (int k = n_p - 1; k >= reuse + 1 && k >= n_p - 12; --k) {
                if (sprompt[k] == 248045) { split_pre = k; break; }
            }
            int32_t next_tok = 0;
            if (split_pre > reuse && split_pre < n_p) {
                const int n_pre = split_pre - reuse;
                for (int i = 0; i < n_pre; i += eng.max_chunk) {
                    const int nt = std::min(eng.max_chunk, n_pre - i);
                    eng.forward_tokens(sprompt.data() + reuse + i, nt, false, false);
                    if (model.mtp.loaded) {
                        eng.mtp_kv_only(sprompt.data() + reuse + i + 1, eng.x, nt, reuse + i);
                    }
                    const double el_ms = std::chrono::duration<double>(Clock::now() - t_pp0).count() * 1e3;
                    std::printf("PP %d %d %.0f %.1f\n", reuse + i + nt, n_p, el_ms,
                                (double) (i + nt) / std::max(1e-6, el_ms * 1e-3));
                    std::fflush(stdout);
                }
                live_tokens.insert(live_tokens.end(), sprompt.begin() + reuse, sprompt.begin() + split_pre);
                save_ckpt(live_tokens);
                next_tok = eng.prefill_slice_and_sample(sprompt.data() + split_pre, n_p - split_pre, split_pre, n_p, t_pp0);
                live_tokens.insert(live_tokens.end(), sprompt.begin() + split_pre, sprompt.end());
            } else {
                next_tok = eng.prefill_slice_and_sample(sprompt.data() + reuse, fresh, reuse, n_p, t_pp0);
                live_tokens.insert(live_tokens.end(), sprompt.begin() + reuse, sprompt.end());
            }
            static const bool pen_prompt = K::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
            size_t pen_base = K::penalty_window_from(live_tokens.size() > 0 ? live_tokens.size() - 1 : 0, pen_prompt);
            if (sp.pen_from >= 0 && !pen_prompt) pen_base = std::min<size_t>(pen_base, (size_t) sp.pen_from);
            if (do_sample) {
                next_tok = eng.sample_logits_gpu(sp, req_seed, (uint64_t) (eng.pos - 1),
                                                 live_tokens.data() + pen_base,
                                                 (int64_t) (live_tokens.size() - pen_base), 0, false);
            }
            const double pp_ms = std::chrono::duration<double>(Clock::now() - t_pp0).count() * 1e3;
            save_ckpt(live_tokens);

            const auto t_tg0 = Clock::now();
            int emitted = 0;
            int req_draft_accepted = 0;
            int req_draft_offered = 0;
            const char* finish = "length";
            auto emit_tok = [&](int32_t t) -> bool {
                std::printf("T %d\n", (int) t);
                std::fflush(stdout);
                ++emitted;
                if (is_eos_tok(t)) { finish = "stop"; return false; }
                return emitted < limit;
            };

            if (limit > 0 && emit_tok(next_tok)) {
                std::vector<int32_t> tmp_gen;
                SpecBackoff bo;
                const Engine::SampleParams* sp_ptr = do_sample ? &sp : nullptr;
                auto run_plain_step = [&](int32_t tok) -> int32_t {
                    const int32_t* ptail = live_tokens.data() + pen_base;
                    const int64_t pn = (int64_t) (live_tokens.size() - pen_base);
                    return do_sample ? eng.decode_one_sampled(tok, sp, req_seed, ptail, pn) : eng.decode_one(tok);
                };
                if (use_fore && model.dfly2_paired_mla && model.mtp.loaded && dfly2.loaded) {
                    while (emitted < limit) {
                        const int rem_draft = std::max(0, limit - emitted - 1);
                        if (rem_draft == 0 || (eng.adaptive_spec && bo.plain_rem > 0)) {
                            const auto tp0 = Clock::now();
                            const int32_t prev_tok = next_tok;
                            const int prev_pos = eng.pos;
                            CK(cudaMemcpyAsync(eng.d_mtp_h_save, eng.d_last_h, (size_t) model.n_embd * 4,
                                               cudaMemcpyDeviceToDevice, eng.st));
                            next_tok = run_plain_step(prev_tok);
                            live_tokens.push_back(prev_tok);
                            if (eng.fore_mode != 0) eng.mtp_kv_only(&prev_tok, eng.d_mtp_h_save, 1, prev_pos - 1);
                            const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                            if (rem_draft > 0) bo.record_plain(pms);
                            if (!emit_tok(next_tok)) break;
                            continue;
                        }
                        const auto tr0 = Clock::now();
                        const int32_t anchor = next_tok;
                        tmp_gen.clear();
                        int n_acc = 0, n_dr = 0;
                        const int32_t* ptail = live_tokens.data() + pen_base;
                        const int64_t pn = (int64_t) (live_tokens.size() - pen_base);
                        next_tok = eng.fore_round(dfly2, anchor, tmp_gen, n_acc, &n_dr, sp_ptr, req_seed, ptail, pn, rem_draft);
                        const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                        req_draft_accepted += n_acc;
                        req_draft_offered += n_dr;
                        if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
                        live_tokens.push_back(anchor);
                        for (int k = 0; k < n_acc && k < (int) tmp_gen.size(); ++k) {
                            live_tokens.push_back(tmp_gen[k]);
                        }
                        bool cont = true;
                        for (int32_t t : tmp_gen) {
                            if (!emit_tok(t)) { cont = false; break; }
                        }
                        if (!cont) break;
                    }
                } else if (use_mtp && model.mtp.loaded) {
                    while (emitted < limit) {
                        const int rem_draft = std::max(0, limit - emitted - 1);
                        if (rem_draft == 0 || (eng.adaptive_spec && bo.plain_rem > 0)) {
                            const auto tp0 = Clock::now();
                            const int32_t prev_tok = next_tok;
                            const int prev_pos = eng.pos;
                            CK(cudaMemcpyAsync(eng.d_mtp_h_save, eng.d_last_h, (size_t) model.n_embd * 4,
                                               cudaMemcpyDeviceToDevice, eng.st));
                            next_tok = run_plain_step(prev_tok);
                            live_tokens.push_back(prev_tok);
                            eng.mtp_kv_only(&prev_tok, eng.d_mtp_h_save, 1, prev_pos - 1);
                            const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                            if (rem_draft > 0) bo.record_plain(pms);
                            if (!emit_tok(next_tok)) break;
                            continue;
                        }
                        const auto tr0 = Clock::now();
                        const int32_t anchor = next_tok;
                        tmp_gen.clear();
                        int n_acc = 0, n_dr = 0;
                        const int32_t* ptail = live_tokens.data() + pen_base;
                        const int64_t pn = (int64_t) (live_tokens.size() - pen_base);
                        next_tok = eng.mtp_round(anchor, tmp_gen, n_acc, &n_dr, sp_ptr, req_seed, ptail, pn, rem_draft);
                        const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                        req_draft_accepted += n_acc;
                        req_draft_offered += n_dr;
                        if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
                        live_tokens.push_back(anchor);
                        for (int k = 0; k < n_acc && k < (int) tmp_gen.size(); ++k) {
                            live_tokens.push_back(tmp_gen[k]);
                        }
                        bool cont = true;
                        for (int32_t t : tmp_gen) {
                            if (!emit_tok(t)) { cont = false; break; }
                        }
                        if (!cont) break;
                    }
                } else if (dfly2.loaded) {
                    while (emitted < limit) {
                        const int rem_draft = std::max(0, limit - emitted - 1);
                        if (rem_draft == 0 || (eng.adaptive_spec && bo.plain_rem > 0)) {
                            const auto tp0 = Clock::now();
                            const int32_t prev_tok = next_tok;
                            next_tok = run_plain_step(prev_tok);
                            live_tokens.push_back(prev_tok);
                            const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                            if (rem_draft > 0) bo.record_plain(pms);
                            if (!emit_tok(next_tok)) break;
                            continue;
                        }
                        const auto tr0 = Clock::now();
                        const int32_t anchor = next_tok;
                        tmp_gen.clear();
                        int n_acc = 0, n_dr = 0;
                        const int32_t* ptail = live_tokens.data() + pen_base;
                        const int64_t pn = (int64_t) (live_tokens.size() - pen_base);
                        next_tok = eng.dfly2_round(dfly2, anchor, tmp_gen, n_acc, &n_dr, sp_ptr, req_seed, ptail, pn, rem_draft);
                        const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                        req_draft_accepted += n_acc;
                        req_draft_offered += n_dr;
                        if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
                        live_tokens.push_back(anchor);
                        for (int k = 0; k < n_acc && k < (int) tmp_gen.size(); ++k) {
                            live_tokens.push_back(tmp_gen[k]);
                        }
                        bool cont = true;
                        for (int32_t t : tmp_gen) {
                            if (!emit_tok(t)) { cont = false; break; }
                        }
                        if (!cont) break;
                    }
                } else {
                    while (emitted < limit) {
                        const int32_t prev_tok = next_tok;
                        next_tok = run_plain_step(prev_tok);
                        live_tokens.push_back(prev_tok);
                        if (!emit_tok(next_tok)) break;
                    }
                }
            }
            save_ckpt(live_tokens);
            const double tg_ms = std::chrono::duration<double>(Clock::now() - t_tg0).count() * 1e3;
            std::printf("DONE %d %d %.2f %.2f %s %d %d %d 0 0 0 0 0.0 %d\n",
                        emitted, n_p, pp_ms, tg_ms, finish, req_draft_accepted, req_draft_offered, reuse, fresh);
            std::fflush(stdout);
        }
        eng.print_profile_detail();
        return 0;
    }

    const bool cli_sample = cli_sp.active();
    uint64_t cli_seed = cli_sp.has_seed ? cli_sp.seed : 0x9e3779b97f4a7c15ULL;
    const auto t0 = Clock::now();
    int32_t next_tok = eng.prefill_and_sample(prompt);
    std::vector<int32_t> cli_hist = prompt;
    static const bool cli_pen_prompt = K::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
    const size_t cli_pen_base = K::penalty_window_from(cli_hist.size() > 0 ? cli_hist.size() - 1 : 0, cli_pen_prompt);
    if (cli_sample) {
        next_tok = eng.sample_logits_gpu(cli_sp, cli_seed, (uint64_t) (eng.pos - 1),
                                         cli_hist.data() + cli_pen_base,
                                         (int64_t) (cli_hist.size() - cli_pen_base), 0, false);
    }
    const double pp_ms = std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;

    if (!dump_logits.empty()) {
        std::vector<float> hl((size_t) model.vocab_size);
        CK(cudaMemcpy(hl.data(), eng.logits, hl.size() * 4, cudaMemcpyDeviceToHost));
        FILE* fp = std::fopen(dump_logits.c_str(), "wb");
        if (fp) {
            std::fwrite(hl.data(), 4, hl.size(), fp);
            std::fclose(fp);
        }
    }

    std::vector<int32_t> gen;
    gen.push_back(next_tok);
    const auto t1 = Clock::now();
    const Engine::SampleParams* cli_sp_ptr = cli_sample ? &cli_sp : nullptr;
    auto run_cli_plain = [&](int32_t tok) -> int32_t {
        const int32_t* ptail = cli_hist.data() + cli_pen_base;
        const int64_t pn = (int64_t) (cli_hist.size() - cli_pen_base);
        return cli_sample ? eng.decode_one_sampled(tok, cli_sp, cli_seed, ptail, pn) : eng.decode_one(tok);
    };

    if (use_fore && model.dfly2_paired_mla && model.mtp.loaded && dfly2.loaded) {
        int rounds = 0;
        int total_accept = 0;
        SpecBackoff bo;
        while ((int) gen.size() < n_gen) {
            if (eng.adaptive_spec && bo.plain_rem > 0) {
                const auto tp0 = Clock::now();
                const int32_t prev_tok = next_tok;
                const int prev_pos = eng.pos;
                CK(cudaMemcpyAsync(eng.d_mtp_h_save, eng.d_last_h, (size_t) model.n_embd * 4, cudaMemcpyDeviceToDevice, eng.st));
                next_tok = run_cli_plain(prev_tok);
                cli_hist.push_back(prev_tok);
                if (eng.fore_mode != 0) eng.mtp_kv_only(&prev_tok, eng.d_mtp_h_save, 1, prev_pos - 1);
                const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                bo.record_plain(pms);
                gen.push_back(next_tok);
                continue;
            }
            const auto tr0 = Clock::now();
            const int32_t anchor = next_tok;
            const size_t prev_sz = gen.size();
            int n_acc = 0;
            const int32_t* ptail = cli_hist.data() + cli_pen_base;
            const int64_t pn = (int64_t) (cli_hist.size() - cli_pen_base);
            const int rem_cap = std::min(std::max(0, ctx - eng.pos - 1), std::max(0, n_gen - (int) gen.size() - 1));
            next_tok = eng.fore_round(dfly2, anchor, gen, n_acc, nullptr, cli_sp_ptr, cli_seed, ptail, pn, rem_cap);
            const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
            cli_hist.push_back(anchor);
            for (int k = 0; k < n_acc && (prev_sz + (size_t) k) < gen.size(); ++k) {
                cli_hist.push_back(gen[prev_sz + (size_t) k]);
            }
            ++rounds;
            total_accept += n_acc;
            if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
        }
        if (bo.plain_fallback_toks > 0) {
            std::fprintf(stderr, "strata-qsa27b: FoRE adaptive back-off ran %d plain tokens (plain_ema=%.2f ms/tok)\n",
                         bo.plain_fallback_toks, bo.plain_ms_tok);
        }
        if ((int) gen.size() > n_gen) gen.resize((size_t) n_gen);
        const double tg_ms = std::chrono::duration<double>(Clock::now() - t1).count() * 1e3;
        const double mean_tau = rounds > 0 ? (double) (total_accept + rounds) / rounds : 1.0;
        const char* mode_s = (eng.fore_mode == 0) ? "1a" : ((eng.fore_mode == 1) ? "1b" : ((eng.fore_mode == 2) ? "2a" : "2a-mtp"));
        if (eng.do_profile && eng.prof_rounds > 0) {
            const double R = (double) eng.prof_rounds;
            std::fprintf(stderr,
                         "PROFILE/FoRE-round(%s%s): bb=%.2f ms | mtp1=%.2f ms | corr=%.2f ms | head=%.2f ms | verify=%.2f ms | commit=%.2f ms | sum=%.2f ms\n",
                         mode_s, eng.fore_vis ? "+vis" : "",
                         eng.prof_bb_ms/R, eng.prof_fore_mtp_ms/R, eng.prof_corr_ms/R, eng.prof_head_ms/R,
                         eng.prof_ver_ms/R, eng.prof_com_ms/R,
                         (eng.prof_bb_ms + eng.prof_fore_mtp_ms + eng.prof_corr_ms + eng.prof_head_ms + eng.prof_ver_ms + eng.prof_com_ms)/R);
        }
        std::printf("prompt=%zu (%.1f ms) | FoRE(%s%s) gen=%zu (%.1f ms, %.2f tok/s) | rounds=%d accepted=%d/%d mean_tau=%.3f forks=%d a_hits=%d b_hits=%d misses=%d b_bonus=%d\n",
                    prompt.size(), pp_ms, mode_s, eng.fore_vis ? "+vis" : "", gen.size(), tg_ms,
                    (gen.size() > 1) ? ((double) (gen.size() - 1) / (tg_ms * 1e-3)) : 0.0,
                    rounds, total_accept, eng.total_drafted, mean_tau,
                    eng.fore_forks, eng.fore_a_hits, eng.fore_b_hits, eng.fore_misses, eng.fore_b_bonus_toks);
    } else if (use_mtp && model.mtp.loaded) {
        int rounds = 0;
        int total_accept = 0;
        SpecBackoff bo;
        while ((int) gen.size() < n_gen) {
            if (eng.adaptive_spec && bo.plain_rem > 0) {
                const auto tp0 = Clock::now();
                const int32_t prev_tok = next_tok;
                const int prev_pos = eng.pos;
                CK(cudaMemcpyAsync(eng.d_mtp_h_save, eng.d_last_h, (size_t) model.n_embd * 4, cudaMemcpyDeviceToDevice, eng.st));
                next_tok = run_cli_plain(prev_tok);
                cli_hist.push_back(prev_tok);
                eng.mtp_kv_only(&prev_tok, eng.d_mtp_h_save, 1, prev_pos - 1);
                const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                bo.record_plain(pms);
                gen.push_back(next_tok);
                continue;
            }
            const auto tr0 = Clock::now();
            const int32_t anchor = next_tok;
            const size_t prev_sz = gen.size();
            int n_acc = 0;
            const int32_t* ptail = cli_hist.data() + cli_pen_base;
            const int64_t pn = (int64_t) (cli_hist.size() - cli_pen_base);
            next_tok = eng.mtp_round(anchor, gen, n_acc, nullptr, cli_sp_ptr, cli_seed, ptail, pn,
                                     std::max(0, ctx - eng.pos - 1));
            const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
            cli_hist.push_back(anchor);
            for (int k = 0; k < n_acc && (prev_sz + (size_t) k) < gen.size(); ++k) {
                cli_hist.push_back(gen[prev_sz + (size_t) k]);
            }
            ++rounds;
            total_accept += n_acc;
            if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
        }
        if (bo.plain_fallback_toks > 0) {
            std::fprintf(stderr, "strata-qsa27b: MTP adaptive back-off ran %d plain tokens (plain_ema=%.2f ms/tok)\n",
                         bo.plain_fallback_toks, bo.plain_ms_tok);
        }
        if ((int) gen.size() > n_gen) gen.resize((size_t) n_gen);
        const double tg_ms = std::chrono::duration<double>(Clock::now() - t1).count() * 1e3;
        const double mean_tau = rounds > 0 ? (double) (total_accept + rounds) / rounds : 1.0;
        if (eng.do_profile && eng.prof_rounds > 0) {
            const double R = (double) eng.prof_rounds;
            std::fprintf(stderr, "PROFILE/MTP-round: mtp_layer=%.2f ms | head=%.2f ms | verify=%.2f ms | commit+kv=%.2f ms | sum=%.2f ms\n",
                         eng.prof_bb_ms/R, eng.prof_head_ms/R, eng.prof_ver_ms/R, eng.prof_com_ms/R,
                         (eng.prof_bb_ms + eng.prof_head_ms + eng.prof_ver_ms + eng.prof_com_ms)/R);
        }
        std::printf("prompt=%zu (%.1f ms) | MTP(k=%d) gen=%zu (%.1f ms, %.2f tok/s) | rounds=%d accepted=%d/%d mean_tau=%.3f\n",
                    prompt.size(), pp_ms, eng.max_drafts, gen.size(), tg_ms,
                    (gen.size() > 1) ? ((double) (gen.size() - 1) / (tg_ms * 1e-3)) : 0.0,
                    rounds, total_accept, eng.total_drafted, mean_tau);
    } else if (dfly2.loaded) {
        int rounds = 0;
        int total_accept = 0;
        SpecBackoff bo;
        while ((int) gen.size() < n_gen) {
            if (eng.adaptive_spec && bo.plain_rem > 0) {
                const auto tp0 = Clock::now();
                const int32_t prev_tok = next_tok;
                next_tok = run_cli_plain(prev_tok);
                cli_hist.push_back(prev_tok);
                const double pms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                bo.record_plain(pms);
                gen.push_back(next_tok);
                continue;
            }
            const auto tr0 = Clock::now();
            const int32_t anchor = next_tok;
            const size_t prev_sz = gen.size();
            int n_acc = 0;
            const int32_t* ptail = cli_hist.data() + cli_pen_base;
            const int64_t pn = (int64_t) (cli_hist.size() - cli_pen_base);
            next_tok = eng.dfly2_round(dfly2, anchor, gen, n_acc, nullptr, cli_sp_ptr, cli_seed, ptail, pn);
            const double rms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
            cli_hist.push_back(anchor);
            for (int k = 0; k < n_acc && (prev_sz + (size_t) k) < gen.size(); ++k) {
                cli_hist.push_back(gen[prev_sz + (size_t) k]);
            }
            ++rounds;
            total_accept += n_acc;
            if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1]);
        }
        if (bo.plain_fallback_toks > 0) {
            std::fprintf(stderr, "strata-qsa27b: adaptive back-off ran %d plain tokens (plain_ema=%.2f ms/tok)\n",
                         bo.plain_fallback_toks, bo.plain_ms_tok);
        }
        if ((int) gen.size() > n_gen) gen.resize((size_t) n_gen);
        const double tg_ms = std::chrono::duration<double>(Clock::now() - t1).count() * 1e3;
        const double mean_tau = rounds > 0 ? (double) (total_accept + rounds) / rounds : 1.0;
        if (eng.do_profile && eng.prof_rounds > 0) {
            const double R = (double) eng.prof_rounds;
            std::fprintf(stderr, "PROFILE/round: backbone=%.2f ms | corr(5x)=%.2f ms | draft_head(5x)=%.2f ms | verify(T=6)=%.2f ms | commit=%.2f ms | sum=%.2f ms\n",
                         eng.prof_bb_ms/R, eng.prof_corr_ms/R, eng.prof_head_ms/R, eng.prof_ver_ms/R, eng.prof_com_ms/R,
                         (eng.prof_bb_ms + eng.prof_corr_ms + eng.prof_head_ms + eng.prof_ver_ms + eng.prof_com_ms)/R);
        }
        std::printf("prompt=%zu (%.1f ms) | DFly2 gen=%zu (%.1f ms, %.2f tok/s) | rounds=%d accepted=%d/%d mean_tau=%.3f\n",
                    prompt.size(), pp_ms, gen.size(), tg_ms,
                    gen.size() > 1 ? (double) (gen.size() - 1) / (tg_ms * 1e-3) : 0.0,
                    rounds, total_accept, eng.total_drafted, mean_tau);
    } else {
        for (int i = 1; i < n_gen; ++i) {
            const int32_t prev_tok = next_tok;
            next_tok = run_cli_plain(prev_tok);
            cli_hist.push_back(prev_tok);
            gen.push_back(next_tok);
        }
        const double tg_ms = std::chrono::duration<double>(Clock::now() - t1).count() * 1e3;
        std::printf("prompt=%zu (%.1f ms) | gen=%zu (%.1f ms, %.2f tok/s)\n",
                    prompt.size(), pp_ms, gen.size(), tg_ms,
                    gen.size() > 1 ? (double) (gen.size() - 1) / (tg_ms * 1e-3) : 0.0);
    }

    std::printf("tokens:");
    for (int32_t id : gen) std::printf(" %d", id);
    std::printf("\n");
    eng.print_profile_detail();
    return 0;
}

}  // namespace strata::qsa27b

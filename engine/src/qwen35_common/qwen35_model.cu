// src/qwen35_common/qwen35_model.cu - loading the qwen35 trunk from a GGUF (see qwen35_model.hpp).
#include "qwen35_model.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace strata::qwen35_common {

namespace K = strata::kernels;

static const char* g_prog = "strata";
const char* prog() { return g_prog; }
void set_prog(const char* name) { g_prog = name; }

void check_cuda(cudaError_t e, const char* expr, const char* file, int line) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: CUDA error %s at %s:%d: %s\n", prog(), expr, file, line, cudaGetErrorString(e));
    std::exit(1);
}
#define CK(x) QWEN35_CK(x)

TrunkModel::~TrunkModel() {
    for (void* p : device_allocs) cudaFree(p);
}

// ---- host dequantization

static bool vec_type_ok(uint32_t type, uint64_t n) {
    switch (type) {
    case 0: case 1: case 30: return true;
    case 8: return n % 32 == 0;
    case 11: case 12: case 13: case 14: case 23: return n % 256 == 0;
    default: return false;
    }
}

static void dequant_vec(uint32_t type, const uint8_t* src, size_t n, float* h) {
    switch (type) {
    case 0: std::memcpy(h, src, n * 4); break;
    case 1: for (size_t i = 0; i < n; ++i) h[i] = strata::fp16_to_fp32(strata::read_u16(src + 2 * i)); break;
    case 30: for (size_t i = 0; i < n; ++i) h[i] = strata::bf16_to_fp32(strata::read_u16(src + 2 * i)); break;
    case 8: for (size_t b = 0; b < n / 32; ++b) strata::dequantize_q8_0(src + b * 34, h + b * 32); break;
    case 11: for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q3_K(src + b * 110, h + b * 256); break;
    case 12: for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q4_K(src + b * 144, h + b * 256); break;
    case 13: for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q5_K(src + b * 176, h + b * 256); break;
    case 14: for (size_t b = 0; b < n / 256; ++b) strata::dequantize_q6_K(src + b * 210, h + b * 256); break;
    case 23: for (size_t b = 0; b < n / 256; ++b) strata::dequantize_iq4_xs(src + b * 136, h + b * 256); break;
    default: std::fprintf(stderr, "%s: vector type %u was not checked\n", prog(), type); std::abort();
    }
}

/// The row types dequant_embd and the draft head read.
static bool row_type_ok(uint32_t type, int n) {
    return type != 11 && type != 23 && vec_type_ok(type, (uint64_t) n);
}

void TrunkModel::dequant_embd(int32_t tok, float* dst) const {
    if (tok < 0 || tok >= vocab_size) {
        std::memset(dst, 0, (size_t) n_embd * sizeof(float));
        return;
    }
    dequant_vec((uint32_t) embd_type, embd_host + (size_t) tok * embd_row_bytes, (size_t) n_embd, dst);
}

void* TrunkModel::upload(const void* src, size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes));
    device_allocs.push_back(d);
    CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    vram_bytes += bytes;
    return d;
}

__half* TrunkModel::upload_f16(const std::vector<float>& h) {
    std::vector<__half> h16(h.size());
    for (size_t i = 0; i < h.size(); ++i) h16[i] = __float2half(h[i]);
    return (__half*) upload(h16.data(), h16.size() * sizeof(__half));
}

// ---- the two walks

namespace {

class Checker : public WeightVisitor {
public:
    Checker(const strata::GgufModel& g, std::string& e) : gm(g), err(e) {}
    bool checking() const override { return true; }
    void fail(const std::string& why) override { if (err.empty()) err = why; }
    void mat(Mat& dst, const std::string& name, int64_t n_in, int64_t n_out) override {
        const strata::TensorInfo* t = have(name);
        if (!t) return;
        if (t->shape.size() != 2 || (int64_t) t->shape[0] != n_in || (n_out >= 0 && (int64_t) t->shape[1] != n_out))
            return fail(name + " has shape " + shape(*t) + ", expected [" + std::to_string(n_in) + ", " +
                        (n_out >= 0 ? std::to_string(n_out) : std::string("*")) + "]");
        if (!K::native_mmvq_supported((int) t->type))
            return fail(name + ": type " + std::to_string(t->type) + " (" + t->type_name() + ") is not supported for a matrix");
        dst.type = (int) t->type;
        dst.n_in = (int) t->shape[0];
        dst.n_out = (int) t->shape[1];
    }
    void vec(const float*&, const std::string& name, int64_t n) override { values(name, n); }
    void host(std::vector<float>&, const std::string& name, int64_t n) override { values(name, n); }

private:
    static std::string shape(const strata::TensorInfo& t) {
        std::string s = "[";
        for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(t.shape[i]);
        return s + "]";
    }
    const strata::TensorInfo* have(const std::string& name) {
        size_t s = 0;
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            fail("missing tensor: " + name);
        } else if (!gm.in_bounds(*t, s)) {
            fail(name + ": its " + std::to_string(strata::tensor_payload_bytes(*t)) + " bytes of type " +
                 std::to_string(t->type) + " are not inside the file");
            t = nullptr;
        }
        return t;
    }
    void values(const std::string& name, int64_t n) {
        const strata::TensorInfo* t = have(name);
        if (!t) return;
        if ((int64_t) t->elements() != n)
            return fail(name + " has shape " + shape(*t) + ", expected " + std::to_string(n) + " values");
        if (!vec_type_ok(t->type, t->elements()))
            fail(name + ": type " + std::to_string(t->type) + " (" + t->type_name() + ") cannot be read as fp32");
    }
    const strata::GgufModel& gm;
    std::string& err;
};

class Uploader : public WeightVisitor {
public:
    explicit Uploader(TrunkModel& mm) : m(mm) {}
    bool checking() const override { return false; }
    void fail(const std::string& why) override {
        std::fprintf(stderr, "%s: %s\n", prog(), why.c_str());
        std::abort();   // a check the first walk did not make
    }
    void mat(Mat& dst, const std::string& name, int64_t, int64_t) override {
        size_t s = 0;
        const strata::TensorInfo& t = *m.file->find(name, &s);
        dst.type = (int) t.type;
        dst.n_in = (int) t.shape[0];
        dst.n_out = (int) t.shape[1];
        dst.d = (const uint8_t*) m.upload(m.file->shard(s).tensor_data(t), (size_t) strata::tensor_payload_bytes(t));
    }
    void vec(const float*& dst, const std::string& name, int64_t n) override {
        std::vector<float> h;
        host(h, name, n);
        dst = (const float*) m.upload(h.data(), h.size() * sizeof(float));
    }
    void host(std::vector<float>& dst, const std::string& name, int64_t n) override {
        size_t s = 0;
        const strata::TensorInfo& t = *m.file->find(name, &s);
        dst.resize((size_t) n);
        dequant_vec(t.type, m.file->shard(s).tensor_data(t), (size_t) n, dst.data());
    }

private:
    TrunkModel& m;
};

}  // namespace

// ---- hyperparameters

bool TrunkModel::meta_count(const std::string& key, int& out, std::string& err) const {
    uint64_t v = 0;
    const std::string e = strata::read_count(file->meta(), prefix + key, true, v);
    if (!e.empty() || v == 0 || v > 0x7fffffff) {
        if (err.empty()) err = e.empty() ? prefix + key + " = " + std::to_string(v) + " is out of range" : e;
        return false;
    }
    out = (int) v;
    return true;
}

bool TrunkModel::open(const std::string& path, std::string& err) {
    err.clear();
    try {
        file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const strata::GgufFile& meta = file->meta();
    const strata::MetaValue* arch = meta.get("general.architecture");
    if (!arch || strata::model_family(meta) != strata::ModelFamily::Qwen35) {
        err = "not a " + std::string(strata::model_family_title(strata::ModelFamily::Qwen35)) + " model (architecture '" +
              (arch ? arch->s : std::string()) + "')";
        return false;
    }
    prefix = arch->s + ".";

    int block_count = 0, conv_kernel = 0, value_len = 0, inner = 0;
    uint64_t mtp_blocks = 0;   // llama.cpp's converter omits the key with --no-mtp
    meta_count("block_count", block_count, err);
    const std::string e = strata::read_count(meta, prefix + "nextn_predict_layers", false, mtp_blocks);
    if (err.empty()) err = e;
    meta_count("embedding_length", n_embd, err);
    meta_count("feed_forward_length", n_ff, err);
    meta_count("attention.head_count", n_head, err);
    meta_count("attention.head_count_kv", n_head_kv, err);
    meta_count("attention.key_length", head_dim, err);
    meta_count("attention.value_length", value_len, err);
    meta_count("rope.dimension_count", n_rot, err);
    meta_count("full_attention_interval", full_attn_interval, err);
    meta_count("ssm.group_count", ssm_k_heads, err);
    meta_count("ssm.time_step_rank", ssm_v_heads, err);
    meta_count("ssm.state_size", ssm_state_size, err);
    meta_count("ssm.conv_kernel", conv_kernel, err);
    meta_count("ssm.inner_size", inner, err);
    for (auto kv : {std::make_pair("attention.layer_norm_rms_epsilon", &eps), std::make_pair("rope.freq_base", &rope_base)}) {
        const strata::MetaValue* v = meta.get(prefix + kv.first);
        if (v && v->is_num() && v->num() > 0) *kv.second = (float) v->num();
        else if (err.empty()) err = prefix + kv.first + " is missing or not a positive number";
    }
    if (!err.empty()) return false;
    if (mtp_blocks >= (uint64_t) block_count) {
        err = prefix + "nextn_predict_layers is not smaller than " + prefix + "block_count";
        return false;
    }
    n_mtp = (int) mtp_blocks;
    n_layers = block_count - n_mtp;

    // what the trunk's kernels are written for
    const auto want = [&](bool ok, const std::string& what) {
        if (!ok && err.empty()) err = "unsupported shape: " + what;
    };
    want(ssm_state_size == 128, "ssm.state_size " + std::to_string(ssm_state_size) + " (128)");
    want(conv_kernel == 4, "ssm.conv_kernel " + std::to_string(conv_kernel) + " (4)");
    want(inner == ssm_v_heads * ssm_state_size, "ssm.inner_size " + std::to_string(inner) + " (time_step_rank * state_size)");
    want(ssm_v_heads % ssm_k_heads == 0, "ssm.time_step_rank is not a multiple of ssm.group_count");
    want(value_len == head_dim, "attention.value_length differs from attention.key_length");
    want(head_dim <= 256 && n_rot <= head_dim && n_rot % 2 == 0, "attention.key_length " + std::to_string(head_dim) +
         ", rope.dimension_count " + std::to_string(n_rot));
    want(n_head % n_head_kv == 0, "attention.head_count is not a multiple of attention.head_count_kv");
    want(n_embd % 256 == 0 && n_ff % 256 == 0, "embedding_length / feed_forward_length is not a multiple of 256");
    ssm_conv_channels = 2 * ssm_k_heads * ssm_state_size + ssm_v_heads * ssm_state_size;
    if (!err.empty()) return false;

    layers.assign((size_t) n_layers, Layer());
    gdn_slot_to_layer.clear();
    attn_slot_to_layer.clear();
    for (int l = 0; l < n_layers; ++l) {
        Layer& y = layers[(size_t) l];
        y.layer_idx = l;
        y.full_attn = ((l + 1) % full_attn_interval == 0);
        if (y.full_attn) {
            y.attn_idx = (int) attn_slot_to_layer.size();
            attn_slot_to_layer.push_back(l);
        } else {
            y.gdn_idx = (int) gdn_slot_to_layer.size();
            gdn_slot_to_layer.push_back(l);
        }
    }
    n_attn = (int) attn_slot_to_layer.size();
    n_gdn = (int) gdn_slot_to_layer.size();
    return true;
}

// ---- the trunk's tensors

void TrunkModel::visit_trunk(WeightVisitor& v) {
    const int64_t N = n_embd, FF = n_ff, C = ssm_conv_channels, HV = ssm_v_heads, S = ssm_state_size;
    v.vec(out_norm, "output_norm.weight", N);
    v.mat(lm_head, "output.weight", N, vocab_size);
    for (Layer& y : layers) {
        const std::string b = "blk." + std::to_string(y.layer_idx) + ".";
        v.vec(y.attn_norm, b + "attn_norm.weight", N);
        v.vec(y.post_norm, b + "post_attention_norm.weight", N);
        if (!y.full_attn) {
            v.mat(y.qkv, b + "attn_qkv.weight", N, C);
            v.mat(y.zg, b + "attn_gate.weight", N, HV * S);
            v.mat(y.ssm_out, b + "ssm_out.weight", HV * S, N);
            v.vec(y.alpha, b + "ssm_alpha.weight", HV * N);
            v.vec(y.beta, b + "ssm_beta.weight", HV * N);
            v.vec(y.conv, b + "ssm_conv1d.weight", C * 4);
            v.vec(y.dt, b + "ssm_dt.bias", HV);
            v.vec(y.ssm_a, b + "ssm_a", HV);
            v.vec(y.ssm_norm, b + "ssm_norm.weight", S);
        }
        v.mat(y.ffn_gate, b + "ffn_gate.weight", N, FF);
        v.mat(y.ffn_up, b + "ffn_up.weight", N, FF);
        v.mat(y.ffn_down, b + "ffn_down.weight", FF, N);
    }
}

void TrunkModel::visit_mtp(WeightVisitor& v) {
    const int64_t N = n_embd, FF = n_ff, H = n_head, HKV = n_head_kv, HD = head_dim;
    const std::string b = "blk." + std::to_string(n_layers) + ".";
    v.vec(mtp.enorm, b + "nextn.enorm.weight", N);
    v.vec(mtp.hnorm, b + "nextn.hnorm.weight", N);
    v.vec(mtp.shared_head_norm, b + "nextn.shared_head_norm.weight", N);
    v.mat(mtp.eh_proj, b + "nextn.eh_proj.weight", 2 * N, N);
    v.vec(mtp.attn_norm, b + "attn_norm.weight", N);
    v.vec(mtp.post_norm, b + "post_attention_norm.weight", N);
    v.mat(mtp.attn.wq, b + "attn_q.weight", N, H * 2 * HD);
    v.mat(mtp.attn.wk, b + "attn_k.weight", N, HKV * HD);
    v.mat(mtp.attn.wv, b + "attn_v.weight", N, HKV * HD);
    v.mat(mtp.attn.wo, b + "attn_output.weight", H * HD, N);
    v.vec(mtp.attn.q_norm, b + "attn_q_norm.weight", HD);
    v.vec(mtp.attn.k_norm, b + "attn_k_norm.weight", HD);
    v.mat(mtp.ffn_gate, b + "ffn_gate.weight", N, FF);
    v.mat(mtp.ffn_up, b + "ffn_up.weight", N, FF);
    v.mat(mtp.ffn_down, b + "ffn_down.weight", FF, N);
}

bool TrunkModel::load(const LoadOptions& opt, const std::function<void(WeightVisitor&)>& visit_attn, std::string& err) {
    const auto t0 = Clock::now();
    err.clear();

    // 1. every check, on the host
    {
        size_t s = 0;
        const strata::TensorInfo* t = file->find("token_embd.weight", &s);
        if (!t) { err = "missing tensor: token_embd.weight"; return false; }
        if (t->shape.size() != 2 || (int64_t) t->shape[0] != n_embd || t->shape[1] == 0 || t->shape[1] > 0x7fffffff ||
            !file->in_bounds(*t, s)) {
            err = "token_embd.weight does not have rows of " + std::to_string(n_embd) + " values inside the file";
            return false;
        }
        if (!row_type_ok(t->type, n_embd)) {
            err = "unsupported token_embd type " + std::to_string(t->type);
            return false;
        }
        embd_host = file->shard(s).tensor_data(*t);
        embd_type = (int) t->type;
        vocab_size = (int) t->shape[1];
        int be = 0, bb = 0;
        strata::block_geometry((uint32_t) embd_type, be, bb);
        embd_row_bytes = (size_t) (n_embd / be) * (size_t) bb;
    }
    if (!read_draft_vocab(opt, err)) return false;

    const bool load_mtp = opt.want_mtp && n_mtp > 0;
    Checker check(*file, err);
    visit_trunk(check);
    visit_attn(check);
    if (load_mtp) visit_mtp(check);
    if (!draft_d2t.empty() && err.empty() && !row_type_ok((uint32_t) lm_head.type, n_embd))
        err = "a draft head cannot be made of an output.weight of type " + std::to_string(lm_head.type);
    if (load_mtp && err.empty() && (n_head != n_head_kv * 6 || head_dim != 256))
        err = "the MTP block's attention needs 6 query heads per KV head and head_dim 256";
    if (!err.empty()) return false;

    // 2. the same walk, uploading
    Uploader up(*this);
    visit_trunk(up);
    if (lm_head.type == 14 && K::native_q6_k_packed_enabled()) K::native_q6_k_pack(lm_head.d, lm_head.n_in, lm_head.n_out, "lm_head");
    if (!draft_d2t.empty()) build_draft_head();
    visit_attn(up);
    if (load_mtp) {
        visit_mtp(up);
        mtp.loaded = true;
        std::fprintf(stderr, "%s: loaded native MTP layer blk.%d\n", prog(), n_layers);
    } else if (opt.want_mtp) {
        std::fprintf(stderr, "%s: WARNING --mtp requested but the GGUF has no MTP block (nextn_predict_layers = %d)\n", prog(), n_mtp);
    }

    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::fprintf(stderr, "%s: loaded %d layers (%d GDN + %d full attention), %.2f GiB weights in %.2fs (%.2f GiB VRAM free)\n",
                 prog(), n_layers, n_gdn, n_attn, (double) vram_bytes / (1 << 30), sec, (double) fr / (1 << 30));
    return true;
}

// ---- the draft head: a Q4_0 copy of some rows of the head, with a Q8_0 embedding table for the same rows

bool TrunkModel::read_draft_vocab(const LoadOptions& opt, std::string& err) {
    draft_d2t.clear();
    if (opt.draft_vocab_file.empty() && !(opt.draft_vocab > 0 && opt.draft_vocab < vocab_size)) return true;
    std::vector<uint8_t> picked((size_t) vocab_size, 0);
    if (!opt.draft_vocab_file.empty()) {
        std::ifstream ifs(opt.draft_vocab_file);
        if (!ifs) {
            err = "cannot open --draft-vocab-file: " + opt.draft_vocab_file;
            return false;
        }
        int32_t id = 0;
        while (ifs >> id) {
            if (id >= 0 && id < vocab_size && !picked[(size_t) id]) {
                picked[(size_t) id] = 1;
                draft_d2t.push_back(id);
            }
        }
        // Pad up to multiple of 256 if needed
        const int target_v = std::min(vocab_size, std::max(256, (((int) draft_d2t.size() + 255) / 256) * 256));
        for (int32_t fid = 0; fid < vocab_size && (int) draft_d2t.size() < target_v; ++fid) {
            if (!picked[(size_t) fid]) { picked[(size_t) fid] = 1; draft_d2t.push_back(fid); }
        }
    } else {
        const int target_v = std::min(vocab_size, std::max(256, (opt.draft_vocab / 256) * 256));
        draft_d2t.reserve((size_t) target_v);
        auto add_id = [&](int32_t id) {
            if (id >= 0 && id < vocab_size && !picked[(size_t) id] && (int) draft_d2t.size() < target_v) {
                picked[(size_t) id] = 1;
                draft_d2t.push_back(id);
            }
        };
        for (int32_t id = std::max(0, vocab_size - 512); id < vocab_size; ++id) add_id(id);
        for (int32_t id = 0; id < vocab_size && (int) draft_d2t.size() < target_v; ++id) add_id(id);
    }
    std::sort(draft_d2t.begin(), draft_d2t.end());
    return true;
}

void TrunkModel::build_draft_head() {
    const auto td0 = Clock::now();
    const int actual_v = (int) draft_d2t.size();
    size_t s_out = 0;
    const strata::TensorInfo& t_out = *file->find("output.weight", &s_out);
    const uint8_t* raw_out = file->shard(s_out).tensor_data(t_out);
    int be = 0, bb = 0;
    strata::block_geometry((uint32_t) t_out.type, be, bb);
    const size_t src_row_bytes = (size_t) (n_embd / be) * (size_t) bb;
    const size_t nb_row = (size_t) n_embd / 32;
    const size_t dst_row_bytes = nb_row * 18;
    std::vector<uint8_t> q4_host((size_t) actual_v * dst_row_bytes);
    std::vector<float> row_f32((size_t) n_embd);
    for (int r = 0; r < actual_v; ++r) {
        dequant_vec(t_out.type, raw_out + (size_t) draft_d2t[(size_t) r] * src_row_bytes, (size_t) n_embd, row_f32.data());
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
    draft_head.d = (const uint8_t*) upload(q4_host.data(), q4_host.size());
    draft_head.type = 2;
    draft_head.n_in = n_embd;
    draft_head.n_out = actual_v;
    // Also build GPU Q8_0 embedding table for the same shortlist (eliminates CPU dequant + H2D per draft slot)
    draft_t2d.assign((size_t) vocab_size, -1);
    for (int r = 0; r < actual_v; ++r) draft_t2d[(size_t) draft_d2t[(size_t) r]] = r;
    const size_t emb_row_q8 = nb_row * 34;
    std::vector<uint8_t> emb_q8_host((size_t) actual_v * emb_row_q8);
    for (int r = 0; r < actual_v; ++r) {
        dequant_embd(draft_d2t[(size_t) r], row_f32.data());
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
    draft_embd_q8 = (const uint8_t*) upload(emb_q8_host.data(), emb_q8_host.size());
    d_draft_d2t = (int32_t*) upload(draft_d2t.data(), (size_t) actual_v * sizeof(int32_t));
    d_draft_t2d = (int32_t*) upload(draft_t2d.data(), (size_t) vocab_size * sizeof(int32_t));

    const double dms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
    std::fprintf(stderr, "%s: built Q4_0 draft_head (%.1f MiB) + Q8_0 gpu_embd (%.1f MiB) for %d/%d vocab in %.0f ms\n",
                 prog(), (double) q4_host.size() / (1 << 20), (double) emb_q8_host.size() / (1 << 20), actual_v, vocab_size, dms);
}

}  // namespace strata::qwen35_common

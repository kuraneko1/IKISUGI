#pragma once
// src/qwen35_common/qwen35_model.hpp - the weights of the qwen35 trunk (Qwen3.8-27B): hyperparameters, the gated-delta-net layers,
// the SwiGLU FFNs, the norms, the head, the draft head, the MTP block, and the GGUF loading helpers.
//
// A family adds its full-attention layers through `visit_attn`: the same walk first checks every tensor (name, type, shape, inside
// the file) without touching the GPU, and then uploads them, so what was checked is what is uploaded.
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::qwen35_common {

using Clock = std::chrono::steady_clock;

/// The program's name in messages ("strata-qsa27b").
const char* prog();
void set_prog(const char* name);

/// Ends the process with the CUDA error's text.
void check_cuda(cudaError_t e, const char* expr, const char* file, int line);
#define QWEN35_CK(x) ::strata::qwen35_common::check_cuda((x), #x, __FILE__, __LINE__)

struct Mat {
    const uint8_t* d = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

/// A trunk layer without its attention: what a gated-delta-net layer needs, and what every layer needs.
struct Layer {
    int layer_idx = 0;
    bool full_attn = false;   // (layer_idx + 1) % full_attention_interval == 0
    int attn_idx = -1;        // the how-manyth full-attention layer
    int gdn_idx = -1;         // the how-manyth gated-delta-net layer

    const float* attn_norm = nullptr;
    const float* post_norm = nullptr;

    // gated-delta-net
    Mat qkv, zg, ssm_out;
    const float* alpha = nullptr;   // [HV, N] f32
    const float* beta = nullptr;    // [HV, N] f32
    const float* conv = nullptr;    // [C, 4] f32
    const float* dt = nullptr;      // [HV] f32
    const float* ssm_a = nullptr;   // [HV] f32
    const float* ssm_norm = nullptr;// [128] f32

    // SwiGLU FFN
    Mat ffn_gate, ffn_up, ffn_down;
};

/// A GQA attention's projections (the MTP block's; a family may use it for its own layers).
struct GqaWeights {
    Mat wq, wk, wv, wo;              // wq: [q, gate] per head
    const float* q_norm = nullptr;   // [HD]
    const float* k_norm = nullptr;   // [HD]
};

struct MtpLayer {
    bool loaded = false;
    const float* enorm = nullptr;            // [N] f32
    const float* hnorm = nullptr;            // [N] f32
    const float* shared_head_norm = nullptr; // [N] f32
    const float* attn_norm = nullptr;        // [N] f32
    const float* post_norm = nullptr;        // [N] f32
    Mat eh_proj;                             // [2*N, N]
    GqaWeights attn;
    Mat ffn_gate, ffn_up, ffn_down;
};

struct LoadOptions {
    bool want_mtp = false;
    int draft_vocab = 0;              // > 0: a draft head of that many rows
    std::string draft_vocab_file;     // the rows' token ids
};

/// Walks the tensors a model is made of: once to check, once to upload.
class WeightVisitor {
public:
    virtual ~WeightVisitor() = default;
    /// A quantized matrix [n_in, n_out]; n_out < 0: any (dst.n_out says which, also while checking).
    virtual void mat(Mat& dst, const std::string& name, int64_t n_in, int64_t n_out) = 0;
    /// n values as fp32 on the GPU.
    virtual void vec(const float*& dst, const std::string& name, int64_t n) = 0;
    /// n values as fp32 in host memory (left empty while checking).
    virtual void host(std::vector<float>& dst, const std::string& name, int64_t n) = 0;
    /// Whether this walk only checks.
    virtual bool checking() const = 0;
    /// A problem with no tensor to name; the first one is kept.
    virtual void fail(const std::string& why) = 0;
};

struct TrunkModel {
    std::shared_ptr<strata::GgufModel> file;
    std::string prefix;   // the metadata keys' prefix: general.architecture + "."

    int n_layers = 0;     // trunk layers, without the MTP block
    int n_mtp = 0;        // blocks behind the trunk; an absent nextn_predict_layers is 0
    int n_attn = 0;
    int n_gdn = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    int vocab_size = 0;
    int full_attn_interval = 0;

    int ssm_k_heads = 0;
    int ssm_v_heads = 0;
    int ssm_state_size = 0;
    int ssm_conv_channels = 0;

    float eps = 0.0f;
    float rope_base = 0.0f;

    const uint8_t* embd_host = nullptr;
    int embd_type = 0;
    size_t embd_row_bytes = 0;

    const float* out_norm = nullptr;
    Mat lm_head;
    Mat draft_head;
    std::vector<int32_t> draft_d2t;         // [draft_vocab] -> token id
    std::vector<int32_t> draft_t2d;         // [vocab_size] -> shortlist idx or -1
    int32_t* d_draft_d2t = nullptr;         // [draft_vocab] on GPU
    int32_t* d_draft_t2d = nullptr;         // [vocab_size] on GPU
    const uint8_t* draft_embd_q8 = nullptr; // [draft_vocab, n_embd/32 * 34] on GPU

    MtpLayer mtp;

    std::vector<Layer> layers;
    std::vector<int> gdn_slot_to_layer;
    std::vector<int> attn_slot_to_layer;

    uint64_t vram_bytes = 0;
    std::vector<void*> device_allocs;

    TrunkModel() = default;
    TrunkModel(const TrunkModel&) = delete;
    TrunkModel& operator=(const TrunkModel&) = delete;
    ~TrunkModel();

    /// Opens the GGUF and reads the hyperparameters.  Host only.  The file's identity is settled before (classify_model).
    bool open(const std::string& path, std::string& err);
    /// Checks every tensor of the trunk, the MTP block when wanted, and the family's attention layers, then uploads them.
    /// Nothing is allocated on the GPU before every check has passed.
    bool load(const LoadOptions& opt, const std::function<void(WeightVisitor&)>& visit_attn, std::string& err);

    /// A metadata count under `prefix`; `key` must be there.
    bool meta_count(const std::string& key, int& out, std::string& err) const;

    /// Token `tok`'s embedding in fp32 (zeros for an id outside the vocabulary).
    void dequant_embd(int32_t tok, float* dst) const;

    /// Uploads host values; the model owns the buffer.
    void* upload(const void* src, size_t bytes);
    __half* upload_f16(const std::vector<float>& h);

private:
    void visit_trunk(WeightVisitor& v);
    void visit_mtp(WeightVisitor& v);
    void build_draft_head();
    bool read_draft_vocab(const LoadOptions& opt, std::string& err);
};

}  // namespace strata::qwen35_common

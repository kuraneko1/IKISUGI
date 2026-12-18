#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace strata::mistral5 {

struct Mistral5Options {
    int gpu_id = 0;                  // GPU 0 (Stage 0): Tesla V100-PCIE-32GB (sm_70)
    int gpu2_id = -1;                // GPU 1 (Stage 1) for 2-GPU layer-split or TP=2 (-1 = single GPU)
    int tp_size = 1;                 // 1 = single-GPU / 2-GPU layer-split; 2 = 2-GPU exact TP=2 + Split-KV (#66-#70)
    int split_block = -1;            // Block index where Stage 1 begins (-1 = auto VRAM-balanced split)
    int max_ctx = 65536;             // Target context length (FP16 KV + FP16 DSA K)
    int cpu_threads = 0;             // 0 = auto (physical cores)
    double vram_cache_gb = 0.0;      // 0 = auto-fill remaining V100 VRAM minus headroom (rejected with tp_size==2)
    double vram_headroom_gb = 1.5;   // Safety margin on V100 32GB (ignored with tp_size==2)
    bool enable_mtp = true;          // Load MTP layer (FP16 dense + MXFP4 experts)
    bool enable_vision = false;      // Load Pixtral Vision encoder (FP16, ~3.08 GiB)
    bool vision_ondemand = false;    // Issue #37: keep Pixtral Vision weights in pinned RAM and load to GPU on-demand
    int vision_idle_evict_sec = 60;  // Issue #37: hysteresis idle timeout (seconds) before evicting on-demand vision from VRAM
    int mtp_prefill_evict_tokens = 0;// Issue #37: min prefill tokens to evict MTP dense weights during prefill (0 = disabled)
    bool use_cuda_graph = true;      // Capture CUDA Graphs for T=1 decode
    bool mxfp4_split_half = false;   // false = OCP interleaved (2j, 2j+1); true = GGML split-half (j, j+16)
    bool use_scaled_f16 = false;     // Issue #32: power-of-2 row-scaled FP16 packing [4096, 8192) + FP64 row repair
    bool enable_gpu_verify = false;  // Issue #32: 32B GPU-resident verify state (NaN/max_abs/FNV-1a/expert hits in CUDA Graph)
    bool use_qgemm4_tc_ref = false;  // Issue #32: voltamaxxing vm_qgemm4_tc-style 64x64x32 SMEM-dequant WMMA kernel for A/B
    int logits_chunk_vocab = 0;      // Issue #32: chunked greedy lm_head+argmax tile width (0 = full vocab)
    int gpipe_chunk = 0;             // Issue #111: opt-in 2-GPU P2P GPipe prefill chunk (0 = default 2048; 64..2048 multiple of 64)
    bool kv_q8 = false;              // Q8_0 (block-32 INT8) KV + DSA K cache (~2x smaller VRAM, enables 1M ctx on 2x V100)
    int draft_lmhead = 0;            // 0=auto (MXFP4 if fits, else INT8), 1=FP16, 2=INT8, 3=MXFP4 (draft-only, verified output exact)
    bool target_lmhead_mx = false;   // APPROXIMATE: use MXFP4 SOA LM head for the verified/final target path too (default false = exact)
    bool split_lm_draft_partial = false; // Issue #140: opt-in 2-GPU draft partial max/sum-exp merge (drops hi-logits P2P copy; confidence grouping differs)
    bool gpu_sampling = false;       // Issue #149 opt-in: GPU-resident temp/min_p/top_p/top_k sampling for non-MTP stochastic decode (drops full logits D2H; MTP top_p/top_k fallback stays CPU)
    int dr_double_mode = 0;          // Issue #141: 0=default legacy (2-GPU P2P on unless STRATA_NO_DR_DOUBLE=1), 1=on, 2=off, 3=auto (free-VRAM aware)
    bool moe_m64 = true;             // Issue #166: allow M64 (MG=8) MoE tier at T>=1024 (default true; --no-moe-m64 / STRATA_NO_MOE_M64=1)
    int decode_mqa_splitkv_s = 0;    // Issue #189: opt-in decode Q8 MQA mh_splitkv S override (0 = default: 32 at T=1, 16 otherwise)
    bool verbose = true;
};

// Issue #32: 32-byte device-resident verify state (voltamaxxing vm_step_state ABI, zero host sync, CUDA Graph safe).
struct alignas(32) Mistral5VerifyState {
    uint32_t token_fnv1a = 2166136261u; // Rolling 32-bit FNV-1a hash of greedy emitted token IDs
    uint32_t nonfinite_count = 0;       // Atomic count of NaN/Inf activation elements detected
    uint32_t max_abs_bits = 0;          // Atomic max IEEE-754 float bits of activation |x|
    uint32_t overflow_rows = 0;         // Rows exceeding unscaled FP16 max (65504.0f)
    uint32_t step_count = 0;            // Verified decode/prefill token steps recorded on-GPU
    uint32_t expert_vram_hits = 0;      // On-GPU VRAM expert slot hit counter
    uint32_t expert_ram_misses = 0;     // On-GPU Host RAM expert miss counter
    uint32_t repair_rows = 0;           // Corrupted rows recomputed via FP64 FMA repair kernel
};
static_assert(sizeof(Mistral5VerifyState) == 32, "Mistral5VerifyState must be exactly 32 bytes");

struct Mistral5BlockSpec {
    int block_idx = 0;        // 0..43
    int safetensors_layer = 0;// layer index in consolidated-*.safetensors (e.g. 0, 1, 5, 7, ...)
    char mixer = 0;           // 'M' (GDP), '*' (NoPE MQA+DSA), or 0 (none)
    char ffn = 0;             // 'E' (Shortcut MoE), '-' (Dense FFN), or 0 (none)
    int gdp_idx = -1;         // 0..31 if mixer == 'M'
    int attn_idx = -1;        // 0..7  if mixer == '*'
    int moe_idx = -1;         // 0..27 if ffn == 'E'
    int dense_ffn_idx = -1;   // 0..3  if ffn == '-'
};

struct Mistral5Config {
    int dim = 3072;
    int n_layers = 72;
    int head_dim = 256;
    int hidden_dim = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;

    // Wide Residual
    int wr_count = 3;
    float wr_max_forget = 0.1f;

    // Gated DeltaProduct (GDP)
    int gdp_qk_heads = 24;
    int gdp_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    float gdp_decay_lower_bound = 0.0f; // >= 0 means no clamp (null in params.json)

    // DSA Indexer
    int dsa_top_k = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;

    // Latent Shortcut MoE
    int n_experts = 512;
    int top_k = 10;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    int n_shared_experts = 1;
    float routed_scale = 3.16f;
    float sqrelu_clamp_scale = 16.0f;
    bool router_bias_logit = false; // false = "score", true = "logit"

    // MTP
    bool has_mtp = false;
    int mtp_depth = 3;

    // Vision (Pixtral)
    bool has_vision = false;
    int vis_dim = 2048;
    int vis_ff = 6144;
    int vis_layers = 30;
    int vis_heads = 16;
    int vis_patch = 14;
    int vis_spatial_merge = 2;
    int vis_max_image_size = 1540;
    float vis_rope_theta = 10000.0f;
    bool vis_gelu_tanh = false; // params.json vision_encoder.projector_gelu_tanh_approximate
    int image_token_id = 10;
    int image_break_token_id = 12;
    int image_end_token_id = 13;

    std::string hybrid_layer_pattern;
    std::vector<Mistral5BlockSpec> blocks;
    int n_gdp_layers = 0;
    int n_attn_layers = 0;
    int n_moe_layers = 0;
    int n_dense_ffn_layers = 0;
};

struct Mistral5Stats {
    size_t vram_dense_bytes = 0;
    size_t vram_kv_state_bytes = 0;
    size_t vram_expert_cache_bytes = 0;
    size_t ram_expert_bytes = 0;
    // Issue #148: actual live allocation accounting (bytes; GPU categories summed across stages)
    size_t vram_workspace_bytes = 0;        // persistent activation/prefill/MoE/MTP workspaces + misc tables
    size_t vram_draft_lmhead_bytes = 0;     // draft-only quantized LM head (MXFP4 or INT8+scale)
    size_t vram_lm_split_bytes = 0;         // extra 2-GPU split LM-head weights + partial/logit buffers
    size_t vram_vision_bytes = 0;           // currently VRAM-resident on-demand Pixtral Vision slab
    size_t vram_vision_temp_peak_bytes = 0; // peak temporary VRAM workspace during encode_image
    size_t vram_total_bytes = 0;            // all persistent GPU allocations across active stages
    size_t vram_stage_bytes[2] = {0, 0};    // persistent GPU bytes on Stage 0 / Stage 1
    size_t pinned_host_bytes = 0;           // current pinned host bytes (all sources below)
    size_t pinned_host_checkpoint_bytes = 0;// prefix-checkpoint pinned blobs
    size_t pinned_host_ram_expert_bytes = 0;// cudaHostRegister'd RAM expert prefix
    int vram_expert_slots = 0;
    int total_experts = 0;
    uint64_t expert_hits = 0;
    uint64_t expert_misses = 0;
    double prefill_ms = 0.0;
    int prefill_tokens = 0;
    double decode_ms = 0.0;
    int decode_tokens = 0;
    uint64_t mtp_proposed = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_early_exits = 0;
    Mistral5VerifyState verify_state{};
    float verify_max_abs = 0.0f;
};

struct GenerateParams {
    int max_tokens = 128;
    float temperature = 0.0f; // 0 = greedy argmax; Mistral 5 recommended: temp=1.0, top_p=1.0, min_p=0.005
    float top_p = 1.0f;
    float min_p = 0.005f;     // Relative probability floor (p >= min_p * p_max)
    int top_k = 0;            // 0 = disabled (recommended with min_p)
    uint64_t seed = 42;
    bool use_mtp = true;
    int mtp_depth = 3;        // 1..3 speculative draft depth when use_mtp=true
    float mtp_conf_threshold = 0.0f; // Confidence early-exit threshold in (0,1); 0 = disabled
    bool stop_on_eos = true;
};

class Mistral5Engine {
public:
    Mistral5Engine();
    ~Mistral5Engine();

    Mistral5Engine(const Mistral5Engine&) = delete;
    Mistral5Engine& operator=(const Mistral5Engine&) = delete;

    bool load(const std::string& model_dir, const Mistral5Options& opts, std::string& err);
    void reset();

    // Forward pass returning host logits [vocab_size] for the last token.
    bool prefill(const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err, bool sync_mtp = true);
    bool decode_one(int32_t token_id, std::vector<float>& logits_out, std::string& err);

    // High-level text generation with streaming callback.
    bool generate(const std::string& prompt,
                  const GenerateParams& params,
                  const std::function<void(int32_t tok_id, const std::string& piece)>& on_token,
                  std::string& err);

    // High-level text generation from pre-tokenized IDs (avoids double tokenization in HTTP server).
    bool generate_ids(const std::vector<int32_t>& ids,
                      const GenerateParams& params,
                      const std::function<void(int32_t tok_id, const std::string& piece)>& on_token,
                      std::string& err);

    // Multimodal generation with a Pixtral Vision input image (requires opts.enable_vision = true).
    bool generate_with_image(const std::string& prompt,
                             const std::string& image_path,
                             const GenerateParams& params,
                             const std::function<void(int32_t tok_id, const std::string& piece)>& on_token,
                             std::string& err);

    // Multimodal generation from pre-tokenized prompt IDs (as returned by encode(text, true),
    // with BOS at index 0) and an in-memory encoded image (PNG/JPG/BMP/PPM bytes). Avoids the
    // temporary file and re-tokenizing the prompt in the HTTP server.
    bool generate_with_image_ids(const std::vector<int32_t>& ids,
                                 std::string_view image_bytes,
                                 const GenerateParams& params,
                                 const std::function<void(int32_t tok_id, const std::string& piece)>& on_token,
                                 std::string& err);

    // Encode an image through Pixtral Vision (FP16) -> [hm * wm, dim] FP32 embeddings.
    bool encode_image(const std::string& image_path,
                      std::vector<float>& out_embeds,
                      int& out_hm, int& out_wm,
                      std::string& err);

    // Promote hottest RAM experts into V100 VRAM cache using accumulated routing hit counts.
    int rebalance_expert_cache();

    // Thread-safe generation abort control (for HTTP/WebUI Stop button).
    void request_stop();
    void clear_stop();

    // Tokenizer helpers
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    const Mistral5Config& config() const;
    Mistral5Stats stats(bool include_gpu_verify = true) const;
    int current_pos() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool run_decode_loop(std::vector<float>& logits,
                         const GenerateParams& params,
                         const std::function<void(int32_t, const std::string&)>& on_token,
                         std::string& err);
    bool generate_with_prepared_image(const std::vector<int32_t>& ids,
                                      const std::vector<float>& img_embeds,
                                      int hm, int wm,
                                      const GenerateParams& params,
                                      const std::function<void(int32_t, const std::string&)>& on_token,
                                      std::string& err);
};

} // namespace strata::mistral5

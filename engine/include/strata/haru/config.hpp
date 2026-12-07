// include/strata/haru/config.hpp - Pure C++20 Haru model configuration (zero Python/PyTorch dependency).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::haru {

struct CodecConfig {
    int latent_dim = 64;
    int base_channels = 32;
    std::vector<int> ratios = {8, 5, 5, 4, 2, 2};
    std::vector<int> encoder_depths = {3, 3, 3, 3, 3, 3, 8};
    std::vector<int> decoder_depths = {8, 3, 3, 3, 3, 3, 3};
    float norm_eps = 1e-5f;
    float latent_std = 0.5f;
};

struct HeadConfig {
    int hidden_size = 3072;
    int latent_dim = 64;
    int num_layers = 4;
    float ffn_ratio = 3.0f;
    float norm_eps = 1e-5f;
    float interval_embed = 7.0f;
    int num_steps = 1;
    float guidance_scale = 1.5f;

    int ffn_dim() const { return static_cast<int>(hidden_size * ffn_ratio); }
};

struct LmConfig {
    std::string model_type = "qwen3_5_moe_text";
    int vocab_size = 248320;
    int hidden_size = 3072;
    int num_hidden_layers = 48;
    int eos_token_id = 248044;
    bool tie_word_embeddings = false;
};

struct HaruConfig {
    int sample_rate = 24000;
    int frame_samples = 3200;
    float frame_rate = 7.5f;
    int latent_dim = 64;
    int pad_token_id = 248076;
    int eop_token_id = 248071;
    int host_topk = 8;  // 1..8, default 8 (disabled); overridden by STRATA_HOST_TOPK / --host-topk

    LmConfig lm;
    CodecConfig codec;
    HeadConfig head;

    int hidden_size() const { return lm.hidden_size; }
};

/// Clamp host_topk into valid [1, 8] range (returns 8 for non-positive inputs).
int clamp_host_topk(int v);

/// Read STRATA_HOST_TOPK environment variable, returning `fallback` if unset/empty.
int resolve_host_topk_env(int fallback = 8);

/// Parse Haru's `config.json` into `out`. Returns false with `err` on failure.
bool load_haru_config(const std::string& json_path, HaruConfig& out, std::string& err);

}  // namespace strata::haru

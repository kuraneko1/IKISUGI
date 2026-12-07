// src/haru/config.cpp - Haru config.json parser.
#include "strata/haru/config.hpp"

#include "json_min.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace strata::haru {

int clamp_host_topk(int v) {
    if (v < 1) return 8;
    return std::min(8, v);
}

int resolve_host_topk_env(int fallback) {
    if (const char* env = std::getenv("STRATA_HOST_TOPK"); env && *env) {
        return clamp_host_topk(std::atoi(env));
    }
    return clamp_host_topk(fallback);
}

namespace {
void read_int_vec(const detail::JsonVal* v, std::vector<int>& out) {
    if (!v || v->type != detail::JsonVal::Array) return;
    out.clear();
    out.reserve(v->arr.size());
    for (const auto& e : v->arr) out.push_back(e.as_int());
}
}  // namespace

bool load_haru_config(const std::string& json_path, HaruConfig& out, std::string& err) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        err = "cannot open config file: " + json_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string text = oss.str();

    detail::JsonVal root;
    detail::JsonParser parser(text);
    if (!parser.parse(root, err) || root.type != detail::JsonVal::Object) {
        if (err.empty()) err = "config.json root is not an object";
        return false;
    }

    if (auto* v = root.get("sample_rate")) out.sample_rate = v->as_int(out.sample_rate);
    if (auto* v = root.get("frame_samples")) out.frame_samples = v->as_int(out.frame_samples);
    if (auto* v = root.get("frame_rate")) out.frame_rate = static_cast<float>(v->as_double(out.frame_rate));
    if (auto* v = root.get("latent_dim")) out.latent_dim = v->as_int(out.latent_dim);
    if (auto* v = root.get("pad_token_id")) out.pad_token_id = v->as_int(out.pad_token_id);
    if (auto* v = root.get("eop_token_id")) out.eop_token_id = v->as_int(out.eop_token_id);
    if (auto* v = root.get("host_topk")) out.host_topk = clamp_host_topk(v->as_int(out.host_topk));
    out.host_topk = resolve_host_topk_env(out.host_topk);

    if (auto* lm = root.get("lm"); lm && lm->type == detail::JsonVal::Object) {
        if (auto* v = lm->get("model_type")) out.lm.model_type = v->as_str();
        if (auto* v = lm->get("vocab_size")) out.lm.vocab_size = v->as_int(out.lm.vocab_size);
        if (auto* v = lm->get("hidden_size")) out.lm.hidden_size = v->as_int(out.lm.hidden_size);
        if (auto* v = lm->get("num_hidden_layers")) out.lm.num_hidden_layers = v->as_int(out.lm.num_hidden_layers);
        if (auto* v = lm->get("eos_token_id")) out.lm.eos_token_id = v->as_int(out.lm.eos_token_id);
        if (auto* v = lm->get("tie_word_embeddings")) out.lm.tie_word_embeddings = v->as_bool(out.lm.tie_word_embeddings);
    }

    if (auto* codec = root.get("codec"); codec && codec->type == detail::JsonVal::Object) {
        if (auto* v = codec->get("latent_dim")) out.codec.latent_dim = v->as_int(out.codec.latent_dim);
        if (auto* v = codec->get("base_channels")) out.codec.base_channels = v->as_int(out.codec.base_channels);
        read_int_vec(codec->get("ratios"), out.codec.ratios);
        read_int_vec(codec->get("encoder_depths"), out.codec.encoder_depths);
        read_int_vec(codec->get("decoder_depths"), out.codec.decoder_depths);
        if (auto* v = codec->get("norm_eps")) out.codec.norm_eps = static_cast<float>(v->as_double(out.codec.norm_eps));
        if (auto* v = codec->get("latent_std")) out.codec.latent_std = static_cast<float>(v->as_double(out.codec.latent_std));
    }

    if (auto* head = root.get("head"); head && head->type == detail::JsonVal::Object) {
        if (auto* v = head->get("hidden_size")) out.head.hidden_size = v->as_int(out.head.hidden_size);
        if (auto* v = head->get("latent_dim")) out.head.latent_dim = v->as_int(out.head.latent_dim);
        if (auto* v = head->get("num_layers")) out.head.num_layers = v->as_int(out.head.num_layers);
        if (auto* v = head->get("ffn_ratio")) out.head.ffn_ratio = static_cast<float>(v->as_double(out.head.ffn_ratio));
        if (auto* v = head->get("norm_eps")) out.head.norm_eps = static_cast<float>(v->as_double(out.head.norm_eps));
        if (auto* v = head->get("interval_embed")) out.head.interval_embed = static_cast<float>(v->as_double(out.head.interval_embed));
        if (auto* v = head->get("num_steps")) out.head.num_steps = v->as_int(out.head.num_steps);
        if (auto* v = head->get("guidance_scale")) out.head.guidance_scale = static_cast<float>(v->as_double(out.head.guidance_scale));
    }
    return true;
}

}  // namespace strata::haru

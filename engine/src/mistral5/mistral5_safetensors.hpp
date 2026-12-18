#pragma once

#include "strata/mistral5/engine.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::mistral5 {

// Minimal self-contained JSON value/parser for params.json, safetensors headers, and tekken.json.
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    bool has(const std::string& k) const { return type == J_OBJ && obj.find(k) != obj.end(); }
    const JsonVal& operator[](const std::string& k) const {
        static const JsonVal nil;
        if (type != J_OBJ) return nil;
        auto it = obj.find(k);
        return it == obj.end() ? nil : it->second;
    }
    int as_int(int def = 0) const {
        if (type != J_NUM) return def;
        if (!(num >= (double)std::numeric_limits<int>::min() &&
              num <= (double)std::numeric_limits<int>::max())) return def;
        return static_cast<int>(num);
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type != J_NUM) return def;
        // Compare in double: integers above 2^53 are not exactly representable,
        // but any value outside this conservative range is certainly invalid here.
        if (!(num >= -9223372036854775807.0 && num < 9223372036854775808.0)) return def;
        return static_cast<int64_t>(num);
    }
    bool as_i64_exact(int64_t& out) const {
        if (type != J_NUM) return false;
        if (!(num >= -9223372036854775807.0 && num < 9223372036854775808.0)) return false;
        if (std::trunc(num) != num) return false;
        out = static_cast<int64_t>(num);
        return true;
    }
    float as_float(float def = 0.0f) const { return type == J_NUM ? static_cast<float>(num) : def; }
    bool as_bool(bool def = false) const { return type == J_BOOL ? b : def; }
    std::string as_str(const std::string& def = "") const { return type == J_STR ? str : def; }
};

class JsonParser {
    const char* s_;
    size_t len_;
    size_t p_ = 0;
    size_t max_nodes_;
    size_t nodes_ = 0;

    void skip_ws() {
        while (p_ < len_ && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) ++p_;
    }

    bool parse_hex4(uint32_t& out) {
        if (p_ + 4 > len_) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') out |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp < 0x80) {
            dst.push_back((char)cp);
        } else if (cp < 0x800) {
            dst.push_back((char)(0xC0 | (cp >> 6)));
            dst.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            dst.push_back((char)(0xE0 | (cp >> 12)));
            dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            dst.push_back((char)(0xF0 | (cp >> 18)));
            dst.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_string(std::string& out) {
        if (p_ >= len_ || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < len_) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= len_) return false;
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (!(p_ + 6 <= len_ && s_[p_] == '\\' && s_[p_ + 1] == 'u')) return false;
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& v, int depth = 0) {
        if (depth > 64) return false;
        if (max_nodes_ != 0 && ++nodes_ > max_nodes_) return false;
        skip_ws();
        if (p_ >= len_) return false;
        char c = s_[p_];
        if (c == '"') {
            v.type = JsonVal::J_STR;
            return parse_string(v.str);
        }
        if (c == '{') {
            v.type = JsonVal::J_OBJ;
            ++p_;
            skip_ws();
            if (p_ < len_ && s_[p_] == '}') { ++p_; return true; }
            while (p_ < len_) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p_ >= len_ || s_[p_] != ':') return false;
                ++p_;
                JsonVal child;
                if (!parse_value(child, depth + 1)) return false;
                v.obj.emplace(std::move(k), std::move(child));
                skip_ws();
                if (p_ < len_ && s_[p_] == ',') { ++p_; continue; }
                if (p_ < len_ && s_[p_] == '}') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = JsonVal::J_ARR;
            ++p_;
            skip_ws();
            if (p_ < len_ && s_[p_] == ']') { ++p_; return true; }
            while (p_ < len_) {
                JsonVal child;
                if (!parse_value(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                skip_ws();
                if (p_ < len_ && s_[p_] == ',') { ++p_; continue; }
                if (p_ < len_ && s_[p_] == ']') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= len_ && std::memcmp(s_ + p_, "true", 4) == 0) {
            v.type = JsonVal::J_BOOL; v.b = true; p_ += 4; return true;
        }
        if (c == 'f' && p_ + 5 <= len_ && std::memcmp(s_ + p_, "false", 5) == 0) {
            v.type = JsonVal::J_BOOL; v.b = false; p_ += 5; return true;
        }
        if (c == 'n' && p_ + 4 <= len_ && std::memcmp(s_ + p_, "null", 4) == 0) {
            v.type = JsonVal::J_NULL; p_ += 4; return true;
        }
        // Number: parse within [s_, s_ + len_) (header buffers are not NUL-terminated).
        const size_t start = p_;
        if (p_ < len_ && s_[p_] == '-') ++p_;
        const size_t digits0 = p_;
        while (p_ < len_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        if (p_ == digits0) return false;
        if (p_ < len_ && s_[p_] == '.') {
            ++p_;
            const size_t frac0 = p_;
            while (p_ < len_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            if (p_ == frac0) return false;
        }
        if (p_ < len_ && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < len_ && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            const size_t exp0 = p_;
            while (p_ < len_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            if (p_ == exp0) return false;
        }
        std::string num_str(s_ + start, p_ - start);
        char* endp = nullptr;
        errno = 0;
        v.num = std::strtod(num_str.c_str(), &endp);
        if (!endp || *endp != '\0') return false;
        if (errno == ERANGE && (v.num == std::numeric_limits<double>::infinity() ||
                                v.num == -std::numeric_limits<double>::infinity())) {
            // Out-of-range finite literal: treat as invalid rather than accepting inf.
            return false;
        }
        v.type = JsonVal::J_NUM;
        return true;
    }

public:
    JsonParser(const char* s, size_t len, size_t max_nodes = 0)
        : s_(s), len_(len), max_nodes_(max_nodes) {}
    bool parse(JsonVal& out) {
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == len_;
    }
};

inline bool parse_json_string(const std::string& text, JsonVal& out) {
    JsonParser p(text.data(), text.size());
    return p.parse(out);
}

inline bool parse_json_string_limited(const std::string& text, JsonVal& out, size_t max_nodes) {
    JsonParser p(text.data(), text.size(), max_nodes);
    return p.parse(out);
}

inline bool parse_json_bytes_limited(const char* data, size_t len, JsonVal& out, size_t max_nodes) {
    JsonParser p(data, len, max_nodes);
    return p.parse(out);
}

inline bool parse_json_file(const std::string& path, JsonVal& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!parse_json_string(buf, out)) { err = "invalid JSON in " + path; return false; }
    return true;
}

// Parse hybrid_layer_pattern into physical blocks matching consolidated-*.safetensors layer indices.
// In Mistral 5 Megatron checkpoints, each 'E' merges into the preceding 'M' or '*' layer index,
// while standalone '-' has its own layer index.
inline bool parse_mistral5_config_json(const JsonVal& root, Mistral5Config& cfg, std::string& err) {
    if (root.type != JsonVal::J_OBJ) {
        err = "invalid params.json: root must be a JSON object";
        return false;
    }
    auto fail = [&](const std::string& msg) -> bool {
        err = "invalid params.json: " + msg;
        return false;
    };
    auto req_obj = [&](const JsonVal& obj, const char* key, const JsonVal*& out) -> bool {
        if (!obj.has(key)) return fail(std::string("missing '") + key + "'");
        const JsonVal& v = obj[key];
        if (v.type != JsonVal::J_OBJ) return fail(std::string("invalid '") + key + "'");
        out = &v;
        return true;
    };
    auto req_int = [&](const JsonVal& obj, const char* key, const std::string& full, int& out) -> bool {
        if (!obj.has(key)) return fail("missing '" + full + "'");
        int64_t x = 0;
        const JsonVal& v = obj[key];
        if (!v.as_i64_exact(x) ||
            x < (int64_t)std::numeric_limits<int>::min() ||
            x > (int64_t)std::numeric_limits<int>::max()) {
            return fail("invalid '" + full + "'");
        }
        out = (int)x;
        return true;
    };
    auto req_float = [&](const JsonVal& obj, const char* key, const std::string& full, float& out) -> bool {
        if (!obj.has(key)) return fail("missing '" + full + "'");
        const JsonVal& v = obj[key];
        if (v.type != JsonVal::J_NUM || !std::isfinite(v.num)) return fail("invalid '" + full + "'");
        out = static_cast<float>(v.num);
        return true;
    };

    if (!req_int(root, "dim", "dim", cfg.dim)) return false;
    if (!req_int(root, "n_layers", "n_layers", cfg.n_layers)) return false;
    if (!req_int(root, "head_dim", "head_dim", cfg.head_dim)) return false;
    if (!req_int(root, "hidden_dim", "hidden_dim", cfg.hidden_dim)) return false;
    if (!req_int(root, "n_heads", "n_heads", cfg.n_heads)) return false;
    if (!req_int(root, "n_kv_heads", "n_kv_heads", cfg.n_kv_heads)) return false;
    if (!req_int(root, "vocab_size", "vocab_size", cfg.vocab_size)) return false;
    if (!req_int(root, "max_position_embeddings", "max_position_embeddings", cfg.max_position_embeddings)) return false;
    if (!req_float(root, "norm_eps", "norm_eps", cfg.norm_eps)) return false;
    if (!req_float(root, "squared_relu_tanh_clamp_scale", "squared_relu_tanh_clamp_scale", cfg.sqrelu_clamp_scale)) return false;
    if (!root.has("hybrid_layer_pattern") || root["hybrid_layer_pattern"].type != JsonVal::J_STR) {
        return fail("missing or invalid 'hybrid_layer_pattern'");
    }
    cfg.hybrid_layer_pattern = root["hybrid_layer_pattern"].str;

    const JsonVal* residual = nullptr;
    if (!req_obj(root, "residual", residual)) return false;
    const JsonVal* wr = nullptr;
    if (!req_obj(*residual, "wide_residual", wr)) return false;
    if (!req_int(*wr, "num_residuals", "residual.wide_residual.num_residuals", cfg.wr_count)) return false;
    cfg.wr_max_forget = 0.1f;
    if (wr->has("retention")) {
        const JsonVal& rt = (*wr)["retention"];
        if (rt.type != JsonVal::J_OBJ) return fail("invalid 'residual.wide_residual.retention'");
        if (rt.has("max_forget") &&
            !req_float(rt, "max_forget", "residual.wide_residual.retention.max_forget", cfg.wr_max_forget)) {
            return false;
        }
    }

    const JsonVal* g = nullptr;
    if (!req_obj(root, "gdp", g)) return false;
    if (!req_int(*g, "n_qk_heads", "gdp.n_qk_heads", cfg.gdp_qk_heads)) return false;
    if (!req_int(*g, "n_v_heads", "gdp.n_v_heads", cfg.gdp_v_heads)) return false;
    if (!req_int(*g, "qk_head_dim", "gdp.qk_head_dim", cfg.gdp_qk_head_dim)) return false;
    if (!req_int(*g, "v_head_dim", "gdp.v_head_dim", cfg.gdp_v_head_dim)) return false;
    if (!req_int(*g, "conv_kernel_size", "gdp.conv_kernel_size", cfg.gdp_conv_kernel)) return false;
    if (!req_int(*g, "num_householder", "gdp.num_householder", cfg.gdp_num_householder)) return false;
    cfg.gdp_decay_lower_bound = 0.0f;
    if (g->has("decay")) {
        const JsonVal& dec = (*g)["decay"];
        if (dec.type != JsonVal::J_OBJ) return fail("invalid 'gdp.decay'");
        if (dec.has("lower_bound")) {
            const JsonVal& lb = dec["lower_bound"];
            if (lb.type == JsonVal::J_NUM) {
                if (!std::isfinite(lb.num)) return fail("invalid 'gdp.decay.lower_bound'");
                cfg.gdp_decay_lower_bound = static_cast<float>(lb.num);
            } else if (lb.type != JsonVal::J_NULL) {
                return fail("invalid 'gdp.decay.lower_bound'");
            }
        }
    }

    const JsonVal* d = nullptr;
    if (!req_obj(root, "dsa", d)) return false;
    if (!req_int(*d, "topk", "dsa.topk", cfg.dsa_top_k)) return false;
    if (!req_int(*d, "n_heads", "dsa.n_heads", cfg.dsa_n_heads)) return false;
    if (!req_int(*d, "head_dim", "dsa.head_dim", cfg.dsa_head_dim)) return false;
    if (!req_float(*d, "norm_eps", "dsa.norm_eps", cfg.dsa_norm_eps)) return false;

    const JsonVal* m = nullptr;
    if (!req_obj(root, "moe", m)) return false;
    if (!req_int(*m, "num_experts", "moe.num_experts", cfg.n_experts)) return false;
    if (!req_int(*m, "num_experts_per_tok", "moe.num_experts_per_tok", cfg.top_k)) return false;
    if (!req_int(*m, "expert_hidden_dim", "moe.expert_hidden_dim", cfg.expert_hidden_dim)) return false;
    if (!req_int(*m, "expert_latent_dim", "moe.expert_latent_dim", cfg.expert_latent_dim)) return false;
    if (!req_int(*m, "num_shared_experts", "moe.num_shared_experts", cfg.n_shared_experts)) return false;
    if (!req_float(*m, "routed_scale", "moe.routed_scale", cfg.routed_scale)) return false;
    cfg.router_bias_logit = false;
    if (m->has("router_bias_space")) {
        const JsonVal& space = (*m)["router_bias_space"];
        if (space.type != JsonVal::J_STR || (space.str != "score" && space.str != "logit")) {
            return fail("invalid 'moe.router_bias_space'");
        }
        cfg.router_bias_logit = (space.str == "logit");
    }

    cfg.has_mtp = false;
    cfg.mtp_depth = 3;
    if (root.has("mtp")) {
        const JsonVal& mtp = root["mtp"];
        if (mtp.type == JsonVal::J_OBJ) {
            int mtp_layers = 0;
            if (!req_int(mtp, "n_layers", "mtp.n_layers", mtp_layers)) return false;
            cfg.has_mtp = mtp_layers > 0;
            if (mtp.has("depth") && !req_int(mtp, "depth", "mtp.depth", cfg.mtp_depth)) return false;
        } else if (mtp.type != JsonVal::J_NULL) {
            return fail("invalid 'mtp'");
        }
    }

    cfg.has_vision = false;
    if (root.has("vision_encoder")) {
        const JsonVal& v = root["vision_encoder"];
        if (v.type == JsonVal::J_OBJ) {
            cfg.has_vision = true;
            if (!req_int(v, "hidden_size", "vision_encoder.hidden_size", cfg.vis_dim)) return false;
            if (!req_int(v, "intermediate_size", "vision_encoder.intermediate_size", cfg.vis_ff)) return false;
            if (!req_int(v, "num_hidden_layers", "vision_encoder.num_hidden_layers", cfg.vis_layers)) return false;
            if (!req_int(v, "num_attention_heads", "vision_encoder.num_attention_heads", cfg.vis_heads)) return false;
            if (!req_int(v, "patch_size", "vision_encoder.patch_size", cfg.vis_patch)) return false;
            if (!req_int(v, "spatial_merge_size", "vision_encoder.spatial_merge_size", cfg.vis_spatial_merge)) return false;
            if (!req_int(v, "max_image_size", "vision_encoder.max_image_size", cfg.vis_max_image_size)) return false;
            if (!req_float(v, "rope_theta", "vision_encoder.rope_theta", cfg.vis_rope_theta)) return false;
            cfg.vis_gelu_tanh = false;
            if (v.has("projector_gelu_tanh_approximate")) {
                const JsonVal& gt = v["projector_gelu_tanh_approximate"];
                if (gt.type != JsonVal::J_BOOL) return fail("invalid 'vision_encoder.projector_gelu_tanh_approximate'");
                cfg.vis_gelu_tanh = gt.b;
            }
            if (!req_int(v, "image_token_id", "vision_encoder.image_token_id", cfg.image_token_id)) return false;
            if (!req_int(v, "image_break_token_id", "vision_encoder.image_break_token_id", cfg.image_break_token_id)) return false;
            if (!req_int(v, "image_end_token_id", "vision_encoder.image_end_token_id", cfg.image_end_token_id)) return false;
        } else if (v.type != JsonVal::J_NULL) {
            return fail("invalid 'vision_encoder'");
        }
    }

    // Build physical block schedule from hybrid_layer_pattern.
    cfg.blocks.clear();
    cfg.n_gdp_layers = cfg.n_attn_layers = cfg.n_moe_layers = cfg.n_dense_ffn_layers = 0;
    const std::string& pat = cfg.hybrid_layer_pattern;
    if (pat.empty()) {
        err = "invalid params.json: hybrid_layer_pattern is empty";
        return false;
    }
    if (cfg.n_layers <= 0 || pat.size() != (size_t)cfg.n_layers) {
        err = "invalid params.json: hybrid_layer_pattern length " + std::to_string(pat.size()) +
              " does not match n_layers " + std::to_string(cfg.n_layers);
        return false;
    }
    for (size_t i = 0; i < pat.size(); ++i) {
        char c = pat[i];
        if (c == 'M' || c == '*') {
            Mistral5BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.safetensors_layer = (int)i;
            b.mixer = c;
            if (c == 'M') b.gdp_idx = cfg.n_gdp_layers++;
            else b.attn_idx = cfg.n_attn_layers++;
            if (i + 1 < pat.size() && pat[i + 1] == 'E') {
                b.ffn = 'E';
                b.moe_idx = cfg.n_moe_layers++;
                ++i; // 'E' shares safetensors_layer with its preceding mixer
            }
            cfg.blocks.push_back(b);
        } else if (c == '-') {
            Mistral5BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.safetensors_layer = (int)i;
            b.mixer = 0;
            b.ffn = '-';
            b.dense_ffn_idx = cfg.n_dense_ffn_layers++;
            cfg.blocks.push_back(b);
        } else if (c == 'E') {
            err = "unexpected standalone 'E' in hybrid_layer_pattern";
            return false;
        } else {
            err = "unknown character '" + std::string(1, c) + "' in hybrid_layer_pattern at index " + std::to_string(i);
            return false;
        }
    }
    if (cfg.blocks.empty()) {
        err = "invalid params.json: hybrid_layer_pattern produced no blocks";
        return false;
    }
    return true;
}

inline bool parse_mistral5_config(const std::string& model_dir, Mistral5Config& cfg, std::string& err) {
    JsonVal root;
    if (!parse_json_file(model_dir + "/params.json", root, err)) return false;
    return parse_mistral5_config_json(root, cfg, err);
}

inline bool parse_mistral5_config_str(const std::string& json_str, Mistral5Config& cfg, std::string& err) {
    JsonVal root;
    if (!parse_json_string(json_str, root)) { err = "failed to parse params_json from GGUF"; return false; }
    return parse_mistral5_config_json(root, cfg, err);
}

inline int safetensors_dtype_itemsize(const std::string& dtype) {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" ||
        dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") return 2;
    if (dtype == "U32" || dtype == "I32" || dtype == "F32") return 4;
    if (dtype == "U64" || dtype == "I64" || dtype == "F64") return 8;
    return 0;
}

struct TensorEntry {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t byte_offset = 0; // absolute offset from start of mmap
    uint64_t nbytes = 0;
};

// Zero-copy mmap multi-shard Safetensors reader.
class SafetensorsStore {
    struct MappedShard {
        std::string path;
        int fd = -1;
        void* data = MAP_FAILED;
        size_t size = 0;
    };
    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorEntry> index_;

public:
    ~SafetensorsStore() { close(); }

    void close() {
        for (auto& s : shards_) {
            if (s.data != MAP_FAILED && s.data != nullptr) munmap(s.data, s.size);
            if (s.fd >= 0) ::close(s.fd);
            s.data = MAP_FAILED;
            s.fd = -1;
        }
        shards_.clear();
        index_.clear();
    }

    bool open_dir(const std::string& dir, std::string& err) {
        close();
        namespace fs = std::filesystem;
        std::vector<std::string> files;
        std::error_code ec;
        fs::directory_iterator it(dir, ec);
        if (ec) { err = "cannot open model directory " + dir + ": " + ec.message(); return false; }
        for (fs::directory_iterator end; it != end; it.increment(ec)) {
            if (ec) { err = "cannot scan model directory " + dir + ": " + ec.message(); return false; }
            std::error_code fec;
            if (!it->is_regular_file(fec)) continue;
            std::string fn = it->path().filename().string();
            if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                files.push_back(it->path().string());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) { err = "no .safetensors files in " + dir; return false; }

        for (size_t si = 0; si < files.size(); ++si) {
            int fd = ::open(files[si].c_str(), O_RDONLY);
            if (fd < 0) { err = "failed to open " + files[si]; return false; }
            struct stat st{};
            if (fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed " + files[si]; return false; }
            if (st.st_size < 8) { ::close(fd); err = "truncated safetensors " + files[si]; return false; }
            void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { ::close(fd); err = "mmap failed " + files[si]; return false; }
            // We walk each shard sequentially (layer by layer) during load.
            (void)madvise(p, (size_t)st.st_size, MADV_SEQUENTIAL);
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            shards_.push_back({files[si], fd, p, (size_t)st.st_size});

            uint64_t hlen = 0;
            std::memcpy(&hlen, p, 8);
            const uint64_t file_size = (uint64_t)st.st_size;
            if (hlen > file_size - 8) { err = "invalid header length in " + files[si]; return false; }

            JsonVal hdr;
            JsonParser parser(static_cast<const char*>(p) + 8, (size_t)hlen);
            if (!parser.parse(hdr) || hdr.type != JsonVal::J_OBJ) {
                err = "failed to parse safetensors header in " + files[si];
                return false;
            }
            uint64_t base = 8 + hlen;
            for (const auto& kv : hdr.obj) {
                if (kv.first == "__metadata__") continue;
                const auto& info = kv.second;
                if (info.type != JsonVal::J_OBJ) {
                    err = "invalid tensor metadata in " + files[si];
                    return false;
                }
                TensorEntry te;
                te.shard_idx = (int)si;
                te.dtype = info["dtype"].as_str();
                if (te.dtype.empty()) { err = "missing dtype in " + files[si]; return false; }
                const int itemsize = safetensors_dtype_itemsize(te.dtype);
                if (itemsize <= 0) {
                    err = "unsupported dtype " + te.dtype + " in " + files[si];
                    return false;
                }
                const auto& sh = info["shape"];
                if (sh.type != JsonVal::J_ARR) { err = "missing shape in " + files[si]; return false; }
                uint64_t shape_elems = 1;
                for (const auto& d : sh.arr) {
                    int64_t dim = -1;
                    if (!d.as_i64_exact(dim) || dim < 0) {
                        err = "invalid shape in " + files[si];
                        return false;
                    }
                    if (dim != 0 && shape_elems > std::numeric_limits<uint64_t>::max() / (uint64_t)dim) {
                        err = "tensor shape overflow in " + files[si];
                        return false;
                    }
                    shape_elems *= (uint64_t)dim;
                    te.shape.push_back(dim);
                }
                if (shape_elems > std::numeric_limits<uint64_t>::max() / (uint64_t)itemsize) {
                    err = "tensor shape overflow in " + files[si];
                    return false;
                }
                const uint64_t expected_nbytes = shape_elems * (uint64_t)itemsize;
                const auto& offs = info["data_offsets"];
                if (offs.type != JsonVal::J_ARR || offs.arr.size() != 2) {
                    err = "invalid data_offsets in " + files[si];
                    return false;
                }
                int64_t o0s = -1, o1s = -1;
                if (!offs.arr[0].as_i64_exact(o0s) || !offs.arr[1].as_i64_exact(o1s)) {
                    err = "invalid data_offsets in " + files[si];
                    return false;
                }
                if (o0s < 0 || o1s < o0s) {
                    err = "invalid data_offsets range in " + files[si];
                    return false;
                }
                uint64_t o0 = (uint64_t)o0s;
                uint64_t o1 = (uint64_t)o1s;
                if (o1 - o0 != expected_nbytes) {
                    err = "tensor size does not match shape in " + files[si];
                    return false;
                }
                if (base > file_size || o1 > file_size - base) {
                    err = "tensor data out of bounds in " + files[si];
                    return false;
                }
                te.byte_offset = base + o0;
                te.nbytes = o1 - o0;
                index_.emplace(kv.first, std::move(te));
            }
        }
        return true;
    }

    bool has(const std::string& key) const { return index_.find(key) != index_.end(); }

    const TensorEntry* find(const std::string& key) const {
        auto it = index_.find(key);
        return it == index_.end() ? nullptr : &it->second;
    }

    const uint8_t* ptr(const TensorEntry& te) const {
        return static_cast<const uint8_t*>(shards_[te.shard_idx].data) + te.byte_offset;
    }

    const uint8_t* ptr(const std::string& key, TensorEntry* out_te = nullptr) const {
        const TensorEntry* te = find(key);
        if (!te) return nullptr;
        if (out_te) *out_te = *te;
        return ptr(*te);
    }

    // Advise kernel to drop clean page cache for shards after copying into GPU/RAM arenas.
    void advise_dontneed() {
        for (auto& s : shards_) {
            if (s.data != MAP_FAILED && s.data != nullptr && s.size > 0) {
                (void)madvise(s.data, s.size, MADV_DONTNEED);
            }
            if (s.fd >= 0) (void)posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    // Drop page cache for all shards except the pages covering one tensor range, which stays
    // mapped for the engine's zero-copy tok_embeddings reference (Issue #151).
    void advise_dontneed_excluding(int keep_shard, uint64_t keep_offset, uint64_t keep_nbytes) {
        const long pgsz = ::sysconf(_SC_PAGESIZE);
        const uint64_t page = (pgsz > 0) ? (uint64_t)pgsz : 4096ull;
        auto advise_range = [](MappedShard& s, uint64_t off, uint64_t len) {
            if (len == 0) return;
            if (s.data != MAP_FAILED && s.data != nullptr) {
                (void)madvise(static_cast<uint8_t*>(s.data) + off, (size_t)len, MADV_DONTNEED);
            }
            if (s.fd >= 0) (void)posix_fadvise(s.fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
        };
        for (size_t i = 0; i < shards_.size(); ++i) {
            auto& s = shards_[i];
            if ((int)i != keep_shard || keep_nbytes == 0 || keep_offset >= s.size) {
                advise_range(s, 0, s.size);
                continue;
            }
            const uint64_t keep_end = (keep_nbytes > s.size - keep_offset)
                                          ? s.size : keep_offset + keep_nbytes;
            const uint64_t lo = keep_offset - (keep_offset % page);
            uint64_t hi = keep_end;
            if (hi % page != 0) {
                const uint64_t rem = page - (hi % page);
                hi = (hi > std::numeric_limits<uint64_t>::max() - rem)
                         ? std::numeric_limits<uint64_t>::max() : hi + rem;
            }
            if (hi > s.size) hi = s.size;
            if (lo > 0) advise_range(s, 0, lo);
            if (hi < s.size) advise_range(s, hi, s.size - hi);
        }
    }

    // Release every mmap/fd except the shard backing a retained zero-copy tensor reference.
    // Index entries for released shards are dropped so stale pointers cannot be requested.
    void retain_shard(int keep_shard) {
        for (size_t i = 0; i < shards_.size(); ++i) {
            if ((int)i == keep_shard) continue;
            auto& s = shards_[i];
            if (s.data != MAP_FAILED && s.data != nullptr && s.size > 0) ::munmap(s.data, s.size);
            if (s.fd >= 0) ::close(s.fd);
            s.data = MAP_FAILED;
            s.fd = -1;
            s.size = 0;
            s.path.clear();
        }
        for (auto it = index_.begin(); it != index_.end();) {
            if (it->second.shard_idx != keep_shard) it = index_.erase(it);
            else ++it;
        }
    }

    size_t num_tensors() const { return index_.size(); }
};

// Fast BF16 -> FP32 scalar conversion.
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 F32 -> F16 (round-to-nearest-even) for host-side BF16 -> FP16 conversion.
// Matches the GPU clamp_f16_range path: finite values and +/-Inf saturate to the
// largest finite half (+/-65504); NaN stays NaN.
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant) return (uint16_t)(sign | 0x7C00u | 0x0200u);
        return (uint16_t)(sign | 0x7BFFu); // clamp +/-Inf to +/-65504
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu); // clamp finite max 65504 to avoid Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) ++half_mant;
        return (uint16_t)(sign | half_mant);
    }
    uint32_t round_bit = 0x00001000u;
    uint32_t rem = mant & 0x00001FFFu;
    uint32_t hmant = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x400u) {
            hmant = 0;
            ++new_exp;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | hmant);
}

// Interleaved per-block MXFP4 layout: 17 bytes per 32 elements = [1B UE8M0 scale][16B packed FP4].
// Exact same byte size as separate (weight + weight_scale), but keeps scale + nibbles in 1 cache line.
inline void pack_mxfp4_matrix(uint8_t* dst,
                              const uint8_t* w_nibbles,
                              const uint8_t* w_scales,
                              int rows,
                              int cols) {
    const int n_blocks = cols / 32;
    const int row_nib_bytes = cols / 2;
    uint8_t* out = dst;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rn = w_nibbles + (size_t)r * row_nib_bytes;
        const uint8_t* rs = w_scales + (size_t)r * n_blocks;
        for (int b = 0; b < n_blocks; ++b) {
            out[0] = rs[b];
            std::memcpy(out + 1, rn + (size_t)b * 16, 16);
            out += 17;
        }
    }
}

// Load-time SOA packing (Issue #147): same byte size/layout as pack_mxfp4_matrix followed by
// mxfp4_aos_to_soa_kernel, but written directly during the host load pack (no AOS->SOA GPU
// kernel + full D2D copy). Layout: [total_blocks * 16B nibble quads][total_blocks scales].
inline void pack_mxfp4_matrix_soa(uint8_t* dst,
                                  const uint8_t* w_nibbles,
                                  const uint8_t* w_scales,
                                  int rows,
                                  int cols) {
    const int n_blocks = cols / 32;
    const int row_nib_bytes = cols / 2;
    const uint64_t total_blocks = (uint64_t)rows * (uint64_t)n_blocks;
    uint8_t* dst_q = dst;
    uint8_t* dst_s = dst + total_blocks * 16ull;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rn = w_nibbles + (size_t)r * row_nib_bytes;
        const uint8_t* rs = w_scales + (size_t)r * n_blocks;
        for (int b = 0; b < n_blocks; ++b) {
            const uint64_t bi = (uint64_t)r * (uint64_t)n_blocks + (uint64_t)b;
            std::memcpy(dst_q + bi * 16ull, rn + (size_t)b * 16, 16);
            dst_s[bi] = rs[b];
        }
    }
}

// Host-side equivalent of mxfp4_aos_to_soa_kernel (used for pre-packed GGUF experts).
inline void aos_to_soa_mxfp4_host(uint8_t* dst,
                                  const uint8_t* src,
                                  uint64_t total_blocks) {
    uint8_t* dst_q = dst;
    uint8_t* dst_s = dst + total_blocks * 16ull;
    for (uint64_t bi = 0; bi < total_blocks; ++bi) {
        const uint8_t* blk = src + bi * 17ull;
        dst_s[bi] = blk[0];
        std::memcpy(dst_q + bi * 16ull, blk + 1, 16);
    }
}

} // namespace strata::mistral5

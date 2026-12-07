// include/strata/haru/expert_placement_policy.hpp
// Standalone header-only MoE router activity profiling, entropy-ordered GPU layer placement,
// global decayed-LFU / SLRU expert cache replacement policy, and offline prewarm planner.
// Zero external dependencies (C++17 standard library only).
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::haru {

constexpr int kDefaultNumLayers = 48;
constexpr int kDefaultNumExperts = 256;
constexpr int kDefaultTopK = 8;

namespace detail {

inline uint64_t fnv1a_update(uint64_t hash, const uint8_t* data, size_t len) {
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= kPrime;
    }
    return hash;
}

inline uint64_t fnv1a_init() {
    return 14695981039346656037ULL;
}

inline void write_u32_le(std::ostream& os, uint32_t v, uint64_t& hash) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    os.write(reinterpret_cast<const char*>(b), 4);
    hash = fnv1a_update(hash, b, 4);
}

inline void write_u64_le(std::ostream& os, uint64_t v, uint64_t& hash) {
    uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu),
    };
    os.write(reinterpret_cast<const char*>(b), 8);
    hash = fnv1a_update(hash, b, 8);
}

inline bool read_u32_le(std::istream& is, uint32_t& out, uint64_t& hash) {
    uint8_t b[4]{};
    if (!is.read(reinterpret_cast<char*>(b), 4)) return false;
    hash = fnv1a_update(hash, b, 4);
    out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
          (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

inline bool read_u64_le(std::istream& is, uint64_t& out, uint64_t& hash, bool update_hash = true) {
    uint8_t b[8]{};
    if (!is.read(reinterpret_cast<char*>(b), 8)) return false;
    if (update_hash) hash = fnv1a_update(hash, b, 8);
    out = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8) |
          (static_cast<uint64_t>(b[2]) << 16) | (static_cast<uint64_t>(b[3]) << 24) |
          (static_cast<uint64_t>(b[4]) << 32) | (static_cast<uint64_t>(b[5]) << 40) |
          (static_cast<uint64_t>(b[6]) << 48) | (static_cast<uint64_t>(b[7]) << 56);
    return true;
}

// Minimal zero-dependency JSON cursor for RouterActivityTable serialization.
class JsonCursor {
public:
    explicit JsonCursor(const std::string& src) : s_(src) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
        uint64_t v = 0;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            uint64_t digit = static_cast<uint64_t>(s_[pos_] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10) return false;
            v = v * 10 + digit;
            ++pos_;
        }
        out = v;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return true;
        }
        // Number
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        return pos_ > start;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
};

}  // namespace detail

/// Per-layer MoE router activation frequency table (default: 48 layers x 256 experts).
/// Supports online/offline trace recording, Shannon entropy analysis, and JSON/binary persistence.
class RouterActivityTable {
public:
    explicit RouterActivityTable(int num_layers = kDefaultNumLayers, int num_experts = kDefaultNumExperts) {
        resize(num_layers, num_experts);
    }

    void resize(int num_layers, int num_experts) {
        num_layers_ = std::max(0, num_layers);
        num_experts_ = std::max(0, num_experts);
        total_steps_ = 0;
        counts_.assign(static_cast<size_t>(num_layers_) * static_cast<size_t>(num_experts_), 0ULL);
        layer_totals_.assign(static_cast<size_t>(num_layers_), 0ULL);
    }

    void reset() {
        total_steps_ = 0;
        std::fill(counts_.begin(), counts_.end(), 0ULL);
        std::fill(layer_totals_.begin(), layer_totals_.end(), 0ULL);
    }

    int num_layers() const { return num_layers_; }
    int num_experts() const { return num_experts_; }
    uint64_t total_steps() const { return total_steps_; }

    void advance_step(uint64_t steps = 1) { total_steps_ += steps; }

    bool record(int layer, int expert, uint64_t weight = 1) {
        if (layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) return false;
        counts_[idx(layer, expert)] += weight;
        layer_totals_[static_cast<size_t>(layer)] += weight;
        return true;
    }

    void record_topk(int layer, const int* expert_ids, int k) {
        if (!expert_ids || layer < 0 || layer >= num_layers_) return;
        for (int i = 0; i < k; ++i) {
            const int e = expert_ids[i];
            if (e >= 0 && e < num_experts_) {
                counts_[idx(layer, e)] += 1ULL;
                layer_totals_[static_cast<size_t>(layer)] += 1ULL;
            }
        }
    }

    void record_topk(int layer, const std::vector<int>& expert_ids) {
        record_topk(layer, expert_ids.data(), static_cast<int>(expert_ids.size()));
    }

    bool merge(const RouterActivityTable& other) {
        if (other.num_layers_ != num_layers_ || other.num_experts_ != num_experts_) return false;
        total_steps_ += other.total_steps_;
        for (size_t i = 0; i < counts_.size(); ++i) counts_[i] += other.counts_[i];
        for (size_t l = 0; l < layer_totals_.size(); ++l) layer_totals_[l] += other.layer_totals_[l];
        return true;
    }

    uint64_t count(int layer, int expert) const {
        if (layer < 0 || layer >= num_layers_ || expert < 0 || expert >= num_experts_) return 0ULL;
        return counts_[idx(layer, expert)];
    }

    uint64_t layer_total(int layer) const {
        if (layer < 0 || layer >= num_layers_) return 0ULL;
        return layer_totals_[static_cast<size_t>(layer)];
    }

    uint64_t total_activations() const {
        uint64_t sum = 0;
        for (uint64_t v : layer_totals_) sum += v;
        return sum;
    }

    /// Returns empirical activation probability distribution p_{l,e} for a layer.
    std::vector<double> layer_probabilities(int layer) const {
        std::vector<double> probs(static_cast<size_t>(num_experts_), 0.0);
        if (layer < 0 || layer >= num_layers_ || num_experts_ <= 0) return probs;
        const uint64_t tot = layer_totals_[static_cast<size_t>(layer)];
        if (tot == 0) return probs;
        const double inv = 1.0 / static_cast<double>(tot);
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
            probs[static_cast<size_t>(e)] = static_cast<double>(counts_[base + static_cast<size_t>(e)]) * inv;
        }
        return probs;
    }

    /// Shannon entropy H_l = -sum_e p_{l,e} * log2(p_{l,e}) in bits. Returns 0.0 if unobserved.
    double layer_entropy(int layer) const {
        if (layer < 0 || layer >= num_layers_ || num_experts_ <= 0) return 0.0;
        const uint64_t tot = layer_totals_[static_cast<size_t>(layer)];
        if (tot == 0) return 0.0;
        const double inv = 1.0 / static_cast<double>(tot);
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        double h = 0.0;
        for (int e = 0; e < num_experts_; ++e) {
            const uint64_t c = counts_[base + static_cast<size_t>(e)];
            if (c > 0) {
                const double p = static_cast<double>(c) * inv;
                h -= p * std::log2(p);
            }
        }
        return (h < 0.0) ? 0.0 : h;
    }

    /// Normalized entropy H_l / log2(num_experts) in [0, 1].
    double normalized_entropy(int layer) const {
        if (num_experts_ <= 1) return 0.0;
        return layer_entropy(layer) / std::log2(static_cast<double>(num_experts_));
    }

    std::vector<double> all_entropies() const {
        std::vector<double> out(static_cast<size_t>(num_layers_), 0.0);
        for (int l = 0; l < num_layers_; ++l) out[static_cast<size_t>(l)] = layer_entropy(l);
        return out;
    }

    /// Expert IDs sorted by descending activation count (tie-broken by ascending expert ID).
    std::vector<int> sorted_experts(int layer) const {
        std::vector<int> ids(static_cast<size_t>(num_experts_));
        std::iota(ids.begin(), ids.end(), 0);
        if (layer < 0 || layer >= num_layers_) return ids;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            const uint64_t ca = counts_[base + static_cast<size_t>(a)];
            const uint64_t cb = counts_[base + static_cast<size_t>(b)];
            if (ca != cb) return ca > cb;
            return a < b;
        });
        return ids;
    }

    /// Cumulative activation probability covered by the top-m hottest experts in `layer`.
    double top_m_coverage(int layer, int m) const {
        if (layer < 0 || layer >= num_layers_ || m <= 0 || num_experts_ <= 0) return 0.0;
        const uint64_t tot = layer_totals_[static_cast<size_t>(layer)];
        if (tot == 0) return 0.0;
        const int clamped = std::min(m, num_experts_);
        const auto order = sorted_experts(layer);
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        uint64_t covered = 0;
        for (int i = 0; i < clamped; ++i) {
            covered += counts_[base + static_cast<size_t>(order[static_cast<size_t>(i)])];
        }
        return static_cast<double>(covered) / static_cast<double>(tot);
    }

    bool save_binary(const std::string& path, std::string& err) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "failed to open binary trace for writing: " + path;
            return false;
        }
        uint64_t hash = detail::fnv1a_init();
        const uint8_t magic[4] = {'S', 'H', 'E', 'P'};
        ofs.write(reinterpret_cast<const char*>(magic), 4);
        hash = detail::fnv1a_update(hash, magic, 4);

        detail::write_u32_le(ofs, 1u, hash);
        detail::write_u32_le(ofs, static_cast<uint32_t>(num_layers_), hash);
        detail::write_u32_le(ofs, static_cast<uint32_t>(num_experts_), hash);
        detail::write_u64_le(ofs, total_steps_, hash);
        for (uint64_t c : counts_) {
            detail::write_u64_le(ofs, c, hash);
        }
        uint64_t dummy = 0;
        detail::write_u64_le(ofs, hash, dummy);
        if (!ofs.good()) {
            err = "write error while saving binary trace: " + path;
            return false;
        }
        return true;
    }

    static bool load_binary(const std::string& path, RouterActivityTable& out, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            err = "failed to open binary trace for reading: " + path;
            return false;
        }
        uint64_t hash = detail::fnv1a_init();
        uint8_t magic[4]{};
        if (!ifs.read(reinterpret_cast<char*>(magic), 4) ||
            magic[0] != 'S' || magic[1] != 'H' || magic[2] != 'E' || magic[3] != 'P') {
            err = "invalid binary trace magic header";
            return false;
        }
        hash = detail::fnv1a_update(hash, magic, 4);

        uint32_t version = 0, nl = 0, ne = 0;
        uint64_t steps = 0;
        if (!detail::read_u32_le(ifs, version, hash) ||
            !detail::read_u32_le(ifs, nl, hash) ||
            !detail::read_u32_le(ifs, ne, hash) ||
            !detail::read_u64_le(ifs, steps, hash)) {
            err = "truncated binary trace header";
            return false;
        }
        if (version != 1u) {
            err = "unsupported binary trace version: " + std::to_string(version);
            return false;
        }
        if (nl > 4096u || ne > 65536u) {
            err = "implausible binary trace dimensions";
            return false;
        }

        RouterActivityTable tmp(static_cast<int>(nl), static_cast<int>(ne));
        tmp.total_steps_ = steps;
        for (uint32_t l = 0; l < nl; ++l) {
            uint64_t row_sum = 0;
            for (uint32_t e = 0; e < ne; ++e) {
                uint64_t c = 0;
                if (!detail::read_u64_le(ifs, c, hash)) {
                    err = "truncated binary trace payload";
                    return false;
                }
                tmp.counts_[static_cast<size_t>(l) * static_cast<size_t>(ne) + static_cast<size_t>(e)] = c;
                row_sum += c;
            }
            tmp.layer_totals_[static_cast<size_t>(l)] = row_sum;
        }

        uint64_t stored_checksum = 0;
        if (!detail::read_u64_le(ifs, stored_checksum, hash, false)) {
            err = "missing binary trace checksum";
            return false;
        }
        if (stored_checksum != hash) {
            err = "binary trace checksum mismatch";
            return false;
        }
        out = std::move(tmp);
        return true;
    }

    bool save_json(const std::string& path, std::string& err) const {
        std::ofstream ofs(path, std::ios::trunc);
        if (!ofs) {
            err = "failed to open JSON trace for writing: " + path;
            return false;
        }
        ofs << "{\n";
        ofs << "  \"version\": 1,\n";
        ofs << "  \"num_layers\": " << num_layers_ << ",\n";
        ofs << "  \"num_experts\": " << num_experts_ << ",\n";
        ofs << "  \"total_steps\": " << total_steps_ << ",\n";
        ofs << "  \"counts\": [\n";
        for (int l = 0; l < num_layers_; ++l) {
            ofs << "    [";
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(num_experts_);
            for (int e = 0; e < num_experts_; ++e) {
                if (e > 0) ofs << ",";
                ofs << counts_[base + static_cast<size_t>(e)];
            }
            ofs << "]";
            if (l + 1 < num_layers_) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        if (!ofs.good()) {
            err = "write error while saving JSON trace: " + path;
            return false;
        }
        return true;
    }

    static bool load_json(const std::string& path, RouterActivityTable& out, std::string& err) {
        std::ifstream ifs(path);
        if (!ifs) {
            err = "failed to open JSON trace for reading: " + path;
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();

        detail::JsonCursor cur(text);
        if (!cur.consume('{')) {
            err = "JSON trace must start with '{'";
            return false;
        }

        uint64_t version = 1;
        uint64_t nl = 0, ne = 0, steps = 0;
        bool has_nl = false, has_ne = false, has_counts = false;
        std::vector<std::vector<uint64_t>> rows;

        if (!cur.consume('}')) {
            while (true) {
                std::string key;
                if (!cur.parse_string(key) || !cur.consume(':')) {
                    err = "malformed JSON key/colon in trace";
                    return false;
                }
                if (key == "version") {
                    if (!cur.parse_uint64(version)) { err = "invalid JSON version"; return false; }
                } else if (key == "num_layers") {
                    if (!cur.parse_uint64(nl)) { err = "invalid JSON num_layers"; return false; }
                    has_nl = true;
                } else if (key == "num_experts") {
                    if (!cur.parse_uint64(ne)) { err = "invalid JSON num_experts"; return false; }
                    has_ne = true;
                } else if (key == "total_steps") {
                    if (!cur.parse_uint64(steps)) { err = "invalid JSON total_steps"; return false; }
                } else if (key == "counts") {
                    if (!cur.consume('[')) { err = "counts must be an array"; return false; }
                    rows.clear();
                    if (!cur.consume(']')) {
                        while (true) {
                            if (!cur.consume('[')) { err = "counts row must be an array"; return false; }
                            std::vector<uint64_t> row;
                            if (!cur.consume(']')) {
                                while (true) {
                                    uint64_t v = 0;
                                    if (!cur.parse_uint64(v)) { err = "invalid count integer"; return false; }
                                    row.push_back(v);
                                    if (cur.consume(']')) break;
                                    if (!cur.consume(',')) { err = "expected ',' in counts row"; return false; }
                                }
                            }
                            rows.push_back(std::move(row));
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) { err = "expected ',' between counts rows"; return false; }
                        }
                    }
                    has_counts = true;
                } else {
                    if (!cur.skip_value()) { err = "failed to skip unknown JSON key: " + key; return false; }
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) { err = "expected ',' or '}' in JSON object"; return false; }
            }
        }

        if (version != 1u) {
            err = "unsupported JSON trace version: " + std::to_string(version);
            return false;
        }
        if (!has_counts) {
            err = "JSON trace missing 'counts' array";
            return false;
        }
        if (!has_nl) nl = static_cast<uint64_t>(rows.size());
        if (!has_ne) ne = rows.empty() ? 0ULL : static_cast<uint64_t>(rows[0].size());
        if (rows.size() != static_cast<size_t>(nl)) {
            err = "JSON counts row count does not match num_layers";
            return false;
        }

        RouterActivityTable tmp(static_cast<int>(nl), static_cast<int>(ne));
        tmp.total_steps_ = steps;
        for (size_t l = 0; l < rows.size(); ++l) {
            if (rows[l].size() != static_cast<size_t>(ne)) {
                err = "JSON counts column count does not match num_experts";
                return false;
            }
            uint64_t row_sum = 0;
            for (size_t e = 0; e < rows[l].size(); ++e) {
                tmp.counts_[l * static_cast<size_t>(ne) + e] = rows[l][e];
                row_sum += rows[l][e];
            }
            tmp.layer_totals_[l] = row_sum;
        }
        out = std::move(tmp);
        return true;
    }

private:
    size_t idx(int layer, int expert) const {
        return static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert);
    }

    int num_layers_ = kDefaultNumLayers;
    int num_experts_ = kDefaultNumExperts;
    uint64_t total_steps_ = 0;
    std::vector<uint64_t> counts_;
    std::vector<uint64_t> layer_totals_;
};

/// VRAM / slot budget specification for the MoE expert placement solver.
struct PlacementBudget {
    int full_gpu_layers = 0;
    int total_cache_slots = 0;
    int min_slots_per_offload_layer = 0;
    int max_slots_per_offload_layer = -1;  // < 0 means num_experts - 1
    bool prefer_low_entropy_slots = true;

    /// Derive full_gpu_layers and total_cache_slots from a raw VRAM byte budget.
    static PlacementBudget from_vram_bytes(size_t vram_budget_bytes,
                                           size_t bytes_per_expert,
                                           int num_layers = kDefaultNumLayers,
                                           int num_experts = kDefaultNumExperts,
                                           int min_slots_per_offload = 0) {
        PlacementBudget b;
        b.min_slots_per_offload_layer = std::max(0, min_slots_per_offload);
        if (bytes_per_expert == 0 || num_layers <= 0 || num_experts <= 0) return b;

        const uint64_t total_slots = static_cast<uint64_t>(vram_budget_bytes / bytes_per_expert);
        const uint64_t all_full = static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts);
        if (total_slots >= all_full) {
            b.full_gpu_layers = num_layers;
            b.total_cache_slots = 0;
            return b;
        }

        // Maximize full GPU layers while reserving at least min_slots_per_offload for every offload layer.
        int best_full = 0;
        for (int g = num_layers - 1; g >= 0; --g) {
            const uint64_t need_full = static_cast<uint64_t>(g) * static_cast<uint64_t>(num_experts);
            const uint64_t need_min =
                static_cast<uint64_t>(num_layers - g) * static_cast<uint64_t>(b.min_slots_per_offload_layer);
            if (need_full + need_min <= total_slots) {
                best_full = g;
                break;
            }
        }
        b.full_gpu_layers = best_full;
        const uint64_t used_full = static_cast<uint64_t>(best_full) * static_cast<uint64_t>(num_experts);
        b.total_cache_slots = (total_slots > used_full) ? static_cast<int>(total_slots - used_full) : 0;
        return b;
    }
};

/// Result of the layer placement and per-layer cache slot allocation solver.
struct PlacementPlan {
    int num_layers = 0;
    int num_experts = 0;
    std::vector<bool> full_gpu;
    std::vector<int> cache_slots;
    std::vector<double> entropies;
    std::vector<int> full_gpu_layer_ids;   // Ordered by descending entropy
    std::vector<int> offload_layer_ids;    // Ordered by ascending entropy (most skewed first)
    double expected_overall_hit_rate = 0.0;
    double expected_offload_hit_rate = 0.0;

    int total_full_gpu_layers() const { return static_cast<int>(full_gpu_layer_ids.size()); }

    int total_offload_cache_slots() const {
        int s = 0;
        for (int l = 0; l < num_layers; ++l) {
            if (!full_gpu[static_cast<size_t>(l)]) s += cache_slots[static_cast<size_t>(l)];
        }
        return s;
    }
};

namespace detail {

inline void finalize_placement_metrics(const RouterActivityTable& table, PlacementPlan& plan) {
    const int L = plan.num_layers;
    if (L <= 0) return;
    double overall_sum = 0.0;
    double offload_sum = 0.0;
    int offload_cnt = 0;
    for (int l = 0; l < L; ++l) {
        if (plan.full_gpu[static_cast<size_t>(l)]) {
            overall_sum += 1.0;
        } else {
            const double cov = (table.layer_total(l) > 0)
                                   ? table.top_m_coverage(l, plan.cache_slots[static_cast<size_t>(l)])
                                   : (plan.num_experts > 0
                                          ? static_cast<double>(std::min(plan.cache_slots[static_cast<size_t>(l)],
                                                                         plan.num_experts)) /
                                                static_cast<double>(plan.num_experts)
                                          : 0.0);
            overall_sum += cov;
            offload_sum += cov;
            ++offload_cnt;
        }
    }
    plan.expected_overall_hit_rate = overall_sum / static_cast<double>(L);
    plan.expected_offload_hit_rate = (offload_cnt > 0) ? (offload_sum / static_cast<double>(offload_cnt)) : 1.0;
}

}  // namespace detail

/// Entropy-ordered GPU layer placement solver:
/// 1) Selects the highest-entropy (most uniformly distributed) layers for full GPU residency.
/// 2) Allocates surplus VRAM cache slots across remaining lower-entropy (skewed) layers by
///    maximizing marginal hit-rate gain (greedy concave optimization over sorted expert probabilities).
inline PlacementPlan solve_entropy_placement(const RouterActivityTable& table, const PlacementBudget& budget) {
    const int L = table.num_layers();
    const int E = table.num_experts();
    PlacementPlan plan;
    plan.num_layers = L;
    plan.num_experts = E;
    plan.full_gpu.assign(static_cast<size_t>(L), false);
    plan.cache_slots.assign(static_cast<size_t>(L), 0);
    plan.entropies = table.all_entropies();
    if (L <= 0 || E <= 0) return plan;

    const double max_entropy = (E > 1) ? std::log2(static_cast<double>(E)) : 0.0;
    std::vector<double> eff_entropy(static_cast<size_t>(L), max_entropy);
    for (int l = 0; l < L; ++l) {
        if (table.layer_total(l) > 0) eff_entropy[static_cast<size_t>(l)] = plan.entropies[static_cast<size_t>(l)];
    }

    // Rank layers by descending effective entropy (high entropy -> full GPU residency).
    std::vector<int> order(static_cast<size_t>(L));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (eff_entropy[static_cast<size_t>(a)] != eff_entropy[static_cast<size_t>(b)]) {
            return eff_entropy[static_cast<size_t>(a)] > eff_entropy[static_cast<size_t>(b)];
        }
        return a < b;
    });

    const int full_cnt = std::clamp(budget.full_gpu_layers, 0, L);
    for (int i = 0; i < full_cnt; ++i) {
        const int l = order[static_cast<size_t>(i)];
        plan.full_gpu[static_cast<size_t>(l)] = true;
        plan.cache_slots[static_cast<size_t>(l)] = E;
        plan.full_gpu_layer_ids.push_back(l);
    }

    // Offload layers ordered by ascending entropy (most skewed first).
    for (int i = L - 1; i >= full_cnt; --i) {
        plan.offload_layer_ids.push_back(order[static_cast<size_t>(i)]);
    }

    if (plan.offload_layer_ids.empty() || budget.total_cache_slots <= 0) {
        detail::finalize_placement_metrics(table, plan);
        return plan;
    }

    const int max_slots = (budget.max_slots_per_offload_layer < 0)
                              ? std::max(0, E - 1)
                              : std::clamp(budget.max_slots_per_offload_layer, 0, E);
    int rem_slots = budget.total_cache_slots;

    // Step 2a: satisfy minimum slot guarantee (most skewed layers prioritized if budget is tight).
    const int min_slots = std::clamp(budget.min_slots_per_offload_layer, 0, max_slots);
    if (min_slots > 0) {
        for (int l : plan.offload_layer_ids) {
            const int give = std::min(min_slots, rem_slots);
            plan.cache_slots[static_cast<size_t>(l)] += give;
            rem_slots -= give;
            if (rem_slots <= 0) break;
        }
    }

    // Step 2b: greedy marginal hit-rate allocation over sorted probabilities p_{l,(s)}.
    // Since cumulative coverage is concave in slot count, greedy selection is globally optimal.
    std::vector<std::vector<double>> sorted_probs(static_cast<size_t>(L));
    for (int l : plan.offload_layer_ids) {
        if (table.layer_total(l) > 0) {
            auto p = table.layer_probabilities(l);
            std::sort(p.begin(), p.end(), std::greater<double>());
            sorted_probs[static_cast<size_t>(l)] = std::move(p);
        } else {
            sorted_probs[static_cast<size_t>(l)].assign(static_cast<size_t>(E), 1.0 / static_cast<double>(E));
        }
    }

    struct SlotGain {
        double gain;
        double neg_entropy;  // higher = lower entropy (skewed layer tie-break)
        int layer;
        bool operator<(const SlotGain& o) const {
            if (gain != o.gain) return gain < o.gain;
            if (neg_entropy != o.neg_entropy) return neg_entropy < o.neg_entropy;
            return layer > o.layer;
        }
    };

    std::priority_queue<SlotGain> pq;
    for (int l : plan.offload_layer_ids) {
        const int s = plan.cache_slots[static_cast<size_t>(l)];
        if (s < max_slots && s < E) {
            const double bias = budget.prefer_low_entropy_slots ? -eff_entropy[static_cast<size_t>(l)] : 0.0;
            pq.push(SlotGain{sorted_probs[static_cast<size_t>(l)][static_cast<size_t>(s)], bias, l});
        }
    }

    while (rem_slots > 0 && !pq.empty()) {
        const SlotGain top = pq.top();
        pq.pop();
        const int l = top.layer;
        const int s = ++plan.cache_slots[static_cast<size_t>(l)];
        --rem_slots;
        if (s < max_slots && s < E) {
            const double bias = budget.prefer_low_entropy_slots ? -eff_entropy[static_cast<size_t>(l)] : 0.0;
            pq.push(SlotGain{sorted_probs[static_cast<size_t>(l)][static_cast<size_t>(s)], bias, l});
        }
    }

    detail::finalize_placement_metrics(table, plan);
    return plan;
}

/// Baseline uniform placement: places first `full_gpu_layers` layers on GPU and divides
/// `total_cache_slots` uniformly across remaining offload layers.
inline PlacementPlan solve_uniform_placement(const RouterActivityTable& table, const PlacementBudget& budget) {
    const int L = table.num_layers();
    const int E = table.num_experts();
    PlacementPlan plan;
    plan.num_layers = L;
    plan.num_experts = E;
    plan.full_gpu.assign(static_cast<size_t>(L), false);
    plan.cache_slots.assign(static_cast<size_t>(L), 0);
    plan.entropies = table.all_entropies();
    if (L <= 0 || E <= 0) return plan;

    const int full_cnt = std::clamp(budget.full_gpu_layers, 0, L);
    for (int l = 0; l < full_cnt; ++l) {
        plan.full_gpu[static_cast<size_t>(l)] = true;
        plan.cache_slots[static_cast<size_t>(l)] = E;
        plan.full_gpu_layer_ids.push_back(l);
    }
    for (int l = full_cnt; l < L; ++l) {
        plan.offload_layer_ids.push_back(l);
    }

    const int off_cnt = static_cast<int>(plan.offload_layer_ids.size());
    if (off_cnt > 0 && budget.total_cache_slots > 0) {
        const int max_slots = (budget.max_slots_per_offload_layer < 0)
                                  ? std::max(0, E - 1)
                                  : std::clamp(budget.max_slots_per_offload_layer, 0, E);
        const int base = budget.total_cache_slots / off_cnt;
        int rem = budget.total_cache_slots % off_cnt;
        for (int l : plan.offload_layer_ids) {
            int s = base + (rem > 0 ? 1 : 0);
            if (rem > 0) --rem;
            plan.cache_slots[static_cast<size_t>(l)] = std::min(s, max_slots);
        }
    }

    detail::finalize_placement_metrics(table, plan);
    return plan;
}

enum class EvictionPolicy {
    LRU,
    SLRU_LFU,
};

struct CacheConfig {
    EvictionPolicy policy = EvictionPolicy::SLRU_LFU;
    double protected_ratio = 0.75;
    int promote_hits = 2;              // Hits in probationary segment before promoting to protected
    uint64_t decay_interval = 4096;    // Global access interval for LFU score aging
    double decay_factor = 0.5;
    double prewarm_score_scale = 64.0; // Initial LFU score scale when seeding from offline trace
    double admission_margin = 0.0;     // Candidate must satisfy freq >= victim_freq + margin
};

/// Compute (protected_cap, probationary_cap) segment sizes for a layer cache of `capacity` slots.
/// Specifically protects hot experts against LRU thrashing when `capacity < 8`.
inline std::pair<int, int> compute_slru_segment_caps(int capacity, double protected_ratio = 0.75) {
    if (capacity <= 0) return {0, 0};
    if (capacity == 1) return {1, 0};  // Single slot guarded by LFU admission filter
    if (capacity < 8) {
        const int prob = (capacity >= 6) ? 2 : 1;
        return {capacity - prob, prob};
    }
    const double clamped = std::clamp(protected_ratio, 0.1, 0.95);
    const int prot = std::clamp(static_cast<int>(std::llround(static_cast<double>(capacity) * clamped)),
                                1, capacity - 1);
    return {prot, capacity - prot};
}

struct PrewarmSlot {
    int layer = 0;
    int expert = 0;
    double probability = 0.0;
    bool start_protected = false;
};

struct PrewarmPlan {
    std::vector<std::vector<int>> layer_experts;
    std::vector<int> layer_protected_counts;
    std::vector<PrewarmSlot> ordered_slots;  // Global priority order (highest hit contribution first)
    double expected_overall_hit_rate = 0.0;
    double expected_offload_hit_rate = 0.0;
};

/// Generate startup prewarm slots from an offline trace (e.g., Japanese conversational corpus)
/// and a solved PlacementPlan.
inline PrewarmPlan generate_prewarm_plan(const RouterActivityTable& offline_trace,
                                         const PlacementPlan& plan,
                                         const CacheConfig& cfg = CacheConfig{}) {
    PrewarmPlan out;
    const int L = plan.num_layers;
    out.layer_experts.resize(static_cast<size_t>(L));
    out.layer_protected_counts.assign(static_cast<size_t>(L), 0);
    out.expected_overall_hit_rate = plan.expected_overall_hit_rate;
    out.expected_offload_hit_rate = plan.expected_offload_hit_rate;

    for (int l = 0; l < L; ++l) {
        if (plan.full_gpu[static_cast<size_t>(l)]) continue;
        const int slots = std::clamp(plan.cache_slots[static_cast<size_t>(l)], 0, plan.num_experts);
        if (slots <= 0) continue;

        const auto [prot_cap, prob_cap] = compute_slru_segment_caps(slots, cfg.protected_ratio);
        (void)prob_cap;
        out.layer_protected_counts[static_cast<size_t>(l)] = prot_cap;

        const auto ranked = offline_trace.sorted_experts(l);
        const auto probs = offline_trace.layer_probabilities(l);
        out.layer_experts[static_cast<size_t>(l)].reserve(static_cast<size_t>(slots));
        for (int i = 0; i < slots && i < static_cast<int>(ranked.size()); ++i) {
            const int e = ranked[static_cast<size_t>(i)];
            const double p = (e >= 0 && e < static_cast<int>(probs.size())) ? probs[static_cast<size_t>(e)] : 0.0;
            const bool is_prot = (i < prot_cap);
            out.layer_experts[static_cast<size_t>(l)].push_back(e);
            out.ordered_slots.push_back(PrewarmSlot{l, e, p, is_prot});
        }
    }

    std::sort(out.ordered_slots.begin(), out.ordered_slots.end(), [](const PrewarmSlot& a, const PrewarmSlot& b) {
        if (a.probability != b.probability) return a.probability > b.probability;
        if (a.start_protected != b.start_protected) return a.start_protected > b.start_protected;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    return out;
}

struct CacheStats {
    uint64_t total_accesses = 0;
    uint64_t total_hits = 0;
    uint64_t offload_accesses = 0;
    uint64_t offload_hits = 0;
    uint64_t evictions = 0;
    uint64_t promotions = 0;
    uint64_t admission_rejections = 0;

    double overall_hit_rate() const {
        return (total_accesses > 0) ? (static_cast<double>(total_hits) / static_cast<double>(total_accesses)) : 0.0;
    }

    double offload_hit_rate() const {
        return (offload_accesses > 0) ? (static_cast<double>(offload_hits) / static_cast<double>(offload_accesses))
                                      : 1.0;
    }
};

/// Multi-layer MoE Hot-Expert cache manager implementing either baseline LRU or
/// thrashing-resistant global decayed-LFU + SLRU (protected/probationary) replacement.
class ExpertCacheManager {
public:
    ExpertCacheManager() = default;

    ExpertCacheManager(const PlacementPlan& plan, const CacheConfig& cfg = CacheConfig{}) {
        init(plan, cfg);
    }

    void init(const PlacementPlan& plan, const CacheConfig& cfg = CacheConfig{}) {
        plan_ = plan;
        cfg_ = cfg;
        global_clock_ = 0;
        accesses_since_decay_ = 0;
        stats_ = CacheStats{};

        const int L = plan.num_layers;
        const int E = plan.num_experts;
        layers_.clear();
        layers_.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            st.full_gpu = plan.full_gpu[static_cast<size_t>(l)];
            st.capacity = st.full_gpu ? E : std::clamp(plan.cache_slots[static_cast<size_t>(l)], 0, E);
            const auto [prot_cap, prob_cap] = compute_slru_segment_caps(st.capacity, cfg_.protected_ratio);
            st.protected_cap = prot_cap;
            st.probationary_cap = prob_cap;
            st.slot_of_expert.assign(static_cast<size_t>(E), -1);
            st.freq.assign(static_cast<size_t>(E), 0.0);
            st.slots.clear();
            st.slots.reserve(static_cast<size_t>(st.capacity));
        }
    }

    /// Prewarm offload layer caches from an offline PrewarmPlan.
    /// If `seed_trace` is provided, initializes per-expert LFU scores proportionally to trace probabilities.
    void prewarm(const PrewarmPlan& prewarm_plan, const RouterActivityTable* seed_trace = nullptr) {
        const int L = plan_.num_layers;
        const int E = plan_.num_experts;
        for (int l = 0; l < L; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.full_gpu || st.capacity <= 0) continue;

            st.slots.clear();
            std::fill(st.slot_of_expert.begin(), st.slot_of_expert.end(), -1);
            std::fill(st.freq.begin(), st.freq.end(), 0.0);
            st.protected_count = 0;
            st.probationary_count = 0;

            if (seed_trace && seed_trace->num_layers() == L && seed_trace->num_experts() == E &&
                seed_trace->layer_total(l) > 0) {
                const auto probs = seed_trace->layer_probabilities(l);
                for (int e = 0; e < E; ++e) {
                    st.freq[static_cast<size_t>(e)] = probs[static_cast<size_t>(e)] * cfg_.prewarm_score_scale;
                }
            }

            if (l >= static_cast<int>(prewarm_plan.layer_experts.size())) continue;
            const auto& experts = prewarm_plan.layer_experts[static_cast<size_t>(l)];
            const int target_prot =
                (l < static_cast<int>(prewarm_plan.layer_protected_counts.size()))
                    ? std::min(prewarm_plan.layer_protected_counts[static_cast<size_t>(l)], st.protected_cap)
                    : st.protected_cap;

            for (size_t i = 0; i < experts.size() && static_cast<int>(st.slots.size()) < st.capacity; ++i) {
                const int e = experts[i];
                if (e < 0 || e >= E || st.slot_of_expert[static_cast<size_t>(e)] >= 0) continue;
                const bool in_prot = (cfg_.policy == EvictionPolicy::SLRU_LFU) &&
                                     (static_cast<int>(i) < target_prot) &&
                                     (st.protected_count < st.protected_cap);
                SlotEntry entry;
                entry.expert = e;
                entry.in_protected = in_prot;
                entry.last_used = ++global_clock_;
                entry.prob_hits = in_prot ? cfg_.promote_hits : 1;
                if (st.freq[static_cast<size_t>(e)] <= 0.0) {
                    // Fallback monotone seed if no seed_trace was supplied.
                    st.freq[static_cast<size_t>(e)] =
                        static_cast<double>(st.capacity - static_cast<int>(i)) + 1.0;
                }
                const int idx = static_cast<int>(st.slots.size());
                st.slots.push_back(entry);
                st.slot_of_expert[static_cast<size_t>(e)] = idx;
                if (in_prot) {
                    ++st.protected_count;
                } else {
                    ++st.probationary_count;
                }
            }
        }
    }

    /// Record an expert access at (layer, expert). Returns true on cache/GPU hit, false on miss.
    bool access(int layer, int expert) {
        if (layer < 0 || layer >= plan_.num_layers || expert < 0 || expert >= plan_.num_experts) {
            return false;
        }
        ++stats_.total_accesses;
        auto& st = layers_[static_cast<size_t>(layer)];
        if (st.full_gpu) {
            ++stats_.total_hits;
            return true;
        }
        ++stats_.offload_accesses;
        if (st.capacity <= 0) return false;

        ++global_clock_;
        if (cfg_.policy == EvictionPolicy::SLRU_LFU && cfg_.decay_interval > 0) {
            if (++accesses_since_decay_ >= cfg_.decay_interval) {
                decay_global_scores();
                accesses_since_decay_ = 0;
            }
        }

        if (cfg_.policy == EvictionPolicy::LRU) {
            return access_lru(st, expert);
        }
        return access_slru_lfu(st, expert);
    }

    size_t access_topk(int layer, const int* experts, int k) {
        size_t hits = 0;
        if (!experts) return 0;
        for (int i = 0; i < k; ++i) {
            if (access(layer, experts[i])) ++hits;
        }
        return hits;
    }

    size_t access_topk(int layer, const std::vector<int>& experts) {
        return access_topk(layer, experts.data(), static_cast<int>(experts.size()));
    }

    const CacheStats& stats() const { return stats_; }
    void reset_stats() { stats_ = CacheStats{}; }
    const PlacementPlan& plan() const { return plan_; }

    std::vector<int> resident_experts(int layer) const {
        std::vector<int> out;
        if (layer < 0 || layer >= plan_.num_layers) return out;
        const auto& st = layers_[static_cast<size_t>(layer)];
        out.reserve(st.slots.size());
        for (const auto& s : st.slots) out.push_back(s.expert);
        return out;
    }

    std::vector<int> protected_experts(int layer) const {
        std::vector<int> out;
        if (layer < 0 || layer >= plan_.num_layers) return out;
        const auto& st = layers_[static_cast<size_t>(layer)];
        for (const auto& s : st.slots) {
            if (s.in_protected) out.push_back(s.expert);
        }
        return out;
    }

private:
    struct SlotEntry {
        int expert = -1;
        bool in_protected = false;
        uint64_t last_used = 0;
        int prob_hits = 0;
    };

    struct LayerState {
        bool full_gpu = false;
        int capacity = 0;
        int protected_cap = 0;
        int probationary_cap = 0;
        int protected_count = 0;
        int probationary_count = 0;
        std::vector<SlotEntry> slots;
        std::vector<int> slot_of_expert;
        std::vector<double> freq;
    };

    void decay_global_scores() {
        const double factor = std::clamp(cfg_.decay_factor, 0.05, 0.99);
        for (auto& st : layers_) {
            if (st.full_gpu) continue;
            for (double& f : st.freq) f *= factor;
        }
    }

    bool access_lru(LayerState& st, int expert) {
        const int pos = st.slot_of_expert[static_cast<size_t>(expert)];
        if (pos >= 0) {
            st.slots[static_cast<size_t>(pos)].last_used = global_clock_;
            ++stats_.total_hits;
            ++stats_.offload_hits;
            return true;
        }
        if (static_cast<int>(st.slots.size()) < st.capacity) {
            const int idx = static_cast<int>(st.slots.size());
            st.slots.push_back(SlotEntry{expert, false, global_clock_, 1});
            st.slot_of_expert[static_cast<size_t>(expert)] = idx;
            return false;
        }
        // Evict strictly oldest last_used.
        int victim = 0;
        uint64_t oldest = st.slots[0].last_used;
        for (int i = 1; i < static_cast<int>(st.slots.size()); ++i) {
            if (st.slots[static_cast<size_t>(i)].last_used < oldest) {
                oldest = st.slots[static_cast<size_t>(i)].last_used;
                victim = i;
            }
        }
        const int old_expert = st.slots[static_cast<size_t>(victim)].expert;
        st.slot_of_expert[static_cast<size_t>(old_expert)] = -1;
        st.slots[static_cast<size_t>(victim)] = SlotEntry{expert, false, global_clock_, 1};
        st.slot_of_expert[static_cast<size_t>(expert)] = victim;
        ++stats_.evictions;
        return false;
    }

    static int find_weakest_in_segment(const LayerState& st, bool in_protected) {
        int victim = -1;
        double min_freq = std::numeric_limits<double>::infinity();
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < static_cast<int>(st.slots.size()); ++i) {
            const auto& e = st.slots[static_cast<size_t>(i)];
            if (e.in_protected != in_protected) continue;
            const double f = st.freq[static_cast<size_t>(e.expert)];
            if (victim < 0 || f < min_freq || (f == min_freq && e.last_used < oldest)) {
                victim = i;
                min_freq = f;
                oldest = e.last_used;
            }
        }
        return victim;
    }

    bool access_slru_lfu(LayerState& st, int expert) {
        st.freq[static_cast<size_t>(expert)] += 1.0;
        const double cand_freq = st.freq[static_cast<size_t>(expert)];

        const int pos = st.slot_of_expert[static_cast<size_t>(expert)];
        if (pos >= 0) {
            auto& entry = st.slots[static_cast<size_t>(pos)];
            entry.last_used = global_clock_;
            ++stats_.total_hits;
            ++stats_.offload_hits;

            if (!entry.in_protected && st.protected_cap > 0) {
                ++entry.prob_hits;
                if (entry.prob_hits >= cfg_.promote_hits) {
                    if (st.protected_count < st.protected_cap) {
                        entry.in_protected = true;
                        ++st.protected_count;
                        --st.probationary_count;
                        ++stats_.promotions;
                    } else {
                        const int weak_prot = find_weakest_in_segment(st, true);
                        if (weak_prot >= 0 &&
                            cand_freq >= st.freq[static_cast<size_t>(st.slots[static_cast<size_t>(weak_prot)].expert)]) {
                            // Demote weakest protected expert to probationary and promote `entry`.
                            st.slots[static_cast<size_t>(weak_prot)].in_protected = false;
                            st.slots[static_cast<size_t>(weak_prot)].prob_hits = 0;
                            entry.in_protected = true;
                            ++stats_.promotions;
                        }
                    }
                }
            }
            return true;
        }

        // Cache miss: fill free slot if available.
        if (static_cast<int>(st.slots.size()) < st.capacity) {
            const bool to_prot = (st.probationary_cap == 0) ||
                                 (st.probationary_count >= st.probationary_cap && st.protected_count < st.protected_cap);
            const int idx = static_cast<int>(st.slots.size());
            st.slots.push_back(SlotEntry{expert, to_prot, global_clock_, 1});
            st.slot_of_expert[static_cast<size_t>(expert)] = idx;
            if (to_prot) {
                ++st.protected_count;
            } else {
                ++st.probationary_count;
            }
            return false;
        }

        // Full cache: if a recurring expert tracked by global decayed-LFU has strictly outgrown
        // the weakest protected entry, admit it to protected and demote the weakest protected entry
        // (enables fast adaptation under distribution drift even when probationary_cap < top_k).
        if (st.protected_count > 0 && cand_freq >= static_cast<double>(cfg_.promote_hits)) {
            const int weak_prot = find_weakest_in_segment(st, true);
            if (weak_prot >= 0) {
                const double weak_prot_freq =
                    st.freq[static_cast<size_t>(st.slots[static_cast<size_t>(weak_prot)].expert)];
                if (cand_freq > weak_prot_freq + cfg_.admission_margin) {
                    if (st.probationary_count > 0) {
                        const int victim_prob = find_weakest_in_segment(st, false);
                        if (victim_prob >= 0) {
                            const int old_prob_expert = st.slots[static_cast<size_t>(victim_prob)].expert;
                            st.slot_of_expert[static_cast<size_t>(old_prob_expert)] = -1;
                            st.slots[static_cast<size_t>(weak_prot)].in_protected = false;
                            st.slots[static_cast<size_t>(weak_prot)].prob_hits = 0;
                            st.slots[static_cast<size_t>(victim_prob)] =
                                SlotEntry{expert, true, global_clock_, cfg_.promote_hits};
                            st.slot_of_expert[static_cast<size_t>(expert)] = victim_prob;
                            ++stats_.evictions;
                            ++stats_.promotions;
                            return false;
                        }
                    } else {
                        const int old_expert = st.slots[static_cast<size_t>(weak_prot)].expert;
                        st.slot_of_expert[static_cast<size_t>(old_expert)] = -1;
                        st.slots[static_cast<size_t>(weak_prot)] =
                            SlotEntry{expert, true, global_clock_, cfg_.promote_hits};
                        st.slot_of_expert[static_cast<size_t>(expert)] = weak_prot;
                        ++stats_.evictions;
                        return false;
                    }
                }
            }
        }

        // Otherwise protect the protected segment by only considering probationary victims
        // (or the single protected slot when capacity == 1) with an LFU admission guard.
        const bool target_prot = (st.probationary_count == 0);
        const int victim = find_weakest_in_segment(st, target_prot);
        if (victim < 0) return false;

        const int victim_expert = st.slots[static_cast<size_t>(victim)].expert;
        const double victim_freq = st.freq[static_cast<size_t>(victim_expert)];
        if (cand_freq < victim_freq + cfg_.admission_margin) {
            ++stats_.admission_rejections;
            return false;
        }

        st.slot_of_expert[static_cast<size_t>(victim_expert)] = -1;
        st.slots[static_cast<size_t>(victim)] = SlotEntry{expert, target_prot, global_clock_, 1};
        st.slot_of_expert[static_cast<size_t>(expert)] = victim;
        ++stats_.evictions;
        return false;
    }

    PlacementPlan plan_;
    CacheConfig cfg_;
    uint64_t global_clock_ = 0;
    uint64_t accesses_since_decay_ = 0;
    CacheStats stats_;
    std::vector<LayerState> layers_;
};

}  // namespace strata::haru

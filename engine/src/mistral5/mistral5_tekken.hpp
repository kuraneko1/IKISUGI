#pragma once

#include "mistral5_safetensors.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::mistral5 {

class TekkenTokenizer {
    int num_special_ = 1000;
    int vocab_size_ = 262144;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_rank_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    int32_t byte_to_id_[256] = {};

    static std::string b64_decode(const std::string& in) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        };
        std::string out;
        out.reserve((in.size() * 3) / 4);
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            int8_t d = T[c];
            if (d == -1) {
                if (c == '=') break;
                continue;
            }
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // Standard BPE merge on a single byte chunk using Tekken rank table.
    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        // Fast exact match
        auto it = bytes_to_rank_.find(chunk);
        if (it != bytes_to_rank_.end()) {
            out.push_back(it->second + num_special_);
            return;
        }
        struct Part {
            size_t pos;
            size_t len;
        };
        std::vector<Part> parts;
        parts.reserve(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i) parts.push_back({i, 1});

        while (parts.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                std::string cand(chunk.data() + parts[i].pos, parts[i].len + parts[i + 1].len);
                auto f = bytes_to_rank_.find(cand);
                if (f != bytes_to_rank_.end() && f->second < best_rank) {
                    best_rank = f->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            parts[best_idx].len += parts[best_idx + 1].len;
            parts.erase(parts.begin() + (ptrdiff_t)(best_idx + 1));
        }
        for (const auto& pt : parts) {
            std::string s(chunk.data() + pt.pos, pt.len);
            auto f = bytes_to_rank_.find(s);
            if (f != bytes_to_rank_.end()) {
                out.push_back(f->second + num_special_);
            } else {
                for (unsigned char b : s) out.push_back(byte_to_id_[b]);
            }
        }
    }

public:
    bool load_from_json(const JsonVal& root) {
        if (root.has("config")) {
            num_special_ = root["config"]["default_num_special_tokens"].as_int(1000);
            vocab_size_ = root["config"]["default_vocab_size"].as_int(262144);
        }
        id_to_bytes_.assign((size_t)vocab_size_, "");
        bytes_to_rank_.clear();
        bytes_to_rank_.reserve((size_t)vocab_size_);
        special_to_id_.clear();

        if (root.has("special_tokens")) {
            for (const auto& sp : root["special_tokens"].arr) {
                int rank = sp["rank"].as_int(-1);
                std::string tok = sp["token_str"].as_str();
                if (rank >= 0 && rank < num_special_) {
                    id_to_bytes_[(size_t)rank] = tok;
                    if (!tok.empty()) special_to_id_[tok] = rank;
                }
            }
        }
        if (root.has("vocab")) {
            for (const auto& v : root["vocab"].arr) {
                int rank = v["rank"].as_int(-1);
                int id = rank + num_special_;
                if (rank < 0 || id >= vocab_size_) continue;
                std::string raw = b64_decode(v["token_bytes"].as_str());
                id_to_bytes_[(size_t)id] = raw;
                if (bytes_to_rank_.find(raw) == bytes_to_rank_.end()) {
                    bytes_to_rank_.emplace(raw, rank);
                }
                if (raw.size() == 1) {
                    byte_to_id_[(unsigned char)raw[0]] = id;
                }
            }
        }
        return true;
    }

    bool load(const std::string& tekken_path, std::string& err) {
        JsonVal root;
        if (!parse_json_file(tekken_path, root, err)) return false;
        return load_from_json(root);
    }

    bool load_from_string(const std::string& json_str, std::string& err) {
        JsonVal root;
        if (!parse_json_string(json_str, root)) { err = "failed to parse tekken_json from GGUF"; return false; }
        return load_from_json(root);
    }

    int32_t bos_id() const { return 1; }
    int32_t eos_id() const { return 2; }
    int vocab_size() const { return vocab_size_; }

    // Pre-tokenize text into word/punctuation/whitespace chunks and apply BPE.
    // Handles special tokens like [INST], [/INST], <s>, </s> verbatim.
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const {
        std::vector<int32_t> ids;
        if (add_bos) ids.push_back(bos_id());

        // Split on special tokens first (longest match at current pos).
        size_t pos = 0;
        std::string buf;
        auto flush_buf = [&]() {
            if (buf.empty()) return;
            // Simple whitespace/word splitter close to Tekken's regex for ASCII/UTF-8 text
            size_t i = 0;
            while (i < buf.size()) {
                size_t start = i;
                unsigned char c = (unsigned char)buf[i];
                if (c == '\r' || c == '\n') {
                    while (i < buf.size() && (buf[i] == '\r' || buf[i] == '\n')) ++i;
                } else if (c == ' ' || c == '\t') {
                    ++i;
                    // Attach following word (standard GPT2/Tekken leading-space word merge)
                    if (i < buf.size() && (unsigned char)buf[i] > 0x20) {
                        bool is_alnum = std::isalnum((unsigned char)buf[i]) || (unsigned char)buf[i] >= 0x80;
                        if (is_alnum) {
                            while (i < buf.size() && (std::isalnum((unsigned char)buf[i]) || (unsigned char)buf[i] >= 0x80)) ++i;
                        } else {
                            while (i < buf.size() && (unsigned char)buf[i] > 0x20 && !std::isalnum((unsigned char)buf[i]) && (unsigned char)buf[i] < 0x80) ++i;
                        }
                    } else {
                        while (i < buf.size() && (buf[i] == ' ' || buf[i] == '\t')) ++i;
                    }
                } else if (std::isdigit(c)) {
                    // Tekken pre-tokenization regex (\p{N}) splits numbers into single digits.
                    ++i;
                } else if (std::isalpha(c) || c >= 0x80) {
                    while (i < buf.size() && (std::isalpha((unsigned char)buf[i]) || (unsigned char)buf[i] >= 0x80)) ++i;
                } else {
                    while (i < buf.size() && (unsigned char)buf[i] > 0x20 && !std::isalnum((unsigned char)buf[i]) && (unsigned char)buf[i] < 0x80) ++i;
                }
                bpe_encode_chunk(buf.substr(start, i - start), ids);
            }
            buf.clear();
        };

        while (pos < text.size()) {
            bool matched_sp = false;
            if (text[pos] == '[' || text[pos] == '<') {
                // Check common control tokens
                for (const auto& kv : special_to_id_) {
                    const std::string& sp = kv.first;
                    if (sp.size() >= 3 && pos + sp.size() <= text.size() &&
                        std::memcmp(text.data() + pos, sp.data(), sp.size()) == 0) {
                        flush_buf();
                        ids.push_back(kv.second);
                        pos += sp.size();
                        matched_sp = true;
                        break;
                    }
                }
            }
            if (!matched_sp) {
                buf.push_back(text[pos++]);
            }
        }
        flush_buf();
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= (int32_t)id_to_bytes_.size()) return "";
        return id_to_bytes_[(size_t)id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }
};

} // namespace strata::mistral5

#pragma once

#include "mistral5_safetensors.hpp"
#include "mistral5_unicode.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::mistral5 {

class TekkenTokenizer {
    int num_special_ = 1000;
    int vocab_size_ = 262144;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_rank_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_sorted_;
    int32_t byte_to_id_[256];

    struct CpInfo {
        uint32_t cp;
        uint16_t flags;
        size_t off;
    };

    static uint16_t unicode_flags(uint32_t cp) {
        if (cp < 128u) {
            static const uint16_t kAsciiFlags[128] = {
                /* 0x00..0x08 */ 0,0,0,0,0,0,0,0,0,
                /* 0x09..0x0D \t \n \v \f \r */ 0x100,0x100,0x100,0x100,0x100,
                /* 0x0E..0x1F */ 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                /* 0x20 space */ 0x100,
                /* 0x21..0x2F !..\/ */ 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                /* 0x30..0x39 0..9 */ 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
                /* 0x3A..0x40 :..@ */ 0,0,0,0,0,0,0,
                /* 0x41..0x5A A..Z */ 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03,
                /* 0x5B..0x60 [..` */ 0,0,0,0,0,0,
                /* 0x61..0x7A a..z */ 0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,0x21,
                /* 0x7B..0x7F {..DEL */ 0,0,0,0,0
            };
            return kAsciiFlags[cp];
        }
        size_t lo = 0, hi = kUnicodeRangesCount;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            const auto& r = kUnicodeRanges[mid];
            if (cp < r.start) hi = mid;
            else if (cp > r.end) lo = mid + 1;
            else return r.flags;
        }
        return 0;
    }

    static void decode_codepoints(const std::string& s, std::vector<CpInfo>& out) {
        out.clear();
        out.reserve(s.size());
        const size_t len = s.size();
        size_t i = 0;
        while (i < len) {
            const unsigned char c = (unsigned char)s[i];
            uint32_t cp = c;
            size_t n = 1;
            if (c < 0x80) {
                n = 1;
            } else if (c >= 0xC2 && c <= 0xDF && i + 1 < len &&
                       ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
                cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
                n = 2;
            } else if (c >= 0xE0 && c <= 0xEF && i + 2 < len &&
                       ((unsigned char)s[i + 1] & 0xC0) == 0x80 &&
                       ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
                uint32_t v = ((uint32_t)(c & 0x0F) << 12) |
                             ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                             ((unsigned char)s[i + 2] & 0x3F);
                if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) { cp = v; n = 3; }
            } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < len &&
                       ((unsigned char)s[i + 1] & 0xC0) == 0x80 &&
                       ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
                       ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
                uint32_t v = ((uint32_t)(c & 0x07) << 18) |
                             ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                             ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) |
                             ((unsigned char)s[i + 3] & 0x3F);
                if (v >= 0x10000 && v <= 0x10FFFF) { cp = v; n = 4; }
            }
            out.push_back({cp, n > 1 ? unicode_flags(cp) : (c < 0x80 ? unicode_flags(cp) : (uint16_t)0), i});
            i += n;
        }
    }

    // Exact Tekken v15 / tiktoken-style pre-tokenization pattern:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    // |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
    // | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::string_view> pretokenize_chunks(const std::string& buf) const {
        std::vector<std::string_view> chunks;
        std::vector<CpInfo> cps;
        decode_codepoints(buf, cps);
        const size_t n = cps.size();
        if (n == 0) return chunks;
        chunks.reserve(n / 4 + 8);
        auto fl = [&](size_t i) -> uint16_t { return cps[i].flags; };
        auto is_space = [&](size_t i) { return (fl(i) & 0x100u) != 0; };
        auto not_lno_opt = [&](size_t i) {
            uint32_t c = cps[i].cp;
            return c != '\r' && c != '\n' && (fl(i) & 0x81u) == 0;
        };
        auto try_alt1 = [&](size_t q) -> size_t {
            if (q >= n) return 0;
            size_t r = q;
            while (r < n && (fl(r) & 0x5Eu)) ++r; // Lu Lt Lm Lo M
            for (size_t k = r + 1; k-- > q;) {
                if (k < n && (fl(k) & 0x78u)) { // Ll Lm Lo M
                    size_t e = k;
                    while (e < n && (fl(e) & 0x78u)) ++e;
                    return e;
                }
            }
            return 0;
        };
        auto try_alt2 = [&](size_t q) -> size_t {
            if (q >= n) return 0;
            size_t r = q;
            while (r < n && (fl(r) & 0x5Eu)) ++r;
            if (r == q) return 0;
            size_t e = r;
            while (e < n && (fl(e) & 0x78u)) ++e;
            return e;
        };
        auto try_alt5 = [&](size_t q) -> size_t {
            if (q >= n) return 0;
            size_t r = q;
            while (r < n && !(fl(r) & 0x100u) && !(fl(r) & 0x81u)) ++r;
            if (r == q) return 0;
            while (r < n && (cps[r].cp == '\r' || cps[r].cp == '\n' || cps[r].cp == '/')) ++r;
            return r;
        };

        size_t p = 0;
        while (p < n) {
            size_t end = 0;
            // 1. ...upper* lower+
            if (not_lno_opt(p)) { end = try_alt1(p + 1); if (end) goto matched; }
            end = try_alt1(p); if (end) goto matched;
            // 2. ...upper+ lower*
            if (not_lno_opt(p)) { end = try_alt2(p + 1); if (end) goto matched; }
            end = try_alt2(p); if (end) goto matched;
            // 3/4. numbers grouped from the right in 1-3 digits
            if (fl(p) & 0x80u) {
                size_t r = p;
                while (r < n && (fl(r) & 0x80u)) ++r;
                size_t take = (r - p) % 3;
                if (take == 0) take = 3;
                end = p + take;
                goto matched;
            }
            // 5. optional leading ASCII space + punctuation/symbol run + CR/LF/slash tail
            if (cps[p].cp == ' ') { end = try_alt5(p + 1); if (end) goto matched; }
            end = try_alt5(p); if (end) goto matched;
            // 6. whitespace prefix through the last newline
            if (is_space(p)) {
                size_t r = p;
                while (r < n && is_space(r)) ++r;
                for (size_t k = r; k > p; --k) {
                    if (cps[k - 1].cp == '\r' || cps[k - 1].cp == '\n') {
                        end = k;
                        goto matched;
                    }
                }
            }
            // 7. whitespace run leaving the final whitespace char when followed by non-space
            if (is_space(p)) {
                size_t r = p;
                while (r < n && is_space(r)) ++r;
                if (r == n || r - p >= 2) {
                    end = (r == n) ? r : (r - 1);
                    goto matched;
                }
            }
            // 8. remaining whitespace
            if (is_space(p)) {
                size_t r = p;
                while (r < n && is_space(r)) ++r;
                end = r;
                goto matched;
            }
            end = p + 1; // safety fallback (should be unreachable)
        matched:
            if (end <= p) end = p + 1;
            const size_t b0 = cps[p].off;
            const size_t b1 = (end < n) ? cps[end].off : buf.size();
            chunks.emplace_back(buf.data() + b0, b1 - b0);
            p = end;
        }
        return chunks;
    }

    void pretokenize_encode(const std::string& buf, std::vector<int32_t>& ids) const {
        std::string scratch;
        scratch.reserve(64);
        for (std::string_view chunk : pretokenize_chunks(buf)) bpe_encode_chunk(chunk, ids, scratch);
    }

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
        uint32_t val = 0;
        int valb = -8;
        for (unsigned char c : in) {
            int8_t d = T[c];
            if (d == -1) {
                if (c == '=') break;
                continue;
            }
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // Standard BPE merge on a single byte chunk using Tekken rank table.
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out, std::string& cand) const {
        if (chunk.empty()) return;
        // Fast exact match
        cand.assign(chunk.data(), chunk.size());
        auto it = bytes_to_rank_.find(cand);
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
                cand.assign(chunk.data() + parts[i].pos, parts[i].len + parts[i + 1].len);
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
            cand.assign(chunk.data() + pt.pos, pt.len);
            auto f = bytes_to_rank_.find(cand);
            if (f != bytes_to_rank_.end()) {
                out.push_back(f->second + num_special_);
            } else {
                for (unsigned char b : cand) {
                    if (byte_to_id_[b] < 0) {
                        throw std::runtime_error("tekken tokenizer: byte is not mapped to a token");
                    }
                    out.push_back(byte_to_id_[b]);
                }
            }
        }
    }

    static constexpr int kMaxVocabSize = 1 << 20;

    static bool read_config_int(const JsonVal& cfg, const char* key, int def, int& out) {
        if (!cfg.has(key)) { out = def; return true; }
        const JsonVal& v = cfg[key];
        if (v.type != JsonVal::J_NUM || !(v.num >= 0.0) ||
            !(v.num <= (double)std::numeric_limits<int>::max())) return false;
        int iv = (int)v.num;
        if ((double)iv != v.num) return false;
        out = iv;
        return true;
    }

public:
    TekkenTokenizer() {
        for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;
    }

    bool load_from_json(const JsonVal& root, std::string& err) {
        if (root.type != JsonVal::J_OBJ) {
            err = "tekken.json: root must be a JSON object";
            return false;
        }
        if (!root.has("vocab") || root["vocab"].type != JsonVal::J_ARR) {
            err = "tekken.json: missing vocab array";
            return false;
        }
        if (!root.has("special_tokens") || root["special_tokens"].type != JsonVal::J_ARR ||
            root["special_tokens"].arr.empty()) {
            err = "tekken.json: missing special_tokens array";
            return false;
        }
        int num_special = 1000;
        int vocab_size = 262144;
        if (root.has("config")) {
            const JsonVal& cfg = root["config"];
            if (cfg.type != JsonVal::J_OBJ) {
                err = "tekken.json: config must be an object";
                return false;
            }
            if (!read_config_int(cfg, "default_num_special_tokens", 1000, num_special)) {
                err = "tekken.json: invalid config.default_num_special_tokens";
                return false;
            }
            if (!read_config_int(cfg, "default_vocab_size", 262144, vocab_size)) {
                err = "tekken.json: invalid config.default_vocab_size";
                return false;
            }
        }
        if (num_special < 0 || vocab_size <= 0 || num_special > vocab_size ||
            vocab_size > kMaxVocabSize) {
            err = "tekken.json: invalid tokenizer vocab metadata (num_special=" +
                  std::to_string(num_special) + ", vocab_size=" + std::to_string(vocab_size) + ")";
            return false;
        }
        num_special_ = num_special;
        vocab_size_ = vocab_size;
        id_to_bytes_.assign((size_t)vocab_size_, "");
        bytes_to_rank_.clear();
        bytes_to_rank_.reserve((size_t)vocab_size_);
        special_to_id_.clear();
        specials_sorted_.clear();
        for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

        std::vector<uint8_t> special_seen((size_t)num_special_, 0);
        for (const auto& sp : root["special_tokens"].arr) {
            if (sp.type != JsonVal::J_OBJ || !sp.has("rank") || sp["rank"].type != JsonVal::J_NUM ||
                !(sp["rank"].num >= 0.0) ||
                !(sp["rank"].num <= (double)std::numeric_limits<int>::max()) ||
                sp["rank"].num != (double)(int)sp["rank"].num) {
                err = "tekken.json: invalid special token entry";
                return false;
            }
            int rank = (int)sp["rank"].num;
            if (rank >= num_special_) {
                err = "tekken.json: special token rank out of range";
                return false;
            }
            if (special_seen[(size_t)rank]) {
                err = "tekken.json: duplicate special token rank " + std::to_string(rank);
                return false;
            }
            if (!sp.has("token_str") || sp["token_str"].type != JsonVal::J_STR) {
                err = "tekken.json: special token missing token_str";
                return false;
            }
            special_seen[(size_t)rank] = 1;
            std::string tok = sp["token_str"].str;
            id_to_bytes_[(size_t)rank] = tok;
            if (!tok.empty()) special_to_id_[tok] = rank;
        }
        auto bos_it = special_to_id_.find("<s>");
        auto eos_it = special_to_id_.find("</s>");
        if (bos_it == special_to_id_.end() || eos_it == special_to_id_.end()) {
            err = "tekken.json: missing <s> or </s> special token";
            return false;
        }
        bos_id_ = bos_it->second;
        eos_id_ = eos_it->second;

        std::vector<uint8_t> vocab_seen((size_t)vocab_size_, 0);
        for (const auto& v : root["vocab"].arr) {
            if (v.type != JsonVal::J_OBJ || !v.has("rank") || v["rank"].type != JsonVal::J_NUM ||
                !(v["rank"].num >= 0.0) ||
                !(v["rank"].num <= (double)std::numeric_limits<int>::max()) ||
                v["rank"].num != (double)(int)v["rank"].num) {
                err = "tekken.json: invalid vocab entry";
                return false;
            }
            int rank = (int)v["rank"].num;
            long long id = (long long)rank + (long long)num_special_;
            if (id < 0 || id >= vocab_size_) {
                err = "tekken.json: vocab rank out of range";
                return false;
            }
            if (vocab_seen[(size_t)id]) {
                err = "tekken.json: duplicate vocab rank " + std::to_string(rank);
                return false;
            }
            if (!v.has("token_bytes") || v["token_bytes"].type != JsonVal::J_STR) {
                err = "tekken.json: vocab entry missing token_bytes";
                return false;
            }
            vocab_seen[(size_t)id] = 1;
            std::string raw = b64_decode(v["token_bytes"].str);
            id_to_bytes_[(size_t)id] = raw;
            if (bytes_to_rank_.find(raw) == bytes_to_rank_.end()) {
                bytes_to_rank_.emplace(raw, rank);
            }
            if (raw.size() == 1) {
                byte_to_id_[(unsigned char)raw[0]] = (int32_t)id;
            }
        }
        for (int b = 0; b < 256; ++b) {
            if (byte_to_id_[b] < 0) {
                char hex[16];
                std::snprintf(hex, sizeof(hex), "0x%02x", b);
                err = std::string("tekken.json: vocab does not cover byte ") + hex;
                return false;
            }
        }
        for (const auto& kv : special_to_id_) specials_sorted_.emplace_back(kv.first, kv.second);
        std::sort(specials_sorted_.begin(), specials_sorted_.end(),
                  [](const auto& a, const auto& b) {
                      if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                      return a.first < b.first;
                  });
        return true;
    }

    bool load(const std::string& tekken_path, std::string& err) {
        JsonVal root;
        if (!parse_json_file(tekken_path, root, err)) return false;
        return load_from_json(root, err);
    }

    bool load_from_string(const std::string& json_str, std::string& err) {
        JsonVal root;
        if (!parse_json_string(json_str, root)) { err = "failed to parse tekken_json from GGUF"; return false; }
        return load_from_json(root, err);
    }

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int vocab_size() const { return vocab_size_; }
    std::vector<std::string> pretokenize(const std::string& text) const {
        auto views = pretokenize_chunks(text);
        std::vector<std::string> out;
        out.reserve(views.size());
        for (auto sv : views) out.emplace_back(sv.data(), sv.size());
        return out;
    }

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
            pretokenize_encode(buf, ids);
            buf.clear();
        };

        while (pos < text.size()) {
            bool matched_sp = false;
            if (text[pos] == '[' || text[pos] == '<') {
                // Longest-match control tokens.
                for (const auto& kv : specials_sorted_) {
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

// src/haru/bpe_tokenizer.cpp - Fast zero-dependency HuggingFace tokenizer.json BPE loader & encoder.
#include "strata/haru/bpe_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace strata::haru {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Fast streaming cursor over tokenizer.json (avoids allocating a 500k-node JSON DOM tree)
struct FastJson {
    const char* s;
    size_t n;
    size_t p = 0;

    void ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }

    bool read_string(std::string& out) {
        ws();
        if (p >= n || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                char e = s[p++];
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
                        if (p + 4 > n) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else return false;
                        }
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            for (int i = 0; i < 4; ++i) {
                                char h = s[p++];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (h - 'A' + 10);
                                else return false;
                            }
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        out += cp_to_utf8(cp);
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

    bool read_int(int& out) {
        ws();
        if (p >= n) return false;
        char* endp = nullptr;
        long v = std::strtol(s + p, &endp, 10);
        if (!endp || endp == s + p) return false;
        out = static_cast<int>(v);
        p = static_cast<size_t>(endp - s);
        return true;
    }

    bool skip_value() {
        ws();
        if (p >= n) return false;
        char c = s[p];
        if (c == '"') {
            std::string tmp;
            return read_string(tmp);
        }
        if (c == '{') {
            ++p;
            ws();
            if (p < n && s[p] == '}') { ++p; return true; }
            std::string k;
            while (p < n) {
                if (!read_string(k)) return false;
                ws();
                if (p >= n || s[p] != ':') return false;
                ++p;
                if (!skip_value()) return false;
                ws();
                if (p < n && s[p] == '}') { ++p; return true; }
                if (p >= n || s[p] != ',') return false;
                ++p;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            ws();
            if (p < n && s[p] == ']') { ++p; return true; }
            while (p < n) {
                if (!skip_value()) return false;
                ws();
                if (p < n && s[p] == ']') { ++p; return true; }
                if (p >= n || s[p] != ',') return false;
                ++p;
            }
            return false;
        }
        // number / bool / null
        while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\t' && s[p] != '\r' &&
               s[p] != '\n')
            ++p;
        return true;
    }
};

}  // namespace

void BpeTokenizer::init_byte_tables() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + extra++);
        }
    }
    utf8_to_byte_.clear();
    for (size_t i = 0; i < 256; ++i) {
        std::string u = cp_to_utf8(static_cast<uint32_t>(cs[i]));
        byte_to_utf8_[bs[i]] = u;
        utf8_to_byte_[u] = static_cast<uint8_t>(bs[i]);
    }
}

bool BpeTokenizer::load(const std::string& tokenizer_json_path, std::string& err) {
    init_byte_tables();
    piece_to_id_.clear();
    id_to_piece_.clear();
    merge_rank_.clear();
    special_tokens_.clear();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) {
        err = "cannot open tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    FastJson fj{buf.data(), buf.size(), 0};
    fj.ws();
    if (fj.p >= fj.n || fj.s[fj.p] != '{') {
        err = "invalid tokenizer.json";
        return false;
    }
    ++fj.p;

    int max_id = -1;
    std::vector<std::pair<int, std::string>> all_entries;
    all_entries.reserve(260000);

    std::string key;
    while (fj.p < fj.n) {
        fj.ws();
        if (fj.s[fj.p] == '}') { ++fj.p; break; }
        if (!fj.read_string(key)) { err = "bad top key in tokenizer.json"; return false; }
        fj.ws();
        if (fj.p >= fj.n || fj.s[fj.p] != ':') { err = "expected ':'"; return false; }
        ++fj.p;

        if (key == "added_tokens") {
            fj.ws();
            if (fj.p >= fj.n || fj.s[fj.p] != '[') { err = "expected '[' for added_tokens"; return false; }
            ++fj.p;
            while (fj.p < fj.n) {
                fj.ws();
                if (fj.s[fj.p] == ']') { ++fj.p; break; }
                if (fj.s[fj.p] != '{') { err = "expected '{' in added_tokens"; return false; }
                ++fj.p;
                int tid = -1;
                std::string content;
                std::string ak;
                while (fj.p < fj.n) {
                    fj.ws();
                    if (fj.s[fj.p] == '}') { ++fj.p; break; }
                    if (!fj.read_string(ak)) return false;
                    fj.ws(); ++fj.p;  // ':'
                    if (ak == "id") fj.read_int(tid);
                    else if (ak == "content") fj.read_string(content);
                    else fj.skip_value();
                    fj.ws();
                    if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
                }
                if (tid >= 0 && !content.empty()) {
                    special_tokens_.emplace_back(content, tid);
                    all_entries.emplace_back(tid, content);
                    if (tid > max_id) max_id = tid;
                }
                fj.ws();
                if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
            }
        } else if (key == "model") {
            fj.ws();
            if (fj.p >= fj.n || fj.s[fj.p] != '{') { err = "expected '{' for model"; return false; }
            ++fj.p;
            std::string mk;
            while (fj.p < fj.n) {
                fj.ws();
                if (fj.s[fj.p] == '}') { ++fj.p; break; }
                if (!fj.read_string(mk)) return false;
                fj.ws(); ++fj.p;  // ':'
                if (mk == "vocab") {
                    fj.ws();
                    if (fj.p >= fj.n || fj.s[fj.p] != '{') return false;
                    ++fj.p;
                    std::string piece;
                    while (fj.p < fj.n) {
                        fj.ws();
                        if (fj.s[fj.p] == '}') { ++fj.p; break; }
                        if (!fj.read_string(piece)) return false;
                        fj.ws(); ++fj.p;  // ':'
                        int tid = -1;
                        if (!fj.read_int(tid)) return false;
                        piece_to_id_[piece] = tid;
                        all_entries.emplace_back(tid, piece);
                        if (tid > max_id) max_id = tid;
                        fj.ws();
                        if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
                    }
                } else if (mk == "merges") {
                    fj.ws();
                    if (fj.p >= fj.n || fj.s[fj.p] != '[') return false;
                    ++fj.p;
                    merge_rank_.reserve(260000);
                    int rank = 0;
                    std::string m, m2;
                    while (fj.p < fj.n) {
                        fj.ws();
                        if (fj.s[fj.p] == ']') { ++fj.p; break; }
                        if (fj.s[fj.p] == '"') {
                            if (!fj.read_string(m)) return false;
                            merge_rank_[m] = rank++;
                        } else if (fj.s[fj.p] == '[') {
                            ++fj.p;
                            if (!fj.read_string(m)) return false;
                            fj.ws(); if (fj.s[fj.p] == ',') ++fj.p;
                            if (!fj.read_string(m2)) return false;
                            fj.ws(); if (fj.s[fj.p] == ']') ++fj.p;
                            merge_rank_[m + " " + m2] = rank++;
                        } else {
                            fj.skip_value();
                        }
                        fj.ws();
                        if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
                    }
                } else {
                    fj.skip_value();
                }
                fj.ws();
                if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
            }
        } else {
            fj.skip_value();
        }
        fj.ws();
        if (fj.p < fj.n && fj.s[fj.p] == ',') ++fj.p;
    }

    if (max_id < 0) {
        err = "empty vocab in tokenizer.json";
        return false;
    }
    id_to_piece_.resize(static_cast<size_t>(max_id) + 1);
    for (const auto& [tid, piece] : all_entries) {
        if (tid >= 0 && static_cast<size_t>(tid) < id_to_piece_.size()) {
            id_to_piece_[static_cast<size_t>(tid)] = piece;
        }
    }
    for (const auto& [content, tid] : special_tokens_) {
        piece_to_id_[content] = tid;
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return true;
}

std::vector<int> BpeTokenizer::encode_chunk(const std::string& chunk) const {
    if (chunk.empty()) return {};
    std::vector<std::string> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) syms.push_back(byte_to_utf8_[b]);

    while (syms.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_idx = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_rank_.find(syms[i] + " " + syms[i + 1]);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        const std::string a = syms[best_idx];
        const std::string b = syms[best_idx + 1];
        const std::string ab = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(ab);
                i += 2;
            } else {
                next.push_back(std::move(syms[i]));
                ++i;
            }
        }
        syms = std::move(next);
    }

    std::vector<int> ids;
    ids.reserve(syms.size());
    for (const auto& sym : syms) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) ids.push_back(it->second);
    }
    return ids;
}

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t pos = 0;
    const size_t n = text.size();

    auto flush_plain = [&](size_t start, size_t end) {
        // Simple whitespace/newline/punctuation boundary pre-split (matches GPT-2/Qwen2 byte-BPE behavior)
        size_t cur = start;
        while (cur < end) {
            size_t next = cur + 1;
            const unsigned char c0 = static_cast<unsigned char>(text[cur]);
            if (c0 == '\n' || c0 == '\r') {
                while (next < end && (text[next] == '\n' || text[next] == '\r')) ++next;
            } else if (c0 == ' ') {
                // Attach leading space to following word if ASCII letter/digit/non-ASCII
                if (next < end && text[next] != ' ' && text[next] != '\n' && text[next] != '\r') {
                    const unsigned char c1 = static_cast<unsigned char>(text[next]);
                    if (std::isalpha(c1) || c1 >= 0x80) {
                        ++next;
                        while (next < end) {
                            unsigned char cc = static_cast<unsigned char>(text[next]);
                            if (std::isalpha(cc) || cc >= 0x80) ++next;
                            else break;
                        }
                    } else if (std::isdigit(c1)) {
                        ++next;  // Qwen2 splits single digits
                    } else {
                        ++next;
                    }
                } else {
                    while (next < end && text[next] == ' ') ++next;
                }
            } else if (std::isalpha(c0) || c0 >= 0x80) {
                while (next < end) {
                    unsigned char cc = static_cast<unsigned char>(text[next]);
                    if (std::isalpha(cc) || cc >= 0x80) ++next;
                    else break;
                }
            } else if (std::isdigit(c0)) {
                // Qwen2 pre-tokenizer keeps single digits separate
            }
            auto ids = encode_chunk(text.substr(cur, next - cur));
            out.insert(out.end(), ids.begin(), ids.end());
            cur = next;
        }
    };

    size_t plain_start = 0;
    while (pos < n) {
        int matched_id = -1;
        size_t matched_len = 0;
        for (const auto& [st, sid] : special_tokens_) {
            if (pos + st.size() <= n && text.compare(pos, st.size(), st) == 0) {
                matched_id = sid;
                matched_len = st.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) flush_plain(plain_start, pos);
            out.push_back(matched_id);
            pos += matched_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (n > plain_start) flush_plain(plain_start, n);
    return out;
}

std::vector<int> BpeTokenizer::encode_system_prompt(const std::string& system_prompt) const {
    if (system_prompt.empty()) return {};
    return encode("<|im_start|>system\n" + system_prompt + "<|im_end|>\n");
}

std::string BpeTokenizer::decode_token_bytes(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return {};
    const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
    if (piece.empty()) return {};
    // Special tokens return verbatim
    for (const auto& [st, sid] : special_tokens_) {
        if (sid == id) return st;
    }
    std::string bytes;
    bytes.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        const uint8_t c = static_cast<uint8_t>(piece[i]);
        size_t len = 1;
        if ((c & 0x80u) == 0) len = 1;
        else if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        if (i + len > piece.size()) len = piece.size() - i;
        auto it = utf8_to_byte_.find(piece.substr(i, len));
        if (it != utf8_to_byte_.end()) bytes.push_back(static_cast<char>(it->second));
        else bytes.append(piece, i, len);
        i += len;
    }
    return bytes;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token_bytes(id);
    return out;
}

}  // namespace strata::haru

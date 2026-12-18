#pragma once

#include "mistral5_safetensors.hpp"
#include "mistral5_unicode.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::mistral5 {

class TekkenTokenizer {
    struct StringViewHash {
        size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };
    using SvIdMap = std::unordered_map<std::string_view, int32_t, StringViewHash>;

    int num_special_ = 1000;
    int vocab_size_ = 262144;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    // Single flat arena owns every token byte string. Views below must stay valid for
    // the lifetime of the loaded tokenizer; load_from_json reserves the exact upper
    // bound up front so the arena never reallocates while views are inserted.
    std::vector<char> arena_;
    std::vector<std::string_view> id_to_bytes_;
    SvIdMap bytes_to_rank_;
    SvIdMap special_to_id_;
    struct SpecialTrieNode {
        std::vector<std::pair<unsigned char, int32_t>> edges;
        int32_t token_id = -1;
    };
    std::vector<SpecialTrieNode> special_trie_;
    int32_t byte_to_id_[256];

    struct CpInfo {
        uint32_t cp;
        uint16_t flags;
        size_t off;
    };

    struct BpeNode {
        uint32_t len = 1;
        int32_t prev = -1;
        int32_t next = -1;
        uint32_t ver = 0;
        bool active = true;
    };

    struct BpeHeapEntry {
        int32_t rank;
        int32_t left;
        int32_t right;
        uint32_t left_ver;
        uint32_t right_ver;
    };

    struct BpeHeapCmp {
        bool operator()(const BpeHeapEntry& a, const BpeHeapEntry& b) const {
            if (a.rank != b.rank) return a.rank > b.rank;
            return a.left > b.left;
        }
    };

    // Per-encode() scratch storage (kept local for thread safety) reused across
    // pretokenization chunks and special-token splits.
    struct EncodeScratch {
        std::vector<CpInfo> cps;
        std::vector<std::string_view> chunks;
        std::vector<BpeNode> nodes;
        std::vector<BpeHeapEntry> heap;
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
    void pretokenize_chunks(const std::string& buf,
                            std::vector<std::string_view>& chunks,
                            std::vector<CpInfo>& cps) const {
        chunks.clear();
        decode_codepoints(buf, cps);
        const size_t n = cps.size();
        if (n == 0) return;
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
    }

    void pretokenize_encode(const std::string& buf, std::vector<int32_t>& ids, EncodeScratch& scratch) const {
        pretokenize_chunks(buf, scratch.chunks, scratch.cps);
        for (std::string_view chunk : scratch.chunks) bpe_encode_chunk(chunk, ids, scratch);
    }

    static const int8_t* b64_table() {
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
        return T;
    }

    static void b64_decode_append(std::string_view in, std::vector<char>& out) {
        const int8_t* T = b64_table();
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
    }

    // Standard BPE merge on a single byte chunk using Tekken rank table.
    // Adjacent pairs live in a linked list and a min-heap keyed by (rank, left
    // byte offset), which reproduces the original "lowest rank, leftmost pair"
    // merge order in O(n log n) without substring allocations.
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out,
                          EncodeScratch& scratch) const {
        if (chunk.empty()) return;
        // Fast exact match
        if (auto it = bytes_to_rank_.find(chunk); it != bytes_to_rank_.end()) {
            out.push_back(it->second + num_special_);
            return;
        }
        const size_t n = chunk.size();
        auto& nodes = scratch.nodes;
        nodes.resize(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i].len = 1;
            nodes[i].prev = (i == 0) ? -1 : (int32_t)(i - 1);
            nodes[i].next = (i + 1 == n) ? -1 : (int32_t)(i + 1);
            nodes[i].ver = 0;
            nodes[i].active = true;
        }
        auto& heap = scratch.heap;
        heap.clear();
        heap.reserve(n);
        auto add_entry = [&](int32_t l, int32_t r) {
            const size_t len = (size_t)nodes[(size_t)l].len + (size_t)nodes[(size_t)r].len;
            const std::string_view cand = chunk.substr((size_t)l, len);
            auto f = bytes_to_rank_.find(cand);
            if (f == bytes_to_rank_.end()) return;
            heap.push_back({f->second, l, r, nodes[(size_t)l].ver, nodes[(size_t)r].ver});
            std::push_heap(heap.begin(), heap.end(), BpeHeapCmp{});
        };
        for (int32_t i = 0; i + 1 < (int32_t)n; ++i) add_entry(i, i + 1);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), BpeHeapCmp{});
            const BpeHeapEntry e = heap.back();
            heap.pop_back();
            const int32_t l = e.left, r = e.right;
            BpeNode& ln = nodes[(size_t)l];
            BpeNode& rn = nodes[(size_t)r];
            if (!ln.active || !rn.active || ln.next != r) continue;
            if (ln.ver != e.left_ver || rn.ver != e.right_ver) continue;
            ln.len += rn.len;
            ln.next = rn.next;
            ln.ver += 1;
            rn.active = false;
            rn.ver += 1;
            if (ln.next >= 0) nodes[(size_t)ln.next].prev = l;
            if (ln.prev >= 0) add_entry(ln.prev, l);
            if (ln.next >= 0) add_entry(l, ln.next);
        }
        int32_t l = 0;
        while (l >= 0) {
            const BpeNode& nd = nodes[(size_t)l];
            const std::string_view part = chunk.substr((size_t)l, (size_t)nd.len);
            auto f = bytes_to_rank_.find(part);
            if (f != bytes_to_rank_.end()) {
                out.push_back(f->second + num_special_);
            } else {
                for (size_t k = 0; k < part.size(); ++k) {
                    const unsigned char b = (unsigned char)part[k];
                    if (byte_to_id_[b] < 0) {
                        throw std::runtime_error("tekken tokenizer: byte is not mapped to a token");
                    }
                    out.push_back(byte_to_id_[b]);
                }
            }
            l = nd.next;
        }
    }

    static int32_t find_special_edge(const SpecialTrieNode& node, unsigned char c) {
        size_t lo = 0, hi = node.edges.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (node.edges[mid].first < c) lo = mid + 1;
            else hi = mid;
        }
        if (lo < node.edges.size() && node.edges[lo].first == c) return node.edges[lo].second;
        return -1;
    }

    void build_special_trie() {
        special_trie_.clear();
        special_trie_.emplace_back();
        if (special_to_id_.empty()) return;
        std::vector<std::pair<std::string_view, int32_t>> toks;
        toks.reserve(special_to_id_.size());
        for (const auto& kv : special_to_id_) {
            std::string_view sv = kv.first;
            // Only '[' / '<' prefixed tokens with length >= 3 can ever match.
            if (sv.size() >= 3 && (sv[0] == '[' || sv[0] == '<')) toks.emplace_back(sv, kv.second);
        }
        std::sort(toks.begin(), toks.end(), [](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
            return a.first < b.first;
        });
        for (const auto& kv : toks) {
            int32_t node = 0;
            for (unsigned char c : kv.first) {
                int32_t next = find_special_edge(special_trie_[(size_t)node], c);
                if (next < 0) {
                    next = (int32_t)special_trie_.size();
                    special_trie_.emplace_back();
                    auto& edges = special_trie_[(size_t)node].edges;
                    edges.emplace_back(c, next);
                    size_t k = edges.size();
                    while (k > 1 && edges[k - 2].first > edges[k - 1].first) {
                        std::swap(edges[k - 2], edges[k - 1]);
                        --k;
                    }
                }
                node = next;
            }
            special_trie_[(size_t)node].token_id = kv.second;
        }
    }

    // Lightweight JSON scanner used to load tekken.json without building a DOM
    // (avoids one unordered_map + heap strings per vocab entry). It accepts the
    // same JSON surface as JsonParser, including its escape and number rules.
    struct JsonScan {
        const char* s = nullptr;
        size_t len = 0;
        size_t p = 0;

        JsonScan(const char* data, size_t len_, size_t p_ = 0) : s(data), len(len_), p(p_) {}

        void skip_ws() {
            while (p < len && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
        }

        bool parse_hex4(uint32_t& out) {
            if (p + 4 > len) return false;
            out = 0;
            for (int i = 0; i < 4; ++i) {
                const char c = s[p++];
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

        // Decode into *out when non-null, otherwise only validate.
        bool scan_string(std::string* out) {
            if (p >= len || s[p] != '"') return false;
            ++p;
            if (out) out->clear();
            while (p < len) {
                const char c = s[p++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (p >= len) return false;
                    const char e = s[p++];
                    switch (e) {
                        case '"': if (out) out->push_back('"'); break;
                        case '\\': if (out) out->push_back('\\'); break;
                        case '/': if (out) out->push_back('/'); break;
                        case 'b': if (out) out->push_back('\b'); break;
                        case 'f': if (out) out->push_back('\f'); break;
                        case 'n': if (out) out->push_back('\n'); break;
                        case 'r': if (out) out->push_back('\r'); break;
                        case 't': if (out) out->push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return false;
                            if (cp >= 0xD800 && cp <= 0xDBFF) {
                                if (!(p + 6 <= len && s[p] == '\\' && s[p + 1] == 'u')) return false;
                                p += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                                return false;
                            }
                            if (out) append_utf8(*out, cp);
                            break;
                        }
                        default: if (out) out->push_back(e); break;
                    }
                } else if (out) {
                    out->push_back(c);
                }
            }
            return false;
        }

        bool string_to(std::string& out) { return scan_string(&out); }
        bool skip_string() { return scan_string(nullptr); }

        bool scan_number(double* out) {
            const size_t start = p;
            if (p < len && s[p] == '-') ++p;
            const size_t digits0 = p;
            while (p < len && s[p] >= '0' && s[p] <= '9') ++p;
            if (p == digits0) return false;
            bool has_frac_exp = false;
            if (p < len && s[p] == '.') {
                has_frac_exp = true;
                ++p;
                const size_t frac0 = p;
                while (p < len && s[p] >= '0' && s[p] <= '9') ++p;
                if (p == frac0) return false;
            }
            if (p < len && (s[p] == 'e' || s[p] == 'E')) {
                has_frac_exp = true;
                ++p;
                if (p < len && (s[p] == '+' || s[p] == '-')) ++p;
                const size_t exp0 = p;
                while (p < len && s[p] >= '0' && s[p] <= '9') ++p;
                if (p == exp0) return false;
            }
            const size_t n = p - start;
            if (!out && !has_frac_exp && n <= 18) return true;
            char stackbuf[64];
            std::string heapbuf;
            char* buf = stackbuf;
            if (n < sizeof(stackbuf)) {
                std::memcpy(stackbuf, s + start, n);
                stackbuf[n] = '\0';
            } else {
                heapbuf.assign(s + start, n);
                buf = &heapbuf[0];
            }
            char* endp = nullptr;
            errno = 0;
            const double v = std::strtod(buf, &endp);
            if (!endp || *endp != '\0') return false;
            if (errno == ERANGE && (v == std::numeric_limits<double>::infinity() ||
                                    v == -std::numeric_limits<double>::infinity())) {
                return false;
            }
            if (out) *out = v;
            return true;
        }

        bool skip_literal(const char* lit, size_t n) {
            if (p + n > len || std::memcmp(s + p, lit, n) != 0) return false;
            p += n;
            return true;
        }

        bool skip_value(int depth) {
            if (depth > 64) return false;
            skip_ws();
            if (p >= len) return false;
            const char c = s[p];
            if (c == '"') return skip_string();
            if (c == '{') {
                ++p;
                skip_ws();
                if (p < len && s[p] == '}') { ++p; return true; }
                while (p < len) {
                    skip_ws();
                    if (!skip_string()) return false;
                    skip_ws();
                    if (p >= len || s[p] != ':') return false;
                    ++p;
                    if (!skip_value(depth + 1)) return false;
                    skip_ws();
                    if (p < len && s[p] == ',') { ++p; continue; }
                    if (p < len && s[p] == '}') { ++p; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++p;
                skip_ws();
                if (p < len && s[p] == ']') { ++p; return true; }
                while (p < len) {
                    if (!skip_value(depth + 1)) return false;
                    skip_ws();
                    if (p < len && s[p] == ',') { ++p; continue; }
                    if (p < len && s[p] == ']') { ++p; return true; }
                    return false;
                }
                return false;
            }
            if (c == 't') return skip_literal("true", 4);
            if (c == 'f') return skip_literal("false", 5);
            if (c == 'n') return skip_literal("null", 4);
            return scan_number(nullptr);
        }
    };

    struct Span {
        size_t begin = 0;
        size_t end = 0;
        bool present = false;
    };

    struct FastDoc {
        Span config;
        Span special;
        Span vocab;
        bool root_obj = false;
    };

    static bool scan_object_fields(JsonScan& sc, const char* key0, const char* key1,
                                   Span& f0, Span& f1) {
        if (sc.p >= sc.len || sc.s[sc.p] != '{') return false;
        ++sc.p;
        sc.skip_ws();
        if (sc.p < sc.len && sc.s[sc.p] == '}') { ++sc.p; return true; }
        while (true) {
            sc.skip_ws();
            std::string key;
            if (!sc.string_to(key)) return false;
            sc.skip_ws();
            if (sc.p >= sc.len || sc.s[sc.p] != ':') return false;
            ++sc.p;
            sc.skip_ws();
            const size_t vb = sc.p;
            if (!sc.skip_value(0)) return false;
            const size_t ve = sc.p;
            if (key == key0) {
                if (!f0.present) f0 = {vb, ve, true};
            } else if (key1 && key == key1) {
                if (!f1.present) f1 = {vb, ve, true};
            }
            sc.skip_ws();
            if (sc.p < sc.len && sc.s[sc.p] == ',') { ++sc.p; continue; }
            if (sc.p < sc.len && sc.s[sc.p] == '}') { ++sc.p; return true; }
            return false;
        }
    }

    static bool span_is_string(const char* s, const Span& sp) {
        return sp.present && sp.begin < sp.end && s[sp.begin] == '"';
    }

    static bool span_is_number(const char* s, const Span& sp) {
        if (!sp.present || sp.begin >= sp.end) return false;
        const char c = s[sp.begin];
        return c == '-' || (c >= '0' && c <= '9');
    }

    static bool parse_span_number(const char* s, size_t len, const Span& sp, double& out) {
        JsonScan sc(s, sp.end, sp.begin);
        if (!sc.scan_number(&out)) return false;
        return sc.p == sp.end;
    }

    static bool span_string_has_escape(const char* s, const Span& sp) {
        if (sp.end <= sp.begin + 2) return false;
        return std::memchr(s + sp.begin + 1, '\\', sp.end - sp.begin - 2) != nullptr;
    }

    static bool decode_span_string(const char* s, const Span& sp, std::string& out) {
        JsonScan sc(s, sp.end, sp.begin);
        if (!sc.string_to(out)) return false;
        return sc.p == sp.end;
    }

    static bool array_span_empty(const char* s, const Span& sp) {
        if (sp.begin >= sp.end || s[sp.begin] != '[') return false;
        JsonScan sc(s, sp.end, sp.begin);
        ++sc.p;
        sc.skip_ws();
        return sc.p < sc.len && s[sc.p] == ']';
    }

    static bool fast_scan_document(const char* data, size_t len, FastDoc& doc) {
        JsonScan sc(data, len, 0);
        sc.skip_ws();
        if (sc.p >= sc.len) return false;
        if (sc.s[sc.p] != '{') {
            if (!sc.skip_value(0)) return false;
            sc.skip_ws();
            return sc.p == sc.len;
        }
        doc.root_obj = true;
        ++sc.p;
        sc.skip_ws();
        if (sc.p < sc.len && sc.s[sc.p] == '}') {
            ++sc.p;
            sc.skip_ws();
            return sc.p == sc.len;
        }
        std::string key;
        while (true) {
            sc.skip_ws();
            if (!sc.string_to(key)) return false;
            sc.skip_ws();
            if (sc.p >= sc.len || sc.s[sc.p] != ':') return false;
            ++sc.p;
            sc.skip_ws();
            const size_t vb = sc.p;
            if (!sc.skip_value(1)) return false;
            const size_t ve = sc.p;
            if (key == "config") {
                if (!doc.config.present) doc.config = {vb, ve, true};
            } else if (key == "special_tokens") {
                if (!doc.special.present) doc.special = {vb, ve, true};
            } else if (key == "vocab") {
                if (!doc.vocab.present) doc.vocab = {vb, ve, true};
            }
            sc.skip_ws();
            if (sc.p < sc.len && sc.s[sc.p] == ',') { ++sc.p; continue; }
            if (sc.p < sc.len && sc.s[sc.p] == '}') {
                ++sc.p;
                sc.skip_ws();
                return sc.p == sc.len;
            }
            return false;
        }
    }

    bool load_from_document(const char* data, size_t len, const FastDoc& doc, std::string& err) {
        if (!doc.root_obj) {
            err = "tekken.json: root must be a JSON object";
            return false;
        }
        if (!doc.vocab.present || doc.vocab.begin >= doc.vocab.end || data[doc.vocab.begin] != '[') {
            err = "tekken.json: missing vocab array";
            return false;
        }
        if (!doc.special.present || doc.special.begin >= doc.special.end ||
            data[doc.special.begin] != '[' || array_span_empty(data, doc.special)) {
            err = "tekken.json: missing special_tokens array";
            return false;
        }
        int num_special = 1000;
        int vocab_size = 262144;
        if (doc.config.present) {
            if (doc.config.begin >= doc.config.end || data[doc.config.begin] != '{') {
                err = "tekken.json: config must be an object";
                return false;
            }
            Span cfg_num, cfg_vocab;
            JsonScan c(data, doc.config.end, doc.config.begin);
            if (!scan_object_fields(c, "default_num_special_tokens", "default_vocab_size", cfg_num, cfg_vocab)) {
                err = "tekken.json: config must be an object";
                return false;
            }
            auto read_cfg = [&](const Span& sp, int def, int& out) -> bool {
                if (!sp.present) { out = def; return true; }
                if (!span_is_number(data, sp)) return false;
                double v = 0.0;
                if (!parse_span_number(data, len, sp, v)) return false;
                if (!(v >= 0.0) || !(v <= (double)std::numeric_limits<int>::max())) return false;
                const int iv = (int)v;
                if ((double)iv != v) return false;
                out = iv;
                return true;
            };
            if (!read_cfg(cfg_num, 1000, num_special)) {
                err = "tekken.json: invalid config.default_num_special_tokens";
                return false;
            }
            if (!read_cfg(cfg_vocab, 262144, vocab_size)) {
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
        arena_.clear();
        id_to_bytes_.assign((size_t)vocab_size_, std::string_view{});
        bytes_to_rank_.clear();
        bytes_to_rank_.reserve((size_t)vocab_size_);
        special_to_id_.clear();
        for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;
        struct RawSpan { size_t off; size_t len; };
        struct VocabRec { size_t off; size_t len; int32_t rank; };
        struct SpecialRec { size_t off; size_t len; int32_t rank; };
        std::vector<RawSpan> id_spans((size_t)vocab_size_);
        std::vector<VocabRec> vocab_recs;
        vocab_recs.reserve(std::min<size_t>((size_t)vocab_size_, len / 32 + 16));
        std::vector<SpecialRec> special_recs;
        std::vector<uint8_t> special_seen((size_t)num_special_, 0);
        std::vector<uint8_t> vocab_seen((size_t)vocab_size_, 0);

        auto append_raw = [&](const char* p, size_t n) -> RawSpan {
            const size_t off = arena_.size();
            if (n) arena_.insert(arena_.end(), p, p + n);
            return {off, n};
        };
        auto decode_token_string = [&](const Span& sp, std::string& scratch, RawSpan& out) -> bool {
            if (span_string_has_escape(data, sp)) {
                if (!decode_span_string(data, sp, scratch)) return false;
                out = append_raw(scratch.data(), scratch.size());
            } else {
                out = append_raw(data + sp.begin + 1, sp.end - sp.begin - 2);
            }
            return true;
        };

        {
            JsonScan sc(data, doc.special.end, doc.special.begin);
            ++sc.p; // '['
            sc.skip_ws();
            std::string scratch;
            while (true) {
                sc.skip_ws();
                if (sc.p >= sc.len || data[sc.p] != '{') {
                    err = "tekken.json: invalid special token entry";
                    return false;
                }
                Span rank_sp, tok_sp;
                if (!scan_object_fields(sc, "rank", "token_str", rank_sp, tok_sp)) {
                    err = "tekken.json: invalid special token entry";
                    return false;
                }
                double rv = 0.0;
                if (!span_is_number(data, rank_sp) ||
                    !parse_span_number(data, len, rank_sp, rv) ||
                    !(rv >= 0.0) || !(rv <= (double)std::numeric_limits<int>::max()) ||
                    rv != (double)(int)rv) {
                    err = "tekken.json: invalid special token entry";
                    return false;
                }
                const int rank = (int)rv;
                if (rank >= num_special_) {
                    err = "tekken.json: special token rank out of range";
                    return false;
                }
                if (special_seen[(size_t)rank]) {
                    err = "tekken.json: duplicate special token rank " + std::to_string(rank);
                    return false;
                }
                if (!span_is_string(data, tok_sp)) {
                    err = "tekken.json: special token missing token_str";
                    return false;
                }
                special_seen[(size_t)rank] = 1;
                RawSpan rs;
                if (!decode_token_string(tok_sp, scratch, rs)) {
                    err = "tekken.json: invalid special token entry";
                    return false;
                }
                id_spans[(size_t)rank] = rs;
                special_recs.push_back({rs.off, rs.len, rank});
                sc.skip_ws();
                if (sc.p < sc.len && data[sc.p] == ',') { ++sc.p; continue; }
                if (sc.p < sc.len && data[sc.p] == ']') { ++sc.p; break; }
                err = "tekken.json: invalid special token entry";
                return false;
            }
        }
        {
            int32_t bos = -1, eos = -1;
            for (const auto& rec : special_recs) {
                if (rec.len == 0) continue;
                const std::string_view tok(arena_.data() + rec.off, rec.len);
                if (tok == "<s>") bos = rec.rank;
                else if (tok == "</s>") eos = rec.rank;
            }
            if (bos < 0 || eos < 0) {
                err = "tekken.json: missing <s> or </s> special token";
                return false;
            }
            bos_id_ = bos;
            eos_id_ = eos;
        }
        {
            JsonScan sc(data, doc.vocab.end, doc.vocab.begin);
            ++sc.p; // '['
            sc.skip_ws();
            if (sc.p < sc.len && data[sc.p] == ']') {
                ++sc.p;
            } else {
                std::string scratch;
                while (true) {
                    sc.skip_ws();
                    if (sc.p >= sc.len || data[sc.p] != '{') {
                        err = "tekken.json: invalid vocab entry";
                        return false;
                    }
                    Span rank_sp, tok_sp;
                    if (!scan_object_fields(sc, "rank", "token_bytes", rank_sp, tok_sp)) {
                        err = "tekken.json: invalid vocab entry";
                        return false;
                    }
                    double rv = 0.0;
                    if (!span_is_number(data, rank_sp) ||
                        !parse_span_number(data, len, rank_sp, rv) ||
                        !(rv >= 0.0) || !(rv <= (double)std::numeric_limits<int>::max()) ||
                        rv != (double)(int)rv) {
                        err = "tekken.json: invalid vocab entry";
                        return false;
                    }
                    const int rank = (int)rv;
                    const long long id = (long long)rank + (long long)num_special_;
                    if (id < 0 || id >= vocab_size_) {
                        err = "tekken.json: vocab rank out of range";
                        return false;
                    }
                    if (vocab_seen[(size_t)id]) {
                        err = "tekken.json: duplicate vocab rank " + std::to_string(rank);
                        return false;
                    }
                    if (!span_is_string(data, tok_sp)) {
                        err = "tekken.json: vocab entry missing token_bytes";
                        return false;
                    }
                    vocab_seen[(size_t)id] = 1;
                    const size_t before = arena_.size();
                    if (span_string_has_escape(data, tok_sp)) {
                        if (!decode_span_string(data, tok_sp, scratch)) {
                            err = "tekken.json: invalid vocab entry";
                            return false;
                        }
                        b64_decode_append(scratch, arena_);
                    } else {
                        const size_t n = tok_sp.end - tok_sp.begin - 2;
                        b64_decode_append(std::string_view(data + tok_sp.begin + 1, n), arena_);
                    }
                    const size_t raw_len = arena_.size() - before;
                    RawSpan raw{before, raw_len};
                    id_spans[(size_t)id] = raw;
                    vocab_recs.push_back({raw.off, raw.len, rank});
                    if (raw_len == 1) byte_to_id_[(unsigned char)arena_[before]] = (int32_t)id;
                    sc.skip_ws();
                    if (sc.p < sc.len && data[sc.p] == ',') { ++sc.p; continue; }
                    if (sc.p < sc.len && data[sc.p] == ']') { ++sc.p; break; }
                    err = "tekken.json: invalid vocab entry";
                    return false;
                }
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
        auto span_view = [&](const RawSpan& sp) -> std::string_view {
            if (sp.len == 0) return {};
            return std::string_view(arena_.data() + sp.off, sp.len);
        };
        for (size_t id = 0; id < id_spans.size(); ++id) id_to_bytes_[id] = span_view(id_spans[id]);
        for (const auto& rec : vocab_recs) {
            bytes_to_rank_.try_emplace(span_view({rec.off, rec.len}), rec.rank);
        }
        special_to_id_.reserve(special_recs.size());
        for (const auto& rec : special_recs) {
            const std::string_view tok = span_view({rec.off, rec.len});
            if (!tok.empty()) special_to_id_[tok] = rec.rank;
        }
        build_special_trie();
        return true;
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
        special_trie_.emplace_back();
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
        // Upper bound for all token bytes stored in the flat arena: special token
        // strings verbatim plus floor(3/4) of every base64 token_bytes string.
        size_t arena_need = 0;
        auto add_need = [&](size_t n) -> bool {
            if (n > std::numeric_limits<size_t>::max() - arena_need) return false;
            arena_need += n;
            return true;
        };
        for (const auto& sp : root["special_tokens"].arr) {
            if (sp.type == JsonVal::J_OBJ && sp.has("token_str") &&
                sp["token_str"].type == JsonVal::J_STR) {
                if (!add_need(sp["token_str"].str.size())) {
                    err = "tekken.json: tokenizer vocab too large";
                    return false;
                }
            }
        }
        for (const auto& v : root["vocab"].arr) {
            if (v.type == JsonVal::J_OBJ && v.has("token_bytes") &&
                v["token_bytes"].type == JsonVal::J_STR) {
                const size_t n = v["token_bytes"].str.size();
                const size_t bound = (n / 4) * 3 + ((n % 4) * 3) / 4;
                if (!add_need(bound)) {
                    err = "tekken.json: tokenizer vocab too large";
                    return false;
                }
            }
        }
        num_special_ = num_special;
        vocab_size_ = vocab_size;
        arena_.clear();
        arena_.reserve(arena_need);
        id_to_bytes_.assign((size_t)vocab_size_, std::string_view{});
        bytes_to_rank_.clear();
        bytes_to_rank_.reserve((size_t)vocab_size_);
        special_to_id_.clear();
        special_to_id_.reserve(root["special_tokens"].arr.size());
        for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

        auto arena_append = [&](const char* p, size_t n) -> std::string_view {
            if (n == 0) return {};
            if (n > arena_.capacity() - arena_.size()) {
                throw std::runtime_error("tekken tokenizer: internal arena overflow");
            }
            const size_t off = arena_.size();
            arena_.insert(arena_.end(), p, p + n);
            return std::string_view(arena_.data() + off, n);
        };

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
            std::string_view tok = arena_append(sp["token_str"].str.data(), sp["token_str"].str.size());
            id_to_bytes_[(size_t)rank] = tok;
            if (!tok.empty()) special_to_id_[tok] = rank;
        }
        auto bos_it = special_to_id_.find(std::string_view("<s>"));
        auto eos_it = special_to_id_.find(std::string_view("</s>"));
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
            std::string_view raw;
            {
                const std::string& enc = v["token_bytes"].str;
                const size_t off = arena_.size();
                b64_decode_append(enc, arena_);
                if (arena_.size() > off) {
                    raw = std::string_view(arena_.data() + off, arena_.size() - off);
                }
            }
            id_to_bytes_[(size_t)id] = raw;
            bytes_to_rank_.try_emplace(raw, rank);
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
        build_special_trie();
        return true;
    }

    bool load(const std::string& tekken_path, std::string& err) {
        std::ifstream f(tekken_path, std::ios::binary);
        if (!f) { err = "cannot open " + tekken_path; return false; }
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        FastDoc doc;
        if (!fast_scan_document(buf.data(), buf.size(), doc)) {
            err = "invalid JSON in " + tekken_path;
            return false;
        }
        return load_from_document(buf.data(), buf.size(), doc, err);
    }

    bool load_from_string(const std::string& json_str, std::string& err) {
        FastDoc doc;
        if (!fast_scan_document(json_str.data(), json_str.size(), doc)) {
            err = "failed to parse tekken_json from GGUF";
            return false;
        }
        return load_from_document(json_str.data(), json_str.size(), doc, err);
    }

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int vocab_size() const { return vocab_size_; }
    std::vector<std::string> pretokenize(const std::string& text) const {
        std::vector<std::string_view> views;
        std::vector<CpInfo> cps;
        pretokenize_chunks(text, views, cps);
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
        EncodeScratch scratch;
        auto flush_buf = [&]() {
            if (buf.empty()) return;
            pretokenize_encode(buf, ids, scratch);
            buf.clear();
        };

        while (pos < text.size()) {
            bool matched_sp = false;
            if ((text[pos] == '[' || text[pos] == '<') && !special_trie_.empty()) {
                // Longest-match control tokens via the byte trie.
                int32_t node = 0;
                size_t scan = pos;
                int32_t best_id = -1;
                size_t best_len = 0;
                while (scan < text.size()) {
                    int32_t next = find_special_edge(special_trie_[(size_t)node], (unsigned char)text[scan]);
                    if (next < 0) break;
                    node = next;
                    ++scan;
                    if (special_trie_[(size_t)node].token_id >= 0) {
                        best_id = special_trie_[(size_t)node].token_id;
                        best_len = scan - pos;
                    }
                }
                if (best_id >= 0) {
                    flush_buf();
                    ids.push_back(best_id);
                    pos += best_len;
                    matched_sp = true;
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
        const std::string_view sv = id_to_bytes_[(size_t)id];
        return sv.empty() ? std::string() : std::string(sv.data(), sv.size());
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) {
            if (id < 0 || id >= (int32_t)id_to_bytes_.size()) continue;
            const std::string_view sv = id_to_bytes_[(size_t)id];
            if (!sv.empty()) out.append(sv.data(), sv.size());
        }
        return out;
    }
};

} // namespace strata::mistral5

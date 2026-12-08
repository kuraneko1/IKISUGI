// include/strata/haru/bpe_tokenizer.hpp - Zero-dependency C++20 HuggingFace tokenizer.json byte-level BPE tokenizer.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::haru {

/// Fast byte-level BPE tokenizer loaded directly from HuggingFace `tokenizer.json` (zero Python/Rust deps).
class BpeTokenizer {
public:
    bool load(const std::string& tokenizer_json_path, std::string& err);
    bool is_loaded() const { return !id_to_piece_.empty(); }

    /// Encode UTF-8 text (handling added/special tokens like `<|im_start|>` and `<|im_end|>`).
    std::vector<int> encode(const std::string& text) const;

    /// Format and encode a Haru ChatML system prompt: `<|im_start|>system\n{prompt}<|im_end|>\n`.
    std::vector<int> encode_system_prompt(const std::string& system_prompt) const;

    /// Decode a single token ID into raw UTF-8 bytes (may be a partial multi-byte UTF-8 sequence).
    std::string decode_token_bytes(int id) const;

    /// Decode a sequence of token IDs to UTF-8 string.
    std::string decode(const std::vector<int>& ids) const;

    size_t vocab_size() const { return id_to_piece_.size(); }

private:
    void init_byte_tables();
    std::vector<int> encode_chunk(const std::string& chunk) const;

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    std::unordered_map<std::string, int> piece_to_id_;
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
    std::vector<std::pair<std::string, int>> special_tokens_;  // sorted longest-first
};

/// Incremental UTF-8 detokenizer for Haru's live text stream (holds back incomplete UTF-8 bytes across frames).
class StreamDetokenizer {
public:
    StreamDetokenizer(const BpeTokenizer& tok, int pad_id, int eop_id, int eos_id)
        : tok_(tok), pad_id_(pad_id), eop_id_(eop_id), eos_id_(eos_id) {}

    void reset() {
        pending_bytes_.clear();
        in_gap_ = false;
    }

    std::string push(int token) {
        if (token == pad_id_ || token == eop_id_ || token == eos_id_) {
            if (in_gap_) return {};
            in_gap_ = true;
            return flush_valid_utf8() + " ";
        }
        in_gap_ = false;
        pending_bytes_ += tok_.decode_token_bytes(token);
        return flush_valid_utf8();
    }

private:
    std::string flush_valid_utf8() {
        std::string out;
        size_t i = 0;
        const size_t n = pending_bytes_.size();
        while (i < n) {
            const uint8_t c = static_cast<uint8_t>(pending_bytes_[i]);
            size_t need = 0;
            if ((c & 0x80u) == 0) need = 1;
            else if (c >= 0xC2u && c <= 0xDFu) need = 2;
            else if (c >= 0xE0u && c <= 0xEFu) need = 3;
            else if (c >= 0xF0u && c <= 0xF4u) need = 4;
            else {
                // Invalid UTF-8 lead or stray continuation byte: drop cleanly without poisoning output
                ++i;
                continue;
            }
            if (i + need > n) {
                // Verify available continuation bytes before holding back; drop malformed prefix immediately
                bool prefix_ok = true;
                for (size_t k = 1; i + k < n; ++k) {
                    const uint8_t cb = static_cast<uint8_t>(pending_bytes_[i + k]);
                    if ((cb & 0xC0u) != 0x80u) {
                        prefix_ok = false;
                        break;
                    }
                }
                if (!prefix_ok) {
                    ++i;
                    continue;
                }
                break;  // valid incomplete multi-byte char: hold for next frame
            }
            bool valid_seq = true;
            for (size_t k = 1; k < need; ++k) {
                const uint8_t cb = static_cast<uint8_t>(pending_bytes_[i + k]);
                if ((cb & 0xC0u) != 0x80u) {
                    valid_seq = false;
                    break;
                }
            }
            if (!valid_seq) {
                ++i;
                continue;
            }
            out.append(pending_bytes_, i, need);
            i += need;
        }
        if (i > 0) pending_bytes_.erase(0, i);
        return out;
    }

    const BpeTokenizer& tok_;
    int pad_id_ = 248076;
    int eop_id_ = 248071;
    int eos_id_ = 248044;
    std::string pending_bytes_;
    bool in_gap_ = false;
};

}  // namespace strata::haru

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

struct LogitLensConfig {
    std::string path;
    int top_k = 10;

    bool enabled() const { return !path.empty(); }
};

/// Process-wide configuration for the per-layer Logit Lens probe.
/// Configure before Verifier::init() or session capture so per-layer residual taps are allocated.
void logit_lens_set_config(const LogitLensConfig& cfg);
const LogitLensConfig& logit_lens_config();

struct LogitLensTopEntry {
    int32_t id = -1;
    float logit = 0.0f;
    float prob = 0.0f;
};

struct LogitLensLayerSummary {
    std::string label;
    std::vector<LogitLensTopEntry> topk;
    int32_t pred_rank = -1;   ///< 0-based rank of pred_token at this layer (-1 if out of range / non-finite)
    float pred_logit = 0.0f;
    float pred_prob = 0.0f;
    float entropy = 0.0f;     ///< Shannon entropy (nats) of the softmax distribution at this layer
    bool finite = true;
};

/// Summarize a single layer's vocab logits (CPU-side, numerically stable softmax + top-K + pred_token rank).
LogitLensLayerSummary logit_lens_summarize(const std::string& label, const float* logits, int64_t n_vocab,
                                           int32_t pred_token, int top_k);

/// Append one JSONL record (for one decoded position) to `fp` and flush.
bool logit_lens_write_jsonl(std::FILE* fp, int64_t pos, int32_t input_token, int32_t pred_token,
                            float ple_scale, const std::vector<LogitLensLayerSummary>& layers);

/// Shared process-wide JSONL sink (safe across multiple Verifier instances such as --pipeline-windows).
bool logit_lens_open(std::string& err);
void logit_lens_close();
bool logit_lens_write_record(int64_t pos, int32_t input_token, int32_t pred_token,
                             float ple_scale, const std::vector<LogitLensLayerSummary>& layers);

}  // namespace strata::core

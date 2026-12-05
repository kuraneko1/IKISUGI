#include "strata/core/logit_lens.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <utility>

namespace strata::core {
namespace {

LogitLensConfig g_logit_lens_cfg;
std::mutex g_logit_lens_mu;
std::FILE* g_logit_lens_fp = nullptr;

void write_json_float(std::FILE* fp, float v) {
    if (std::isfinite(v)) std::fprintf(fp, "%.6g", (double) v);
    else std::fputs("null", fp);
}

void write_json_string(std::FILE* fp, const std::string& s) {
    std::fputc('"', fp);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            std::fputc('\\', fp);
            std::fputc((int) c, fp);
        } else if (c < 0x20) {
            std::fprintf(fp, "\\u%04x", (unsigned) c);
        } else {
            std::fputc((int) c, fp);
        }
    }
    std::fputc('"', fp);
}

}  // namespace

void logit_lens_set_config(const LogitLensConfig& cfg) {
    g_logit_lens_cfg = cfg;
    if (g_logit_lens_cfg.top_k < 1) g_logit_lens_cfg.top_k = 1;
    if (g_logit_lens_cfg.top_k > 64) g_logit_lens_cfg.top_k = 64;
}

const LogitLensConfig& logit_lens_config() { return g_logit_lens_cfg; }

LogitLensLayerSummary logit_lens_summarize(const std::string& label, const float* logits, int64_t n_vocab,
                                           int32_t pred_token, int top_k) {
    LogitLensLayerSummary out;
    out.label = label;
    if (logits == nullptr || n_vocab <= 0) {
        out.finite = false;
        return out;
    }
    const int k = std::max(1, std::min<int>(top_k, (int) std::min<int64_t>(n_vocab, 64)));

    float max_l = -std::numeric_limits<float>::infinity();
    bool all_finite = true;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            all_finite = false;
            continue;
        }
        if (v > max_l) max_l = v;
    }
    out.finite = all_finite;
    if (!std::isfinite(max_l)) return out;

    // Maintain a min-heap of size <= k for top-K (higher logit wins; smaller id breaks ties).
    struct Item {
        float logit;
        int32_t id;
    };
    auto worse = [](const Item& a, const Item& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };
    std::vector<Item> heap;
    heap.reserve((size_t) k);

    const bool has_pred = pred_token >= 0 && (int64_t) pred_token < n_vocab && std::isfinite(logits[pred_token]);
    const float pred_l = has_pred ? logits[pred_token] : 0.0f;
    int32_t pred_rank = has_pred ? 0 : -1;

    double sum_exp = 0.0;
    double sum_exp_shifted_l = 0.0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double shifted = (double) v - (double) max_l;
        const double e = std::exp(shifted);
        sum_exp += e;
        sum_exp_shifted_l += e * shifted;

        if (has_pred) {
            if (v > pred_l || (v == pred_l && (int32_t) i < pred_token)) ++pred_rank;
        }

        const Item cur{v, (int32_t) i};
        if ((int) heap.size() < k) {
            heap.push_back(cur);
            std::push_heap(heap.begin(), heap.end(), worse);
        } else if (worse(cur, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = cur;
            std::push_heap(heap.begin(), heap.end(), worse);
        }
    }

    std::sort(heap.begin(), heap.end(), [](const Item& a, const Item& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    });

    const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
    const double log_sum = (sum_exp > 0.0) ? std::log(sum_exp) : 0.0;
    out.entropy = (sum_exp > 0.0) ? (float) std::max(0.0, log_sum - sum_exp_shifted_l * inv_sum) : 0.0f;

    out.topk.reserve(heap.size());
    for (const auto& it : heap) {
        const float prob = (float) (std::exp((double) it.logit - (double) max_l) * inv_sum);
        out.topk.push_back(LogitLensTopEntry{it.id, it.logit, prob});
    }
    if (has_pred) {
        out.pred_rank = pred_rank;
        out.pred_logit = pred_l;
        out.pred_prob = (float) (std::exp((double) pred_l - (double) max_l) * inv_sum);
    }
    return out;
}

bool logit_lens_write_jsonl(std::FILE* fp, int64_t pos, int32_t input_token, int32_t pred_token,
                            float ple_scale, const std::vector<LogitLensLayerSummary>& layers) {
    if (fp == nullptr) return false;
    std::fprintf(fp, "{\"pos\":%lld,\"input_token\":%d,\"pred_token\":%d,\"ple_scale\":",
                 (long long) pos, (int) input_token, (int) pred_token);
    write_json_float(fp, ple_scale);
    std::fputs(",\"layers\":[", fp);
    for (size_t li = 0; li < layers.size(); ++li) {
        const auto& L = layers[li];
        if (li > 0) std::fputc(',', fp);
        std::fputs("{\"layer\":", fp);
        write_json_string(fp, L.label);
        std::fprintf(fp, ",\"finite\":%s,\"pred_rank\":%d,\"pred_logit\":",
                     L.finite ? "true" : "false", (int) L.pred_rank);
        write_json_float(fp, L.pred_logit);
        std::fputs(",\"pred_prob\":", fp);
        write_json_float(fp, L.pred_prob);
        std::fputs(",\"entropy\":", fp);
        write_json_float(fp, L.entropy);
        std::fputs(",\"topk\":[", fp);
        for (size_t ti = 0; ti < L.topk.size(); ++ti) {
            const auto& e = L.topk[ti];
            if (ti > 0) std::fputc(',', fp);
            std::fprintf(fp, "{\"id\":%d,\"logit\":", (int) e.id);
            write_json_float(fp, e.logit);
            std::fputs(",\"prob\":", fp);
            write_json_float(fp, e.prob);
            std::fputc('}', fp);
        }
        std::fputs("]}", fp);
    }
    std::fputs("]}\n", fp);
    return std::fflush(fp) == 0 && !std::ferror(fp);
}

bool logit_lens_open(std::string& err) {
    std::lock_guard<std::mutex> lk(g_logit_lens_mu);
    if (!g_logit_lens_cfg.enabled()) return true;
    if (g_logit_lens_fp != nullptr) return true;
    g_logit_lens_fp = std::fopen(g_logit_lens_cfg.path.c_str(), "wb");
    if (g_logit_lens_fp == nullptr) {
        err = std::string("cannot open --logit-lens output ") + g_logit_lens_cfg.path;
        return false;
    }
    return true;
}

void logit_lens_close() {
    std::lock_guard<std::mutex> lk(g_logit_lens_mu);
    if (g_logit_lens_fp != nullptr) {
        std::fclose(g_logit_lens_fp);
        g_logit_lens_fp = nullptr;
    }
}

bool logit_lens_write_record(int64_t pos, int32_t input_token, int32_t pred_token,
                             float ple_scale, const std::vector<LogitLensLayerSummary>& layers) {
    std::lock_guard<std::mutex> lk(g_logit_lens_mu);
    if (g_logit_lens_fp == nullptr) return false;
    return logit_lens_write_jsonl(g_logit_lens_fp, pos, input_token, pred_token, ple_scale, layers);
}

}  // namespace strata::core

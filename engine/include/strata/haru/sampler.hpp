// include/strata/haru/sampler.hpp - Pure C++ Haru text-stream sampler (DRY + top-k + top-p + PAD/EOP control).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::haru {

struct DryConfig {
    float multiplier = 0.8f;
    float base = 1.75f;
    int allowed_length = 1;
    int lookback = 1024;
    int max_match_length = 32;
    float max_penalty = 32.0f;

    int history_size() const { return lookback + max_match_length + 1; }
};

class DryState {
public:
    DryState(const DryConfig& cfg, std::unordered_set<int> exempt)
        : cfg_(cfg), exempt_(std::move(exempt)) {}

    void reset() {
        history_.clear();
        penalties_.clear();
    }

    void update(int token) {
        if (exempt_.count(token)) return;
        history_.push_back(token);
        const int extra = static_cast<int>(history_.size()) - cfg_.history_size();
        if (extra > 0) history_.erase(history_.begin(), history_.begin() + extra);

        penalties_.clear();
        const int n = static_cast<int>(history_.size());
        if (n < std::max(1, cfg_.allowed_length)) return;
        std::unordered_map<int, int> longest;
        const int last = history_.back();
        const int stop = std::max(0, n - 1 - cfg_.lookback);
        for (int j = n - 2; j >= stop; --j) {
            if (history_[j] != last) continue;
            int len = 1;
            while (len < cfg_.max_match_length && j - len >= 0 && history_[j - len] == history_[n - 1 - len]) {
                ++len;
            }
            if (len >= cfg_.allowed_length) {
                const int cand = history_[j + 1];
                auto it = longest.find(cand);
                if (it == longest.end() || len > it->second) longest[cand] = len;
            }
        }
        for (const auto& [tok, len] : longest) {
            if (exempt_.count(tok)) continue;
            float p = cfg_.multiplier * std::pow(cfg_.base, static_cast<float>(len - cfg_.allowed_length));
            penalties_[tok] = std::min(cfg_.max_penalty, p);
        }
    }

    void apply(float* logits, int vocab_size) const {
        for (const auto& [tok, pen] : penalties_) {
            if (tok >= 0 && tok < vocab_size) logits[tok] -= pen;
        }
    }

private:
    DryConfig cfg_;
    std::unordered_set<int> exempt_;
    std::vector<int> history_;
    std::unordered_map<int, float> penalties_;
};

struct SampleConfig {
    float temperature = 0.7f;
    int top_k = 25;
    float top_p = 1.0f;
    float eop_bias = 0.0f;
    bool use_dry = true;
    DryConfig dry;
};

inline int sample_text_token(float* logits, int vocab_size, const SampleConfig& cfg, std::mt19937_64& rng) {
    if (cfg.temperature <= 0.0f) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    const int k = (cfg.top_k > 0 && cfg.top_k < vocab_size) ? cfg.top_k : vocab_size;
    std::vector<std::pair<float, int>> cands;
    cands.reserve(static_cast<size_t>(k));
    const float inv_t = 1.0f / cfg.temperature;

    if (k < vocab_size) {
        // Maintain min-heap of size k for O(V log k) top-k
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
        for (int i = 0; i < vocab_size; ++i) {
            float v = logits[i];
            if (!std::isfinite(v)) continue;
            if (static_cast<int>(cands.size()) < k) {
                cands.emplace_back(v, i);
                if (static_cast<int>(cands.size()) == k) std::make_heap(cands.begin(), cands.end(), cmp);
            } else if (v > cands.front().first) {
                std::pop_heap(cands.begin(), cands.end(), cmp);
                cands.back() = {v, i};
                std::push_heap(cands.begin(), cands.end(), cmp);
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(logits[i])) cands.emplace_back(logits[i], i);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    if (cands.empty()) return 0;

    const float max_l = cands[0].first * inv_t;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cands[i].first * inv_t - max_l));
        sum_p += probs[i];
    }
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        double keep_sum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            double p = probs[i] / sum_p;
            if (cum < static_cast<double>(cfg.top_p)) {
                keep_sum += probs[i];
                cum += p;
            } else {
                probs[i] = 0.0;
            }
        }
        sum_p = keep_sum;
    }
    std::uniform_real_distribution<double> u01(0.0, sum_p);
    double r = u01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands.front().second;
}

}  // namespace strata::haru

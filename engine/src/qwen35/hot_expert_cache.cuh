#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::qwen35::hot_cache {

struct SlotPlan {
    std::vector<int> slots_per_layer;
    int total_slots = 0;
    int cached_layers = 0;
    size_t planned_bytes = 0;
};

/// Parse optional STRATA_HARU_HOT_SLOTS override:
///   unset / empty / 0 ->  0 (default disabled until surplus VRAM & hybrid sync are tuned)
///   "auto" / -1       -> -1 (auto: use all surplus VRAM with min_slots_per_layer guard)
///   > 0               ->  per-layer slot cap
inline int parse_hot_slot_cap_env() {
    const char* v = std::getenv("STRATA_HARU_HOT_SLOTS");
    if (!v || !*v) return 0;
    if (v[0] == 'a' || v[0] == 'A') return -1;
    const int n = std::atoi(v);
    return n < 0 ? -1 : n;
}

/// Optional STRATA_HARU_RESERVE_HOT_LAYERS=<N>: hold back N full GPU layers on main GPU
/// so their VRAM (~1.27 GiB/layer) feeds the hot-expert slot cache across host layers.
inline int parse_reserve_hot_layers_env() {
    const char* v = std::getenv("STRATA_HARU_RESERVE_HOT_LAYERS");
    if (!v || !*v) return 0;
    const int n = std::atoi(v);
    return n > 0 ? n : 0;
}

/// Distribute surplus main-GPU VRAM across host layers (where[li] < 0) while ensuring every cached layer
/// receives at least `min_slots_per_layer` slots (avoiding 1-3 slot layers whose hybrid dispatch overhead
/// exceeds their hit savings). Keeps every host layer strictly below `ne` slots.
inline SlotPlan plan_hot_expert_slots(const std::vector<int>& where, const std::vector<size_t>& strides,
                                      size_t rem_bytes, int ne, size_t mmq_tail, int per_layer_cap = -1,
                                      int min_slots_per_layer = 6) {
    SlotPlan plan;
    const size_t n_layers = where.size();
    plan.slots_per_layer.assign(n_layers, 0);
    if (n_layers == 0 || strides.size() != n_layers || ne <= 1 || rem_bytes == 0 || per_layer_cap == 0) {
        return plan;
    }

    const int cap = (per_layer_cap > 0) ? std::min(per_layer_cap, ne - 1) : (ne - 1);
    const int min_slots = std::min(std::max(1, min_slots_per_layer), cap);

    // Phase 1: activate as many host layers as can afford at least `min_slots` slots each.
    size_t used = 0;
    std::vector<size_t> active_layers;
    for (size_t li = 0; li < n_layers; ++li) {
        if (where[li] >= 0 || strides[li] == 0) continue;
        const size_t need = (size_t) min_slots * strides[li] + mmq_tail;
        if (used + need <= rem_bytes) {
            used += need;
            plan.slots_per_layer[li] = min_slots;
            plan.total_slots += min_slots;
            active_layers.push_back(li);
        }
    }

    // Phase 2: distribute remaining surplus round-robin across activated layers only.
    bool progressed = !active_layers.empty();
    while (progressed) {
        progressed = false;
        for (size_t li : active_layers) {
            if (plan.slots_per_layer[li] >= cap) continue;
            if (used + strides[li] <= rem_bytes) {
                used += strides[li];
                ++plan.slots_per_layer[li];
                ++plan.total_slots;
                progressed = true;
            }
        }
    }

    plan.cached_layers = (int) active_layers.size();
    plan.planned_bytes = used;
    return plan;
}

struct SwapOp {
    size_t layer = 0;
    int slot = 0;
    int hot_expert = 0;
    int cold_expert = 0;
};

struct LayerView {
    int n_slots = 0;
    std::vector<int>* slot_of = nullptr;
    std::vector<int>* exp_in_slot = nullptr;
    std::vector<double>* score = nullptr;
};

/// Select and apply host-side slot swaps with:
///   - per-layer cap (prevents early-layer starvation when max_swaps < n_swappable)
///   - round-robin layer cursor across rebalance calls
///   - full-layer score decay for every swappable layer regardless of swap budget exhaustion
inline std::vector<SwapOp> plan_and_apply_rebalance(std::vector<LayerView>& layers, int ne, int max_swaps,
                                                    size_t& cursor, double decay = 0.5) {
    std::vector<SwapOp> swaps;
    if (layers.empty() || ne <= 1 || max_swaps <= 0) return swaps;

    int n_swappable = 0;
    for (const LayerView& lv : layers) {
        if (lv.n_slots > 0 && lv.n_slots < ne && lv.slot_of && lv.exp_in_slot && lv.score) {
            ++n_swappable;
        }
    }
    if (n_swappable == 0) return swaps;

    const int per_layer_cap = (max_swaps < n_swappable) ? 1 : (max_swaps + n_swappable - 1) / n_swappable;
    std::vector<int> order((size_t) ne);
    std::vector<int> victims;

    auto swap_layer = [&](size_t li, int budget) -> int {
        LayerView& lv = layers[li];
        const int S = lv.n_slots;
        if (S <= 0 || S >= ne || !lv.slot_of || !lv.exp_in_slot || !lv.score || budget <= 0) return 0;

        auto& slot_of = *lv.slot_of;
        auto& exp_in_slot = *lv.exp_in_slot;
        const auto& score = *lv.score;

        for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });

        victims.resize((size_t) S);
        for (int s = 0; s < S; ++s) victims[(size_t) s] = s;
        std::sort(victims.begin(), victims.end(), [&](int a, int b) {
            return score[(size_t) exp_in_slot[(size_t) a]] < score[(size_t) exp_in_slot[(size_t) b]];
        });

        int done = 0;
        size_t vi = 0;
        for (int i = 0; i < S && done < budget; ++i) {
            const int x = order[(size_t) i];
            if (slot_of[(size_t) x] >= 0) continue;
            while (vi < victims.size()) {
                const int s = victims[vi];
                const int y = exp_in_slot[(size_t) s];
                // SLRU-style admission hysteresis (1.15x margin) prevents thrashing when slots <= top_k.
                if (score[(size_t) x] <= score[(size_t) y] * 1.15) {
                    vi = victims.size();
                    break;
                }
                ++vi;
                slot_of[(size_t) y] = -1;
                slot_of[(size_t) x] = s;
                exp_in_slot[(size_t) s] = x;
                swaps.push_back(SwapOp{li, s, x, y});
                ++done;
                break;
            }
            if (vi >= victims.size()) break;
        }
        return done;
    };

    int left = max_swaps;
    const size_t n_layers = layers.size();
    const size_t start = cursor % n_layers;
    size_t next_cursor = start;

    for (size_t step = 0; step < n_layers && left > 0; ++step) {
        const size_t li = (start + step) % n_layers;
        const LayerView& lv = layers[li];
        if (lv.n_slots <= 0 || lv.n_slots >= ne || !lv.slot_of || !lv.exp_in_slot || !lv.score) continue;
        const int take = std::min(left, std::min(lv.n_slots, per_layer_cap));
        left -= swap_layer(li, take);
        next_cursor = (li + 1) % n_layers;
    }

    // If a large rebalance budget (e.g. post-prefill rebalance(256)) still has leftover swaps,
    // do a second pass so layers with more slots can fill remaining hot entries.
    if (left > 0 && max_swaps >= n_swappable) {
        for (size_t step = 0; step < n_layers && left > 0; ++step) {
            const size_t li = (start + step) % n_layers;
            const LayerView& lv = layers[li];
            if (lv.n_slots <= 0 || lv.n_slots >= ne || !lv.slot_of || !lv.exp_in_slot || !lv.score) continue;
            left -= swap_layer(li, std::min(left, lv.n_slots));
        }
    }

    cursor = next_cursor;

    // Decay scores across ALL swappable layers so untouched layers never accumulate stale counts.
    for (LayerView& lv : layers) {
        if (lv.n_slots > 0 && lv.n_slots < ne && lv.score) {
            for (double& v : *lv.score) v *= decay;
        }
    }

    return swaps;
}

}  // namespace strata::qwen35::hot_cache

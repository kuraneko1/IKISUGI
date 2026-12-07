// src/haru/expert_placement_policy_test.cpp
// Standalone CPU unit test & Zipf synthetic trace benchmark for expert_placement_policy.hpp.
#include "strata/haru/expert_placement_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::haru;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

namespace {

// Sample `k` distinct experts without replacement from a per-layer Zipf(alpha) distribution
// with a random per-layer expert permutation.
struct LayerZipfSampler {
    std::vector<int> perm;
    std::vector<double> weights;

    LayerZipfSampler(int num_experts, double alpha, std::mt19937_64& rng)
        : perm(static_cast<size_t>(num_experts)), weights(static_cast<size_t>(num_experts)) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        double sum = 0.0;
        for (int r = 0; r < num_experts; ++r) {
            weights[static_cast<size_t>(r)] = 1.0 / std::pow(static_cast<double>(r + 1), alpha);
            sum += weights[static_cast<size_t>(r)];
        }
        for (double& w : weights) w /= sum;
    }

    // Weighted sampling without replacement using Efraimidis-Spirakis keys u^(1/w).
    // Fast enough for E=256 and exact.
    void sample_topk(int k, std::mt19937_64& rng, std::vector<int>& out) const {
        const int E = static_cast<int>(perm.size());
        std::uniform_real_distribution<double> udist(1e-12, 1.0 - 1e-12);
        // Track top-k keys directly (avoid full sort).
        std::vector<std::pair<double, int>> top;
        top.reserve(static_cast<size_t>(k));
        for (int r = 0; r < E; ++r) {
            // log(u) / w is monotonic with u^(1/w) and avoids underflow.
            const double key = std::log(udist(rng)) / weights[static_cast<size_t>(r)];
            const int eid = perm[static_cast<size_t>(r)];
            if (static_cast<int>(top.size()) < k) {
                top.emplace_back(key, eid);
                if (static_cast<int>(top.size()) == k) {
                    std::make_heap(top.begin(), top.end(),
                                   [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            } else if (key > top.front().first) {
                std::pop_heap(top.begin(), top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                top.back() = {key, eid};
                std::push_heap(top.begin(), top.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        }
        // Sort descending by key (highest router score first).
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        out.resize(top.size());
        for (size_t i = 0; i < top.size(); ++i) out[i] = top[i].second;
    }
};

// Build a realistic 48-layer Zipf alpha schedule whose mean is strictly 1.17.
// Reflects typical MoE behavior: early/late layers are more uniform (lower alpha, higher entropy)
// while middle layers specialize strongly (higher alpha, lower entropy), with natural variation.
std::vector<double> make_layer_alphas(int num_layers, double target_mean) {
    std::vector<double> alphas(static_cast<size_t>(num_layers), target_mean);
    for (int l = 0; l < num_layers; ++l) {
        const double x = static_cast<double>(l) / static_cast<double>(std::max(1, num_layers - 1));
        // Bell-like specialization in middle layers + subtle alternating variation.
        const double bell = std::sin(3.14159265358979323846 * x);
        const double wave = 0.12 * std::cos(6.28318530717958647692 * 3.0 * x);
        alphas[static_cast<size_t>(l)] = 0.65 + 1.00 * bell + wave;
    }
    double sum = 0.0;
    for (double a : alphas) sum += a;
    const double shift = target_mean - (sum / static_cast<double>(num_layers));
    for (double& a : alphas) a += shift;
    return alphas;
}

int test_entropy_math() {
    RouterActivityTable tbl(4, 256);
    // Layer 0: uniform over all 256 experts -> H = 8.0 bits
    for (int e = 0; e < 256; ++e) tbl.record(0, e, 10);
    // Layer 1: delta on expert 42 -> H = 0.0 bits
    tbl.record(1, 42, 1000);
    // Layer 2: 50/50 split on experts 3 and 7 -> H = 1.0 bits
    tbl.record(2, 3, 500);
    tbl.record(2, 7, 500);
    // Layer 3: unobserved -> H = 0.0 bits

    CHECK(std::fabs(tbl.layer_entropy(0) - 8.0) < 1e-9, "uniform 256 entropy must be 8.0");
    CHECK(std::fabs(tbl.normalized_entropy(0) - 1.0) < 1e-9, "uniform normalized entropy must be 1.0");
    CHECK(std::fabs(tbl.layer_entropy(1) - 0.0) < 1e-9, "delta entropy must be 0.0");
    CHECK(std::fabs(tbl.layer_entropy(2) - 1.0) < 1e-9, "50/50 entropy must be 1.0");
    CHECK(std::fabs(tbl.layer_entropy(3) - 0.0) < 1e-9, "unobserved entropy must be 0.0");
    CHECK(std::fabs(tbl.top_m_coverage(2, 1) - 0.5) < 1e-9, "top-1 coverage for 50/50 must be 0.5");
    CHECK(std::fabs(tbl.top_m_coverage(2, 2) - 1.0) < 1e-9, "top-2 coverage for 50/50 must be 1.0");
    std::printf("[PASS] test_entropy_math\n");
    return 0;
}

int test_persistence_roundtrip() {
    RouterActivityTable orig(48, 256);
    std::mt19937_64 rng(12345);
    for (int l = 0; l < 48; ++l) {
        for (int e = 0; e < 256; ++e) {
            const uint64_t w = (rng() % 5 == 0) ? (rng() % 5000 + 1) : 0ULL;
            if (w > 0) orig.record(l, e, w);
        }
    }
    orig.advance_step(777);

    const std::string json_path = "/tmp/test_epp_trace.json";
    const std::string bin_path = "/tmp/test_epp_trace.bin";
    std::string err;

    CHECK(orig.save_json(json_path, err), ("save_json failed: " + err).c_str());
    RouterActivityTable from_json;
    CHECK(RouterActivityTable::load_json(json_path, from_json, err), ("load_json failed: " + err).c_str());

    CHECK(orig.save_binary(bin_path, err), ("save_binary failed: " + err).c_str());
    RouterActivityTable from_bin;
    CHECK(RouterActivityTable::load_binary(bin_path, from_bin, err), ("load_binary failed: " + err).c_str());

    for (const auto* loaded : {&from_json, &from_bin}) {
        CHECK(loaded->num_layers() == 48 && loaded->num_experts() == 256, "dimensions mismatch");
        CHECK(loaded->total_steps() == 777, "total_steps mismatch");
        for (int l = 0; l < 48; ++l) {
            CHECK(loaded->layer_total(l) == orig.layer_total(l), "layer_total mismatch");
            CHECK(std::fabs(loaded->layer_entropy(l) - orig.layer_entropy(l)) < 1e-12, "entropy mismatch");
            for (int e = 0; e < 256; ++e) {
                CHECK(loaded->count(l, e) == orig.count(l, e), "cell count mismatch");
            }
        }
    }

    // Corrupt last byte of binary file and verify checksum catches it.
    {
        std::fstream fs(bin_path, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs.good(), "failed to reopen binary file for corruption test");
        fs.seekg(-1, std::ios::end);
        char last = 0;
        fs.read(&last, 1);
        last ^= 0x5A;
        fs.seekp(-1, std::ios::end);
        fs.write(&last, 1);
    }
    RouterActivityTable corrupted;
    CHECK(!RouterActivityTable::load_binary(bin_path, corrupted, err),
          "corrupted binary trace must fail checksum");

    std::remove(json_path.c_str());
    std::remove(bin_path.c_str());
    std::printf("[PASS] test_persistence_roundtrip\n");
    return 0;
}

int test_small_slot_thrashing_avoidance() {
    // Single offload layer with slots = 4 (< 8) and top_k = 8 under Zipf(1.17).
    // Pure LRU suffers severe thrashing because each step requests 8 experts > 4 slots.
    std::mt19937_64 rng(9001);
    LayerZipfSampler sampler(256, 1.17, rng);

    PlacementPlan plan;
    plan.num_layers = 1;
    plan.num_experts = 256;
    plan.full_gpu = {false};
    plan.cache_slots = {4};
    plan.offload_layer_ids = {0};

    CacheConfig lru_cfg;
    lru_cfg.policy = EvictionPolicy::LRU;
    ExpertCacheManager lru_cache(plan, lru_cfg);

    CacheConfig slru_cfg;
    slru_cfg.policy = EvictionPolicy::SLRU_LFU;
    ExpertCacheManager slru_cache(plan, slru_cfg);

    std::vector<int> topk;
    for (int step = 0; step < 2000; ++step) {
        sampler.sample_topk(kDefaultTopK, rng, topk);
        lru_cache.access_topk(0, topk);
        slru_cache.access_topk(0, topk);
    }

    const double lru_hr = lru_cache.stats().offload_hit_rate() * 100.0;
    const double slru_hr = slru_cache.stats().offload_hit_rate() * 100.0;
    std::printf("[INFO] slots=4 (<8) thrashing test: LRU=%.2f%% vs SLRU_LFU=%.2f%% (delta=+%.2f pp)\n",
                lru_hr, slru_hr, slru_hr - lru_hr);
    CHECK(slru_hr > lru_hr + 10.0, "SLRU_LFU must avoid LRU thrashing for slots < 8 by >10 pp");
    std::printf("[PASS] test_small_slot_thrashing_avoidance\n");
    return 0;
}

int test_zipf_end_to_end_benchmark() {
    constexpr int L = kDefaultNumLayers;     // 48
    constexpr int E = kDefaultNumExperts;    // 256
    constexpr int K = kDefaultTopK;          // 8
    constexpr double kMeanAlpha = 1.17;

    const auto alphas = make_layer_alphas(L, kMeanAlpha);
    double actual_mean = std::accumulate(alphas.begin(), alphas.end(), 0.0) / static_cast<double>(L);
    CHECK(std::fabs(actual_mean - kMeanAlpha) < 1e-9, "mean alpha must equal 1.17");

    std::mt19937_64 rng_model(20261208ULL);
    std::vector<LayerZipfSampler> samplers;
    samplers.reserve(L);
    for (int l = 0; l < L; ++l) {
        samplers.emplace_back(E, alphas[static_cast<size_t>(l)], rng_model);
    }

    // 1) Offline profiling trace (simulating Japanese conversational corpus).
    RouterActivityTable offline_trace(L, E);
    std::mt19937_64 rng_train(424242ULL);
    std::vector<int> topk;
    constexpr int kTrainSteps = 2000;
    for (int s = 0; s < kTrainSteps; ++s) {
        for (int l = 0; l < L; ++l) {
            samplers[static_cast<size_t>(l)].sample_topk(K, rng_train, topk);
            offline_trace.record_topk(l, topk);
        }
        offline_trace.advance_step();
    }

    // 2) Solve placement under identical VRAM budget:
    //    20 full-GPU layers + 168 surplus cache slots across the remaining 28 offload layers
    //    (average 6 slots/offload layer, right in the slots < 8 thrashing regime!).
    PlacementBudget budget;
    budget.full_gpu_layers = 20;
    budget.total_cache_slots = 28 * 6;  // 168 slots
    budget.min_slots_per_offload_layer = 0;

    // Verify from_vram_bytes helper yields matching budget.
    constexpr size_t kBytesPerExpert = 1024ULL * 1024ULL;  // 1 MiB synthetic unit
    const size_t vram_bytes = static_cast<size_t>(20 * E + 168) * kBytesPerExpert;
    const PlacementBudget derived = PlacementBudget::from_vram_bytes(vram_bytes, kBytesPerExpert, L, E, 0);
    CHECK(derived.full_gpu_layers == 20 && derived.total_cache_slots == 168,
          "from_vram_bytes mismatch");

    const PlacementPlan uniform_plan = solve_uniform_placement(offline_trace, budget);
    const PlacementPlan entropy_plan = solve_entropy_placement(offline_trace, budget);

    // Verify entropy solver selected strictly higher-entropy layers for full GPU residency.
    double min_full_h = 1e9, max_off_h = -1.0;
    for (int l = 0; l < L; ++l) {
        if (entropy_plan.full_gpu[static_cast<size_t>(l)]) {
            min_full_h = std::min(min_full_h, entropy_plan.entropies[static_cast<size_t>(l)]);
        } else {
            max_off_h = std::max(max_off_h, entropy_plan.entropies[static_cast<size_t>(l)]);
        }
    }
    CHECK(min_full_h + 1e-12 >= max_off_h, "full GPU layers must have >= entropy than offload layers");
    CHECK(entropy_plan.total_full_gpu_layers() == 20, "full_gpu_layers count mismatch");
    CHECK(entropy_plan.total_offload_cache_slots() == 168, "total_offload_cache_slots mismatch");
    CHECK(entropy_plan.expected_overall_hit_rate > uniform_plan.expected_overall_hit_rate,
          "entropy placement expected hit rate must exceed uniform placement");

    // 3) Generate independent evaluation trace (3000 tokens).
    constexpr int kEvalSteps = 3000;
    std::mt19937_64 rng_eval(777888999ULL);
    std::vector<std::vector<std::vector<int>>> eval_trace(
        kEvalSteps, std::vector<std::vector<int>>(L));
    for (int s = 0; s < kEvalSteps; ++s) {
        for (int l = 0; l < L; ++l) {
            samplers[static_cast<size_t>(l)].sample_topk(K, rng_eval, eval_trace[static_cast<size_t>(s)][static_cast<size_t>(l)]);
        }
    }

    auto run_eval = [&](const PlacementPlan& plan, EvictionPolicy pol, bool do_prewarm) -> CacheStats {
        CacheConfig cfg;
        cfg.policy = pol;
        ExpertCacheManager mgr(plan, cfg);
        if (do_prewarm) {
            PrewarmPlan pw = generate_prewarm_plan(offline_trace, plan, cfg);
            mgr.prewarm(pw, &offline_trace);
        }
        for (int s = 0; s < kEvalSteps; ++s) {
            for (int l = 0; l < L; ++l) {
                mgr.access_topk(l, eval_trace[static_cast<size_t>(s)][static_cast<size_t>(l)]);
            }
        }
        return mgr.stats();
    };

    const CacheStats st_base = run_eval(uniform_plan, EvictionPolicy::LRU, false);
    const CacheStats st_ent_lru = run_eval(entropy_plan, EvictionPolicy::LRU, false);
    const CacheStats st_uni_slru = run_eval(uniform_plan, EvictionPolicy::SLRU_LFU, false);
    const CacheStats st_ent_slru = run_eval(entropy_plan, EvictionPolicy::SLRU_LFU, false);
    const CacheStats st_full_opt = run_eval(entropy_plan, EvictionPolicy::SLRU_LFU, true);

    const double base_all = st_base.overall_hit_rate() * 100.0;
    const double base_off = st_base.offload_hit_rate() * 100.0;
    const double opt_all = st_full_opt.overall_hit_rate() * 100.0;
    const double opt_off = st_full_opt.offload_hit_rate() * 100.0;

    std::printf("\n=== Zipf Synthetic Trace Benchmark (48L x 256E, top-8, mean alpha=%.2f, 20 full GPU + 168 slots) ===\n",
                actual_mean);
    std::printf("  1. Uniform + LRU (baseline)            : overall = %6.2f%% | offload = %6.2f%%\n",
                base_all, base_off);
    std::printf("  2. Entropy + LRU                       : overall = %6.2f%% | offload = %6.2f%% (delta overall %+.2f pp)\n",
                st_ent_lru.overall_hit_rate() * 100.0, st_ent_lru.offload_hit_rate() * 100.0,
                st_ent_lru.overall_hit_rate() * 100.0 - base_all);
    std::printf("  3. Uniform + SLRU_LFU (cold)           : overall = %6.2f%% | offload = %6.2f%% (delta overall %+.2f pp)\n",
                st_uni_slru.overall_hit_rate() * 100.0, st_uni_slru.offload_hit_rate() * 100.0,
                st_uni_slru.overall_hit_rate() * 100.0 - base_all);
    std::printf("  4. Entropy + SLRU_LFU (cold)           : overall = %6.2f%% | offload = %6.2f%% (delta overall %+.2f pp)\n",
                st_ent_slru.overall_hit_rate() * 100.0, st_ent_slru.offload_hit_rate() * 100.0,
                st_ent_slru.overall_hit_rate() * 100.0 - base_all);
    std::printf("  5. Entropy + SLRU_LFU + Prewarm (OPT07): overall = %6.2f%% | offload = %6.2f%% (delta overall %+.2f pp, offload %+.2f pp)\n",
                opt_all, opt_off, opt_all - base_all, opt_off - base_off);

    CHECK(opt_all - base_all >= 5.0, "overall hit rate gain must be >= +5.0 pp");
    CHECK(opt_off - base_off >= 8.0, "offload hit rate gain must be >= +8.0 pp");
    CHECK(opt_all >= st_ent_slru.overall_hit_rate() * 100.0 - 0.05,
          "offline prewarm should match or beat cold start");
    std::printf("[PASS] test_zipf_end_to_end_benchmark\n");
    return 0;
}

int test_drift_adaptation() {
    // Verify global LFU decay allows cache to adapt when the hot expert set shifts completely.
    PlacementPlan plan;
    plan.num_layers = 1;
    plan.num_experts = 256;
    plan.full_gpu = {false};
    plan.cache_slots = {8};
    plan.offload_layer_ids = {0};

    CacheConfig cfg;
    cfg.policy = EvictionPolicy::SLRU_LFU;
    cfg.decay_interval = 256;
    cfg.decay_factor = 0.5;
    ExpertCacheManager mgr(plan, cfg);

    // Phase 1: experts 0..7 are hot.
    const std::vector<int> phase1 = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int s = 0; s < 300; ++s) mgr.access_topk(0, phase1);
    CHECK(mgr.stats().offload_hit_rate() > 0.95, "phase 1 should saturate near 100%");

    // Phase 2: hot set shifts completely to experts 100..107.
    const std::vector<int> phase2 = {100, 101, 102, 103, 104, 105, 106, 107};
    for (int s = 0; s < 300; ++s) mgr.access_topk(0, phase2);
    mgr.reset_stats();
    for (int s = 0; s < 200; ++s) mgr.access_topk(0, phase2);
    const double post_drift_hr = mgr.stats().offload_hit_rate() * 100.0;
    std::printf("[INFO] post-drift steady-state hit rate: %.2f%%\n", post_drift_hr);
    CHECK(post_drift_hr > 95.0, "SLRU_LFU must adapt to hot-set drift via global score decay");
    std::printf("[PASS] test_drift_adaptation\n");
    return 0;
}

}  // namespace

int main() {
    if (test_entropy_math() != 0) return 1;
    if (test_persistence_roundtrip() != 0) return 1;
    if (test_small_slot_thrashing_avoidance() != 0) return 1;
    if (test_zipf_end_to_end_benchmark() != 0) return 1;
    if (test_drift_adaptation() != 0) return 1;
    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}

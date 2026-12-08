// src/qwen35/adaptive_topk.cuh - Opt-in Adaptive Top-K pruning for Host-only MoE layers (Issue #13).
//
// Mitigates Bias-Rank inversion when pruning Host-layer active experts (e.g. top-8 -> top-6):
//   Step 1: Select 8 candidates via top-8(z + bias) (or top-8(z) if bias == nullptr).
//   Step 2: Re-sort the 8 candidates in descending order of UNBIASED logits `z`, and drop entries
//           beyond `host_topk` (writing `-1` sentinels and `0.0f` weights into the fixed 8-slot
//           D2H packet so `SplitGraphs` CUDA Graph capture and packet layout stay unchanged).
//   Step 3: Re-normalize softmax weights over the remaining `host_topk` unbiased logits to sum to 1.
//   Step 4: Always force K=8 for prefill (T > 1) and the last 4 layers (`layer >= n_layers - 4`).
//           Never dynamically drop general PAD frames to K=4.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::qwen35::adaptive {

constexpr int kMaxExpertsPerLane = 16;  // supports up to 512 experts (32 lanes * 16)
constexpr int kMaxTopK = 16;
constexpr int kProtectedTailLayers = 4;

/// Parse `STRATA_HOST_TOPK` from environment. Returns `k_full` (disabled) when unset or out of range.
inline int host_topk_from_env(int k_full) {
    const char* v = std::getenv("STRATA_HOST_TOPK");
    if (!v || !*v) return k_full;
    const int k = std::atoi(v);
    if (k < 1 || k >= k_full) return k_full;
    return k;
}

/// Step 4 guard: pruning is only active for T==1 decode on Host-only layers before the final 4 layers.
inline bool should_prune_host(int host_topk, int k_full, int T, size_t layer, size_t n_layers, bool is_host_only,
                              int n_expert = 256) {
    if (!is_host_only) return false;
    if (T != 1) return false;  // Prefill (T > 1) always keeps full K
    if (n_layers <= static_cast<size_t>(kProtectedTailLayers) ||
        layer >= n_layers - static_cast<size_t>(kProtectedTailLayers)) {
        return false;  // Final 4 layers (and MTP layer) always keep full K
    }
    return host_topk >= 1 && host_topk < k_full && k_full <= kMaxTopK &&
           n_expert > 0 && n_expert <= 32 * kMaxExpertsPerLane;
}

/// Single-warp T==1 adaptive top-k router with Bias-Rank inversion mitigation.
/// Writes fixed `k_full` slots to `ids` and `weights`, with `-1` / `0.0f` sentinels for pruned slots.
__global__ void __launch_bounds__(32) k_route_topk_adaptive_host(const float* __restrict__ logits,
                                                                 const float* __restrict__ bias,
                                                                 int32_t* __restrict__ ids,
                                                                 float* __restrict__ weights,
                                                                 int n_expert, int k_full, int k_keep) {
    const int lane = threadIdx.x;
    __shared__ int32_t s_id[kMaxTopK];
    __shared__ float s_raw[kMaxTopK];

    float raw[kMaxExpertsPerLane];
    float sel[kMaxExpertsPerLane];
#pragma unroll
    for (int i = 0; i < kMaxExpertsPerLane; ++i) {
        const int idx = lane + i * 32;
        if (idx < n_expert) {
            float rv = logits[idx];
            if (__isnanf(rv)) rv = -INFINITY;
            else if (rv > FLT_MAX) rv = FLT_MAX;
            const float bv = bias ? bias[idx] : 0.0f;
            float sv;
            if (__isnanf(bv) || rv == -INFINITY || bv == -INFINITY) {
                sv = -INFINITY;
            } else {
                sv = rv + bv;
                if (__isnanf(sv)) sv = -INFINITY;
                else if (sv > FLT_MAX) sv = FLT_MAX;
            }
            raw[i] = rv;
            sel[i] = sv;
        } else {
            raw[i] = -INFINITY;
            sel[i] = -INFINITY;
        }
    }

    // Step 1: cand[0..k_full-1] = topK(z + bias) with lower-index tie-breaking (excluding already-selected -INFINITY).
    for (int rank = 0; rank < k_full; ++rank) {
        float best_sel = -INFINITY;
        float best_raw = -FLT_MAX;
        int expert = INT32_MAX;
#pragma unroll
        for (int i = 0; i < kMaxExpertsPerLane; ++i) {
            const int idx = lane + i * 32;
            if (idx < n_expert && sel[i] > -INFINITY && (expert == INT32_MAX || sel[i] > best_sel)) {
                best_sel = sel[i];
                best_raw = raw[i];
                expert = idx;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float osel = __shfl_xor_sync(0xffffffffu, best_sel, mask, 32);
            const float oraw = __shfl_xor_sync(0xffffffffu, best_raw, mask, 32);
            const int oid = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (osel > best_sel || (osel == best_sel && oid < expert)) {
                best_sel = osel;
                best_raw = oraw;
                expert = oid;
            }
        }
        if (expert < n_expert) {
            if ((expert & 31) == lane) sel[expert >> 5] = -INFINITY;
            if (lane == 0) {
                s_id[rank] = expert;
                s_raw[rank] = best_raw;
            }
        } else if (lane == 0) {
            s_id[rank] = -1;
            s_raw[rank] = -INFINITY;
        }
    }
    __syncwarp();

    // Step 2 & Step 3 (lane 0): re-sort candidates by unbiased `z`, drop beyond `k_keep` with `-1` sentinels,
    // and re-normalize softmax weights over the remaining valid entries to sum to 1.
    if (lane == 0) {
        for (int i = 1; i < k_full; ++i) {
            const float key_raw = s_raw[i];
            const int32_t key_id = s_id[i];
            int j = i - 1;
            while (j >= 0 && (s_id[j] < 0 || (key_id >= 0 && (s_raw[j] < key_raw ||
                                                              (s_raw[j] == key_raw && s_id[j] > key_id))))) {
                s_raw[j + 1] = s_raw[j];
                s_id[j + 1] = s_id[j];
                --j;
            }
            s_raw[j + 1] = key_raw;
            s_id[j + 1] = key_id;
        }

        int valid_k = 0;
        while (valid_k < k_keep && s_id[valid_k] >= 0) ++valid_k;
        if (valid_k == 0) {
            for (int k = 0; k < k_full; ++k) {
                ids[k] = -1;
                weights[k] = 0.0f;
            }
            return;
        }

        const float mx = s_raw[0];
        if (!isfinite(mx)) {
            const float uni = 1.0f / static_cast<float>(valid_k);
            for (int k = 0; k < k_full; ++k) {
                ids[k] = (k < valid_k) ? s_id[k] : -1;
                weights[k] = (k < valid_k) ? uni : 0.0f;
            }
            return;
        }
        float w_buf[kMaxTopK];
        float sum = 0.0f;
        for (int k = 0; k < valid_k; ++k) {
            const float ew = (s_raw[k] > -INFINITY) ? expf(s_raw[k] - mx) : 0.0f;
            w_buf[k] = ew;
            sum += ew;
        }
        const float inv_sum = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : (1.0f / static_cast<float>(valid_k));
        for (int k = 0; k < k_full; ++k) {
            if (k < valid_k) {
                ids[k] = s_id[k];
                weights[k] = (sum > 0.0f && isfinite(sum)) ? (w_buf[k] * inv_sum) : inv_sum;
            } else {
                ids[k] = -1;
                weights[k] = 0.0f;
            }
        }
    }
}

/// Minimal hook for q36_engine.cu: returns true if adaptive host-layer pruning handled routing.
inline bool try_route_host_t1(const float* logits, const float* bias, int32_t* ids, float* weights,
                              int n_expert, int k_full, int T, size_t layer, size_t n_layers,
                              bool is_host_only, cudaStream_t st) {
    const int k_keep = host_topk_from_env(k_full);
    if (!should_prune_host(k_keep, k_full, T, layer, n_layers, is_host_only, n_expert)) return false;
    k_route_topk_adaptive_host<<<1, 32, 0, st>>>(logits, bias, ids, weights, n_expert, k_full, k_keep);
    return true;
}

/// CPU-side T==1 host-only expert execution and weighted combine skipping `-1` sentinel slots.
/// Returns the number of active experts actually executed.
template <typename JobT, typename PoolPtrT, typename FmtT, typename ActPtrT>
inline int run_host_experts_t1(PoolPtrT& pool, const FmtT& fmt, const uint8_t* hblobs, size_t stride,
                               ActPtrT acts, const int32_t* ids_src, const float* ewts_src,
                               int Kp, int N, float* cpu_out, float* h_moe_out,
                               const uint8_t* direct_src_g = nullptr, size_t direct_src_gsz = 0,
                               const FmtT* direct_fmts = nullptr) {
    JobT jbuf[kMaxTopK];
    float active_w[kMaxTopK];
    int n_active = 0;
    for (int k = 0; k < Kp; ++k) {
        const int32_t id = ids_src[k];
        if (id < 0) continue;
        if (hblobs) {
            jbuf[n_active].blob = hblobs + static_cast<size_t>(id) * stride;
            jbuf[n_active].fmt = nullptr;
        } else {
            jbuf[n_active].blob = direct_src_g + static_cast<size_t>(id) * direct_src_gsz;
            jbuf[n_active].fmt = &direct_fmts[id];
        }
        jbuf[n_active].nact[0] = acts;
        jbuf[n_active].out[0] = cpu_out + static_cast<size_t>(n_active) * N;
        jbuf[n_active].nt = 1;
        active_w[n_active] = ewts_src[k];
        ++n_active;
    }
    if (n_active == 0) {
        std::memset(h_moe_out, 0, static_cast<size_t>(N) * sizeof(float));
        return 0;
    }
    pool->run_split_multi_native(fmt, jbuf, n_active);
    const float w0 = active_w[0];
    const float* __restrict__ p0 = cpu_out;
    float* __restrict__ out = h_moe_out;
    for (int i = 0; i < N; ++i) out[i] = w0 * p0[i];
    for (int k = 1; k < n_active; ++k) {
        const float wk = active_w[k];
        const float* __restrict__ pk = cpu_out + static_cast<size_t>(k) * N;
        for (int i = 0; i < N; ++i) out[i] = std::fma(wk, pk[i], out[i]);
    }
    return n_active;
}

}  // namespace strata::qwen35::adaptive

#pragma once
// src/qsa27b/qsa27b_kernels.cuh - the device kernels of the QSA v2 attention: the sparse indexer, the selected-block attention over
// an FP16 KV cache, the latent (MLA) KV cache, and the context half of the DFly2 drafter's attention over either cache.
// The trunk's kernels are in ../qwen35_common/ (compiled once, strata_qwen35_common).
#include "../qwen35_common/qwen35_math.cuh"
#include "../qwen35_common/qwen35_types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 720
#error "Volta SM70/SM72 WMMA fragment mapping required"
#endif

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::qsa27b {

using namespace strata::qwen35_common;

static constexpr int kQsaBlock = 4;
static constexpr int kQsaIdxDim = 128;
static constexpr int kQsaIdxHeads = 4;
static constexpr int kQsaTopBlocks = 512;   // 512 * 4 = 2048 tokens
static constexpr int kQsaAttnSplits = 8;    // Split-K partitions for sparse attention
static constexpr int kMlaDecSplits = 32;        // Split-K partitions for Shared-KV WMMA decode/verify/DFly2 MLA
static constexpr int kIdxScoreDecodeCTAs = 160; // Fixed persistent grid (2 CTAs/SM x 80 SMs) for long-context decode/verify

struct TwoPhaseKvDesc {
    const uint8_t* base_c_kv;
    const uint8_t* base_k_rope;
    const float*   base_k_inv_rms;
    const int32_t* d_split_pos;
    int            gen_cap;
};

// Milestone 9: Tensor Core Dense Causal Prefill Attention helpers (Volta HMMA.884 via cuBLAS)
__global__ void k_attn_tc_pack_q(const float* __restrict__ q, __half* __restrict__ q_tc,
                                 int T, int H, int HKV, int HD) {
    const int G = H / HKV;
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    const int kh = head / G;
    const int g  = head % G;
    const size_t dst = ((size_t) kh * (G * T) + (size_t) g * T + t) * HD + d;
    q_tc[dst] = __float2half(q[((size_t) t * H + head) * HD + d]);
}

__global__ void __launch_bounds__(256) k_attn_tc_causal_softmax(const float* __restrict__ S,
                                                                __half* __restrict__ P,
                                                                int T, int G, int L, int p0) {
    __shared__ float sh[32];
    const int row = blockIdx.x;          // 0 .. HKV * G * T - 1
    const int t = row % T;
    const int max_j = p0 + t;
    const float* sr = S + (size_t) row * L;
    __half* pr = P + (size_t) row * L;

    float mx = -1e30f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        mx = fmaxf(mx, sr[j]);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (threadIdx.x == 0) sh[0] = mx;
    __syncthreads();
    mx = sh[0];
    __syncthreads();

    float sm = 0.0f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        sm += expf(sr[j] - mx);
    }
    sm = block_sum(sm, sh);
    const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;

    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        pr[j] = (j <= max_j) ? __float2half(expf(sr[j] - mx) * inv) : __float2half(0.0f);
    }
}

__global__ void k_attn_tc_unpack_gate(const float* __restrict__ o_tc,
                                      const float* __restrict__ gate,
                                      float* __restrict__ att,
                                      int T, int H, int HKV, int HD) {
    const int G = H / HKV;
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    const int kh = head / G;
    const int g  = head % G;
    const size_t src = ((size_t) kh * (G * T) + (size_t) g * T + t) * HD + d;
    const size_t dst = ((size_t) t * H + head) * HD + d;
    att[dst] = o_tc[src] * (1.0f / (1.0f + expf(-gate[dst])));
}

// ---- QSA v2 Indexer Kernels ----

static constexpr int kQsaIdxPreRing = 4096;

__global__ void k_qsa_v2_k_append(const float* k_raw, const float* pre_w, __half* k_pre_cache,
                                  const int32_t* d_pos, int T, int ctx, float eps) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    if (pos >= ctx) return;
    const int i = threadIdx.x;
    const float v = k_raw[(size_t) t * kQsaIdxDim + i];
    const float s = block_sum(v * v, sh);
    const float r = rsqrtf(s / (float) kQsaIdxDim + eps);
    k_pre_cache[(size_t) (pos & (kQsaIdxPreRing - 1)) * kQsaIdxDim + i] = __float2half(v * r * pre_w[i]);
}

template <bool TWO_PHASE = false>
__global__ void k_qsa_v2_k_pool_dyn(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                    const int32_t* d_pos, int T, int max_blks, int n_rot, float rope_base, float eps,
                                    const int32_t* d_split_pos = nullptr, int gen_blks = 0) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int p0 = *d_pos;
    const int blk0 = p0 / kQsaBlock;
    const int n_blks = (p0 + T) / kQsaBlock - blk0;
    if ((int) blockIdx.x >= n_blks) return;
    const int b = blk0 + blockIdx.x;
    const int lb = TWO_PHASE ? (b - ((*d_split_pos) >> 2)) : b;
    if (TWO_PHASE) {
        if (lb < 0 || lb >= gen_blks || b >= max_blks) return;
    } else {
        if (b < 0 || b >= max_blks) return;
    }
    const int tid = threadIdx.x;
    float v = 0.0f;
    for (int j = 0; j < kQsaBlock; ++j) {
        v += __half2float(k_pre_cache[(size_t) ((b * kQsaBlock + j) & (kQsaIdxPreRing - 1)) * kQsaIdxDim + tid]);
    }
    v *= (1.0f / (float) kQsaBlock);
    const float inv = rsqrtf(block_sum(v * v, sh) / (float) kQsaIdxDim + eps);
    buf[tid] = v * inv * k_norm_w[tid];
    __syncthreads();
    const int half = n_rot / 2;
    const int rope_pos = b * kQsaBlock;
    float out_v = buf[tid];
    if (tid < n_rot) {
        const int p = tid < half ? tid : tid - half;
        const float theta = (float) rope_pos * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        out_v = tid < half ? buf[tid] * cs - buf[tid + half] * sn : buf[tid - half] * sn + buf[tid] * cs;
    }
    idx_pooled[(size_t) (TWO_PHASE ? lb : b) * kQsaIdxDim + tid] = __float2half(out_v);
}

template <bool TWO_PHASE = false>
__global__ void k_qsa_v2_k_pool(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                int blk0, int n_blks, int n_rot, float rope_base, float eps,
                                const int32_t* d_split_pos = nullptr, int gen_blks = 0) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int b = blk0 + blockIdx.x;
    const int lb = TWO_PHASE ? (b - ((*d_split_pos) >> 2)) : b;
    if constexpr (TWO_PHASE) {
        if (lb < 0 || lb >= gen_blks) return;
    }
    const int i = threadIdx.x;
    const int p0 = b * kQsaBlock;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kQsaBlock; ++j) {
        acc += __half2float(k_pre_cache[(size_t) ((p0 + j) & (kQsaIdxPreRing - 1)) * kQsaIdxDim + i]);
    }
    const float m = acc * 0.25f;
    const float s = block_sum(m * m, sh);
    const float r = rsqrtf(s / (float) kQsaIdxDim + eps);
    buf[i] = m * r * k_norm_w[i];
    __syncthreads();
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) p0 * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    idx_pooled[(size_t) (TWO_PHASE ? lb : b) * kQsaIdxDim + i] = __float2half(v);
}

__global__ void k_qsa_v2_q_prep(const float* q_raw, const float* q_norm_w, float* q_out,
                                const int32_t* d_pos, int n_rot, float rope_base, float eps) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int h = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    const int i = threadIdx.x;
    const float v0 = q_raw[((size_t) t * kQsaIdxHeads + h) * kQsaIdxDim + i];
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) kQsaIdxDim + eps);
    buf[i] = v0 * r * q_norm_w[i];
    __syncthreads();
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) pos * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    q_out[((size_t) t * kQsaIdxHeads + h) * kQsaIdxDim + i] = v;
}

template <bool TWO_PHASE = false>
__global__ void k_qsa_v2_score(const float* q_idx, const __half* idx_pooled, float* scores,
                               const int32_t* d_pos, int max_blks,
                               const __half* idx_base = nullptr, const int32_t* d_split_pos = nullptr, int gen_blks = 0) {
    const int pos0 = *d_pos;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blks) return;
    const int pos = pos0 + t;
    const int n_completed = pos / kQsaBlock;
    if (b >= n_completed) {
        if (lane == 0) scores[(size_t) t * max_blks + b] = -1e30f;
        return;
    }
    const int split_blk = TWO_PHASE ? ((*d_split_pos) >> 2) : 0;
    const __half* kb = idx_pooled + (size_t) b * kQsaIdxDim;
    if constexpr (TWO_PHASE) {
        if (b < split_blk) kb = idx_base + (size_t) b * kQsaIdxDim;
        else               kb = idx_pooled + (size_t) min(max(0, b - split_blk), max(0, gen_blks - 1)) * kQsaIdxDim;
    }
    const float* qt = q_idx + (size_t) t * kQsaIdxHeads * kQsaIdxDim;
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kQsaIdxHeads; ++h) {
        float dot = 0.0f;
        const float* qh = qt + h * kQsaIdxDim;
#pragma unroll
        for (int i = lane; i < kQsaIdxDim; i += 32) {
            dot = fmaf(qh[i], __half2float(kb[i]), dot);
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) scores[(size_t) t * max_blks + b] = total;
}

// Volta HMMA.884 Tiled Indexer Scoring for Prefill (T_tile=16 x B_tile=64, 34.8 KB static SMEM -> 2 CTAs/SM)
// Reuses idx_pooled across 16 query tokens (16x HBM bandwidth reduction) + causal early tile skip!
template <bool TWO_PHASE = false>
__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_wmma(const float* __restrict__ q_idx,
                         const __half* __restrict__ idx_pooled,
                         float* __restrict__ scores,
                         const int32_t* __restrict__ d_pos,
                         int T, int max_blks,
                         const __half* __restrict__ idx_base = nullptr,
                         const int32_t* __restrict__ d_split_pos = nullptr,
                         int gen_blks = 0) {
    using namespace nvcuda;
    __shared__ __align__(16) char smem[64 * 136 * 2 + 64 * 136 * 2];
    __half* sh_q = reinterpret_cast<__half*>(smem);
    __half* sh_k = sh_q + 64 * 136;

    const int pos0 = *d_pos;
    const int b_base = blockIdx.x * 64;
    const int t_base = blockIdx.y * 16;
    const int bt_cnt = min(16, T - t_base);
    if (bt_cnt <= 0) return;
    const int tid = threadIdx.x;

    const int max_comp_tile = (pos0 + t_base + bt_cnt - 1) / kQsaBlock;
    if (b_base >= max_comp_tile) {
        for (int idx = tid; idx < bt_cnt * 64; idx += 256) {
            const int bt = idx >> 6;
            const int b = b_base + (idx & 63);
            if (b < max_blks) scores[(size_t) (t_base + bt) * max_blks + b] = -1e30f;
        }
        return;
    }

    // Load Q[t_base..+15, 0..3, 0..127] (float4 -> 2x half2) into sh_q[64][136]
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int row = idx >> 5;
        const int col4 = idx & 31;
        const int bt = row >> 2;
        uint2 u = make_uint2(0, 0);
        if (bt < bt_cnt) {
            const int h = row & 3;
            const float4 fv = __ldg(
                reinterpret_cast<const float4*>(q_idx + ((size_t) (t_base + bt) * kQsaIdxHeads + h) * kQsaIdxDim) + col4);
            const __half2 h0 = __halves2half2(__float2half(fv.x), __float2half(fv.y));
            const __half2 h1 = __halves2half2(__float2half(fv.z), __float2half(fv.w));
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
        }
        *reinterpret_cast<uint2*>(sh_q + row * 136 + col4 * 4) = u;
    }

    // Load K[b_base..+63, 0..127] (int4 = 8 halfs) into sh_k[64][136]
    const int split_blk = TWO_PHASE ? ((*d_split_pos) >> 2) : 0;
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int row = idx >> 4;
        const int col = (idx & 15) * 8;
        const int b = b_base + row;
        int4 v = make_int4(0, 0, 0, 0);
        if constexpr (!TWO_PHASE) {
            if (b < max_blks) {
                v = __ldg(reinterpret_cast<const int4*>(idx_pooled + (size_t) b * kQsaIdxDim + col));
            }
        } else {
            if (b < split_blk) {
                v = __ldg(reinterpret_cast<const int4*>(idx_base + (size_t) b * kQsaIdxDim + col));
            } else if (b < max_blks && (b - split_blk) < gen_blks) {
                v = __ldg(reinterpret_cast<const int4*>(idx_pooled + (size_t) (b - split_blk) * kQsaIdxDim + col));
            }
        }
        *reinterpret_cast<int4*>(sh_k + row * 136 + col) = v;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int m_tile = warp_id >> 1;  // 0..3
    const int n_half = warp_id & 1;   // 0..1

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb0, kb1;
        wmma::load_matrix_sync(qa, sh_q + (m_tile * 16) * 136 + kk, 136);
        wmma::load_matrix_sync(kb0, sh_k + (n_half * 32) * 136 + kk, 136);
        wmma::load_matrix_sync(kb1, sh_k + (n_half * 32 + 16) * 136 + kk, 136);
        wmma::mma_sync(c0, qa, kb0, c0);
        wmma::mma_sync(c1, qa, kb1, c1);
    }
    __syncthreads();

    float* sh_s = reinterpret_cast<float*>(smem);  // 64 * 68 floats = 17,408 B <= 34,816 B
    wmma::store_matrix_sync(sh_s + (m_tile * 16) * 68 + n_half * 32, c0, 68, wmma::mem_row_major);
    wmma::store_matrix_sync(sh_s + (m_tile * 16) * 68 + n_half * 32 + 16, c1, 68, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < bt_cnt * 64; idx += 256) {
        const int bt = idx >> 6;
        const int bl = idx & 63;
        const int b = b_base + bl;
        if (b < max_blks) {
            const int n_comp_t = (pos0 + t_base + bt) / kQsaBlock;
            if (b >= n_comp_t) {
                scores[(size_t) (t_base + bt) * max_blks + b] = -1e30f;
            } else {
                const int r0 = bt * 4;
                const float s = fmaxf(0.0f, sh_s[(r0 + 0) * 68 + bl])
                              + fmaxf(0.0f, sh_s[(r0 + 1) * 68 + bl])
                              + fmaxf(0.0f, sh_s[(r0 + 2) * 68 + bl])
                              + fmaxf(0.0f, sh_s[(r0 + 3) * 68 + bl]);
                scores[(size_t) (t_base + bt) * max_blks + b] = s;
            }
        }
    }
}

// Fixed-grid persistent Indexer scoring for T <= 8 decode/verify across arbitrary context lengths (100% CUDA-Graph safe).
// Reads idx_pooled[b] once per block across all t = 0..T-1 with bit-identical FMA/shuffle math independent of T.
template <bool TWO_PHASE = false>
__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_decode(const float* __restrict__ q_idx,
                      const __half* __restrict__ idx_pooled,
                      float* __restrict__ scores,
                      const int32_t* __restrict__ d_pos,
                      int T, int max_blks,
                      const __half* __restrict__ idx_base = nullptr,
                      const int32_t* __restrict__ d_split_pos = nullptr,
                      int gen_blks = 0) {
    __shared__ float sh_q[8][kQsaIdxHeads][kQsaIdxDim];
    const int tid = threadIdx.x;
    const int n4 = (T * kQsaIdxHeads * kQsaIdxDim) >> 2;
    const float4* q_src4 = reinterpret_cast<const float4*>(q_idx);
    float4* q_dst4 = reinterpret_cast<float4*>(&sh_q[0][0][0]);
    for (int i = tid; i < n4; i += 256) {
        q_dst4[i] = __ldg(q_src4 + i);
    }
    __syncthreads();

    const int pos0 = *d_pos;
    const int max_comp = min(max_blks, (pos0 + T - 1) / kQsaBlock);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * 8 + warp_id;
    const int n_warps = gridDim.x * 8;

    const int split_blk = TWO_PHASE ? ((*d_split_pos) >> 2) : 0;
    for (int b = g_warp; b < max_comp; b += n_warps) {
        const __half* src_b = idx_pooled + (size_t) b * kQsaIdxDim;
        if constexpr (TWO_PHASE) {
            if (b < split_blk) src_b = idx_base + (size_t) b * kQsaIdxDim;
            else               src_b = idx_pooled + (size_t) min(b - split_blk, max(0, gen_blks - 1)) * kQsaIdxDim;
        }
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_b + lane * 4));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        for (int t = 0; t < T; ++t) {
            const int n_comp_t = (pos0 + t) / kQsaBlock;
            if (b >= n_comp_t) {
                if (lane == 0) scores[(size_t) t * max_blks + b] = -1e30f;
                continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kQsaIdxHeads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&sh_q[t][h][lane * 4]);
                float dot = fmaf(qv.x, f0.x, fmaf(qv.y, f0.y, fmaf(qv.z, f1.x, qv.w * f1.y)));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                if (dot > 0.0f) total += dot;
            }
            if (lane == 0) scores[(size_t) t * max_blks + b] = total;
        }
    }
}

__device__ __forceinline__ uint32_t qsa_f32_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(512, 1)
k_qsa_v2_select_topk(const float* scores, int32_t* top_blocks, int32_t* n_sel_out,
                     const int32_t* d_pos, int max_blks, int top_k) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int n_completed = pos / kQsaBlock;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t* dst = top_blocks + (size_t) t * top_k;
    if (n_completed <= top_k) {
        for (int i = tid; i < n_completed; i += 512) dst[i] = i;
        if (tid == 0) n_sel_out[t] = n_completed;
        return;
    }

    __shared__ uint32_t s_hist[2048], s_wsum[16], s_wsum_eq[16];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem, s_emitted_eq, s_emitted_all, s_chunk_gt, s_chunk_eq;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = top_k;
        s_emitted_eq = 0;
        s_emitted_all = 0;
    }
    __syncthreads();

    const float* sc = scores + (size_t) t * max_blks;
    const int shifts[3] = {21, 10, 0};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const int nbins_arr[3] = {2048, 2048, 1024};

    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p], nb = nbins_arr[p];
        const uint32_t bm = bmasks[p], pref = s_prefix, mask = s_mask;
        for (int b = tid; b < nb; b += 512) s_hist[b] = 0u;
        __syncthreads();

        auto hist_one = [&](bool valid, float val) {
            const uint32_t ord = valid ? qsa_f32_to_ord(val) : 0u;
            const bool hit = valid && ((ord & mask) == pref);
            if (__ballot_sync(0xffffffffu, hit)) {
                const uint32_t key = hit ? ((ord >> shift) & bm) : 0xFFFFFFFFu;
                const uint32_t m_same = __match_any_sync(0xffffffffu, key);
                if (hit && lane == (__ffs((int) m_same) - 1)) {
                    atomicAdd(&s_hist[key], (uint32_t) __popc(m_same));
                }
            }
        };

        if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
            const int n4 = n_completed >> 2;
            const int n4_pad = (n4 + 511) & ~511;
            const float4* sc4 = reinterpret_cast<const float4*>(sc);
            for (int i4 = tid; i4 < n4_pad; i4 += 512) {
                const bool v4 = (i4 < n4);
                const float4 fv = v4 ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                hist_one(v4, fv.x);
                hist_one(v4, fv.y);
                hist_one(v4, fv.z);
                hist_one(v4, fv.w);
            }
            const int tail0 = n4 << 2;
            if (tail0 + tid < n_completed) {
                const uint32_t ord = qsa_f32_to_ord(__ldg(sc + tail0 + tid));
                if ((ord & mask) == pref) atomicAdd(&s_hist[(ord >> shift) & bm], 1u);
            }
        } else {
            const int n_pad = (n_completed + 511) & ~511;
            for (int i = tid; i < n_pad; i += 512) {
                hist_one(i < n_completed, (i < n_completed) ? __ldg(sc + i) : 0.0f);
            }
        }
        __syncthreads();

        const int per_t = nb >> 9;
        const int base_rev = tid * per_t;
        uint32_t local_sum = 0u, c_arr[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < per_t) {
                c_arr[j] = s_hist[(nb - 1) - (base_rev + j)];
                local_sum += c_arr[j];
            }
        }
        uint32_t wv = local_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane == 31) s_wsum[warp] = wv;
        __syncthreads();

        if (warp == 0) {
            uint32_t gv = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) gv += n;
            }
            if (lane < 16) s_wsum[lane] = gv;
        }
        __syncthreads();

        const uint32_t t_end = ((warp > 0) ? s_wsum[warp - 1] : 0u) + wv;
        const uint32_t t_beg = t_end - local_sum;
        const uint32_t rem = (uint32_t) s_rem;
        __syncthreads();
        if (t_beg < rem && rem <= t_end) {
            uint32_t run = t_beg;
            for (int j = 0; j < per_t; ++j) {
                const uint32_t prev = run;
                run += c_arr[j];
                if (prev < rem && rem <= run) {
                    s_prefix = pref | ((uint32_t) ((nb - 1) - (base_rev + j)) << shift);
                    s_mask = mask | (bm << shift);
                    s_rem = (int) (rem - prev);
                    break;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem;
    const uint32_t lmask = (1u << lane) - 1u;

    for (int base = 0; base < n_completed; base += 512) {
        const int cur_eq = s_emitted_eq;
        const int cur_all = s_emitted_all;
        if (cur_all >= top_k) break;

        const int idx = base + tid;
        const uint32_t ord = (idx < n_completed) ? qsa_f32_to_ord(__ldg(sc + idx)) : 0u;
        const int is_gt = (idx < n_completed && ord > thresh) ? 1 : 0;
        const int is_eq = (idx < n_completed && ord == thresh) ? 1 : 0;
        if (!__syncthreads_or(is_gt | is_eq)) continue;
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int wpos_gt = __popc(m_gt & lmask);
        const int wpos_eq = __popc(m_eq & lmask);
        if (lane == 31) {
            s_wsum[warp] = (uint32_t) __popc(m_gt);
            s_wsum_eq[warp] = (uint32_t) __popc(m_eq);
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t gv_gt = (lane < 16) ? s_wsum[lane] : 0u;
            uint32_t gv_eq = (lane < 16) ? s_wsum_eq[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t n_gt = __shfl_up_sync(0xffffffffu, gv_gt, off);
                uint32_t n_eq = __shfl_up_sync(0xffffffffu, gv_eq, off);
                if (lane >= off) { gv_gt += n_gt; gv_eq += n_eq; }
            }
            if (lane < 16) {
                s_wsum[lane] = gv_gt;
                s_wsum_eq[lane] = gv_eq;
            }
            if (lane == 15) {
                s_chunk_gt = (int) gv_gt;
                s_chunk_eq = (int) gv_eq;
            }
        }
        __syncthreads();

        const int woff_gt = (warp > 0) ? (int) s_wsum[warp - 1] : 0;
        const int woff_eq = (warp > 0) ? (int) s_wsum_eq[warp - 1] : 0;
        const int c_gt = s_chunk_gt;
        const int c_eq = s_chunk_eq;
        const bool partial_eq = (cur_eq < rem_eq) && (cur_eq + c_eq > rem_eq);

        if (!partial_eq) {
            const bool take_eq = (cur_eq < rem_eq);
            const bool sel = is_gt || (take_eq && is_eq);
            const int out_pos = cur_all + (woff_gt + wpos_gt) + (take_eq ? (woff_eq + wpos_eq) : 0);
            if (sel && out_pos < top_k) dst[out_pos] = idx;
            __syncthreads();
            if (tid == 0) {
                if (take_eq) {
                    s_emitted_eq = cur_eq + c_eq;
                    s_emitted_all = cur_all + c_gt + c_eq;
                } else {
                    s_emitted_all = cur_all + c_gt;
                }
            }
            __syncthreads();
        } else {
            const int eq_rank = cur_eq + woff_eq + wpos_eq;
            const int sel = (is_gt || (is_eq && eq_rank < rem_eq)) ? 1 : 0;
            const uint32_t m_sel = __ballot_sync(0xffffffffu, sel);
            const int wpos_sel = __popc(m_sel & lmask);
            __syncthreads();
            if (lane == 31) s_wsum[warp] = (uint32_t) __popc(m_sel);
            __syncthreads();
            if (warp == 0) {
                uint32_t gv_sel = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    uint32_t n_sel = __shfl_up_sync(0xffffffffu, gv_sel, off);
                    if (lane >= off) gv_sel += n_sel;
                }
                if (lane < 16) s_wsum[lane] = gv_sel;
                if (lane == 15) s_chunk_gt = (int) gv_sel;
            }
            __syncthreads();
            const int woff_sel = (warp > 0) ? (int) s_wsum[warp - 1] : 0;
            const int out_pos = cur_all + woff_sel + wpos_sel;
            if (sel && out_pos < top_k) dst[out_pos] = idx;
            __syncthreads();
            if (tid == 0) {
                s_emitted_eq = rem_eq;
                s_emitted_all = cur_all + s_chunk_gt;
            }
            __syncthreads();
        }
    }
    if (tid == 0) n_sel_out[t] = min(s_emitted_all, top_k);
}

// FoRE Tree Indexer Kernels (branch-isolated staging & block b* pooling)
__global__ void k_qsa_v2_k_append_tree(const float* __restrict__ k_raw, const float* __restrict__ pre_w,
                                        __half* __restrict__ idx_stage, int T, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int i = threadIdx.x;
    const float v = k_raw[(size_t) t * kQsaIdxDim + i];
    const float s = block_sum(v * v, sh);
    const float r = rsqrtf(s / (float) kQsaIdxDim + eps);
    idx_stage[(size_t) t * kQsaIdxDim + i] = __float2half(v * r * pre_w[i]);
}

__global__ void k_qsa_v2_k_pool_tree(const __half* __restrict__ k_pre_cache,
                                      const __half* __restrict__ idx_stage,
                                      const float* __restrict__ k_norm_w,
                                      __half* __restrict__ idx_pool_tmp,
                                      const int32_t* __restrict__ d_pos,
                                      const TreeDesc* __restrict__ td,
                                      int n_rot, float rope_base, float eps) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int blk_off = blockIdx.x;  // 0 or 1
    const int br = blockIdx.y;       // 0=Branch A, 1=Branch B
    const int n = td->n;
    const int b_start = (int) td->branch_start;
    if (br == 1 && b_start >= n) return;
    const int leaf = (br == 0) ? (b_start - 1) : (n - 1);
    const int pos0 = *d_pos;
    const int b = (pos0 / kQsaBlock) + blk_off;
    const int max_comp_br = (pos0 + (int) td->depth[leaf]) / kQsaBlock;
    if (b >= max_comp_br) return;

    const int tid = threadIdx.x;
    const int p0 = b * kQsaBlock;
    float v = 0.0f;
#pragma unroll
    for (int j = 0; j < kQsaBlock; ++j) {
        const int p = p0 + j;
        if (p < pos0) {
            v += __half2float(k_pre_cache[(size_t) (p & (kQsaIdxPreRing - 1)) * kQsaIdxDim + tid]);
        } else {
            const int anc = (int) td->anc_at_depth[leaf][p - pos0];
            v += __half2float(idx_stage[(size_t) anc * kQsaIdxDim + tid]);
        }
    }
    v *= (1.0f / (float) kQsaBlock);
    const float inv = rsqrtf(block_sum(v * v, sh) / (float) kQsaIdxDim + eps);
    buf[tid] = v * inv * k_norm_w[tid];
    __syncthreads();
    const int half = n_rot / 2;
    float out_v = buf[tid];
    if (tid < n_rot) {
        const int p = tid < half ? tid : tid - half;
        const float theta = (float) p0 * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        out_v = tid < half ? buf[tid] * cs - buf[tid + half] * sn : buf[tid - half] * sn + buf[tid] * cs;
    }
    idx_pool_tmp[((size_t) br * 2 + blk_off) * kQsaIdxDim + tid] = __float2half(out_v);
}

__global__ void k_qsa_v2_q_prep_tree(const float* __restrict__ q_raw, const float* __restrict__ q_norm_w,
                                      float* __restrict__ q_out,
                                      const int32_t* __restrict__ d_pos, const TreeDesc* __restrict__ td,
                                      int n_rot, float rope_base, float eps) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int h = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + (int) td->depth[t];
    const int i = threadIdx.x;
    const float v0 = q_raw[((size_t) t * kQsaIdxHeads + h) * kQsaIdxDim + i];
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) kQsaIdxDim + eps);
    buf[i] = v0 * r * q_norm_w[i];
    __syncthreads();
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) pos * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    q_out[((size_t) t * kQsaIdxHeads + h) * kQsaIdxDim + i] = v;
}

template <bool TWO_PHASE = false>
__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_decode_tree(const float* __restrict__ q_idx,
                           const __half* __restrict__ idx_pooled,
                           const __half* __restrict__ idx_pool_tmp,
                           float* __restrict__ scores,
                           const int32_t* __restrict__ d_pos,
                           const TreeDesc* __restrict__ td,
                           int T, int max_blks,
                           const __half* __restrict__ idx_base = nullptr,
                           const int32_t* __restrict__ d_split_pos = nullptr,
                           int gen_blks = 0) {
    __shared__ float sh_q[8][kQsaIdxHeads][kQsaIdxDim];
    const int tid = threadIdx.x;
    const int n4 = (T * kQsaIdxHeads * kQsaIdxDim) >> 2;
    const float4* q_src4 = reinterpret_cast<const float4*>(q_idx);
    float4* q_dst4 = reinterpret_cast<float4*>(&sh_q[0][0][0]);
    for (int i = tid; i < n4; i += 256) {
        q_dst4[i] = __ldg(q_src4 + i);
    }
    __syncthreads();

    const int pos0 = *d_pos;
    const int max_comp = min(max_blks, (pos0 + td->max_depth) / kQsaBlock);
    const int b_star = pos0 / kQsaBlock;
    const int b_start = (int) td->branch_start;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * 8 + warp_id;
    const int n_warps = gridDim.x * 8;

    const int split_blk = TWO_PHASE ? ((*d_split_pos) >> 2) : 0;
    for (int b = g_warp; b < max_comp; b += n_warps) {
        float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
        if (b < b_star) {
            const __half* src_b = idx_pooled + (size_t) b * kQsaIdxDim;
            if constexpr (TWO_PHASE) {
                if (b < split_blk) src_b = idx_base + (size_t) b * kQsaIdxDim;
                else               src_b = idx_pooled + (size_t) min(b - split_blk, max(0, gen_blks - 1)) * kQsaIdxDim;
            }
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_b + lane * 4));
            f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        }
        for (int t = 0; t < T; ++t) {
            const int n_comp_t = (pos0 + (int) td->depth[t]) / kQsaBlock;
            if (b >= n_comp_t) {
                if (lane == 0) scores[(size_t) t * max_blks + b] = -1e30f;
                continue;
            }
            if (b >= b_star) {
                const int br = (t >= b_start) ? 1 : 0;
                const int blk_off = b - b_star;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                    idx_pool_tmp + ((size_t) br * 2 + blk_off) * kQsaIdxDim + lane * 4));
                f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            }
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kQsaIdxHeads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&sh_q[t][h][lane * 4]);
                float dot = fmaf(qv.x, f0.x, fmaf(qv.y, f0.y, fmaf(qv.z, f1.x, qv.w * f1.y)));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                if (dot > 0.0f) total += dot;
            }
            if (lane == 0) scores[(size_t) t * max_blks + b] = total;
        }
    }
}

__global__ void __launch_bounds__(512, 1)
k_qsa_v2_select_topk_tree(const float* __restrict__ scores, int32_t* __restrict__ top_blocks,
                          int32_t* __restrict__ n_sel_out, const int32_t* __restrict__ d_pos,
                          const TreeDesc* __restrict__ td, int max_blks, int top_k) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + (int) td->depth[t];
    const int n_completed = pos / kQsaBlock;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t* dst = top_blocks + (size_t) t * top_k;
    if (n_completed <= top_k) {
        for (int i = tid; i < n_completed; i += 512) dst[i] = i;
        if (tid == 0) n_sel_out[t] = n_completed;
        return;
    }

    __shared__ uint32_t s_hist[2048], s_wsum[16], s_wsum_eq[16];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem, s_emitted_eq, s_emitted_all, s_chunk_gt, s_chunk_eq;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = top_k;
        s_emitted_eq = 0;
        s_emitted_all = 0;
    }
    __syncthreads();

    const float* sc = scores + (size_t) t * max_blks;
    const int shifts[3] = {21, 10, 0};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const int nbins_arr[3] = {2048, 2048, 1024};

    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p], nb = nbins_arr[p];
        const uint32_t bm = bmasks[p], pref = s_prefix, mask = s_mask;
        for (int b = tid; b < nb; b += 512) s_hist[b] = 0u;
        __syncthreads();

        auto hist_one = [&](bool valid, float val) {
            const uint32_t ord = valid ? qsa_f32_to_ord(val) : 0u;
            const bool hit = valid && ((ord & mask) == pref);
            if (__ballot_sync(0xffffffffu, hit)) {
                const uint32_t key = hit ? ((ord >> shift) & bm) : 0xFFFFFFFFu;
                const uint32_t m_same = __match_any_sync(0xffffffffu, key);
                if (hit && lane == (__ffs((int) m_same) - 1)) {
                    atomicAdd(&s_hist[key], (uint32_t) __popc(m_same));
                }
            }
        };

        if ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) {
            const int n4 = n_completed >> 2;
            const int n4_pad = (n4 + 511) & ~511;
            const float4* sc4 = reinterpret_cast<const float4*>(sc);
            for (int i4 = tid; i4 < n4_pad; i4 += 512) {
                const bool v4 = (i4 < n4);
                const float4 fv = v4 ? __ldg(sc4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                hist_one(v4, fv.x);
                hist_one(v4, fv.y);
                hist_one(v4, fv.z);
                hist_one(v4, fv.w);
            }
            const int tail0 = n4 << 2;
            if (tail0 + tid < n_completed) {
                const uint32_t ord = qsa_f32_to_ord(__ldg(sc + tail0 + tid));
                if ((ord & mask) == pref) atomicAdd(&s_hist[(ord >> shift) & bm], 1u);
            }
        } else {
            const int n_pad = (n_completed + 511) & ~511;
            for (int i = tid; i < n_pad; i += 512) {
                hist_one(i < n_completed, (i < n_completed) ? __ldg(sc + i) : 0.0f);
            }
        }
        __syncthreads();

        const int per_t = nb / 512;
        const int base_rev = tid * per_t;
        uint32_t c_arr[4];
        uint32_t ls = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t c = (j < per_t) ? s_hist[(nb - 1) - (base_rev + j)] : 0u;
            c_arr[j] = c;
            ls += c;
        }
        uint32_t incl = ls;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t nval = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += nval;
        }
        if (lane == 31) s_wsum[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            uint32_t gv = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t nv = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) gv += nv;
            }
            if (lane < 16) s_wsum[lane] = gv;
        }
        __syncthreads();
        const uint32_t w_off = (warp > 0) ? s_wsum[warp - 1] : 0u;
        const uint32_t t_end = w_off + incl;
        const uint32_t t_beg = t_end - ls;
        const uint32_t rem = (uint32_t) s_rem;
        __syncthreads();
        if (t_beg < rem && rem <= t_end) {
            uint32_t run = t_beg;
            for (int j = 0; j < per_t; ++j) {
                const uint32_t prev = run;
                run += c_arr[j];
                if (prev < rem && rem <= run) {
                    s_prefix = pref | ((uint32_t) ((nb - 1) - (base_rev + j)) << shift);
                    s_mask = mask | (bm << shift);
                    s_rem = (int) (rem - prev);
                    break;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem;
    const uint32_t lmask = (1u << lane) - 1u;

    for (int base = 0; base < n_completed; base += 512) {
        const int cur_eq = s_emitted_eq;
        const int cur_all = s_emitted_all;
        if (cur_all >= top_k) break;

        const int idx = base + tid;
        const uint32_t ord = (idx < n_completed) ? qsa_f32_to_ord(__ldg(sc + idx)) : 0u;
        const int is_gt = (idx < n_completed && ord > thresh) ? 1 : 0;
        const int is_eq = (idx < n_completed && ord == thresh) ? 1 : 0;
        if (!__syncthreads_or(is_gt | is_eq)) continue;
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int wpos_gt = __popc(m_gt & lmask);
        const int wpos_eq = __popc(m_eq & lmask);
        if (lane == 31) {
            s_wsum[warp] = (uint32_t) __popc(m_gt);
            s_wsum_eq[warp] = (uint32_t) __popc(m_eq);
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t gv_gt = (lane < 16) ? s_wsum[lane] : 0u;
            uint32_t gv_eq = (lane < 16) ? s_wsum_eq[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                uint32_t n_gt = __shfl_up_sync(0xffffffffu, gv_gt, off);
                uint32_t n_eq = __shfl_up_sync(0xffffffffu, gv_eq, off);
                if (lane >= off) { gv_gt += n_gt; gv_eq += n_eq; }
            }
            if (lane < 16) {
                s_wsum[lane] = gv_gt;
                s_wsum_eq[lane] = gv_eq;
            }
            if (lane == 15) {
                s_chunk_gt = (int) gv_gt;
                s_chunk_eq = (int) gv_eq;
            }
        }
        __syncthreads();

        const int woff_gt = (warp > 0) ? (int) s_wsum[warp - 1] : 0;
        const int woff_eq = (warp > 0) ? (int) s_wsum_eq[warp - 1] : 0;
        const int c_gt = s_chunk_gt;
        const int c_eq = s_chunk_eq;
        const bool partial_eq = (cur_eq < rem_eq) && (cur_eq + c_eq > rem_eq);

        if (!partial_eq) {
            const bool take_eq = (cur_eq < rem_eq);
            const bool sel = is_gt || (take_eq && is_eq);
            const int out_pos = cur_all + (woff_gt + wpos_gt) + (take_eq ? (woff_eq + wpos_eq) : 0);
            if (sel && out_pos < top_k) dst[out_pos] = idx;
            __syncthreads();
            if (tid == 0) {
                if (take_eq) {
                    s_emitted_eq = cur_eq + c_eq;
                    s_emitted_all = cur_all + c_gt + c_eq;
                } else {
                    s_emitted_all = cur_all + c_gt;
                }
            }
            __syncthreads();
        } else {
            const int eq_rank = cur_eq + woff_eq + wpos_eq;
            const int sel = (is_gt || (is_eq && eq_rank < rem_eq)) ? 1 : 0;
            const uint32_t m_sel = __ballot_sync(0xffffffffu, sel);
            const int wpos_sel = __popc(m_sel & lmask);
            __syncthreads();
            if (lane == 31) s_wsum[warp] = (uint32_t) __popc(m_sel);
            __syncthreads();
            if (warp == 0) {
                uint32_t gv_sel = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    uint32_t n_sel = __shfl_up_sync(0xffffffffu, gv_sel, off);
                    if (lane >= off) gv_sel += n_sel;
                }
                if (lane < 16) s_wsum[lane] = gv_sel;
                if (lane == 15) s_chunk_gt = (int) gv_sel;
            }
            __syncthreads();
            const int woff_sel = (warp > 0) ? (int) s_wsum[warp - 1] : 0;
            const int out_pos = cur_all + woff_sel + wpos_sel;
            if (sel && out_pos < top_k) dst[out_pos] = idx;
            __syncthreads();
            if (tid == 0) {
                s_emitted_eq = rem_eq;
                s_emitted_all = cur_all + s_chunk_gt;
            }
            __syncthreads();
        }
    }
    if (tid == 0) n_sel_out[t] = min(s_emitted_all, top_k);
}

__global__ void k_qsa_v2_trivial_topk_tree(int32_t* __restrict__ top_blocks,
                                            int32_t* __restrict__ n_sel,
                                            const int32_t* __restrict__ d_pos,
                                            const TreeDesc* __restrict__ td,
                                            int max_k) {
    const int p0 = *d_pos;
    const int t = blockIdx.x;
    const int n_comp = (p0 + (int) td->depth[t]) / kQsaBlock;
    const int k = n_comp < max_k ? n_comp : max_k;
    int32_t* out = top_blocks + (size_t) t * max_k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) out[i] = i;
    if (threadIdx.x == 0) n_sel[t] = k;
}

__global__ void k_qsa_v2_idx_commit_tree(const __half* __restrict__ idx_stage,
                                          __half* __restrict__ idx_k_pre,
                                          int pos0, int ctx, TreePath path) {
    const int i = threadIdx.x;
    for (int k = 0; k < path.n_kept; ++k) {
        const int src = path.node[k];
        const int pos = pos0 + k;
        if (pos < 0 || pos >= ctx) continue;
        idx_k_pre[(size_t) (pos & (kQsaIdxPreRing - 1)) * kQsaIdxDim + i] =
            idx_stage[(size_t) src * kQsaIdxDim + i];
    }
}

// ---- Split-K Sparse QSA GQA Attention (FP16 KV cache, 8-way parallel on sm_70) ----
__global__ void k_qsa_sparse_attn_part_f16(const float* q, const __half* kc, const __half* vc,
                                           const int32_t* top_blocks, const int32_t* n_sel_arr,
                                           float* pacc, float* pm, float* pl,
                                           const int32_t* d_pos, int H, int HKV, int ctx, int top_k, float scale) {
    const int pos0 = *d_pos;
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    const int sp = blockIdx.x;
    const int row = blockIdx.y;
    const int t = row / H, h = row % H;
    const int kvh = h / (H / HKV);
    const int pos = pos0 + t;
    const int i = threadIdx.x;

    qs[i] = q[((size_t) t * H + h) * HD + i];
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * HD;
    const __half* Vh = vc + (size_t) kvh * ctx * HD;
    const int32_t* blks = top_blocks + (size_t) t * top_k;
    const int n_sel = n_sel_arr[t];

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int p) {
        const __half* kp = Kh + (size_t) p * HD;
        const __half* vp = Vh + (size_t) p * HD;
        const float score = block_sum(qs[i] * __half2float(kp[i]), sh) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * __half2float(vp[i]);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = blks[bi] * kQsaBlock;
        attend_token(p0);
        attend_token(p0 + 1);
        attend_token(p0 + 2);
        attend_token(p0 + 3);
    }

    if (sp == 0) {
        const int tail_start = (pos / kQsaBlock) * kQsaBlock;
        for (int p = tail_start; p <= pos; ++p) attend_token(p);
    }

    const size_t pidx = (size_t) row * kQsaAttnSplits + sp;
    pacc[pidx * HD + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

__global__ void k_qsa_sparse_attn_merge_f16(const float* pacc, const float* pm, const float* pl,
                                            const float* gate, float* out) {
    constexpr int HD = 256;
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const size_t base = (size_t) row * kQsaAttnSplits;

    float m_all = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        const float lsp = pl[base + sp];
        if (lsp > 0.0f) {
            const float w = __expf(pm[base + sp] - m_all);
            l_all += lsp * w;
            acc += pacc[(base + sp) * HD + i] * w;
        }
    }
    const float o = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    const float g = d_sigm(gate[(size_t) row * HD + i]);
    out[(size_t) row * HD + i] = o * g;
}

// Volta HMMA.884 GQA-6 Shared-KV Sparse Flash-Attention for FP16 KV cache (H=24, HKV=4, G=6, HD=256).
// IS_SPLITK=false (Prefill): grid = dim3(4, T), fused online softmax + sigmoid(gate) write directly to `att`.
// IS_SPLITK=true  (Decode/Verify): grid = dim3(kQsaAttnSplits, 4 * T), writes unnormalized pacc/pm/pl for k_qsa_sparse_attn_merge_f16.
template <bool IS_SPLITK>
__global__ void __launch_bounds__(256, 2)
k_qsa_sparse_flash_f16_wmma(
    const float* __restrict__ q,          // [T, 24, 256]
    const __half* __restrict__ kc,        // [4, ctx, 256]
    const __half* __restrict__ vc,        // [4, ctx, 256]
    const int32_t* __restrict__ top_blocks, // [T, top_k]
    const int32_t* __restrict__ n_sel_arr,  // [T]
    const float* __restrict__ gate,       // [T, 24, 256] (used when !IS_SPLITK)
    float* __restrict__ att,              // [T, 24, 256] (used when !IS_SPLITK)
    float* __restrict__ pacc,             // [T * 24 * kQsaAttnSplits, 256] (used when IS_SPLITK)
    float* __restrict__ pm,               // [T * 24 * kQsaAttnSplits]      (used when IS_SPLITK)
    float* __restrict__ pl,               // [T * 24 * kQsaAttnSplits]      (used when IS_SPLITK)
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale) {
    using namespace nvcuda;
    constexpr int H = 24, HKV = 4, G = 6, HD = 256;
    constexpr int K_STRIDE = 264; // 256 + 8 halfs = 528 B (16B aligned, bank-conflict free)

    alignas(16) __shared__ __half sh_q[16 * K_STRIDE];      //  8,448 B (rows 0..5 active, 6..15 zero)
    alignas(16) __shared__ __half sh_kv[32 * K_STRIDE];     // 16,896 B (reused: K -> V -> epilogue float[16][256])
    alignas(16) __shared__ float  sh_s[4 * 16 * 36];        //  9,216 B (4 split-K partials of [16, 32])
    alignas(16) __shared__ __half sh_p[16 * 40];            //  1,280 B (rows 0..5 softmax weights, 6..15 zero)
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_alpha[16];
    __shared__ int32_t sh_pos[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int kvh, t, sp;
    if constexpr (IS_SPLITK) {
        sp = blockIdx.x;
        t = blockIdx.y / HKV;
        kvh = blockIdx.y % HKV;
    } else {
        sp = 0;
        kvh = blockIdx.x;
        t = blockIdx.y;
    }

    const int pos = (*d_pos) + t;
    const int n_sel = n_sel_arr[t];
    const int tail_start = (pos / kQsaBlock) * kQsaBlock;
    const int32_t* blks = top_blocks + (size_t) t * top_k;

    int b0 = 0, n_blks_tok = 0, n_kv = 0;
    if constexpr (IS_SPLITK) {
        const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
        b0 = sp * b_per_sp;
        const int b1 = min(n_sel, b0 + b_per_sp);
        n_blks_tok = max(0, b1 - b0) * kQsaBlock;
        const int n_tail = (sp == 0) ? (pos - tail_start + 1) : 0;
        n_kv = n_blks_tok + n_tail;
        if (n_kv == 0) {
            if (tid < G) {
                const size_t row = (size_t) t * H + (kvh * G + tid);
                const size_t pidx = row * kQsaAttnSplits + sp;
                pm[pidx] = -1e30f;
                pl[pidx] = 0.0f;
            }
            return;
        }
    } else {
        b0 = 0;
        n_blks_tok = n_sel * kQsaBlock;
        n_kv = n_blks_tok + (pos - tail_start + 1);
    }

    // 1. Prologue: load Q[kvh*6..+5, 0..255] -> sh_q[0..5], zero sh_q[6..15] & sh_p[6..15]
    if (warp_id < G) {
        const int gh = warp_id;
        const int h = kvh * G + gh;
        const float4* q4 = reinterpret_cast<const float4*>(q + ((size_t) t * H + h) * HD);
        uint2* dst2 = reinterpret_cast<uint2*>(sh_q + gh * K_STRIDE);
#pragma unroll
        for (int c = lane; c < (HD >> 2); c += 32) {
            const float4 v = __ldg(q4 + c);
            const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
            const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            dst2[c] = u;
        }
    }
    for (int idx = tid; idx < 10 * 32; idx += 256) {
        const int r = 6 + (idx >> 5);
        const int c8 = idx & 31;
        *reinterpret_cast<uint4*>(sh_q + r * K_STRIDE + c8 * 8) = make_uint4(0, 0, 0, 0);
    }
    for (int idx = tid; idx < 10 * 4; idx += 256) {
        const int r = 6 + (idx >> 2);
        const int c8 = idx & 3;
        *reinterpret_cast<uint4*>(sh_p + r * 40 + c8 * 8) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 16) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = (tid < G) ? 0.0f : 1.0f;
        sh_alpha[tid] = 1.0f;
    }
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * HD;
    const __half* Vh = vc + (size_t) kvh * ctx * HD;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[2];
    wmma::fill_fragment(o_frag[0], 0.0f);
    wmma::fill_fragment(o_frag[1], 0.0f);

    // Proven Volta sm_70 16x16x16 accumulator row mapping (matches k_qsa_mla_sparse_flash_wmma)
    const int r0 = (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;
    const int sk = warp_id >> 1; // 0..3 (K slices of 64)
    const int sn = warp_id & 1;  // 0..1 (N slices of 16)

    for (int k0 = 0; k0 < n_kv; k0 += 32) {
        // Step A: resolve 32 KV positions
        if (tid < 32) {
            const int kv_i = k0 + tid;
            int32_t p = -1;
            if (kv_i < n_blks_tok) {
                p = __ldg(blks + b0 + (kv_i >> 2)) * kQsaBlock + (kv_i & 3);
            } else if (kv_i < n_kv) {
                p = tail_start + (kv_i - n_blks_tok);
            }
            sh_pos[tid] = p;
        }
        __syncthreads();

        // Step B: vectorized 128-bit load K[32][256] -> sh_kv
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp_id + i * 8;
            const int p = sh_pos[r];
            uint4* dst = reinterpret_cast<uint4*>(sh_kv + r * K_STRIDE);
            if (p >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(Kh + (size_t) p * HD);
                dst[lane] = __ldg(src + lane);
            } else {
                dst[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Step C: Q @ K^T WMMA (8 warps = 4 K-slices x 2 N-tiles)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
            wmma::fill_fragment(s_frag, 0.0f);
            const int k_beg = sk * 64;
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sh_q + k_beg + kk, K_STRIDE);
                wmma::load_matrix_sync(kb, sh_kv + (sn * 16) * K_STRIDE + k_beg + kk, K_STRIDE);
                wmma::mma_sync(s_frag, qa, kb, s_frag);
            }
            wmma::store_matrix_sync(sh_s + (sk * 16) * 36 + sn * 16, s_frag, 36, wmma::mem_row_major);
        }
        __syncthreads();

        // Step D: Online Softmax across 6 heads x 32 keys (warps 0..5); disjoint from sh_kv!
        if (warp_id < G) {
            const int gh = warp_id;
            const int p = sh_pos[lane];
            float score = -1e30f;
            if (p >= 0) {
                const float dot = sh_s[(0 * 16 + gh) * 36 + lane]
                                + sh_s[(1 * 16 + gh) * 36 + lane]
                                + sh_s[(2 * 16 + gh) * 36 + lane]
                                + sh_s[(3 * 16 + gh) * 36 + lane];
                score = dot * scale;
            }
            float rmax = score;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            }
            const float m_old = sh_m[gh];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            const float w = (p >= 0) ? __expf(score - m_new) : 0.0f;
            sh_p[gh * 40 + lane] = __float2half(w);
            float rl = w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                rl += __shfl_xor_sync(0xffffffffu, rl, off);
            }
            if (lane == 0) {
                sh_m[gh] = m_new;
                sh_l[gh] = sh_l[gh] * alpha + rl;
                sh_alpha[gh] = alpha;
            }
        }

        // Step E: vectorized 128-bit load V[32][256] -> sh_kv (overlaps warps 6..7 with Step D!)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp_id + i * 8;
            const int p = sh_pos[r];
            uint4* dst = reinterpret_cast<uint4*>(sh_kv + r * K_STRIDE);
            if (p >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(Vh + (size_t) p * HD);
                dst[lane] = __ldg(src + lane);
            } else {
                dst[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Step F: Rescale o_frag and accumulate P @ V WMMA (8 warps x 32 cols = 256 dims)
        const float a0 = sh_alpha[r0];
        const float a1 = sh_alpha[r1];
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
            o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, sh_p + kk, 40);
#pragma unroll
            for (int vt = 0; vt < 2; ++vt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sh_kv + kk * K_STRIDE + (warp_id * 32 + vt * 16), K_STRIDE);
                wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
            }
        }
        __syncthreads();
    }

    // Epilogue: reuse sh_kv (16,896 B) as float sh_out[16][256] (16,384 B)
    if constexpr (!IS_SPLITK) {
        const float inv0 = (sh_l[r0] > 0.0f) ? (1.0f / sh_l[r0]) : 0.0f;
        const float inv1 = (sh_l[r1] > 0.0f) ? (1.0f / sh_l[r1]) : 0.0f;
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            o_frag[vt].x[0] *= inv0; o_frag[vt].x[1] *= inv0; o_frag[vt].x[4] *= inv0; o_frag[vt].x[5] *= inv0;
            o_frag[vt].x[2] *= inv1; o_frag[vt].x[3] *= inv1; o_frag[vt].x[6] *= inv1; o_frag[vt].x[7] *= inv1;
        }
    }
    float* sh_out = reinterpret_cast<float*>(sh_kv);
#pragma unroll
    for (int vt = 0; vt < 2; ++vt) {
        wmma::store_matrix_sync(sh_out + (warp_id * 32 + vt * 16), o_frag[vt], HD, wmma::mem_row_major);
    }
    __syncthreads();

    if (warp_id < G) {
        const int gh = warp_id;
        const int h = kvh * G + gh;
        const float* src = sh_out + gh * HD;
        if constexpr (!IS_SPLITK) {
            const size_t row_off = ((size_t) t * H + h) * HD;
            const float* gp = gate + row_off;
            float* dst = att + row_off;
#pragma unroll
            for (int d = lane; d < HD; d += 32) {
                dst[d] = src[d] * d_sigm(gp[d]);
            }
        } else {
            const size_t row = (size_t) t * H + h;
            const size_t pidx = row * kQsaAttnSplits + sp;
            float* dst = pacc + pidx * HD;
#pragma unroll
            for (int d = lane; d < HD; d += 32) {
                dst[d] = src[d];
            }
            if (lane == 0) {
                pm[pidx] = sh_m[gh];
                pl[pidx] = sh_l[gh];
            }
        }
    }
}

__global__ void k_dfly2_block_attn_part_f16(const float* q, const __half* kc, const __half* vc,
                                            const int32_t* top_blocks, int n_sel, int anchor,
                                            const float* k_blk, const float* v_blk, int B,
                                            float* pacc, float* pm, float* pl,
                                            int H, int HKV, int ctx, float scale,
                                            const int32_t* d_nsel = nullptr, const int32_t* d_anchor = nullptr) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    if (d_nsel) n_sel = *d_nsel;
    if (d_anchor) anchor = *d_anchor;
    const int sp = blockIdx.x;
    const int row = blockIdx.y;
    const int s = row / H, h = row % H;
    const int kvh = h / (H / HKV);
    const int i = threadIdx.x;

    qs[i] = q[((size_t) s * H + h) * HD + i];
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * HD;
    const __half* Vh = vc + (size_t) kvh * ctx * HD;

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_ctx = [&](int p) {
        const __half* kp = Kh + (size_t) p * HD;
        const __half* vp = Vh + (size_t) p * HD;
        const float score = block_sum(qs[i] * __half2float(kp[i]), sh) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * __half2float(vp[i]);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = top_blocks[bi] * kQsaBlock;
        if (p0 + 3 < anchor) {
            attend_ctx(p0);
            attend_ctx(p0 + 1);
            attend_ctx(p0 + 2);
            attend_ctx(p0 + 3);
        } else {
            for (int j = 0; j < kQsaBlock && p0 + j < anchor; ++j) attend_ctx(p0 + j);
        }
    }

    if (sp == 0) {
        if (anchor > 0) {
            const int tail_start = ((anchor - 1) / kQsaBlock) * kQsaBlock;
            for (int p = tail_start; p < anchor; ++p) attend_ctx(p);
        }
        for (int j = 0; j < B; ++j) {
            const float* kj = k_blk + ((size_t) j * HKV + kvh) * HD;
            const float* vj = v_blk + ((size_t) j * HKV + kvh) * HD;
            const float score = block_sum(qs[i] * kj[i], sh) * scale;
            const float m_new = fmaxf(m_max, score);
            const float alpha = __expf(m_max - m_new);
            const float w = __expf(score - m_new);
            acc = acc * alpha + w * vj[i];
            l_sum = l_sum * alpha + w;
            m_max = m_new;
        }
    }

    const size_t pidx = (size_t) row * kQsaAttnSplits + sp;
    pacc[pidx * HD + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

__global__ void k_dfly2_corr_ctx_part_f16(const float* q, const __half* kc, const __half* vc,
                                          const int32_t* top_blocks, int n_sel, int anchor,
                                          float* pacc, float* pm, float* pl,
                                          int H, int HKV, int ctx, float scale,
                                          const int32_t* d_nsel = nullptr, const int32_t* d_anchor = nullptr) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    if (d_nsel) n_sel = *d_nsel;
    if (d_anchor) anchor = *d_anchor;
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / (H / HKV);
    const int i = threadIdx.x;

    qs[i] = q[(size_t) h * HD + i];
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * HD;
    const __half* Vh = vc + (size_t) kvh * ctx * HD;

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_ctx = [&](int p) {
        const __half* kp = Kh + (size_t) p * HD;
        const __half* vp = Vh + (size_t) p * HD;
        const float score = block_sum(qs[i] * __half2float(kp[i]), sh) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * __half2float(vp[i]);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = top_blocks[bi] * kQsaBlock;
        if (p0 + 3 < anchor) {
            attend_ctx(p0);
            attend_ctx(p0 + 1);
            attend_ctx(p0 + 2);
            attend_ctx(p0 + 3);
        } else {
            for (int j = 0; j < kQsaBlock && p0 + j < anchor; ++j) attend_ctx(p0 + j);
        }
    }
    if (sp == 0 && anchor > 0) {
        const int tail_start = ((anchor - 1) / kQsaBlock) * kQsaBlock;
        for (int p = tail_start; p < anchor; ++p) attend_ctx(p);
    }

    const size_t pidx = (size_t) h * kQsaAttnSplits + sp;
    pacc[pidx * HD + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

__global__ void k_dfly2_corr_merge_pre(const float* pacc, const float* pm, const float* pl,
                                       const float* q, const float* k_pre, const float* v_pre,
                                       const float* gate_lin, const float* gate_bias, int max_slots,
                                       int slot_idx, int H, int HKV, float scale, float* out) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int kvh = h / (H / HKV);
    const int i = threadIdx.x;
    const size_t base = (size_t) h * kQsaAttnSplits;

    float m_all = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f, ctx_acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        const float lsp = pl[base + sp];
        if (lsp > 0.0f) {
            const float w = __expf(pm[base + sp] - m_all);
            l_all += lsp * w;
            ctx_acc += pacc[(base + sp) * HD + i] * w;
        }
    }
    const float ctx_o = (l_all > 0.0f) ? (ctx_acc / l_all) : 0.0f;

    qs[i] = q[(size_t) h * HD + i];
    __syncthreads();
    float pm_max = -1e30f, pl_sum = 0.0f, pre_acc = 0.0f;
    for (int j = 0; j <= slot_idx; ++j) {
        const float* kj = k_pre + ((size_t) j * HKV + kvh) * HD;
        const float* vj = v_pre + ((size_t) j * HKV + kvh) * HD;
        const float score = block_sum(qs[i] * kj[i], sh) * scale;
        const float m_new = fmaxf(pm_max, score);
        const float alpha = __expf(pm_max - m_new);
        const float w = __expf(score - m_new);
        pre_acc = pre_acc * alpha + w * vj[i];
        pl_sum = pl_sum * alpha + w;
        pm_max = m_new;
    }
    const float pre_o = (pl_sum > 0.0f) ? (pre_acc / pl_sum) : 0.0f;
    const float g = tanhf(gate_lin[h] + gate_bias[h * max_slots + slot_idx]);
    out[(size_t) h * HD + i] = ctx_o + g * pre_o;
}

// QSA v2 trivial Top-K fast path when max_completed <= kQsaTopBlocks (ctx <= 2048):
// every completed block [0 .. (p0 + t)/4 - 1] is selected, 100% identical to full score+topk!
__global__ void k_qsa_v2_trivial_topk(int32_t* __restrict__ top_blocks,
                                      int32_t* __restrict__ n_sel,
                                      const int32_t* d_pos,
                                      int max_k) {
    const int p0 = *d_pos;
    const int t = blockIdx.x;
    const int n_comp = (p0 + t) / kQsaBlock;
    const int k = n_comp < max_k ? n_comp : max_k;
    int32_t* out = top_blocks + (size_t) t * max_k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) out[i] = i;
    if (threadIdx.x == 0) n_sel[t] = k;
}

// ---- Milestone 14: Native QSA-MLA (384 Q4_0/Q8_0 + dr=4 + Exact KNorm) Kernels ----

static constexpr int kMlaRank = 384;
static constexpr int kMlaKRopeQ8RowBytes = 2 * 34;           // 68 B (64 dims = 2 Q8_0 blocks)

// Pack & prepare Q for MLA: applies q_norm, extracts gate, applies RoPE to [:64],
// outputs q_rope [T, H, 64] (F32) and q_nope_f16 [HKV, G*T, 192] (F16, grouped by KV head).
__global__ void k_mla_q_prep(const float* __restrict__ qg, const float* __restrict__ qw,
                             float* __restrict__ q_rope, __half* __restrict__ q_nope_f16,
                             float* __restrict__ gate, int H, int HKV, int HD, int n_rot,
                             const int32_t* __restrict__ d_pos, int T, float base, float eps) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int i = threadIdx.x;
    const float* src = qg + ((size_t) t * H + h) * 2 * HD;
    const float v0 = (i < HD) ? src[i] : 0.0f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * qw[i];
    __syncthreads();
    if (i >= HD) return;

    gate[((size_t) t * H + h) * HD + i] = src[HD + i];

    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = (i < half) ? i : (i - half);
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float v = (i < half) ? (buf[i] * cs - buf[i + half] * sn) : (buf[i - half] * sn + buf[i] * cs);
        q_rope[((size_t) t * H + h) * n_rot + i] = v;
    } else {
        const int G = H / HKV;
        const int g = h / G;
        const int gh = h % G;
        const int nope_dim = HD - n_rot;
        q_nope_f16[(((size_t) g * (G * T)) + (size_t) t * G + gh) * nope_dim + (i - n_rot)] = __float2half(buf[i]);
    }
}

__global__ void k_mla_q_prep_tree(const float* __restrict__ qg, const float* __restrict__ qw,
                                  float* __restrict__ q_rope, __half* __restrict__ q_nope_f16,
                                  float* __restrict__ gate, int H, int HKV, int HD, int n_rot,
                                  const int32_t* __restrict__ d_pos, const TreeDesc* __restrict__ td,
                                  int T, float base, float eps) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + (int) td->depth[t];
    const int i = threadIdx.x;
    const float* src = qg + ((size_t) t * H + h) * 2 * HD;
    const float v0 = (i < HD) ? src[i] : 0.0f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * qw[i];
    __syncthreads();
    if (i >= HD) return;

    gate[((size_t) t * H + h) * HD + i] = src[HD + i];

    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = (i < half) ? i : (i - half);
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float v = (i < half) ? (buf[i] * cs - buf[i + half] * sn) : (buf[i - half] * sn + buf[i] * cs);
        q_rope[((size_t) t * H + h) * n_rot + i] = v;
    } else {
        const int G = H / HKV;
        const int g = h / G;
        const int gh = h % G;
        const int nope_dim = HD - n_rot;
        q_nope_f16[(((size_t) g * (G * T)) + (size_t) t * G + gh) * nope_dim + (i - n_rot)] = __float2half(buf[i]);
    }
}

// Deterministic batched FP16 GEMM across T = 1..kMaxVerify (eliminates cuBLAS algo variance between T=1 decode & T=2..8 verify)
template <bool B_STRIDE_ZERO>
__global__ void __launch_bounds__(256)
k_mla_small_bmm(const __half* __restrict__ A,
                const __half* __restrict__ B,
                float* __restrict__ C,
                int n_out, int n_in, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    const int c = blockIdx.y;
    const int g = blockIdx.z;
    if (o >= n_out || c >= cols) return;
    const __half2* ah = reinterpret_cast<const __half2*>(A + ((size_t) g * n_out + o) * n_in);
    const __half2* bh = reinterpret_cast<const __half2*>(B + ((size_t) (B_STRIDE_ZERO ? 0 : g) * cols + c) * n_in);
    const int nh2 = n_in >> 1;
    float acc = 0.0f;
    for (int k = lane; k < nh2; k += 32) {
        const float2 av = __half22float2(__ldg(ah + k));
        const float2 bv = __half22float2(__ldg(bh + k));
        acc = fmaf(av.x, bv.x, acc);
        acc = fmaf(av.y, bv.y, acc);
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) C[((size_t) g * cols + c) * n_out + o] = acc;
}

// Write compressed MLA KV cache:
//  - Quantizes c_raw [T, mla_rank] -> Q4_0 or Q8_0 into mla_c_kv
//  - Computes exact pre-quant FP32 inv_rms[g] from (kr_raw[t,g,:64], u_raw[g,t,:192]) -> mla_k_inv_rms
//  - Applies k_norm[:64] + RoPE to kr_raw -> F16/Q8_0 into mla_k_rope [HKV, ctx, 64]
template <bool TWO_PHASE = false>
__global__ void k_mla_kv_write(const float* __restrict__ c_raw, const float* __restrict__ kr_raw,
                               const float* __restrict__ u_raw, const float* __restrict__ kw,
                               uint8_t* __restrict__ c_kv_cache, uint8_t* __restrict__ k_rope_cache,
                               float* __restrict__ k_inv_rms_cache,
                               const int32_t* __restrict__ d_pos, int T, int ctx, int HKV, int HD, int n_rot,
                               float base, float eps, bool use_q8, bool krope_q8, int mla_rank,
                               const int32_t* __restrict__ d_split_pos = nullptr) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int wpos = TWO_PHASE ? (pos - *d_split_pos) : pos;
    if (wpos < 0 || wpos >= ctx) return;

    const int tid = threadIdx.x;   // 0..mla_rank-1
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    // Step A: Quantize c_raw[t, 0..mla_rank-1] (1 warp per 32-element block)
    const float x = c_raw[(size_t) t * mla_rank + tid];
    if (!use_q8) {
        // GGML Q4_0: 18 B/block (2B fp16 d + 16B nibbles)
        float mx = x;
        float amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ox = __shfl_xor_sync(0xffffffffu, mx, o);
            const float oa = __shfl_xor_sync(0xffffffffu, amx, o);
            if (oa > amx) { amx = oa; mx = ox; }
        }
        mx = __shfl_sync(0xffffffffu, mx, 0);
        const __half d_h = __float2half(mx / -8.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) floorf(x * inv_d + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t* dst = c_kv_cache + (size_t) wpos * q4_row_bytes + (size_t) warp * 18;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        if (lane < 16) {
            dst[2 + lane] = (uint8_t) ((q & 0xF) | ((q_hi & 0xF) << 4));
        }
    } else {
        // GGML Q8_0: 34 B/block (2B fp16 d + 32B int8)
        float amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, o));
        const __half d_h = __float2half(amx / 127.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) rintf(x * inv_d);
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        uint8_t* dst = c_kv_cache + (size_t) wpos * q8_row_bytes + (size_t) warp * 34;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        dst[2 + lane] = (uint8_t) ((int8_t) q);
    }

    // Step B: First 4 warps handle the 4 KV heads (Exact pre-quant FP32 inv_rms + RoPE k_rope F16)
    if (warp < HKV) {
        const int g = warp;
        const int nope_dim = HD - n_rot;  // 192
        const float* kr_g = kr_raw + ((size_t) t * HKV + g) * n_rot;
        const float* u_g  = u_raw  + ((size_t) g * T + t) * nope_dim;

        // Sum of squares over 64 rope + 192 nope = 256 dims (each lane handles 2 rope + 6 nope)
        const float r0 = kr_g[lane];
        const float r1 = kr_g[lane + 32];
        float ss = r0 * r0 + r1 * r1;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float uv = u_g[k * 32 + lane];
            ss = fmaf(uv, uv, ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) {
            k_inv_rms_cache[(size_t) g * ctx + wpos] = rsqrtf(ss / (float) HD + eps);
        }

        // Apply effective k_norm[:64] (already +1.0 in GGUF!) + RoPE (half = 32 == warp size!)
        const float g0 = r0 * kw[lane];
        const float g1 = r1 * kw[lane + 32];
        const float theta = (float) pos * powf(base, -2.0f * (float) lane / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float kr0 = g0 * cs - g1 * sn;
        const float kr1 = g0 * sn + g1 * cs;
        if (!krope_q8) {
            __half* kr_dst = reinterpret_cast<__half*>(k_rope_cache) + ((size_t) g * ctx + wpos) * n_rot;
            kr_dst[lane]      = __float2half(kr0);
            kr_dst[lane + 32] = __float2half(kr1);
        } else {
            uint8_t* kr_row = k_rope_cache + ((size_t) g * ctx + wpos) * kMlaKRopeQ8RowBytes;
            float am0 = fabsf(kr0);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, o));
            const float d0 = am0 / 127.0f;
            const float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(kr0 * id0)));
            if (lane == 0) {
                const uint16_t raw = __half_as_ushort(__float2half(d0));
                kr_row[0] = (uint8_t) (raw & 0xFFu);
                kr_row[1] = (uint8_t) (raw >> 8);
            }
            kr_row[2 + lane] = (uint8_t) ((int8_t) q0);
            float am1 = fabsf(kr1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
            const float d1 = am1 / 127.0f;
            const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            int q1 = max(-127, min(127, __float2int_rn(kr1 * id1)));
            if (lane == 0) {
                const uint16_t raw = __half_as_ushort(__float2half(d1));
            kr_row[34] = (uint8_t) (raw & 0xFFu);
            kr_row[35] = (uint8_t) (raw >> 8);
            }
            kr_row[36 + lane] = (uint8_t) ((int8_t) q1);
        }
    }
}

// FoRE Tree MLA KV write: stores at physical slot (pos0 + t) while applying RoPE at logical depth (pos0 + td->depth[t])
template <bool TWO_PHASE = false>
__global__ void k_mla_kv_write_tree(const float* __restrict__ c_raw, const float* __restrict__ kr_raw,
                                     const float* __restrict__ u_raw, const float* __restrict__ kw,
                                     uint8_t* __restrict__ c_kv_cache, uint8_t* __restrict__ k_rope_cache,
                                     float* __restrict__ k_inv_rms_cache,
                                     const int32_t* __restrict__ d_pos, const TreeDesc* __restrict__ td,
                                     int T, int ctx, int HKV, int HD, int n_rot,
                                     float base, float eps, bool use_q8, bool krope_q8, int mla_rank,
                                     const int32_t* __restrict__ d_split_pos = nullptr) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int wpos = TWO_PHASE ? (pos - *d_split_pos) : pos;
    if (wpos < 0 || wpos >= ctx) return;
    const int rope_pos = pos0 + (int) td->depth[t];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    const float x = c_raw[(size_t) t * mla_rank + tid];
    if (!use_q8) {
        float mx = x;
        float amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ox = __shfl_xor_sync(0xffffffffu, mx, o);
            const float oa = __shfl_xor_sync(0xffffffffu, amx, o);
            if (oa > amx) { amx = oa; mx = ox; }
        }
        mx = __shfl_sync(0xffffffffu, mx, 0);
        const __half d_h = __float2half(mx / -8.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) floorf(x * inv_d + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t* dst = c_kv_cache + (size_t) wpos * q4_row_bytes + (size_t) warp * 18;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        if (lane < 16) {
            dst[2 + lane] = (uint8_t) ((q & 0xF) | ((q_hi & 0xF) << 4));
        }
    } else {
        float amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, o));
        const __half d_h = __float2half(amx / 127.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) rintf(x * inv_d);
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        uint8_t* dst = c_kv_cache + (size_t) wpos * q8_row_bytes + (size_t) warp * 34;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        dst[2 + lane] = (uint8_t) ((int8_t) q);
    }

    if (warp < HKV) {
        const int g = warp;
        const int nope_dim = HD - n_rot;
        const float* kr_g = kr_raw + ((size_t) t * HKV + g) * n_rot;
        const float* u_g  = u_raw  + ((size_t) g * T + t) * nope_dim;
        const float r0 = kr_g[lane];
        const float r1 = kr_g[lane + 32];
        float ss = r0 * r0 + r1 * r1;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float uv = u_g[k * 32 + lane];
            ss = fmaf(uv, uv, ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) {
            k_inv_rms_cache[(size_t) g * ctx + wpos] = rsqrtf(ss / (float) HD + eps);
        }

        const float g0 = r0 * kw[lane];
        const float g1 = r1 * kw[lane + 32];
        const float theta = (float) rope_pos * powf(base, -2.0f * (float) lane / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float kr0 = g0 * cs - g1 * sn;
        const float kr1 = g0 * sn + g1 * cs;
        if (!krope_q8) {
            __half* kr_dst = reinterpret_cast<__half*>(k_rope_cache) + ((size_t) g * ctx + wpos) * n_rot;
            kr_dst[lane]      = __float2half(kr0);
            kr_dst[lane + 32] = __float2half(kr1);
        } else {
            uint8_t* kr_row = k_rope_cache + ((size_t) g * ctx + wpos) * kMlaKRopeQ8RowBytes;
            float am0 = fabsf(kr0);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, o));
            const float d0 = am0 / 127.0f;
            const float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(kr0 * id0)));
            if (lane == 0) {
                const uint16_t raw = __half_as_ushort(__float2half(d0));
                kr_row[0] = (uint8_t) (raw & 0xFFu);
                kr_row[1] = (uint8_t) (raw >> 8);
            }
            kr_row[2 + lane] = (uint8_t) ((int8_t) q0);
            float am1 = fabsf(kr1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
            const float d1 = am1 / 127.0f;
            const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            int q1 = max(-127, min(127, __float2int_rn(kr1 * id1)));
            if (lane == 0) {
                const uint16_t raw = __half_as_ushort(__float2half(d1));
                kr_row[34] = (uint8_t) (raw & 0xFFu);
                kr_row[35] = (uint8_t) (raw >> 8);
            }
            kr_row[36 + lane] = (uint8_t) ((int8_t) q1);
        }
    }
}

__global__ void k_mla_kv_convert_range(
    uint8_t* __restrict__ dst_c, uint8_t* __restrict__ dst_kr, float* __restrict__ dst_ir,
    const uint8_t* __restrict__ src_c, const uint8_t* __restrict__ src_kr, const float* __restrict__ src_ir,
    int dst_p0, int src_p0, int dst_cap, int src_ctx, int HKV, int n_rot,
    bool dst_kv_q8, bool dst_kr_q8, bool src_kv_q8, bool src_kr_q8, int mla_rank) {
    const int r = blockIdx.x;
    const int src_p = src_p0 + r;
    const int dst_p = dst_p0 + r;
    if (src_p < 0 || src_p >= src_ctx || dst_p < 0 || dst_p >= dst_cap) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int src_rb = (mla_rank / 32) * (src_kv_q8 ? 34 : 18);
    const int dst_rb = (mla_rank / 32) * (dst_kv_q8 ? 34 : 18);

    float x;
    if (!src_kv_q8) {
        const uint8_t* blk = src_c + (size_t) src_p * src_rb + (size_t) warp * 18;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const uint8_t qb = blk[2 + (lane & 15)];
        const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
        x = (float) (q - 8) * d;
    } else {
        const uint8_t* blk = src_c + (size_t) src_p * src_rb + (size_t) warp * 34;
        const float d = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        x = (float) ((int8_t) blk[2 + lane]) * d;
    }

    if (!dst_kv_q8) {
        float mx = x, amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ox = __shfl_xor_sync(0xffffffffu, mx, o);
            const float oa = __shfl_xor_sync(0xffffffffu, amx, o);
            if (oa > amx) { amx = oa; mx = ox; }
        }
        mx = __shfl_sync(0xffffffffu, mx, 0);
        const __half d_h = __float2half(mx / -8.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) floorf(x * inv_d + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t* dst = dst_c + (size_t) dst_p * dst_rb + (size_t) warp * 18;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        if (lane < 16) dst[2 + lane] = (uint8_t) ((q & 0xF) | ((q_hi & 0xF) << 4));
    } else {
        float amx = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, o));
        const __half d_h = __float2half(amx / 127.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) rintf(x * inv_d);
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        uint8_t* dst = dst_c + (size_t) dst_p * dst_rb + (size_t) warp * 34;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        dst[2 + lane] = (uint8_t) ((int8_t) q);
    }

    if (warp < HKV) {
        const int g = warp;
        if (lane == 0) dst_ir[(size_t) g * dst_cap + dst_p] = src_ir[(size_t) g * src_ctx + src_p];
        float kr0, kr1;
        if (!src_kr_q8) {
            const __half* sp = reinterpret_cast<const __half*>(src_kr) + ((size_t) g * src_ctx + src_p) * n_rot;
            kr0 = __half2float(sp[lane]);
            kr1 = __half2float(sp[lane + 32]);
        } else {
            const uint8_t* sp = src_kr + ((size_t) g * src_ctx + src_p) * kMlaKRopeQ8RowBytes;
            const float d0 = __half2float(__ushort_as_half((uint16_t) sp[0] | ((uint16_t) sp[1] << 8)));
            const float d1 = __half2float(__ushort_as_half((uint16_t) sp[34] | ((uint16_t) sp[35] << 8)));
            kr0 = (float) ((int8_t) sp[2 + lane]) * d0;
            kr1 = (float) ((int8_t) sp[36 + lane]) * d1;
        }
        if (!dst_kr_q8) {
            __half* dp = reinterpret_cast<__half*>(dst_kr) + ((size_t) g * dst_cap + dst_p) * n_rot;
            dp[lane] = __float2half(kr0);
            dp[lane + 32] = __float2half(kr1);
        } else {
            uint8_t* dp = dst_kr + ((size_t) g * dst_cap + dst_p) * kMlaKRopeQ8RowBytes;
            float am0 = fabsf(kr0), am1 = fabsf(kr1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, o));
                am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
            }
            const float d0 = am0 / 127.0f, d1 = am1 / 127.0f;
            const float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(kr0 * id0)));
            const int q1 = max(-127, min(127, __float2int_rn(kr1 * id1)));
            if (lane == 0) {
                const uint16_t r0 = __half_as_ushort(__float2half(d0));
                const uint16_t r1 = __half_as_ushort(__float2half(d1));
                dp[0] = (uint8_t) (r0 & 0xFFu); dp[1] = (uint8_t) (r0 >> 8);
                dp[34] = (uint8_t) (r1 & 0xFFu); dp[35] = (uint8_t) (r1 >> 8);
            }
            dp[2 + lane] = (uint8_t) ((int8_t) q0);
            dp[36 + lane] = (uint8_t) ((int8_t) q1);
        }
    }
}

__global__ void __launch_bounds__(256) k_mla_kv_compact_tree(
    uint8_t* __restrict__ c_kv_cache,
    uint8_t* __restrict__ k_rope_cache,
    float* __restrict__ k_inv_rms_cache,
    int pos0, int ctx, int HKV, bool use_q8, bool krope_q8, int mla_rank, TreePath path) {
    const int tid = threadIdx.x;
    const size_t c_row_bytes = (size_t) (mla_rank / 32) * (use_q8 ? 34 : 18);
    const size_t kr_row_bytes = krope_q8 ? (size_t) kMlaKRopeQ8RowBytes : (size_t) (64 * 2);
    for (int k = 1; k < path.n_kept; ++k) {
        const int src_node = path.node[k];
        if (src_node != k) {
            const int src_p = pos0 + src_node;
            const int dst_p = pos0 + k;
            if (src_p >= 0 && src_p < ctx && dst_p >= 0 && dst_p < ctx) {
            const uint8_t* c_src = c_kv_cache + (size_t) src_p * c_row_bytes;
            uint8_t* c_dst = c_kv_cache + (size_t) dst_p * c_row_bytes;
            for (size_t i = (size_t) tid; i < c_row_bytes; i += blockDim.x) {
                c_dst[i] = c_src[i];
            }
            for (int g = 0; g < HKV; ++g) {
                const uint8_t* kr_src = k_rope_cache + ((size_t) g * ctx + src_p) * kr_row_bytes;
                uint8_t* kr_dst = k_rope_cache + ((size_t) g * ctx + dst_p) * kr_row_bytes;
                for (size_t i = (size_t) tid; i < kr_row_bytes; i += blockDim.x) {
                    kr_dst[i] = kr_src[i];
                }
                if (tid == 0) {
                    k_inv_rms_cache[(size_t) g * ctx + dst_p] = k_inv_rms_cache[(size_t) g * ctx + src_p];
                }
            }
            }
        }
        __syncthreads();
    }
}

// Split-K Sparse Absorbed MLA Attention (mla_rank threads = mla_rank/32 warps, 1 warp per Q4_0/Q8_0 block)
// Zero register spill (1 acc reg/thread), zero 4-byte misalignment, FP32 inv_rms.
template <bool TWO_PHASE = false>
__global__ void k_qsa_mla_sparse_attn_part(
    const float* __restrict__ q_rope,         // [T, H, 64]
    const float* __restrict__ q_lat,          // [HKV, G*T, mla_rank]
    const uint8_t* __restrict__ c_kv_cache,   // [ctx, q4_row_bytes or q8_row_bytes]
    const uint8_t* __restrict__ k_rope_cache, // [HKV, ctx, 68 (Q8_0) or 128 (F16)]
    const float* __restrict__ k_inv_rms,      // [HKV, ctx]
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    float* __restrict__ pacc,                 // [H*T*splits, mla_rank]
    float* __restrict__ pm,                   // [H*T*splits]
    float* __restrict__ pl,                   // [H*T*splits]
    const int32_t* __restrict__ d_pos,
    int H, int HKV, int T, int ctx, int top_k, float scale, bool use_q8, bool krope_q8, int mla_rank,
    TwoPhaseKvDesc tp = {}, bool base_use_q8 = false, bool base_krope_q8 = true) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    const int sp = blockIdx.x;
    const int row = blockIdx.y;
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const int pos = pos0 + t;

    const int i = threadIdx.x;  // 0..mla_rank-1
    const int warp = i >> 5;
    const int lane = i & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    const float ql_i = q_lat[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * mla_rank + i];
    const float qr_i = (i < 64) ? q_rope[((size_t) t * H + h) * 64 + i] : 0.0f;

    const int split_pos = TWO_PHASE ? *tp.d_split_pos : 0;
    const int gen_cap = TWO_PHASE ? tp.gen_cap : ctx;
    const __half* KR_h_f16 = reinterpret_cast<const __half*>(k_rope_cache) + (size_t) kvh * gen_cap * 64;
    const uint8_t* KR_h_q8 = k_rope_cache + (size_t) kvh * gen_cap * kMlaKRopeQ8RowBytes;
    const float* IR_h  = k_inv_rms + (size_t) kvh * gen_cap;
    const __half* B_KR_h_f16 = TWO_PHASE ? (reinterpret_cast<const __half*>(tp.base_k_rope) + (size_t) kvh * ctx * 64) : nullptr;
    const uint8_t* B_KR_h_q8 = TWO_PHASE ? (tp.base_k_rope + (size_t) kvh * ctx * kMlaKRopeQ8RowBytes) : nullptr;
    const float* B_IR_h = TWO_PHASE ? (tp.base_k_inv_rms + (size_t) kvh * ctx) : nullptr;
    const int base_row_bytes = (mla_rank / 32) * (base_use_q8 ? 34 : 18);
    const int gen_row_bytes  = use_q8 ? q8_row_bytes : q4_row_bytes;
    const int32_t* blks = top_blocks + (size_t) t * top_k;
    const int n_sel = n_sel_arr[t];

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int p) {
        const bool from_base = (TWO_PHASE && p < split_pos);
        const int lp = (TWO_PHASE && !from_base) ? (p - split_pos) : p;
        const bool row_q8 = from_base ? base_use_q8 : use_q8;
        const bool row_kr_q8 = from_base ? base_krope_q8 : krope_q8;
        const uint8_t* c_ptr = from_base ? tp.base_c_kv : c_kv_cache;
        const int c_rb = from_base ? base_row_bytes : gen_row_bytes;
        float c_val;
        if (!row_q8) {
            const uint8_t* blk = c_ptr + (size_t) lp * c_rb + (size_t) warp * 18;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            const uint8_t qb = blk[2 + (lane & 15)];
            const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
            c_val = (float) (q - 8) * d;
        } else {
            const uint8_t* blk = c_ptr + (size_t) lp * c_rb + (size_t) warp * 34;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            c_val = (float) ((int8_t) blk[2 + lane]) * d;
        }
        float term = ql_i * c_val;
        if (i < 64) {
            float kr_val;
            if (row_kr_q8) {
                const uint8_t* kr_h = from_base ? B_KR_h_q8 : KR_h_q8;
                const uint8_t* krb = kr_h + (size_t) lp * kMlaKRopeQ8RowBytes + (size_t) warp * 34;
                const uint16_t raw = (uint16_t) krb[0] | ((uint16_t) krb[1] << 8);
                kr_val = (float) ((int8_t) krb[2 + lane]) * __half2float(__ushort_as_half(raw));
            } else {
                const __half* kr_h = from_base ? B_KR_h_f16 : KR_h_f16;
                kr_val = __half2float(kr_h[(size_t) lp * 64 + i]);
            }
            term = fmaf(qr_i, kr_val, term);
        }
        const float dot = block_sum(term, sh);
        const float ir_val = from_base ? B_IR_h[lp] : IR_h[lp];
        const float score = dot * ir_val * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * c_val;
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = blks[bi] * kQsaBlock;
        attend_token(p0);
        attend_token(p0 + 1);
        attend_token(p0 + 2);
        attend_token(p0 + 3);
    }

    if (sp == 0) {
        const int tail_start = (pos / kQsaBlock) * kQsaBlock;
        for (int p = tail_start; p <= pos; ++p) attend_token(p);
    }

    const size_t pidx = (size_t) row * kQsaAttnSplits + sp;
    pacc[pidx * mla_rank + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

template <bool TWO_PHASE = false>
__global__ void k_qsa_mla_sparse_attn_part_tree(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    float* __restrict__ pacc,
    float* __restrict__ pm,
    float* __restrict__ pl,
    const int32_t* __restrict__ d_pos,
    const TreeDesc* __restrict__ td,
    int H, int HKV, int T, int ctx, int top_k, float scale, bool use_q8, bool krope_q8, int mla_rank,
    TwoPhaseKvDesc tp = {}, bool base_use_q8 = false, bool base_krope_q8 = true) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    const int sp = blockIdx.x;
    const int row = blockIdx.y;
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const int pos = pos0 + (int) td->depth[t];

    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    const float ql_i = q_lat[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * mla_rank + i];
    const float qr_i = (i < 64) ? q_rope[((size_t) t * H + h) * 64 + i] : 0.0f;

    const int split_pos = TWO_PHASE ? *tp.d_split_pos : 0;
    const int gen_cap = TWO_PHASE ? tp.gen_cap : ctx;
    const __half* KR_h_f16 = reinterpret_cast<const __half*>(k_rope_cache) + (size_t) kvh * gen_cap * 64;
    const uint8_t* KR_h_q8 = k_rope_cache + (size_t) kvh * gen_cap * kMlaKRopeQ8RowBytes;
    const float* IR_h = k_inv_rms + (size_t) kvh * gen_cap;
    const __half* B_KR_h_f16 = TWO_PHASE ? (reinterpret_cast<const __half*>(tp.base_k_rope) + (size_t) kvh * ctx * 64) : nullptr;
    const uint8_t* B_KR_h_q8 = TWO_PHASE ? (tp.base_k_rope + (size_t) kvh * ctx * kMlaKRopeQ8RowBytes) : nullptr;
    const float* B_IR_h = TWO_PHASE ? (tp.base_k_inv_rms + (size_t) kvh * ctx) : nullptr;
    const int base_row_bytes = (mla_rank / 32) * (base_use_q8 ? 34 : 18);
    const int gen_row_bytes  = use_q8 ? q8_row_bytes : q4_row_bytes;
    const int32_t* blks = top_blocks + (size_t) t * top_k;
    const int n_sel = n_sel_arr[t];

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int p_log) {
        if (p_log > pos) return;
        int p = p_log;
        if (p >= pos0) {
            const int anc = (int) td->anc_at_depth[t][p - pos0];
            if (anc < 0) return;
            p = pos0 + anc;
        }
        if (p < 0 || p >= ctx) return;
        const bool from_base = (TWO_PHASE && p < split_pos);
        const int lp = (TWO_PHASE && !from_base) ? (p - split_pos) : p;
        const bool row_q8 = from_base ? base_use_q8 : use_q8;
        const bool row_kr_q8 = from_base ? base_krope_q8 : krope_q8;
        const uint8_t* c_ptr = from_base ? tp.base_c_kv : c_kv_cache;
        const int c_rb = from_base ? base_row_bytes : gen_row_bytes;
        float c_val;
        if (!row_q8) {
            const uint8_t* blk = c_ptr + (size_t) lp * c_rb + (size_t) warp * 18;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            const uint8_t qb = blk[2 + (lane & 15)];
            const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
            c_val = (float) (q - 8) * d;
        } else {
            const uint8_t* blk = c_ptr + (size_t) lp * c_rb + (size_t) warp * 34;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            c_val = (float) ((int8_t) blk[2 + lane]) * d;
        }
        float term = ql_i * c_val;
        if (i < 64) {
            float kr_val;
            if (row_kr_q8) {
                const uint8_t* kr_h = from_base ? B_KR_h_q8 : KR_h_q8;
                const uint8_t* krb = kr_h + (size_t) lp * kMlaKRopeQ8RowBytes + (size_t) warp * 34;
                const uint16_t raw = (uint16_t) krb[0] | ((uint16_t) krb[1] << 8);
                kr_val = (float) ((int8_t) krb[2 + lane]) * __half2float(__ushort_as_half(raw));
            } else {
                const __half* kr_h = from_base ? B_KR_h_f16 : KR_h_f16;
                kr_val = __half2float(kr_h[(size_t) lp * 64 + i]);
            }
            term = fmaf(qr_i, kr_val, term);
        }
        const float dot = block_sum(term, sh);
        const float ir_val = from_base ? B_IR_h[lp] : IR_h[lp];
        const float score = dot * ir_val * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * c_val;
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = blks[bi] * kQsaBlock;
        attend_token(p0);
        attend_token(p0 + 1);
        attend_token(p0 + 2);
        attend_token(p0 + 3);
    }

    if (sp == 0) {
        const int tail_start = (pos / kQsaBlock) * kQsaBlock;
        for (int p = tail_start; p <= pos; ++p) attend_token(p);
    }

    const size_t pidx = (size_t) row * kQsaAttnSplits + sp;
    pacc[pidx * mla_rank + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

// Shared row dequant / zero helpers for Volta WMMA MLA kernels (1P and 2P share the exact same WMMA compute core).
template <int R>
__device__ __forceinline__ void d_mla_zero_row(int r, int lane, __half* dst_c, __half* sh_kr, float* sh_ir) {
    constexpr int HKV = 4;
    constexpr int NB = R / 32;
#pragma unroll
    for (int b = 0; b < NB; ++b) dst_c[b * 32 + lane] = __float2half(0.0f);
    for (int kvh = 0; kvh < HKV; ++kvh) {
        __half* dst_kr = sh_kr + (kvh * 32 + r) * 72;
        dst_kr[lane] = __float2half(0.0f);
        dst_kr[lane + 32] = __float2half(0.0f);
    }
    if (lane < HKV) sh_ir[lane * 32 + r] = 0.0f;
}

template <int R, bool KV_Q8, bool KROPE_Q8>
__device__ __forceinline__ void d_mla_dequant_row(
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    int lp, int lctx, int r, int lane,
    __half* dst_c, __half* sh_kr, float* sh_ir) {
    constexpr int HKV = 4;
    constexpr int NB = R / 32;
    constexpr int ROW_BYTES = KV_Q8 ? (NB * 34) : (NB * 18);
    const uint8_t* c_row = c_kv_cache + (size_t) lp * ROW_BYTES;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if constexpr (!KV_Q8) {
            const uint8_t* blk = c_row + b * 18;
            const uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(blk));
            const float d = __half2float(__ushort_as_half(raw));
            const uint8_t qb = __ldg(blk + 2 + (lane & 15));
            const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
            dst_c[b * 32 + lane] = __float2half((float) (q - 8) * d);
        } else {
            const uint8_t* blk = c_row + b * 34;
            const uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(blk));
            const float d = __half2float(__ushort_as_half(raw));
            const int8_t q = (int8_t) __ldg(blk + 2 + lane);
            dst_c[b * 32 + lane] = __float2half((float) q * d);
        }
    }
    for (int kvh = 0; kvh < HKV; ++kvh) {
        __half* dst_kr = sh_kr + (kvh * 32 + r) * 72;
        if constexpr (KROPE_Q8) {
            const uint8_t* krb0 = k_rope_cache + ((size_t) kvh * lctx + lp) * kMlaKRopeQ8RowBytes;
            const uint16_t raw0 = __ldg(reinterpret_cast<const uint16_t*>(krb0));
            const float d0 = __half2float(__ushort_as_half(raw0));
            const int8_t q0 = (int8_t) __ldg(krb0 + 2 + lane);
            dst_kr[lane] = __float2half((float) q0 * d0);
            const uint8_t* krb1 = krb0 + 34;
            const uint16_t raw1 = __ldg(reinterpret_cast<const uint16_t*>(krb1));
            const float d1 = __half2float(__ushort_as_half(raw1));
            const int8_t q1 = (int8_t) __ldg(krb1 + 2 + lane);
            dst_kr[lane + 32] = __float2half((float) q1 * d1);
        } else {
            const __half* krp = reinterpret_cast<const __half*>(k_rope_cache) + ((size_t) kvh * lctx + lp) * 64;
            dst_kr[lane] = __ldg(krp + lane);
            dst_kr[lane + 32] = __ldg(krp + lane + 32);
        }
    }
    if (lane < HKV) {
        sh_ir[lane * 32 + r] = __ldg(k_inv_rms + (size_t) lane * lctx + lp);
    }
}

template <int R, bool TWO_PHASE, bool BASE_KV_Q8, bool BASE_KROPE_Q8, bool GEN_KV_Q8, bool GEN_KROPE_Q8>
__device__ __forceinline__ void d_mla_load_tile(
    const uint8_t* __restrict__ c_kv_cache, const uint8_t* __restrict__ k_rope_cache, const float* __restrict__ k_inv_rms,
    const TwoPhaseKvDesc& tp, int split_pos, int ctx, int warp_id, int lane,
    const int32_t* sh_pos, __half* sh_c, __half* sh_kr, float* sh_ir) {
    constexpr int C_STRIDE = R + 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = warp_id + i * 8;
        const int p = sh_pos[r];
        __half* dst_c = sh_c + r * C_STRIDE;
        if (p < 0) {
            d_mla_zero_row<R>(r, lane, dst_c, sh_kr, sh_ir);
        } else {
            if constexpr (!TWO_PHASE) {
                d_mla_dequant_row<R, GEN_KV_Q8, GEN_KROPE_Q8>(c_kv_cache, k_rope_cache, k_inv_rms, p, ctx, r, lane, dst_c, sh_kr, sh_ir);
            } else if (p < split_pos) {
                d_mla_dequant_row<R, BASE_KV_Q8, BASE_KROPE_Q8>(tp.base_c_kv, tp.base_k_rope, tp.base_k_inv_rms, p, ctx, r, lane, dst_c, sh_kr, sh_ir);
            } else {
                d_mla_dequant_row<R, GEN_KV_Q8, GEN_KROPE_Q8>(c_kv_cache, k_rope_cache, k_inv_rms, p - split_pos, tp.gen_cap, r, lane, dst_c, sh_kr, sh_ir);
            }
        }
    }
}

// Volta HMMA.884 Shared-KV Sparse Flash-MLA Prefill Core & Kernels (1P and 2P).
template <int R, bool TWO_PHASE, bool BASE_KV_Q8, bool BASE_KROPE_Q8, bool GEN_KV_Q8, bool GEN_KROPE_Q8>
__device__ __forceinline__ void d_mla_sparse_flash_wmma(
    const float* __restrict__ q_rope,         // [T, 24, 64]
    const float* __restrict__ q_lat,          // [4, 6*T, R]
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,   // [T, top_k]
    const int32_t* __restrict__ n_sel_arr,    // [T]
    __half* __restrict__ out_lat_f16,         // [4, 6*T, R]
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale, TwoPhaseKvDesc tp) {
    using namespace nvcuda;
    constexpr int H = 24, HKV = 4, G = 6;
    constexpr int C_STRIDE = R + 8;
    constexpr int NV = R / 64;

    extern __shared__ char smem_raw[];
    __half* sh_q_lat = reinterpret_cast<__half*>(smem_raw);
    __half* sh_c     = sh_q_lat + 24 * C_STRIDE;
    __half* sh_qr    = sh_c + 32 * C_STRIDE;
    __half* sh_kr    = sh_qr + 34 * 72;
    float*  sh_s0    = reinterpret_cast<float*>(sh_kr + 4 * 32 * 72);
    float*  sh_s1    = sh_s0 + 32 * 36;
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);
    float*  sh_ir    = reinterpret_cast<float*>(sh_p + 24 * 40);
    float*  sh_m     = sh_ir + 4 * 32;
    float*  sh_l     = sh_m + 24;
    float*  sh_alpha = sh_l + 24;
    int32_t* sh_pos  = reinterpret_cast<int32_t*>(sh_alpha + 24);
    float*  sh_s_rope = reinterpret_cast<float*>(sh_kr);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = (*d_pos) + t;
    const int split_pos = TWO_PHASE ? (*tp.d_split_pos) : 0;

    for (int h = warp_id; h < H; h += 8) {
        const int kvh = h / G;
        const int gh = h % G;
        const float4* src4 = reinterpret_cast<const float4*>(
            q_lat + (((size_t) kvh * (G * T)) + (size_t) t * G + gh) * R);
        uint2* dst2 = reinterpret_cast<uint2*>(sh_q_lat + h * C_STRIDE);
        for (int c = lane; c < (R >> 2); c += 32) {
            const float4 v = __ldg(src4 + c);
            const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
            const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            dst2[c] = u;
        }
    }
    for (int idx = tid; idx < 24 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c4 = idx & 15;
        const float4 v = __ldg(reinterpret_cast<const float4*>(q_rope + ((size_t) t * H + h) * 64) + c4);
        const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
        const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(sh_qr + h * 72 + c4 * 4) = u;
    }
    for (int idx = tid; idx < 10 * 16; idx += 256) {
        const int r = 24 + (idx >> 4);
        const int c4 = idx & 15;
        *reinterpret_cast<uint2*>(sh_qr + r * 72 + c4 * 4) = make_uint2(0, 0);
    }
    if (tid < H) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[NV];
#pragma unroll
    for (int vt = 0; vt < NV; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    const int n_sel = n_sel_arr[t];
    const int n_blks_tok = n_sel * kQsaBlock;
    const int tail_start = (pos / kQsaBlock) * kQsaBlock;
    const int n_kv = n_blks_tok + (pos - tail_start + 1);
    const int32_t* blks = top_blocks + (size_t) t * top_k;

    const int rkvh = warp_id >> 1;
    const int rsn  = warp_id & 1;
    const int sk_half = warp_id >> 2;
    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sm_base = sm_tile ? 8 : 0;

    const int m_tile = warp_id >> 2;
    const int v_grp  = warp_id & 3;
    const int m_base = m_tile ? 8 : 0;
    const int r0 = m_base + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;

    for (int k0 = 0; k0 < n_kv; k0 += 32) {
        if (tid < 32) {
            const int kv_i = k0 + tid;
            int32_t p = -1;
            if (kv_i < n_blks_tok) {
                p = __ldg(blks + (kv_i >> 2)) * kQsaBlock + (kv_i & 3);
            } else if (kv_i < n_kv) {
                p = tail_start + (kv_i - n_blks_tok);
            }
            sh_pos[tid] = p;
        }
        __syncthreads();

        d_mla_load_tile<R, TWO_PHASE, BASE_KV_Q8, BASE_KROPE_Q8, GEN_KV_Q8, GEN_KROPE_Q8>(
            c_kv_cache, k_rope_cache, k_inv_rms, tp, split_pos, ctx, warp_id, lane, sh_pos, sh_c, sh_kr, sh_ir);
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> r_frag;
            wmma::fill_fragment(r_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sh_qr + (rkvh * G) * 72 + kk, 72);
                wmma::load_matrix_sync(kb, sh_kr + (rkvh * 32 + rsn * 16) * 72 + kk, 72);
                wmma::mma_sync(r_frag, qa, kb, r_frag);
            }
            __syncthreads();
            wmma::store_matrix_sync(sh_s_rope + (rkvh * 16) * 36 + rsn * 16, r_frag, 36, wmma::mem_row_major);
        }

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
            wmma::fill_fragment(s_frag, 0.0f);
            const int k_start = sk_half * (R >> 1);
            const int k_end = k_start + (R >> 1);
            for (int kk = k_start; kk < k_end; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sh_q_lat + sm_base * C_STRIDE + kk, C_STRIDE);
                wmma::load_matrix_sync(kb, sh_c + (sn_tile * 16) * C_STRIDE + kk, C_STRIDE);
                wmma::mma_sync(s_frag, qa, kb, s_frag);
            }
            float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
            wmma::store_matrix_sync(s_dst + (sm_tile * 16) * 36 + sn_tile * 16, s_frag, 36, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < 192) {
            const int h = tid >> 3;
            const int sub = tid & 7;
            const int c = sub * 4;
            const int s_row = (h < 16) ? h : (h + 8);
            const int kvh = h / G;
            const int gh = h % G;
            const int r_row = kvh * 16 + gh;

            float vv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c + j;
                if (k0 + col < n_kv) {
                    const float dot = sh_s0[s_row * 36 + col] + sh_s1[s_row * 36 + col] + sh_s_rope[r_row * 36 + col];
                    vv[j] = dot * sh_ir[kvh * 32 + col] * scale;
                } else {
                    vv[j] = -1e30f;
                }
            }
            float rmax = fmaxf(fmaxf(vv[0], vv[1]), fmaxf(vv[2], vv[3]));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            float pv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c + j;
                pv[j] = (k0 + col < n_kv) ? __expf(vv[j] - m_new) : 0.0f;
            }
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(pv[0]), __float2half(pv[1]));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(pv[2]), __float2half(pv[3]));

            float rl = pv[0] + pv[1] + pv[2] + pv[3];
            rl += __shfl_xor_sync(0xffffffffu, rl, 4);
            rl += __shfl_xor_sync(0xffffffffu, rl, 2);
            rl += __shfl_xor_sync(0xffffffffu, rl, 1);

            if (sub == 0) {
                sh_m[h] = m_new;
                sh_l[h] = sh_l[h] * alpha + rl;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();

        {
            const float a0 = sh_alpha[r0];
            const float a1 = sh_alpha[r1];
#pragma unroll
            for (int vt = 0; vt < NV; ++vt) {
                o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
                o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
            }
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, sh_p + m_base * 40 + kk, 40);
#pragma unroll
                for (int vt = 0; vt < NV; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, sh_c + kk * C_STRIDE + (v_grp * NV + vt) * 16, C_STRIDE);
                    wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (sh_l[r0] > 0.0f) ? (1.0f / sh_l[r0]) : 0.0f;
    const float inv1 = (sh_l[r1] > 0.0f) ? (1.0f / sh_l[r1]) : 0.0f;
    float* sh_out = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int vt = 0; vt < NV; ++vt) {
        o_frag[vt].x[0] *= inv0; o_frag[vt].x[1] *= inv0; o_frag[vt].x[4] *= inv0; o_frag[vt].x[5] *= inv0;
        o_frag[vt].x[2] *= inv1; o_frag[vt].x[3] *= inv1; o_frag[vt].x[6] *= inv1; o_frag[vt].x[7] *= inv1;
        wmma::store_matrix_sync(sh_out + (m_tile * 16) * R + (v_grp * NV + vt) * 16, o_frag[vt], R, wmma::mem_row_major);
    }
    __syncthreads();

    for (int h = warp_id; h < H; h += 8) {
        const int src_row = (h < 16) ? h : (h + 8);
        const int kvh = h / G;
        const int gh = h % G;
        const float* src = sh_out + src_row * R;
        __half* dst = out_lat_f16 + (((size_t) kvh * (G * T)) + (size_t) t * G + gh) * R;
        for (int d = lane; d < R; d += 32) {
            dst[d] = __float2half(src[d]);
        }
    }
}

template <int R, bool KV_Q8, bool KROPE_Q8>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_sparse_flash_wmma(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    __half* __restrict__ out_lat_f16,
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale) {
    d_mla_sparse_flash_wmma<R, false, KV_Q8, KROPE_Q8, KV_Q8, KROPE_Q8>(
        q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr, out_lat_f16,
        d_pos, T, ctx, top_k, scale, TwoPhaseKvDesc{});
}

template <int R, bool BASE_KV_Q8, bool BASE_KROPE_Q8, bool GEN_KV_Q8, bool GEN_KROPE_Q8>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_sparse_flash_wmma_2p(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    __half* __restrict__ out_lat_f16,
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale, TwoPhaseKvDesc tp) {
    d_mla_sparse_flash_wmma<R, true, BASE_KV_Q8, BASE_KROPE_Q8, GEN_KV_Q8, GEN_KROPE_Q8>(
        q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr, out_lat_f16,
        d_pos, T, ctx, top_k, scale, tp);
}

template <int R>
constexpr size_t mla_flash_wmma_smem_bytes() {
    constexpr int C_STRIDE = R + 8;
    return (size_t) (24 + 32) * C_STRIDE * sizeof(__half)
         + (size_t) 34 * 72 * sizeof(__half)
         + (size_t) 4 * 32 * 72 * sizeof(__half)
         + (size_t) 2 * 32 * 36 * sizeof(float)
         + (size_t) 24 * 40 * sizeof(__half)
         + (size_t) (4 * 32 + 24 + 24 + 24) * sizeof(float)
         + (size_t) 32 * sizeof(int32_t);
}

template <int R, bool TWO_PHASE, bool BASE_KV_Q8, bool BASE_KROPE_Q8, bool GEN_KV_Q8, bool GEN_KROPE_Q8,
          bool IS_DFLY2_CTX, bool IS_TREE>
__device__ __forceinline__ void d_mla_decode_splitk_wmma(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    float* __restrict__ pacc,
    float* __restrict__ pm,
    float* __restrict__ pl,
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale,
    const TreeDesc* __restrict__ td, TwoPhaseKvDesc tp) {
    using namespace nvcuda;
    constexpr int H = 24, HKV = 4, G = 6;
    constexpr int C_STRIDE = R + 8;
    constexpr int NV = R / 64;

    const int sp = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    int pos0 = 0, n_sel, n_blks_tok, tail_start, n_kv, max_valid_p;
    const int32_t* blks;
    if constexpr (!IS_DFLY2_CTX) {
        pos0 = *d_pos;
        const int pos = IS_TREE ? (pos0 + (int) td->depth[t]) : (pos0 + t);
        n_sel = n_sel_arr[t];
        n_blks_tok = n_sel * kQsaBlock;
        tail_start = (pos / kQsaBlock) * kQsaBlock;
        n_kv = n_blks_tok + (pos - tail_start + 1);
        max_valid_p = pos + 1;
        blks = top_blocks + (size_t) t * top_k;
    } else {
        const int anchor = *d_pos;
        n_sel = *n_sel_arr;
        n_blks_tok = n_sel * kQsaBlock;
        tail_start = (anchor > 0) ? (((anchor - 1) / kQsaBlock) * kQsaBlock) : 0;
        const int n_tail = (anchor > 0) ? (anchor - tail_start) : 0;
        n_kv = n_blks_tok + n_tail;
        max_valid_p = anchor;
        blks = top_blocks;
    }

    const int total_tiles = (n_kv + 31) >> 5;
    const int tile0 = (sp * total_tiles) / kMlaDecSplits;
    const int tile1 = ((sp + 1) * total_tiles) / kMlaDecSplits;
    if (tile0 >= tile1) {
        if (tid < H) {
            const size_t pidx = ((size_t) t * H + tid) * kMlaDecSplits + sp;
            pm[pidx] = -1e30f;
            pl[pidx] = 0.0f;
        }
        return;
    }

    extern __shared__ char smem_raw[];
    __half* sh_q_lat = reinterpret_cast<__half*>(smem_raw);
    __half* sh_c     = sh_q_lat + 24 * C_STRIDE;
    __half* sh_qr    = sh_c + 32 * C_STRIDE;
    __half* sh_kr    = sh_qr + 34 * 72;
    float*  sh_s0    = reinterpret_cast<float*>(sh_kr + 4 * 32 * 72);
    float*  sh_s1    = sh_s0 + 32 * 36;
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);
    float*  sh_ir    = reinterpret_cast<float*>(sh_p + 24 * 40);
    float*  sh_m     = sh_ir + 4 * 32;
    float*  sh_l     = sh_m + 24;
    float*  sh_alpha = sh_l + 24;
    int32_t* sh_pos  = reinterpret_cast<int32_t*>(sh_alpha + 24);
    float*  sh_s_rope = reinterpret_cast<float*>(sh_kr);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int split_pos = TWO_PHASE ? (*tp.d_split_pos) : 0;

    for (int h = warp_id; h < H; h += 8) {
        const int kvh = h / G;
        const int gh = h % G;
        const float4* src4 = reinterpret_cast<const float4*>(
            q_lat + (((size_t) kvh * (G * T)) + (size_t) t * G + gh) * R);
        uint2* dst2 = reinterpret_cast<uint2*>(sh_q_lat + h * C_STRIDE);
        for (int c = lane; c < (R >> 2); c += 32) {
            const float4 v = __ldg(src4 + c);
            const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
            const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            dst2[c] = u;
        }
    }
    for (int idx = tid; idx < 24 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c4 = idx & 15;
        const float4 v = __ldg(reinterpret_cast<const float4*>(q_rope + ((size_t) t * H + h) * 64) + c4);
        const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
        const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(sh_qr + h * 72 + c4 * 4) = u;
    }
    for (int idx = tid; idx < 10 * 16; idx += 256) {
        const int r = 24 + (idx >> 4);
        const int c4 = idx & 15;
        *reinterpret_cast<uint2*>(sh_qr + r * 72 + c4 * 4) = make_uint2(0, 0);
    }
    if (tid < H) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[NV];
#pragma unroll
    for (int vt = 0; vt < NV; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    const int rkvh = warp_id >> 1;
    const int rsn  = warp_id & 1;
    const int sk_half = warp_id >> 2;
    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sm_base = sm_tile ? 8 : 0;

    const int m_tile = warp_id >> 2;
    const int v_grp  = warp_id & 3;
    const int m_base = m_tile ? 8 : 0;
    const int r0 = m_base + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;

    for (int tile = tile0; tile < tile1; ++tile) {
        const int k0 = tile * 32;
        if (tid < 32) {
            const int kv_i = k0 + tid;
            int32_t p = -1;
            if (kv_i < n_blks_tok) {
                p = __ldg(blks + (kv_i >> 2)) * kQsaBlock + (kv_i & 3);
            } else if (kv_i < n_kv) {
                p = tail_start + (kv_i - n_blks_tok);
            }
            if (p >= max_valid_p) {
                p = -1;
            } else if constexpr (IS_TREE) {
                if (p >= pos0) {
                    const int anc = (int) td->anc_at_depth[t][p - pos0];
                    p = (anc >= 0 && (pos0 + anc) < ctx) ? (pos0 + anc) : -1;
                }
            }
            sh_pos[tid] = p;
        }
        __syncthreads();

        d_mla_load_tile<R, TWO_PHASE, BASE_KV_Q8, BASE_KROPE_Q8, GEN_KV_Q8, GEN_KROPE_Q8>(
            c_kv_cache, k_rope_cache, k_inv_rms, tp, split_pos, ctx, warp_id, lane, sh_pos, sh_c, sh_kr, sh_ir);
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> r_frag;
            wmma::fill_fragment(r_frag, 0.0f);
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sh_qr + (rkvh * G) * 72 + kk, 72);
                wmma::load_matrix_sync(kb, sh_kr + (rkvh * 32 + rsn * 16) * 72 + kk, 72);
                wmma::mma_sync(r_frag, qa, kb, r_frag);
            }
            __syncthreads();
            wmma::store_matrix_sync(sh_s_rope + (rkvh * 16) * 36 + rsn * 16, r_frag, 36, wmma::mem_row_major);
        }

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
            wmma::fill_fragment(s_frag, 0.0f);
            const int k_start = sk_half * (R >> 1);
            const int k_end = k_start + (R >> 1);
            for (int kk = k_start; kk < k_end; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sh_q_lat + sm_base * C_STRIDE + kk, C_STRIDE);
                wmma::load_matrix_sync(kb, sh_c + (sn_tile * 16) * C_STRIDE + kk, C_STRIDE);
                wmma::mma_sync(s_frag, qa, kb, s_frag);
            }
            float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
            wmma::store_matrix_sync(s_dst + (sm_tile * 16) * 36 + sn_tile * 16, s_frag, 36, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < 192) {
            const int h = tid >> 3;
            const int sub = tid & 7;
            const int c = sub * 4;
            const int s_row = (h < 16) ? h : (h + 8);
            const int kvh = h / G;
            const int gh = h % G;
            const int r_row = kvh * 16 + gh;

            float vv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c + j;
                if (sh_pos[col] >= 0) {
                    const float dot = sh_s0[s_row * 36 + col] + sh_s1[s_row * 36 + col] + sh_s_rope[r_row * 36 + col];
                    vv[j] = dot * sh_ir[kvh * 32 + col] * scale;
                } else {
                    vv[j] = -1e30f;
                }
            }
            float rmax = fmaxf(fmaxf(vv[0], vv[1]), fmaxf(vv[2], vv[3]));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float pv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c + j;
                pv[j] = (sh_pos[col] >= 0) ? __expf(vv[j] - m_new) : 0.0f;
            }
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(pv[0]), __float2half(pv[1]));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(pv[2]), __float2half(pv[3]));

            float rl = pv[0] + pv[1] + pv[2] + pv[3];
            rl += __shfl_xor_sync(0xffffffffu, rl, 4);
            rl += __shfl_xor_sync(0xffffffffu, rl, 2);
            rl += __shfl_xor_sync(0xffffffffu, rl, 1);

            if (sub == 0) {
                sh_m[h] = m_new;
                sh_l[h] = sh_l[h] * alpha + rl;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();

        {
            const float a0 = sh_alpha[r0];
            const float a1 = sh_alpha[r1];
#pragma unroll
            for (int vt = 0; vt < NV; ++vt) {
                o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
                o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
            }
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, sh_p + m_base * 40 + kk, 40);
#pragma unroll
                for (int vt = 0; vt < NV; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, sh_c + kk * C_STRIDE + (v_grp * NV + vt) * 16, C_STRIDE);
                    wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
                }
            }
        }
        __syncthreads();
    }

    if (tid < H) {
        const size_t pidx = ((size_t) t * H + tid) * kMlaDecSplits + sp;
        pm[pidx] = sh_m[tid];
        pl[pidx] = sh_l[tid];
    }
    __syncthreads();

    float* sh_out = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int vt = 0; vt < NV; ++vt) {
        wmma::store_matrix_sync(sh_out + (m_tile * 16) * R + (v_grp * NV + vt) * 16, o_frag[vt], R, wmma::mem_row_major);
    }
    __syncthreads();

    for (int h = warp_id; h < H; h += 8) {
        const int src_row = (h < 16) ? h : (h + 8);
        const size_t pidx = ((size_t) t * H + h) * kMlaDecSplits + sp;
        const float4* src4 = reinterpret_cast<const float4*>(sh_out + src_row * R);
        float4* dst4 = reinterpret_cast<float4*>(pacc + pidx * R);
        for (int d = lane; d < (R >> 2); d += 32) {
            dst4[d] = src4[d];
        }
    }
}

template <int R, bool KV_Q8, bool KROPE_Q8, bool IS_DFLY2_CTX, bool IS_TREE = false>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_decode_splitk_wmma(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    float* __restrict__ pacc,
    float* __restrict__ pm,
    float* __restrict__ pl,
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale,
    const TreeDesc* __restrict__ td = nullptr) {
    d_mla_decode_splitk_wmma<R, false, KV_Q8, KROPE_Q8, KV_Q8, KROPE_Q8, IS_DFLY2_CTX, IS_TREE>(
        q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr,
        pacc, pm, pl, d_pos, T, ctx, top_k, scale, td, TwoPhaseKvDesc{});
}

template <int R, bool BASE_KV_Q8, bool BASE_KROPE_Q8, bool GEN_KV_Q8, bool GEN_KROPE_Q8, bool IS_TREE = false>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_decode_splitk_wmma_2p(
    const float* __restrict__ q_rope,
    const float* __restrict__ q_lat,
    const uint8_t* __restrict__ c_kv_cache,
    const uint8_t* __restrict__ k_rope_cache,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ n_sel_arr,
    float* __restrict__ pacc,
    float* __restrict__ pm,
    float* __restrict__ pl,
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale,
    const TreeDesc* __restrict__ td, TwoPhaseKvDesc tp) {
    d_mla_decode_splitk_wmma<R, true, BASE_KV_Q8, BASE_KROPE_Q8, GEN_KV_Q8, GEN_KROPE_Q8, false, IS_TREE>(
        q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr,
        pacc, pm, pl, d_pos, T, ctx, top_k, scale, td, tp);
}

// 1-warp warp-shuffle Split-K reduction (kMlaDecSplits == 32) -> out_lat_f16 [HKV, G*T, R] + optional lse_ctx [T*H]
__global__ void k_qsa_mla_splitk_merge_lse(
    const float* __restrict__ pacc,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    __half* __restrict__ out_lat_f16,
    float* __restrict__ lse_ctx,
    int H, int HKV, int T, int mla_rank) {
    __shared__ float sh_w[kMlaDecSplits];
    __shared__ float sh_inv_l;
    __shared__ float sh_lse;

    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const size_t base = (size_t) row * kMlaDecSplits;

    if (i < kMlaDecSplits) {
        const float lp = pl[base + i];
        const float mp = (lp > 0.0f) ? pm[base + i] : -1e30f;
        float m_all = mp;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffu, m_all, o));
        }
        const float w = (lp > 0.0f) ? __expf(mp - m_all) : 0.0f;
        sh_w[i] = w;
        float l_all = lp * w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            l_all += __shfl_xor_sync(0xffffffffu, l_all, o);
        }
        if (i == 0) {
            sh_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            sh_lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : (-INFINITY);
        }
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll 4
    for (int sp = 0; sp < kMlaDecSplits; ++sp) {
        const float w = sh_w[sp];
        if (w > 0.0f) {
            acc = fmaf(pacc[(base + sp) * mla_rank + i], w, acc);
        }
    }
    const float o = acc * sh_inv_l;
    out_lat_f16[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * mla_rank + i] = __float2half(o);
    if (i == 0 && lse_ctx != nullptr) {
        lse_ctx[row] = sh_lse;
    }
}

template <typename Fn>
inline void dispatch_mla_wmma_combo(int rank, bool kv_q8, bool krope_q8, Fn&& fn) {
    auto d2 = [&](auto tag_r, bool kq8, bool rq8) {
        if (kq8) {
            if (rq8) fn(tag_r, std::true_type{}, std::true_type{});
            else     fn(tag_r, std::true_type{}, std::false_type{});
        } else {
            if (rq8) fn(tag_r, std::false_type{}, std::true_type{});
            else     fn(tag_r, std::false_type{}, std::false_type{});
        }
    };
    if (rank == 256)      d2(std::integral_constant<int, 256>{}, kv_q8, krope_q8);
    else if (rank == 384) d2(std::integral_constant<int, 384>{}, kv_q8, krope_q8);
    else if (rank == 512) d2(std::integral_constant<int, 512>{}, kv_q8, krope_q8);
}

inline bool mla_2p_wmma_supported(bool bq8, bool brq8, bool gq8, bool grq8) {
    return (!bq8 && brq8 && !gq8 && grq8) ||  // Mode 0: Q4/Q8 + Q4/Q8
           (bq8 && !brq8 && gq8 && !grq8) ||  // Mode 1: Q8/FP16 + Q8/FP16
           (!bq8 && brq8 && gq8 && !grq8);    // Mode 2: Base Q4/Q8 + Gen Q8/FP16
}

template <typename Fn>
inline void dispatch_mla_2p_wmma_combo(int rank, bool bq8, bool brq8, bool gq8, bool grq8, Fn&& fn) {
    auto dmode = [&](auto tag_r) {
        if (!bq8 && brq8 && !gq8 && grq8) {
            fn(tag_r, std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{});
        } else if (bq8 && !brq8 && gq8 && !grq8) {
            fn(tag_r, std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            fn(tag_r, std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{});
        }
    };
    if (rank == 256)      dmode(std::integral_constant<int, 256>{});
    else if (rank == 384) dmode(std::integral_constant<int, 384>{});
    else if (rank == 512) dmode(std::integral_constant<int, 512>{});
}

// Preconfigure dynamic SMEM limits once per device BEFORE any CUDA Graph capture begins!
inline void preconfigure_mla_wmma_kernels() {
    static int configured_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (configured_dev == dev) return;
    for (int r : {256, 384, 512}) {
        for (bool kq8 : {false, true}) {
            for (bool rq8 : {false, true}) {
                dispatch_mla_wmma_combo(r, kq8, rq8, [&](auto tag_r, auto tag_k, auto tag_kr) {
                    constexpr int RR = decltype(tag_r)::value;
                    constexpr bool KQ8 = decltype(tag_k)::value;
                    constexpr bool RQ8 = decltype(tag_kr)::value;
                    constexpr int smem = (int) mla_flash_wmma_smem_bytes<RR>();
                    cudaFuncSetAttribute(k_qsa_mla_sparse_flash_wmma<RR, KQ8, RQ8>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                    cudaFuncSetAttribute(k_qsa_mla_decode_splitk_wmma<RR, KQ8, RQ8, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                    cudaFuncSetAttribute(k_qsa_mla_decode_splitk_wmma<RR, KQ8, RQ8, false, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                    cudaFuncSetAttribute(k_qsa_mla_decode_splitk_wmma<RR, KQ8, RQ8, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                });
            }
        }
        const struct { bool bq8, brq8, gq8, grq8; } kModes[3] = {
            {false, true, false, true},
            {true, false, true, false},
            {false, true, true, false},
        };
        for (const auto& md : kModes) {
            dispatch_mla_2p_wmma_combo(r, md.bq8, md.brq8, md.gq8, md.grq8,
                [&](auto tag_r, auto t_bq8, auto t_brq8, auto t_gq8, auto t_grq8) {
                    constexpr int RR = decltype(tag_r)::value;
                    constexpr bool BQ8 = decltype(t_bq8)::value;
                    constexpr bool BRQ8 = decltype(t_brq8)::value;
                    constexpr bool GQ8 = decltype(t_gq8)::value;
                    constexpr bool GRQ8 = decltype(t_grq8)::value;
                    constexpr int smem = (int) mla_flash_wmma_smem_bytes<RR>();
                    cudaFuncSetAttribute(k_qsa_mla_sparse_flash_wmma_2p<RR, BQ8, BRQ8, GQ8, GRQ8>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                    cudaFuncSetAttribute(k_qsa_mla_decode_splitk_wmma_2p<RR, BQ8, BRQ8, GQ8, GRQ8, false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                    cudaFuncSetAttribute(k_qsa_mla_decode_splitk_wmma_2p<RR, BQ8, BRQ8, GQ8, GRQ8, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                });
        }
    }
    configured_dev = dev;
}

inline void launch_qsa_mla_sparse_flash_wmma(
    const float* q_rope, const float* q_lat, const uint8_t* c_kv_cache, const uint8_t* k_rope_cache,
    const float* k_inv_rms, const int32_t* top_blocks, const int32_t* n_sel_arr, __half* out_lat_f16,
    const int32_t* d_pos, int T, int ctx, int top_k, float scale, bool kv_q8, bool krope_q8, int rank,
    cudaStream_t st) {
    dispatch_mla_wmma_combo(rank, kv_q8, krope_q8, [&](auto tag_r, auto tag_k, auto tag_kr) {
        constexpr int RR = decltype(tag_r)::value;
        constexpr bool KQ8 = decltype(tag_k)::value;
        constexpr bool RQ8 = decltype(tag_kr)::value;
        k_qsa_mla_sparse_flash_wmma<RR, KQ8, RQ8><<<T, 256, mla_flash_wmma_smem_bytes<RR>(), st>>>(
            q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr, out_lat_f16,
            d_pos, T, ctx, top_k, scale);
    });
}

template <bool IS_DFLY2_CTX>
inline void launch_qsa_mla_decode_splitk_wmma(
    const float* q_rope, const float* q_lat, const uint8_t* c_kv_cache, const uint8_t* k_rope_cache,
    const float* k_inv_rms, const int32_t* top_blocks, const int32_t* n_sel_arr,
    float* pacc, float* pm, float* pl,
    const int32_t* d_pos, int T, int ctx, int top_k, float scale, bool kv_q8, bool krope_q8, int rank,
    cudaStream_t st) {
    dispatch_mla_wmma_combo(rank, kv_q8, krope_q8, [&](auto tag_r, auto tag_k, auto tag_kr) {
        constexpr int RR = decltype(tag_r)::value;
        constexpr bool KQ8 = decltype(tag_k)::value;
        constexpr bool RQ8 = decltype(tag_kr)::value;
        k_qsa_mla_decode_splitk_wmma<RR, KQ8, RQ8, IS_DFLY2_CTX>
            <<<dim3(kMlaDecSplits, T), 256, mla_flash_wmma_smem_bytes<RR>(), st>>>(
                q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr,
                pacc, pm, pl, d_pos, T, ctx, top_k, scale);
    });
}

inline void launch_qsa_mla_decode_splitk_wmma_tree(
    const float* q_rope, const float* q_lat, const uint8_t* c_kv_cache, const uint8_t* k_rope_cache,
    const float* k_inv_rms, const int32_t* top_blocks, const int32_t* n_sel_arr,
    float* pacc, float* pm, float* pl,
    const int32_t* d_pos, const TreeDesc* td, int T, int ctx, int top_k, float scale,
    bool kv_q8, bool krope_q8, int rank, cudaStream_t st) {
    dispatch_mla_wmma_combo(rank, kv_q8, krope_q8, [&](auto tag_r, auto tag_k, auto tag_kr) {
        constexpr int RR = decltype(tag_r)::value;
        constexpr bool KQ8 = decltype(tag_k)::value;
        constexpr bool RQ8 = decltype(tag_kr)::value;
        k_qsa_mla_decode_splitk_wmma<RR, KQ8, RQ8, false, true>
            <<<dim3(kMlaDecSplits, T), 256, mla_flash_wmma_smem_bytes<RR>(), st>>>(
                q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr,
                pacc, pm, pl, d_pos, T, ctx, top_k, scale, td);
    });
}

inline void launch_qsa_mla_sparse_flash_wmma_2p(
    const float* q_rope, const float* q_lat, const uint8_t* c_kv_cache, const uint8_t* k_rope_cache,
    const float* k_inv_rms, const int32_t* top_blocks, const int32_t* n_sel_arr, __half* out_lat_f16,
    const int32_t* d_pos, int T, int ctx, int top_k, float scale,
    bool bq8, bool brq8, bool gq8, bool grq8, int rank, TwoPhaseKvDesc tp, cudaStream_t st) {
    dispatch_mla_2p_wmma_combo(rank, bq8, brq8, gq8, grq8,
        [&](auto tag_r, auto t_bq8, auto t_brq8, auto t_gq8, auto t_grq8) {
            constexpr int RR = decltype(tag_r)::value;
            constexpr bool BQ8 = decltype(t_bq8)::value;
            constexpr bool BRQ8 = decltype(t_brq8)::value;
            constexpr bool GQ8 = decltype(t_gq8)::value;
            constexpr bool GRQ8 = decltype(t_grq8)::value;
            k_qsa_mla_sparse_flash_wmma_2p<RR, BQ8, BRQ8, GQ8, GRQ8><<<T, 256, mla_flash_wmma_smem_bytes<RR>(), st>>>(
                q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr, out_lat_f16,
                d_pos, T, ctx, top_k, scale, tp);
        });
}

template <bool IS_TREE>
inline void launch_qsa_mla_decode_splitk_wmma_2p(
    const float* q_rope, const float* q_lat, const uint8_t* c_kv_cache, const uint8_t* k_rope_cache,
    const float* k_inv_rms, const int32_t* top_blocks, const int32_t* n_sel_arr,
    float* pacc, float* pm, float* pl,
    const int32_t* d_pos, const TreeDesc* td, int T, int ctx, int top_k, float scale,
    bool bq8, bool brq8, bool gq8, bool grq8, int rank, TwoPhaseKvDesc tp, cudaStream_t st) {
    dispatch_mla_2p_wmma_combo(rank, bq8, brq8, gq8, grq8,
        [&](auto tag_r, auto t_bq8, auto t_brq8, auto t_gq8, auto t_grq8) {
            constexpr int RR = decltype(tag_r)::value;
            constexpr bool BQ8 = decltype(t_bq8)::value;
            constexpr bool BRQ8 = decltype(t_brq8)::value;
            constexpr bool GQ8 = decltype(t_gq8)::value;
            constexpr bool GRQ8 = decltype(t_grq8)::value;
            k_qsa_mla_decode_splitk_wmma_2p<RR, BQ8, BRQ8, GQ8, GRQ8, IS_TREE>
                <<<dim3(kMlaDecSplits, T), 256, mla_flash_wmma_smem_bytes<RR>(), st>>>(
                    q_rope, q_lat, c_kv_cache, k_rope_cache, k_inv_rms, top_blocks, n_sel_arr,
                    pacc, pm, pl, d_pos, T, ctx, top_k, scale, td, tp);
        });
}

// Merge Split-K MLA latent outputs into F16 [HKV, G*T, mla_rank] (grouped by KV head for cuBLAS W_uv)
__global__ void k_qsa_mla_sparse_attn_merge(const float* __restrict__ pacc, const float* __restrict__ pm,
                                            const float* __restrict__ pl, __half* __restrict__ out_lat_f16,
                                            int H, int HKV, int T, int mla_rank) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;  // 0..mla_rank-1
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const size_t base = (size_t) row * kQsaAttnSplits;

    float m_all = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        const float lsp = pl[base + sp];
        if (lsp > 0.0f) {
            const float w = __expf(pm[base + sp] - m_all);
            l_all += lsp * w;
            acc += pacc[(base + sp) * mla_rank + i] * w;
        }
    }
    const float o = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    out_lat_f16[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * mla_rank + i] = __float2half(o);
}

// Unpack cuBLAS ctx [HKV, G*T, 256] -> multiply sigmoid(gate) -> att [T, H, 256]
__global__ void k_mla_v_gate_unpack(const float* __restrict__ ctx_f32, const float* __restrict__ gate,
                                    float* __restrict__ att, int H, int HKV, int T, int HD) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;  // 0..255
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const float v = ctx_f32[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * HD + i];
    const float g = d_sigm(gate[((size_t) t * H + h) * HD + i]);
    att[((size_t) t * H + h) * HD + i] = v * g;
}

// ---- Milestone 14-3: DFly2 x QSA-MLA KV Share Kernels ----

// Pack DFly2 query q [B, H, 256] -> q_rope [B, H, 64] (F32) + q_nope_f16 [HKV, G*B, 192] (F16)
__global__ void k_dfly2_mla_pack_q(const float* __restrict__ q, float* __restrict__ q_rope,
                                   __half* __restrict__ q_nope_f16, int H, int HKV, int HD, int n_rot, int B) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;  // 0..255
    const float v = q[((size_t) t * H + h) * HD + i];
    if (i < n_rot) {
        q_rope[((size_t) t * H + h) * n_rot + i] = v;
    } else {
        const int G = H / HKV;
        const int g = h / G;
        const int gh = h % G;
        const int nope_dim = HD - n_rot;
        q_nope_f16[(((size_t) g * (G * B)) + (size_t) t * G + gh) * nope_dim + (i - n_rot)] = __float2half(v);
    }
}

// DFly2 Context-Only Split-K MLA Attention over [0 .. anchor - 1] (used by both Backbone B=6 and Correction B=1)
__global__ void k_dfly2_mla_ctx_part(
    const float* __restrict__ q_rope,         // [B, H, 64]
    const float* __restrict__ q_lat,          // [HKV, G*B, mla_rank]
    const uint8_t* __restrict__ c_kv_cache,   // [ctx, q4_row_bytes or q8_row_bytes]
    const uint8_t* __restrict__ k_rope_cache, // [HKV, ctx, 68 (Q8_0) or 128 (F16)]
    const float* __restrict__ k_inv_rms,      // [HKV, ctx]
    const int32_t* __restrict__ snap_top,
    int32_t snap_nsel, int anchor, int B,
    float* __restrict__ pacc,                 // [B*H*splits, mla_rank]
    float* __restrict__ pm, float* __restrict__ pl,
    int H, int HKV, int ctx, float scale, bool use_q8, bool krope_q8, int mla_rank) {
    __shared__ float sh[32];
    const int sp = blockIdx.x;
    const int row = blockIdx.y;
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;

    const int i = threadIdx.x;  // 0..mla_rank-1
    const int warp = i >> 5;
    const int lane = i & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    const float ql_i = q_lat[(((size_t) kvh * (G * B)) + (size_t) t * G + gh) * mla_rank + i];
    const float qr_i = (i < 64) ? q_rope[((size_t) t * H + h) * 64 + i] : 0.0f;

    const __half* KR_h_f16 = reinterpret_cast<const __half*>(k_rope_cache) + (size_t) kvh * ctx * 64;
    const uint8_t* KR_h_q8 = k_rope_cache + (size_t) kvh * ctx * kMlaKRopeQ8RowBytes;
    const float* IR_h  = k_inv_rms + (size_t) kvh * ctx;

    const int b_per_sp = (snap_nsel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(snap_nsel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int p) {
        if (p < 0 || p >= anchor) return;
        float c_val;
        if (!use_q8) {
            const uint8_t* blk = c_kv_cache + (size_t) p * q4_row_bytes + (size_t) warp * 18;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            const uint8_t qb = blk[2 + (lane & 15)];
            const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
            c_val = (float) (q - 8) * d;
        } else {
            const uint8_t* blk = c_kv_cache + (size_t) p * q8_row_bytes + (size_t) warp * 34;
            const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(raw));
            c_val = (float) ((int8_t) blk[2 + lane]) * d;
        }
        float term = ql_i * c_val;
        if (i < 64) {
            float kr_val;
            if (krope_q8) {
                const uint8_t* krb = KR_h_q8 + (size_t) p * kMlaKRopeQ8RowBytes + (size_t) warp * 34;
                const uint16_t raw = (uint16_t) krb[0] | ((uint16_t) krb[1] << 8);
                kr_val = (float) ((int8_t) krb[2 + lane]) * __half2float(__ushort_as_half(raw));
            } else {
                kr_val = __half2float(KR_h_f16[(size_t) p * 64 + i]);
            }
            term = fmaf(qr_i, kr_val, term);
        }
        const float dot = block_sum(term, sh);
        const float score = dot * IR_h[p] * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float w = __expf(score - m_new);
        acc = acc * alpha + w * c_val;
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = snap_top[bi] * kQsaBlock;
        attend_token(p0);
        attend_token(p0 + 1);
        attend_token(p0 + 2);
        attend_token(p0 + 3);
    }

    if (sp == 0 && anchor > 0) {
        const int tail_start = ((anchor - 1) / kQsaBlock) * kQsaBlock;
        for (int p = tail_start; p < anchor; ++p) attend_token(p);
    }

    const size_t pidx = (size_t) row * kQsaAttnSplits + sp;
    pacc[pidx * mla_rank + i] = acc;
    if (i == 0) {
        pm[pidx] = m_max;
        pl[pidx] = l_sum;
    }
}

// Merge Split-K MLA context into F16 out_lat [HKV, G*B, mla_rank] + FP32 lse_ctx [B*H] (-INFINITY if empty!)
__global__ void k_dfly2_mla_ctx_merge_lse(const float* __restrict__ pacc, const float* __restrict__ pm,
                                          const float* __restrict__ pl, __half* __restrict__ out_lat_f16,
                                          float* __restrict__ lse_ctx, int H, int HKV, int B, int mla_rank) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;  // 0..mla_rank-1
    const int t = row / H;
    const int h = row % H;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const size_t base = (size_t) row * kQsaAttnSplits;

    float m_all = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kQsaAttnSplits; ++sp) {
        const float lsp = pl[base + sp];
        if (lsp > 0.0f) {
            const float w = __expf(pm[base + sp] - m_all);
            l_all += lsp * w;
            acc += pacc[(base + sp) * mla_rank + i] * w;
        }
    }
    // P0-6 empty-context guard: output 0.0f and -INFINITY to prevent 0 * NaN
    const float o = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    out_lat_f16[(((size_t) kvh * (G * B)) + (size_t) t * G + gh) * mla_rank + i] = __float2half(o);
    if (i == 0 && lse_ctx != nullptr) {
        lse_ctx[row] = (l_all > 0.0f) ? (m_all + logf(l_all)) : (-INFINITY);
    }
}

// Backbone 2-part LSE merge: combines reconstructed out_ctx [HKV, G*B, 256] + lse_ctx [B*H]
// with non-causal intra-block attention over k_blk/v_blk [B, HKV, 256], then applies sigmoid(gate).
__global__ void k_dfly2_mla_lse_merge_blk_gate(
    const float* __restrict__ out_ctx_f32, const float* __restrict__ lse_ctx,
    const float* __restrict__ q, const float* __restrict__ k_blk, const float* __restrict__ v_blk,
    const float* __restrict__ gate, float* __restrict__ out,
    int H, int HKV, int B, float scale) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;  // 0..255
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const int row = t * H + h;

    qs[i] = q[(size_t) row * HD + i];
    __syncthreads();

    float mb = -1e30f, lb = 0.0f, acc_b = 0.0f;
    for (int j = 0; j < B; ++j) {
        const float* kj = k_blk + ((size_t) j * HKV + kvh) * HD;
        const float* vj = v_blk + ((size_t) j * HKV + kvh) * HD;
        const float score = block_sum(qs[i] * kj[i], sh) * scale;
        const float m_new = fmaxf(mb, score);
        const float alpha = __expf(mb - m_new);
        const float w = __expf(score - m_new);
        acc_b = acc_b * alpha + w * vj[i];
        lb = lb * alpha + w;
        mb = m_new;
    }
    const float o_blk = (lb > 0.0f) ? (acc_b / lb) : 0.0f;
    const float lse_b = (lb > 0.0f) ? (mb + logf(lb)) : (-INFINITY);
    const float lse_c = lse_ctx[row];
    const float o_ctx = out_ctx_f32[(((size_t) kvh * (G * B)) + (size_t) t * G + gh) * HD + i];

    float o_merged;
    if (!isfinite(lse_c)) {
        o_merged = o_blk;
    } else if (!isfinite(lse_b)) {
        o_merged = o_ctx;
    } else {
        const float z_max = fmaxf(lse_c, lse_b);
        const float wc = __expf(lse_c - z_max);
        const float wb = __expf(lse_b - z_max);
        o_merged = (wc * o_ctx + wb * o_blk) / (wc + wb);
    }
    const float g = d_sigm(gate[(size_t) row * HD + i]);
    out[(size_t) row * HD + i] = o_merged * g;
}

// IntraBlockCorrection (Layer 59, B=1): independent softmax over prefix 0..slot_idx, then o_ctx + tanh(g) * o_pre
__global__ void k_dfly2_mla_corr_add_pre(
    const float* __restrict__ out_ctx_f32, const float* __restrict__ q,
    const float* __restrict__ k_pre, const float* __restrict__ v_pre,
    const float* __restrict__ gate_lin, const float* __restrict__ gate_bias,
    int max_slots, int slot_idx, int H, int HKV, float scale, float* __restrict__ out) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const int i = threadIdx.x;  // 0..255

    qs[i] = q[(size_t) h * HD + i];
    __syncthreads();

    float pm_max = -1e30f, pl_sum = 0.0f, pre_acc = 0.0f;
    for (int j = 0; j <= slot_idx; ++j) {
        const float* kj = k_pre + ((size_t) j * HKV + kvh) * HD;
        const float* vj = v_pre + ((size_t) j * HKV + kvh) * HD;
        const float score = block_sum(qs[i] * kj[i], sh) * scale;
        const float m_new = fmaxf(pm_max, score);
        const float alpha = __expf(pm_max - m_new);
        const float w = __expf(score - m_new);
        pre_acc = pre_acc * alpha + w * vj[i];
        pl_sum = pl_sum * alpha + w;
        pm_max = m_new;
    }
    const float pre_o = (pl_sum > 0.0f) ? (pre_acc / pl_sum) : 0.0f;
    const float ctx_o = out_ctx_f32[((size_t) kvh * G + gh) * HD + i];
    const float g = tanhf(gate_lin[h] + gate_bias[h * max_slots + slot_idx]);
    out[(size_t) h * HD + i] = ctx_o + g * pre_o;
}

// Milestone 14-6: Volta Tensor-Core Dense MLA Prefill helpers (L_cur <= kMaxDenseL)
template <bool TWO_PHASE = false>
__global__ void k_mla_tc_dequant_c(const uint8_t* __restrict__ c_kv_cache, __half* __restrict__ c_f16,
                                   int L_cur, bool use_q8, int mla_rank,
                                   const uint8_t* __restrict__ base_c = nullptr,
                                   const int32_t* __restrict__ d_split_pos = nullptr, bool base_q8 = false) {
    const int p = blockIdx.x;
    if (p >= L_cur) return;
    const int sp = TWO_PHASE ? (*d_split_pos) : 0;
    const bool from_base = (TWO_PHASE && p < sp);
    const int lp = (TWO_PHASE && !from_base) ? (p - sp) : p;
    const bool q8 = from_base ? base_q8 : use_q8;
    const uint8_t* c_src = from_base ? base_c : c_kv_cache;
    const int i = threadIdx.x;  // 0..mla_rank-1
    const int warp = i >> 5;
    const int lane = i & 31;
    const int row_bytes = (mla_rank / 32) * (q8 ? 34 : 18);
    float c_val;
    if (!q8) {
        const uint8_t* blk = c_src + (size_t) lp * row_bytes + (size_t) warp * 18;
        const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = __half2float(__ushort_as_half(raw));
        const uint8_t qb = blk[2 + (lane & 15)];
        const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
        c_val = (float) (q - 8) * d;
    } else {
        const uint8_t* blk = c_src + (size_t) lp * row_bytes + (size_t) warp * 34;
        const uint16_t raw = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = __half2float(__ushort_as_half(raw));
        c_val = (float) ((int8_t) blk[2 + lane]) * d;
    }
    c_f16[(size_t) p * mla_rank + i] = __float2half(c_val);
}

template <bool TWO_PHASE = false>
__global__ void k_mla_tc_dequant_kr(const uint8_t* __restrict__ k_rope_cache, __half* __restrict__ kr_f16,
                                    int HKV, int L_cur, int ctx, bool krope_q8,
                                    const uint8_t* __restrict__ base_kr = nullptr,
                                    const int32_t* __restrict__ d_split_pos = nullptr, int gen_cap = 0,
                                    bool base_krope_q8 = true) {
    const int p = blockIdx.x;
    const int kvh = blockIdx.y;
    if (p >= L_cur || kvh >= HKV) return;
    const int sp = TWO_PHASE ? (*d_split_pos) : 0;
    const bool from_base = (TWO_PHASE && p < sp);
    const int lp = (TWO_PHASE && !from_base) ? (p - sp) : p;
    const int stride_ctx = (TWO_PHASE && !from_base) ? gen_cap : ctx;
    const bool rq8 = from_base ? base_krope_q8 : krope_q8;
    const uint8_t* kr_src = from_base ? base_kr : k_rope_cache;
    const int i = threadIdx.x;  // 0..63
    float val;
    if (rq8) {
        const int warp = i >> 5;
        const int lane = i & 31;
        const uint8_t* krb = kr_src + ((size_t) kvh * stride_ctx + lp) * kMlaKRopeQ8RowBytes + (size_t) warp * 34;
        const uint16_t raw = (uint16_t) krb[0] | ((uint16_t) krb[1] << 8);
        val = (float) ((int8_t) krb[2 + lane]) * __half2float(__ushort_as_half(raw));
    } else {
        const __half* kr = reinterpret_cast<const __half*>(kr_src) + ((size_t) kvh * stride_ctx + lp) * 64;
        val = __half2float(kr[i]);
    }
    kr_f16[((size_t) kvh * L_cur + p) * 64 + i] = __float2half(val);
}

__global__ void k_mla_tc_pack_qr(const float* __restrict__ q_rope, __half* __restrict__ qr_f16,
                                 int H, int HKV, int T) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;  // 0..63
    const int G = H / HKV;
    const int kvh = h / G;
    const int gh = h % G;
    const float v = q_rope[((size_t) t * H + h) * 64 + i];
    qr_f16[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * 64 + i] = __float2half(v);
}

template <bool TWO_PHASE = false>
__global__ void __launch_bounds__(256) k_mla_tc_causal_softmax(
    const float* __restrict__ S, const float* __restrict__ k_inv_rms,
    __half* __restrict__ P, int T, int G, int L, int ctx, int p0,
    const float* __restrict__ base_ir = nullptr, const int32_t* __restrict__ d_split_pos = nullptr, int gen_cap = 0) {
    __shared__ float sh[32];
    const int row = blockIdx.x;  // 0 .. HKV * G * T - 1
    const int GT = G * T;
    const int kvh = row / GT;
    const int t = (row % GT) / G;
    const int max_j = p0 + t;
    const float* sr = S + (size_t) row * L;
    const int sp = TWO_PHASE ? (*d_split_pos) : 0;
    const float* ir = k_inv_rms + (size_t) kvh * (TWO_PHASE ? gen_cap : ctx);
    const float* b_ir = TWO_PHASE ? (base_ir + (size_t) kvh * ctx) : nullptr;
    __half* pr = P + (size_t) row * L;
    auto load_ir = [&](int j) -> float {
        if constexpr (!TWO_PHASE) return ir[j];
        return (j < sp) ? b_ir[j] : ir[j - sp];
    };

    float mx = -1e30f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        mx = fmaxf(mx, sr[j] * load_ir(j));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (threadIdx.x == 0) sh[0] = mx;
    __syncthreads();
    mx = sh[0];
    __syncthreads();

    float sm = 0.0f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        sm += expf(sr[j] * load_ir(j) - mx);
    }
    sm = block_sum(sm, sh);
    const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float w = (j <= max_j) ? (expf(sr[j] * load_ir(j) - mx) * inv) : 0.0f;
        pr[j] = __float2half(w);
    }
}

}  // namespace strata::qsa27b

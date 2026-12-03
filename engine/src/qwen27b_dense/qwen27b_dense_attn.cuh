#pragma once
// src/qwen27b_dense/qwen27b_dense_attn.cuh - causal attention of Qwen3.8-27B over the whole of a contiguous FP16 KV cache, on Volta
// (sm_70) HMMA.884 tensor cores: GQA with 6 query heads per KV head, head_dim 256, KV cache [HKV, ctx, 256].
//
//   k_dense_flash_prefill_f16   prompt chunks.  A CTA holds a tile of 32 query rows and streams the keys and values past it once, with
//                               an online softmax: every K/V tile it loads serves 32 rows, and nothing is stored per (row, key).
//   k_dense_flash_decode_f16    decode and verify (T = 1 .. 8 rows per head).  The keys are split over kDenseSplits CTAs per KV head;
//                               a CTA serves all 6 heads of all T rows from one pass over its keys.
//   k_dense_flash_combine_f16   the splits' partial results merged, and the output gate applied.
//
// Query rows are numbered r = t * 6 + g inside a KV head (token t, head g of the group): one tile holds whole tokens' heads next to
// each other, so its rows' causal masks differ in a few keys only.  The KV cache is read through [0, *d_pos + t] for token t: *d_pos
// is read on the device, so a captured graph serves every position.
//
// Decode is bit-identical for a token whatever T it is computed in: which keys a split holds depends on nothing but the key's
// position, a masked key adds exactly nothing, and a row's products do not depend on the other rows of its tile.
#include "../qwen35_common/qwen35_math.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 720
#error "Volta SM70/SM72 WMMA fragment mapping required"
#endif

namespace strata::qwen27b_dense {

static constexpr int kDenseG = 6;         // query heads per KV head
static constexpr int kDenseHD = 256;      // head_dim
static constexpr int kDenseKeys = 32;     // keys per K/V tile
static constexpr int kDenseSplits = 40;   // decode: CTAs per KV head and group of query tiles (4 heads: 160 CTAs, 2 per SM)
static constexpr int kDensePrefillRows = 32;

namespace dense_detail {

static constexpr int kStride = kDenseHD + 8;   // halfs per row in shared memory: 16-byte aligned, no bank conflicts
static constexpr int kSRow = kDenseKeys + 4;   // floats per row of the scores
static constexpr int kPRow = kDenseKeys + 8;   // halfs per row of the weights

/// Rows `row0 + [0, rows)` of the queries q [T, H, 256] (fp32) of KV head `kvh`, as fp16 in sh_q; rows past the last are zero.
__device__ __forceinline__ void load_queries(const float* __restrict__ q, __half* sh_q, int row0, int rows, int n_rows, int H, int kvh) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int r = warp; r < rows; r += 8) {
        uint2* dst = reinterpret_cast<uint2*>(sh_q + r * kStride);
        const int gr = row0 + r;
        if (gr < n_rows) {
            const int t = gr / kDenseG;
            const int h = kvh * kDenseG + (gr - t * kDenseG);
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) t * H + h) * kDenseHD);
#pragma unroll
            for (int c = lane; c < (kDenseHD >> 2); c += 32) {
                const float4 v = __ldg(src + c);
                const __half2 h0 = __halves2half2(__float2half(v.x), __float2half(v.y));
                const __half2 h1 = __halves2half2(__float2half(v.z), __float2half(v.w));
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t*>(&h0);
                u.y = *reinterpret_cast<const uint32_t*>(&h1);
                dst[c] = u;
            }
        } else {
#pragma unroll
            for (int c = lane; c < (kDenseHD >> 2); c += 32) dst[c] = make_uint2(0, 0);
        }
    }
}

/// Rows [p0, p0 + 32) of one KV head's keys or values [ctx, 256] (fp16), 4 of a warp; rows from `end` on are zero.  Reading them and
/// writing them to shared memory are apart, so that arithmetic can run while the reads are on their way.
__device__ __forceinline__ void fetch_kv_tile(const __half* __restrict__ kv, uint4 (&v)[4], int p0, int end) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = p0 + warp + i * 8;
        v[i] = make_uint4(0, 0, 0, 0);
        if (p < end) v[i] = __ldg(reinterpret_cast<const uint4*>(kv + (size_t) p * kDenseHD) + lane);
    }
}
__device__ __forceinline__ void put_kv_tile(__half* sh_kv, const uint4 (&v)[4]) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(sh_kv + (warp + i * 8) * kStride)[lane] = v[i];
}

/// The scores of a tile: 16 x 16 (rows x keys) blocks, each summed over half of head_dim, spread over the 8 warps.  Partial `ks` of
/// row r is at sh_s[(ks * rows + r) * kSRow + key].
template <int ROWS>
__device__ __forceinline__ void score_tile(const __half* sh_q, const __half* sh_kv, float* sh_s) {
    using namespace nvcuda;
    const int warp = threadIdx.x >> 5;
    for (int c = warp; c < (ROWS >> 4) * 4; c += 8) {
        const int mt = c >> 2;           // row tile
        const int nt = (c >> 1) & 1;     // key tile
        const int ks = c & 1;            // half of head_dim
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
#pragma unroll
        for (int kk = 0; kk < kDenseHD / 2; kk += 16) {
            const int d = ks * (kDenseHD / 2) + kk;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, sh_q + (mt * 16) * kStride + d, kStride);
            wmma::load_matrix_sync(kb, sh_kv + (nt * 16) * kStride + d, kStride);
            wmma::mma_sync(s, qa, kb, s);
        }
        wmma::store_matrix_sync(sh_s + (ks * ROWS + mt * 16) * kSRow + nt * 16, s, kSRow, wmma::mem_row_major);
    }
}

/// The online softmax over one tile: weights exp(score - running max) in sh_p, the running maximum m and sum l of every row, and the
/// factor alpha its sum so far shrinks by.  Row r attends to keys [0, pos + row / 6]; a masked key has weight 0.  A warp takes
/// ROWS / 8 rows side by side.
template <int ROWS>
__device__ __forceinline__ void softmax_tile(const float* sh_s, __half* sh_p, float* sh_m, float* sh_l, float* sh_alpha,
                                             int row0, int n_rows, int pos, int k0, int kv_len, float scale) {
    constexpr int N = ROWS / 8;
    const int warp = threadIdx.x >> 5;
    const int key = threadIdx.x & 31;
    float score[N], rmax[N], m_new[N], alpha[N], w[N], sum[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int r = warp + i * 8;
        const int gr = row0 + r;
        const bool on = gr < n_rows && k0 + key < kv_len && k0 + key <= pos + gr / kDenseG;
        score[i] = on ? (sh_s[r * kSRow + key] + sh_s[(ROWS + r) * kSRow + key]) * scale : -1e30f;
        rmax[i] = score[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) rmax[i] = fmaxf(rmax[i], __shfl_xor_sync(0xffffffffu, rmax[i], off));
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int r = warp + i * 8;
        const float m_old = sh_m[r];
        m_new[i] = fmaxf(m_old, rmax[i]);
        alpha[i] = __expf(m_old - m_new[i]);
        w[i] = score[i] > -1e29f ? __expf(score[i] - m_new[i]) : 0.0f;
        sh_p[r * kPRow + key] = __float2half(w[i]);
        sum[i] = w[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], off);
    }
    if (key == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int r = warp + i * 8;
            sh_m[r] = m_new[i];
            sh_l[r] = sh_l[r] * alpha[i] + sum[i];
            sh_alpha[r] = alpha[i];
        }
    }
}

using OFrag = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;

/// Rows r0 / r1 of a 16 x 16 fp32 accumulator's elements x[0,1,4,5] / x[2,3,6,7] (Volta).
__device__ __forceinline__ void scale_rows(OFrag& o, float a0, float a1) {
    o.x[0] *= a0; o.x[1] *= a0; o.x[4] *= a0; o.x[5] *= a0;
    o.x[2] *= a1; o.x[3] *= a1; o.x[6] *= a1; o.x[7] *= a1;
}

/// o[tile] = o[tile] * alpha + weights . values.  Warp w holds columns [w * 32, w * 32 + 32) of every row: o[mt * 2 + vt].
template <int MT>
__device__ __forceinline__ void accumulate_tile(OFrag (&o)[MT * 2], const __half* sh_p, const __half* sh_kv, const float* sh_alpha) {
    using namespace nvcuda;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const float a0 = sh_alpha[mt * 16 + r0];
        const float a1 = sh_alpha[mt * 16 + r1];
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) scale_rows(o[mt * 2 + vt], a0, a1);
    }
#pragma unroll
    for (int kk = 0; kk < kDenseKeys; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) wmma::load_matrix_sync(pa[mt], sh_p + (mt * 16) * kPRow + kk, kPRow);
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
            wmma::load_matrix_sync(vb, sh_kv + kk * kStride + (warp * 32 + vt * 16), kStride);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) wmma::mma_sync(o[mt * 2 + vt], pa[mt], vb, o[mt * 2 + vt]);
        }
    }
}

}  // namespace dense_detail

/// Prompt chunks: grid (ceil(6 T / 32), HKV), 256 threads, 46 KB of shared memory (2 CTAs per SM).
__global__ void __launch_bounds__(256, 2)
k_dense_flash_prefill_f16(const float* __restrict__ q,      // [T, H, 256]
                          const __half* __restrict__ kc,    // [HKV, ctx, 256]
                          const __half* __restrict__ vc,    // [HKV, ctx, 256]
                          const float* __restrict__ gate,   // [T, H, 256]
                          float* __restrict__ att,          // [T, H, 256]
                          const int32_t* __restrict__ d_pos, int T, int H, int ctx, float scale) {
    using namespace nvcuda;
    using namespace dense_detail;
    constexpr int ROWS = kDensePrefillRows, MT = ROWS / 16;
    alignas(16) __shared__ __half sh_q[ROWS * kStride];
    alignas(16) __shared__ __half sh_kv[kDenseKeys * kStride];   // keys, then values, then the result
    alignas(16) __shared__ float sh_s[2 * ROWS * kSRow];
    alignas(16) __shared__ __half sh_p[ROWS * kPRow];
    __shared__ float sh_m[ROWS];
    __shared__ float sh_l[ROWS];
    __shared__ float sh_alpha[ROWS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh = blockIdx.y;
    const int row0 = blockIdx.x * ROWS;
    const int n_rows = kDenseG * T;
    const int pos = *d_pos;
    const int t_last = (min(n_rows, row0 + ROWS) - 1) / kDenseG;
    const int kv_len = min(ctx, pos + t_last + 1);

    load_queries(q, sh_q, row0, ROWS, n_rows, H, kvh);
    if (tid < ROWS) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * kDenseHD;
    const __half* Vh = vc + (size_t) kvh * ctx * kDenseHD;
    OFrag o[MT * 2];
#pragma unroll
    for (int i = 0; i < MT * 2; ++i) wmma::fill_fragment(o[i], 0.0f);

    for (int k0 = 0; k0 < kv_len; k0 += kDenseKeys) {
        uint4 tile[4];
        fetch_kv_tile(Kh, tile, k0, kv_len);
        put_kv_tile(sh_kv, tile);
        __syncthreads();
        score_tile<ROWS>(sh_q, sh_kv, sh_s);
        __syncthreads();
        fetch_kv_tile(Vh, tile, k0, kv_len);
        softmax_tile<ROWS>(sh_s, sh_p, sh_m, sh_l, sh_alpha, row0, n_rows, pos, k0, kv_len, scale);
        put_kv_tile(sh_kv, tile);
        __syncthreads();
        accumulate_tile<MT>(o, sh_p, sh_kv, sh_alpha);
        __syncthreads();
    }

    // normalize, then 16 rows at a time through sh_kv: out = sum / l * sigmoid(gate)
    const int r0 = (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;
    float* sh_out = reinterpret_cast<float*>(sh_kv);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const float l0 = sh_l[mt * 16 + r0];
        const float l1 = sh_l[mt * 16 + r1];
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
        const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            scale_rows(o[mt * 2 + vt], i0, i1);
            wmma::store_matrix_sync(sh_out + (warp * 32 + vt * 16), o[mt * 2 + vt], kDenseHD, wmma::mem_row_major);
        }
        __syncthreads();
        for (int r = warp; r < 16; r += 8) {
            const int gr = row0 + mt * 16 + r;
            if (gr >= n_rows) continue;
            const int t = gr / kDenseG;
            const size_t off = ((size_t) t * H + kvh * kDenseG + (gr - t * kDenseG)) * kDenseHD;
            const float* src = sh_out + r * kDenseHD;
#pragma unroll
            for (int d = lane; d < kDenseHD; d += 32) att[off + d] = src[d] * qwen35_common::d_sigm(gate[off + d]);
        }
        __syncthreads();
    }
}

/// Decode / verify: grid (kDenseSplits, HKV, groups of query rows), 256 threads; a CTA holds MT tiles of 16 rows.  Split `sp` holds the
/// 32-key tiles sp, sp + kDenseSplits, ...  pacc [T * H * splits, 256], pm / pl [T * H * splits]: the unnormalized sums, the maxima
/// and the sums of weights.
template <int MT>
__global__ void __launch_bounds__(256, 2)
k_dense_flash_decode_f16(const float* __restrict__ q,      // [T, H, 256]
                         const __half* __restrict__ kc,    // [HKV, ctx, 256]
                         const __half* __restrict__ vc,    // [HKV, ctx, 256]
                         float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
                         const int32_t* __restrict__ d_pos, int T, int H, int ctx, float scale) {
    using namespace nvcuda;
    using namespace dense_detail;
    constexpr int ROWS = MT * 16;
    alignas(16) __shared__ __half sh_q[ROWS * kStride];
    alignas(16) __shared__ __half sh_kv[kDenseKeys * kStride];
    alignas(16) __shared__ float sh_s[2 * ROWS * kSRow];
    alignas(16) __shared__ __half sh_p[ROWS * kPRow];
    __shared__ float sh_m[ROWS];
    __shared__ float sh_l[ROWS];
    __shared__ float sh_alpha[ROWS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;
    const int row0 = blockIdx.z * ROWS;
    const int n_rows = kDenseG * T;
    const int pos = *d_pos;
    const int t_last = (min(n_rows, row0 + ROWS) - 1) / kDenseG;
    const int kv_len = min(ctx, pos + t_last + 1);

    if (sp * kDenseKeys >= kv_len) {   // no key for this split
        const int gr = row0 + tid;
        if (tid < ROWS && gr < n_rows) {
            const int t = gr / kDenseG;
            const size_t pidx = ((size_t) t * H + kvh * kDenseG + (gr - t * kDenseG)) * kDenseSplits + sp;
            pm[pidx] = -1e30f;
            pl[pidx] = 0.0f;
        }
        return;
    }

    load_queries(q, sh_q, row0, ROWS, n_rows, H, kvh);
    if (tid < ROWS) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    __syncthreads();

    const __half* Kh = kc + (size_t) kvh * ctx * kDenseHD;
    const __half* Vh = vc + (size_t) kvh * ctx * kDenseHD;
    OFrag o[MT * 2];
#pragma unroll
    for (int i = 0; i < MT * 2; ++i) wmma::fill_fragment(o[i], 0.0f);

    for (int k0 = sp * kDenseKeys; k0 < kv_len; k0 += kDenseSplits * kDenseKeys) {
        uint4 tile[4];
        fetch_kv_tile(Kh, tile, k0, kv_len);
        put_kv_tile(sh_kv, tile);
        __syncthreads();
        score_tile<ROWS>(sh_q, sh_kv, sh_s);
        __syncthreads();
        fetch_kv_tile(Vh, tile, k0, kv_len);
        softmax_tile<ROWS>(sh_s, sh_p, sh_m, sh_l, sh_alpha, row0, n_rows, pos, k0, kv_len, scale);
        put_kv_tile(sh_kv, tile);
        __syncthreads();
        accumulate_tile<MT>(o, sh_p, sh_kv, sh_alpha);
        __syncthreads();
    }

    float* sh_out = reinterpret_cast<float*>(sh_kv);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            wmma::store_matrix_sync(sh_out + (warp * 32 + vt * 16), o[mt * 2 + vt], kDenseHD, wmma::mem_row_major);
        }
        __syncthreads();
        for (int r = warp; r < 16; r += 8) {
            const int lr = mt * 16 + r;
            const int gr = row0 + lr;
            if (gr >= n_rows) continue;
            const int t = gr / kDenseG;
            const size_t pidx = ((size_t) t * H + kvh * kDenseG + (gr - t * kDenseG)) * kDenseSplits + sp;
            const float* src = sh_out + r * kDenseHD;
            float* dst = pacc + pidx * kDenseHD;
#pragma unroll
            for (int d = lane; d < kDenseHD; d += 32) dst[d] = src[d];
            if (lane == 0) {
                pm[pidx] = sh_m[lr];
                pl[pidx] = sh_l[lr];
            }
        }
        __syncthreads();
    }
}

/// att[row, 256] = sigmoid(gate) * the kDenseSplits partial results of `row` (= t * H + h) combined.  Grid T * H, 256 threads.
__global__ void __launch_bounds__(256)
k_dense_flash_combine_f16(const float* __restrict__ pacc, const float* __restrict__ pm, const float* __restrict__ pl,
                          const float* __restrict__ gate, float* __restrict__ att) {
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = (size_t) row * kDenseSplits;
    float m_all = -1e30f;
    for (int sp = 0; sp < kDenseSplits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < kDenseSplits; ++sp) {
        const float l = pl[base + sp];
        if (l > 0.0f) {
            const float w = __expf(pm[base + sp] - m_all);
            l_all += l * w;
            acc += pacc[(base + sp) * kDenseHD + d] * w;
        }
    }
    const size_t off = (size_t) row * kDenseHD + d;
    att[off] = (l_all > 0.0f ? acc / l_all : 0.0f) * qwen35_common::d_sigm(gate[off]);
}

// ---- host launchers

inline size_t dense_flash_decode_scratch_rows(int H, int max_T) { return (size_t) max_T * H * kDenseSplits; }

inline void launch_dense_flash_prefill(const float* q, const __half* kc, const __half* vc, const float* gate, float* att,
                                       const int32_t* d_pos, int T, int H, int HKV, int ctx, cudaStream_t st) {
    const unsigned tiles = (unsigned) (kDenseG * T + kDensePrefillRows - 1) / kDensePrefillRows;
    k_dense_flash_prefill_f16<<<dim3(tiles, HKV), 256, 0, st>>>(q, kc, vc, gate, att, d_pos, T, H, ctx, 1.0f / sqrtf((float) kDenseHD));
}

/// T = 1 .. 8: one group of 1 or 2 tiles up to T = 5 (30 rows), two groups of 2 tiles beyond.
inline void launch_dense_flash_decode(const float* q, const __half* kc, const __half* vc, const float* gate, float* pacc, float* pm,
                                      float* pl, float* att, const int32_t* d_pos, int T, int H, int HKV, int ctx, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) kDenseHD);
    const int tiles = (kDenseG * T + 15) / 16;
    if (tiles == 1) {
        k_dense_flash_decode_f16<1><<<dim3(kDenseSplits, HKV), 256, 0, st>>>(q, kc, vc, pacc, pm, pl, d_pos, T, H, ctx, scale);
    } else {
        k_dense_flash_decode_f16<2><<<dim3(kDenseSplits, HKV, (tiles + 1) / 2), 256, 0, st>>>(
            q, kc, vc, pacc, pm, pl, d_pos, T, H, ctx, scale);
    }
    k_dense_flash_combine_f16<<<T * H, 256, 0, st>>>(pacc, pm, pl, gate, att);
}

}  // namespace strata::qwen27b_dense

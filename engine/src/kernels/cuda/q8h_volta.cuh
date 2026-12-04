// src/kernels/cuda/q8h_volta.cuh - Volta (sm_70) Q8_0 (type=8) FP16-activation HMMA.884 MoE Prefill kernels (Wave2-A).
//
// Design:
//   - Device compute path guarded by `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700` (zero build impact on other archs).
//   - PTX `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (same verified fragment layout as i8h_volta.cuh).
//   - Tiles: BM=128, BN=128 main tile + BM=64, BN=128 small-bucket companion, 256 threads (8 warps), `__launch_bounds__(256, 2)`.
//   - BK=32 double-buffered SMEM (`s_w[2][128][32]`, `s_a[2][BM][32]`) with 0-conflict XOR swizzle:
//       swz_c(row, c) = c ^ (((row >> 1) & 1) | ((row >> 2) & 2))
//     Total SMEM: 33,280 B (~32.5 KB) for BM=128, 24,832 B (~24.25 KB) for BM=64 -> 2 CTA/SM on V100 without opt-in.
//   - Native GGUF Q8_0 layout (unconverted): rows are 16B-aligned (e.g. gu_row=2176 B, d_row=544 B).
//     8 threads/row cooperatively load K=128 (4 x block_q8_0 = 136 B) via 9x LDG.128 + __shfl_sync / __funnelshift_r.
//   - `store_w` pre-multiplies `d_w` into FP16 weights (`w_fp16 = (half)q * d_w`) so HMMA accumulates continuously across K=0..n_in
//     in FP32 without per-block `p0` resets.
//   - Gate/Up (`GU=true`): each warp owns 16 Gate rows + the matching 16 Up rows; SwiGLU(g, u) = (g / (1 + __expf(-g))) * u is
//     computed directly in registers -> FP16 -> 16 KB SMEM transpose -> coalesced STG.128 to `h16[n_ent, n_ff]` (no Q8_1 round-trip).
//   - Down (`GU=false`): reads FP16 `h16` directly, writes FP32 `out[ent_dst[e] * n_embd + col]` via two-pass SMEM transpose + STG.128,
//     matching `native_expert_i8`'s output contract.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {
namespace q8h_detail {

constexpr int Q8H_NT = 256;
constexpr int Q8H_BN = 128;
constexpr int Q8H_BK = 32;
constexpr int Q8H_KS = 128;  // 4 x block_q8_0 = 136 B per super-stage

// 0-conflict XOR swizzle on the 16B chunk index c in [0..3] (8 halves per chunk, 32 halves = 64 B = 16 banks per row).
__device__ __forceinline__ int q8h_swz_c(int row, int c) {
    return c ^ (((row >> 1) & 1) | ((row >> 2) & 2));
}

// Convert 4 packed int8 values to 4 FP16 values and pre-multiply by FP16 block scale `d2 = {d_w, d_w}`.
__device__ __forceinline__ uint2 q8h_cvt4_scaled(uint32_t w, __half2 d2) {
    const uint32_t c = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), m), d2);
    const __half2 h = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), m), d2);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void q8h_mma(float (&d)[8], uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// Fetch word wi in [0..31] from 8-thread group's uint4 registers `v`.
__device__ __forceinline__ uint32_t q8h_shfl_v32(const uint4& v, int wi, int grp_lane0) {
    const int src = grp_lane0 | ((wi >> 2) & 7);
    const uint32_t x = __shfl_sync(0xffffffffu, v.x, src);
    const uint32_t y = __shfl_sync(0xffffffffu, v.y, src);
    const uint32_t z = __shfl_sync(0xffffffffu, v.z, src);
    const uint32_t w = __shfl_sync(0xffffffffu, v.w, src);
    const int c = wi & 3;
    return c == 0 ? x : (c == 1 ? y : (c == 2 ? z : w));
}

// Fetch word wi in [0..35] from 8-thread group's `v` (words 0..31) and lane0's `v8` (words 32..35).
__device__ __forceinline__ uint32_t q8h_shfl_v36(const uint4& v, const uint4& v8, int wi, int grp_lane0) {
    const uint32_t fv = q8h_shfl_v32(v, wi, grp_lane0);
    const uint32_t e0 = __shfl_sync(0xffffffffu, v8.x, grp_lane0);
    const uint32_t e1 = __shfl_sync(0xffffffffu, v8.y, grp_lane0);
    const uint32_t e2 = __shfl_sync(0xffffffffu, v8.z, grp_lane0);
    const uint32_t e3 = __shfl_sync(0xffffffffu, v8.w, grp_lane0);
    const int c = wi & 3;
    const uint32_t fe = c == 0 ? e0 : (c == 1 ? e1 : (c == 2 ? e2 : e3));
    return (wi < 32) ? fv : fe;
}

// Extract 4 int8 weights for lane t8 in [0..7] and the FP16 scale `d_w` of block `B` in [0..3] from
// 9x LDG.128 words (`v` across t8=0..7, `v8` on t8==0) of a 136B Q8_0 super-stage at parity `par` (st & 1).
//
// Byte offsets from 16B-aligned base `base16 = row_base + (st>>1)*272 + par*128`:
//   B=0: d at 8*par + 0,   qs at 8*par + 2..33   (w_base = 2*par + 0,  shift=16, d = W[w_base] & 0xFFFF)
//   B=1: d at 8*par + 34,  qs at 8*par + 36..67  (w_base = 2*par + 9,  shift=0,  d = W[w_base-1] >> 16)
//   B=2: d at 8*par + 68,  qs at 8*par + 70..101 (w_base = 2*par + 17, shift=16, d = W[w_base] & 0xFFFF)
//   B=3: d at 8*par + 102, qs at 8*par + 104..135(w_base = 2*par + 26, shift=0,  d = W[w_base-1] >> 16)
template <int B>
__device__ __forceinline__ void q8h_extract_block(
    const uint4& v, const uint4& v8, int par, int t8, int grp_lane0,
    uint32_t& q4, __half& d_w) {
    if constexpr (B == 0 || B == 2) {
        constexpr int W0 = (B == 0) ? 0 : 17;
        const int w_base = (par << 1) + W0;
        const uint32_t w_lo = q8h_shfl_v32(v, w_base + t8, grp_lane0);
        const uint32_t w_next = __shfl_down_sync(0xffffffffu, w_lo, 1, 8);
        const uint32_t w_tail = q8h_shfl_v32(v, w_base + 8, grp_lane0);
        const uint32_t w_hi = (t8 < 7) ? w_next : w_tail;
        q4 = __funnelshift_r(w_lo, w_hi, 16);
        const uint32_t w_d = __shfl_sync(0xffffffffu, w_lo, grp_lane0);
        d_w = __ushort_as_half(static_cast<unsigned short>(w_d & 0xFFFFu));
    } else if constexpr (B == 1) {
        const int w_base = (par << 1) + 9;
        q4 = q8h_shfl_v32(v, w_base + t8, grp_lane0);
        const uint32_t w_d = q8h_shfl_v32(v, w_base - 1, grp_lane0);
        d_w = __ushort_as_half(static_cast<unsigned short>(w_d >> 16));
    } else {  // B == 3: words span [26..35]
        const int w_base = (par << 1) + 26;
        q4 = q8h_shfl_v36(v, v8, w_base + t8, grp_lane0);
        const uint32_t w_d = q8h_shfl_v32(v, w_base - 1, grp_lane0);
        d_w = __ushort_as_half(static_cast<unsigned short>(w_d >> 16));
    }
}

template <int B>
__device__ __forceinline__ void q8h_store_w_blk(
    __half (&sw)[Q8H_BN][Q8H_BK], int par,
    const uint4 (&raw)[4], const uint4 (&ext)[4],
    int grp8, int t8, int grp_lane0, const int (&w_swz2)[4]) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int row = 32 * p + grp8;
        uint32_t q4;
        __half d_w;
        q8h_extract_block<B>(raw[p], ext[p], par, t8, grp_lane0, q4, d_w);
        const uint2 wf16 = q8h_cvt4_scaled(q4, __half2half2(d_w));
        reinterpret_cast<uint2*>(&sw[row][0])[w_swz2[p]] = wf16;
    }
}
#endif

template <int BM>
struct Q8HSmem {
    union {
        struct {
            alignas(16) __half w[2][Q8H_BN][Q8H_BK];
            alignas(16) __half a[2][BM][Q8H_BK];
        } stage;
        alignas(16) __half gu_out[BM][64];  // 16 KB (BM=128) or 8 KB (BM=64)
        alignas(16) float dn_out[BM][64];   // 32 KB (BM=128) or 16 KB (BM=64)
    } buf;
    alignas(16) int32_t s_src[BM];
};

static_assert(sizeof(Q8HSmem<128>) <= 48 * 1024, "Q8HSmem<128> must fit 48 KB default SMEM for 2 CTA/SM on Volta");
static_assert(sizeof(Q8HSmem<64>) <= 48 * 1024, "Q8HSmem<64> must fit 48 KB default SMEM for 2 CTA/SM on Volta");

__global__ void __launch_bounds__(256)
q8h_tiles_kernel(const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups,
                 int bm,
                 int32_t* __restrict__ tile_off) {
    __shared__ int s[256];
    const int ng = *n_groups;
    const int tid = threadIdx.x;
    const int per = (ng + 255) / 256;
    const int g0 = min(ng, tid * per);
    const int g1 = min(ng, g0 + per);
    int sum = 0;
    for (int g = g0; g < g1; ++g) sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    s[tid] = sum;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = tid >= o ? s[tid - o] : 0;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    int run = s[tid] - sum;
    for (int g = g0; g < g1; ++g) {
        tile_off[g] = run;
        run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    }
    if (tid == 255) tile_off[ng] = s[255];
}

template <int BM, bool GU>
__global__ void __launch_bounds__(Q8H_NT, 2)
q8h_volta_kernel(const unsigned long long* __restrict__ grp_ptr,
                 const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups,
                 const int32_t* __restrict__ tile_off,
                 const int32_t* __restrict__ ent_idx,
                 const __half* __restrict__ X,
                 __half* __restrict__ h16,
                 float* __restrict__ out,
                 NativeExpertLayout L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int NM = (BM / 2) / 16;   // 4 for BM=128, 2 for BM=64 (16 entries per mma step per warp)
    constexpr int AP = BM / 64;         // 2 for BM=128, 1 for BM=64 (LDG.128 passes per BK=32 stage)

    __shared__ Q8HSmem<BM> smem;

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;

    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * BM;
    const int e_hi = min(grp_start[g + 1], e_lo + BM);
    const int nv = e_hi - e_lo;

    const uint8_t* const blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x;
    const int K = GU ? static_cast<int>(L.n_embd) : static_cast<int>(L.n_ff);
    const int ns = K / Q8H_KS;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if (tid < BM) {
        smem.s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : (e_lo + tid)) : -1;
    }
    __syncthreads();

    // 8 threads/row cooperative Q8_0 loader: 32 groups x 4 passes = 128 rows
    const int grp8 = tid >> 3;           // 0..31
    const int t8 = tid & 7;              // 0..7
    const int grp_lane0 = (tid & 31) & ~7;
    size_t row_off[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int row = 32 * p + grp8;
        if constexpr (GU) {
            row_off[p] = ((row >= 64) ? L.up_off : static_cast<size_t>(0))
                       + static_cast<size_t>(blockIdx.y * 64 + (row & 63)) * wrb;
        } else {
            row_off[p] = L.down_off + static_cast<size_t>(blockIdx.y * 128 + row) * wrb;
        }
    }

    // Activation loader: 4 threads/row (32 halves = 4 x uint4), AP passes cover BM rows
    const int a_r0 = tid >> 2;           // 0..63
    const int a_c = tid & 3;             // 0..3 (8 halves = 16B chunk)
    const __half* a_base[AP];
    int a_swz[AP];
#pragma unroll
    for (int p = 0; p < AP; ++p) {
        const int a_row = 64 * p + a_r0;
        const int src = smem.s_src[a_row];
        a_base[p] = (src >= 0) ? (X + static_cast<size_t>(src) * static_cast<size_t>(K) + 8 * a_c) : nullptr;
        a_swz[p] = q8h_swz_c(a_row, a_c);
    }

    // Precompute swizzled uint2 store offsets for weight decode (t8 = 2*c + sub)
    const int w_c = t8 >> 1;
    const int w_sub = t8 & 1;
    int w_swz2[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int row = 32 * p + grp8;
        w_swz2[p] = (q8h_swz_c(row, w_c) << 1) | w_sub;
    }

    auto load_w = [&](int st, uint4 (&raw)[4], uint4 (&ext)[4]) {
        const int par = st & 1;
        const size_t st_off16 = static_cast<size_t>(st >> 1) * 272u + static_cast<size_t>(par) * 128u;
        const bool tail8_only = (st + 1 == ns) && (par == 0);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint8_t* const p16 = blob + row_off[p] + st_off16;
            raw[p] = reinterpret_cast<const uint4*>(p16)[t8];
            if (t8 == 0) {
                if (tail8_only) {
                    const uint2 tail = *reinterpret_cast<const uint2*>(p16 + 128);
                    ext[p] = make_uint4(tail.x, tail.y, 0u, 0u);
                } else {
                    ext[p] = *reinterpret_cast<const uint4*>(p16 + 128);
                }
            }
        }
    };

    auto load_a = [&](int k_stage, uint4 (&areg)[AP]) {
        const size_t k_off = static_cast<size_t>(k_stage) * Q8H_BK;
#pragma unroll
        for (int p = 0; p < AP; ++p) {
            areg[p] = (a_base[p] != nullptr)
                ? *reinterpret_cast<const uint4*>(a_base[p] + k_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_a = [&](int dst_buf, const uint4 (&areg)[AP]) {
#pragma unroll
        for (int p = 0; p < AP; ++p) {
            const int a_row = 64 * p + a_r0;
            reinterpret_cast<uint4*>(&smem.buf.stage.a[dst_buf][a_row][0])[a_swz[p]] = areg[p];
        }
    };

    // Warp MMA coordinates: 8 warps = 4 (N) x 2 (M)
    // Warp owns 16 Gate + 16 Up rows (GU) or 16 lo + 16 hi Down rows (Down), and BM/2 entries.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_n = warp & 3;
    const int warp_m = warp >> 2;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;

    const int r0_a = 16 * warp_n + 8 * (qp & 1);           // rows 0..63
    const int r0_b = 64 + r0_a;                             // rows 64..127
    const int c0 = (BM / 2) * warp_m + 8 * (qp >> 1);
    const int row_a0 = r0_a + tl;
    const int row_a1 = r0_b + tl;
    const int col_b0 = c0 + tl;

    float acc0[NM][8];
    float acc1[NM][8];
#pragma unroll
    for (int j = 0; j < NM; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[j][i] = 0.0f;
            acc1[j][i] = 0.0f;
        }
    }

    auto run_mma = [&](int cur_buf) {
        const uint2* const wa0 = reinterpret_cast<const uint2*>(&smem.buf.stage.w[cur_buf][row_a0][0]);
        const uint2* const wa1 = reinterpret_cast<const uint2*>(&smem.buf.stage.w[cur_buf][row_a1][0]);
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            const int c_chunk = k4 >> 1;
            const int c_sub = k4 & 1;
            const int sw_a = (q8h_swz_c(row_a0, c_chunk) << 1) | c_sub;
            const int sw_b = (q8h_swz_c(col_b0, c_chunk) << 1) | c_sub;
            const uint2 a0 = wa0[sw_a];
            const uint2 a1 = wa1[sw_a];
#pragma unroll
            for (int j = 0; j < NM; ++j) {
                const uint2 bv = reinterpret_cast<const uint2*>(&smem.buf.stage.a[cur_buf][col_b0 + 16 * j][0])[sw_b];
                q8h_mma(acc0[j], a0, bv);
                q8h_mma(acc1[j], a1, bv);
            }
        }
    };

    uint4 wraw[4], wext[4], areg[AP];
#pragma unroll
    for (int p = 0; p < 4; ++p) wext[p] = make_uint4(0u, 0u, 0u, 0u);

    // Prologue: load super-stage 0 weights and k_stage 0 activations into buffer 0
    load_w(0, wraw, wext);
    load_a(0, areg);
    q8h_store_w_blk<0>(smem.buf.stage.w[0], 0, wraw, wext, grp8, t8, grp_lane0, w_swz2);
    store_a(0, areg);
    __syncthreads();

    for (int st = 0; st < ns; ++st) {
        const int par = st & 1;
        const int ks0 = st * 4;

        // Sub-stage 0 (buf 0 -> compute; prefetch sub-stage 1 -> buf 1)
        load_a(ks0 + 1, areg);
        q8h_store_w_blk<1>(smem.buf.stage.w[1], par, wraw, wext, grp8, t8, grp_lane0, w_swz2);
        run_mma(0);
        store_a(1, areg);
        __syncthreads();

        // Sub-stage 1 (buf 1 -> compute; prefetch sub-stage 2 -> buf 0)
        load_a(ks0 + 2, areg);
        q8h_store_w_blk<2>(smem.buf.stage.w[0], par, wraw, wext, grp8, t8, grp_lane0, w_swz2);
        run_mma(1);
        store_a(0, areg);
        __syncthreads();

        // Sub-stage 2 (buf 0 -> compute; prefetch sub-stage 3 -> buf 1)
        load_a(ks0 + 3, areg);
        q8h_store_w_blk<3>(smem.buf.stage.w[1], par, wraw, wext, grp8, t8, grp_lane0, w_swz2);
        run_mma(0);
        store_a(1, areg);
        __syncthreads();

        // Sub-stage 3 (buf 1 -> compute; if next super-stage exists, issue 9x LDG.128 before MMA to hide latency)
        if (st + 1 < ns) {
            load_w(st + 1, wraw, wext);
            load_a(ks0 + 4, areg);
            run_mma(1);
            q8h_store_w_blk<0>(smem.buf.stage.w[0], (st + 1) & 1, wraw, wext, grp8, t8, grp_lane0, w_swz2);
            store_a(0, areg);
            __syncthreads();
        } else {
            run_mma(1);
            __syncthreads();
        }
    }

    // Epilogues
    if constexpr (GU) {
        // Direct in-register SwiGLU(g, u) -> FP16 -> 16 KB SMEM transpose -> coalesced STG.128 to h16[n_ent, n_ff]
#pragma unroll
        for (int j = 0; j < NM; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int feat = r0_a + (gg & 1) + (i & 2) + 4 * hh;
                const int col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                const float g_val = acc0[j][i];
                const float u_val = acc1[j][i];
                const float h_val = (g_val / (1.0f + __expf(-g_val))) * u_val;
                smem.buf.gu_out[col][feat] = __float2half_rn(h_val);
            }
        }
        __syncthreads();

        // Coalesced STG.128: each row of 64 halves = 8 x uint4
        const uint4* const src4 = reinterpret_cast<const uint4*>(&smem.buf.gu_out[0][0]);
#pragma unroll
        for (int idx = tid; idx < BM * 8; idx += Q8H_NT) {
            const int col = idx >> 3;
            const int c8 = idx & 7;
            if (col < nv) {
                uint4* const dst4 = reinterpret_cast<uint4*>(
                    h16 + static_cast<size_t>(e_lo + col) * static_cast<size_t>(L.n_ff)
                        + static_cast<size_t>(blockIdx.y) * 64u);
                dst4[c8] = src4[idx];
            }
        }
    } else {
        // Down epilogue: two-pass SMEM transpose (64 output rows per pass) -> coalesced STG.128 to FP32 out[ent_dst[e], n_embd]
        if (tid < BM) {
            smem.s_src[tid] = (e_lo + tid < e_hi) ? ent_idx[e_lo + tid] : -1;
        }
        // Pass 0: output rows 0..63 of this tile (acc0)
#pragma unroll
        for (int j = 0; j < NM; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0_a + (gg & 1) + (i & 2) + 4 * hh;
                const int col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                smem.buf.dn_out[col][row] = acc0[j][i];
            }
        }
        __syncthreads();

        const float4* const dn4 = reinterpret_cast<const float4*>(&smem.buf.dn_out[0][0]);
#pragma unroll
        for (int idx = tid; idx < BM * 16; idx += Q8H_NT) {
            const int col = idx >> 4;
            const int c4 = idx & 15;
            const int dst = smem.s_src[col];
            if (dst >= 0) {
                float4* const o4 = reinterpret_cast<float4*>(
                    out + static_cast<size_t>(dst) * static_cast<size_t>(L.n_embd)
                        + static_cast<size_t>(blockIdx.y) * 128u);
                o4[c4] = dn4[idx];
            }
        }
        __syncthreads();

        // Pass 1: output rows 64..127 of this tile (acc1)
#pragma unroll
        for (int j = 0; j < NM; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0_a + (gg & 1) + (i & 2) + 4 * hh;
                const int col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                smem.buf.dn_out[col][row] = acc1[j][i];
            }
        }
        __syncthreads();

#pragma unroll
        for (int idx = tid; idx < BM * 16; idx += Q8H_NT) {
            const int col = idx >> 4;
            const int c4 = idx & 15;
            const int dst = smem.s_src[col];
            if (dst >= 0) {
                float4* const o4 = reinterpret_cast<float4*>(
                    out + static_cast<size_t>(dst) * static_cast<size_t>(L.n_embd)
                        + static_cast<size_t>(blockIdx.y) * 128u + 64u);
                o4[c4] = dn4[idx];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off;
    (void) ent_idx; (void) X; (void) h16; (void) out; (void) L;
    __trap();
#endif
}

}  // namespace q8h_detail

// Returns true when the current CUDA device is Volta (compute capability 7.0).
inline bool q8h_volta_available() noexcept {
#if defined(__HIPCC__)
    return false;
#else
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    return major == 7 && minor == 0;
#endif
}

// Returns true when the expert layout satisfies Q8_0 Volta HMMA.884 alignment and shape preconditions.
inline bool q8h_volta_layout_supported(const NativeExpertLayout& L) noexcept {
    return L.gu_type == 8 && L.d_type == 8 &&
           !L.gu_nib && !L.nvfp4_ktile && !L.q5k_ktile && !L.q8_0_ktile &&
           L.tail_off == 0 && L.had_block == 0 && !L.situ &&
           L.n_embd > 0 && L.n_ff > 0 &&
           (L.n_embd % 128) == 0 && (L.n_ff % 128) == 0 &&
           (L.gu_row % 16) == 0 && (L.d_row % 16) == 0 &&
           (L.up_off % 16) == 0 && (L.down_off % 16) == 0;
}

// Recommended BM tile size (64 for small average group sizes, 128 for main prefill buckets).
inline int q8h_volta_choose_bm(int64_t cap_groups, int64_t cap_entries) noexcept {
    if (cap_groups <= 0 || cap_entries <= 0) return 64;
    const int64_t avg = cap_entries / cap_groups;
    return avg <= 64 ? 64 : 128;
}

// Upper bound on total tiles across `cap_groups` groups and `cap_entries` entries for tile size `bm`.
inline int64_t q8h_volta_tiles_ub(int64_t cap_groups, int64_t cap_entries, int bm) noexcept {
    if (cap_groups <= 0 || cap_entries <= 0 || bm <= 0) return 0;
    return (cap_entries / bm) + cap_groups;
}

// Build prefix-sum tile table `tile_off[0..n_groups]` on device for tile size `bm` (64 or 128).
inline cudaError_t launch_q8h_volta_tiles(const int32_t* grp_start,
                                          const int32_t* n_groups,
                                          int bm,
                                          int32_t* tile_off,
                                          cudaStream_t stream = nullptr) {
    if (bm != 64 && bm != 128) return cudaErrorInvalidValue;
    q8h_detail::q8h_tiles_kernel<<<1, 256, 0, stream>>>(grp_start, n_groups, bm, tile_off);
    return cudaGetLastError();
}

// Launch Volta Q8_0 Gate/Up + fused in-register SwiGLU -> FP16 `h16[n_ent, n_ff]`.
// `bm` selects 128 (main tile) or 64 (small-bucket companion).
inline cudaError_t launch_q8h_volta_gu(const NativeExpertLayout& L,
                                       const unsigned long long* grp_ptr,
                                       const int32_t* grp_start,
                                       const int32_t* n_groups,
                                       const int32_t* tile_off,
                                       const int32_t* ent_tok,
                                       const __half* x_f16,
                                       __half* h16,
                                       int64_t tiles_ub,
                                       int bm = 128,
                                       cudaStream_t stream = nullptr) {
#if defined(__HIPCC__)
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off;
    (void) ent_tok; (void) x_f16; (void) h16; (void) tiles_ub; (void) bm; (void) stream;
    return cudaErrorNotSupported;
#else
    if (tiles_ub <= 0) return cudaSuccess;
    if (L.gu_type != 8 || (L.n_embd % 128) != 0 || (L.n_ff % 64) != 0 ||
        (L.gu_row % 16) != 0 || (L.up_off % 16) != 0 || (bm != 64 && bm != 128)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned>(tiles_ub), static_cast<unsigned>(L.n_ff / 64));
    if (bm == 64) {
        q8h_detail::q8h_volta_kernel<64, true><<<grid, q8h_detail::Q8H_NT, 0, stream>>>(
            grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_f16, h16, nullptr, L);
    } else {
        q8h_detail::q8h_volta_kernel<128, true><<<grid, q8h_detail::Q8H_NT, 0, stream>>>(
            grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_f16, h16, nullptr, L);
    }
    return cudaGetLastError();
#endif
}

// Launch Volta Q8_0 Down projection reading FP16 `h16[n_ent, n_ff]` and writing FP32 `out[ent_dst[e], n_embd]`.
// `bm` selects 128 (main tile) or 64 (small-bucket companion).
inline cudaError_t launch_q8h_volta_down(const NativeExpertLayout& L,
                                         const unsigned long long* grp_ptr,
                                         const int32_t* grp_start,
                                         const int32_t* n_groups,
                                         const int32_t* tile_off,
                                         const int32_t* ent_dst,
                                         const __half* h16,
                                         float* out,
                                         int64_t tiles_ub,
                                         int bm = 128,
                                         cudaStream_t stream = nullptr) {
#if defined(__HIPCC__)
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off;
    (void) ent_dst; (void) h16; (void) out; (void) tiles_ub; (void) bm; (void) stream;
    return cudaErrorNotSupported;
#else
    if (tiles_ub <= 0) return cudaSuccess;
    if (L.d_type != 8 || (L.n_ff % 128) != 0 || (L.n_embd % 128) != 0 ||
        (L.d_row % 16) != 0 || (L.down_off % 16) != 0 || (bm != 64 && bm != 128)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned>(tiles_ub), static_cast<unsigned>(L.n_embd / 128));
    if (bm == 64) {
        q8h_detail::q8h_volta_kernel<64, false><<<grid, q8h_detail::Q8H_NT, 0, stream>>>(
            grp_ptr, grp_start, n_groups, tile_off, ent_dst, h16, nullptr, out, L);
    } else {
        q8h_detail::q8h_volta_kernel<128, false><<<grid, q8h_detail::Q8H_NT, 0, stream>>>(
            grp_ptr, grp_start, n_groups, tile_off, ent_dst, h16, nullptr, out, L);
    }
    return cudaGetLastError();
#endif
}

}  // namespace strata::kernels

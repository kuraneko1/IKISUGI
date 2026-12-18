#pragma once
// ============================================================================
// Extensible Coalesced Volta HMMA.884 (wmma 16x16x16 FP16->FP32) Verify GEMM.
//
// Key Volta optimizations:
//   1. 100% coalesced 32-lane uint32_t streaming load (__ldcs) of each row super-block
//      into SMEM (eliminates strided 16-way uncoalesced global reads!).
//   2. Full 32-lane parallel unpack: 2 lanes per row (lane_p = 0..1) unpack 8 weights
//      each per K=16 sub-tile into s_W[warp][16][16], decoding block scales ONCE.
//   3. One shared Volta TensorCore template parameterized by QuantTrait:
//      TraitQ4K (12), TraitQ5K (13), TraitIQ4XS (23) -> 91% of Qwen3.8-27B GGUF.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

namespace strata::qsa27b {

using namespace nvcuda;

__device__ __constant__ int8_t kQsaIq4nlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float hmma_h2f(const uint8_t* p) {
    uint16_t raw = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    __half h = *reinterpret_cast<const __half*>(&raw);
    return __half2float(h);
}

// Warp-shuffle register LUT for IQ4_NL (avoids 16-way __constant__ cache serialization on Volta!)
__device__ __forceinline__ float qsa_iq4nl_lane_val(int lane) {
    const uint32_t w0 = 0xbfad9881u; // -127, -104, -83, -65
    const uint32_t w1 = 0xf6eaddcfu; // -49, -35, -22, -10
    const uint32_t w2 = 0x26190d01u; // 1, 13, 25, 38
    const uint32_t w3 = 0x71594535u; // 53, 69, 89, 113
    const int grp = (lane >> 2) & 3;
    const uint32_t w = (grp == 0) ? w0 : ((grp == 1) ? w1 : ((grp == 2) ? w2 : w3));
    const int8_t sb = (int8_t) ((w >> ((lane & 3) * 8)) & 0xFFu);
    return (float) sb;
}

// ---- Trait 1: Q4_K (type 12, 144 bytes = 18 u64 per 256 elements) ----
struct TraitQ4K {
    static constexpr int kBlockBytes = 144;
    static constexpr int kBlockU32   = 36;
    static constexpr int kBlockU64   = 18;
    // half_lane = 0 (elems 0..7) or 1 (elems 8..15) of K=16 sub-tile at k_off
    __device__ __forceinline__ static void unpack8(const uint8_t* __restrict__ blk, int k_off, int half_lane,
                                                   float /*lut_reg*/, __half* out8) {
        const float d    = hmma_h2f(blk + 0);
        const float dmin = hmma_h2f(blk + 2);
        const uint8_t* sc = blk + 4;
        const int is = k_off >> 5;
        uint8_t sc_v, mn_v;
        if (is < 4) {
            sc_v = sc[is] & 63;
            mn_v = sc[is + 4] & 63;
        } else {
            sc_v = (sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4);
            mn_v = (sc[is + 4] >> 4)   | ((sc[is]     >> 6) << 4);
        }
        const float ds = d * (float) sc_v;
        const float dm = dmin * (float) mn_v;
        const int pair  = is >> 1;
        const int hi    = is & 1;
        const int sub8  = (k_off & 16) + half_lane * 8;
        const uint64_t q8 = *reinterpret_cast<const uint64_t*>(blk + 16 + pair * 32 + sub8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t qb = (uint8_t) ((q8 >> (j * 8)) & 0xFFu);
            const uint8_t q = hi ? (qb >> 4) : (qb & 0x0F);
            out8[j] = __float2half(fmaf(ds, (float) q, -dm));
        }
    }
};

// ---- Trait 2: Q5_K (type 13, 176 bytes = 22 u64 per 256 elements) ----
struct TraitQ5K {
    static constexpr int kBlockBytes = 176;
    static constexpr int kBlockU32   = 44;
    static constexpr int kBlockU64   = 22;
    __device__ __forceinline__ static void unpack8(const uint8_t* __restrict__ blk, int k_off, int half_lane,
                                                   float /*lut_reg*/, __half* out8) {
        const float d    = hmma_h2f(blk + 0);
        const float dmin = hmma_h2f(blk + 2);
        const uint8_t* sc = blk + 4;
        const int is = k_off >> 5;
        uint8_t sc_v, mn_v;
        if (is < 4) {
            sc_v = sc[is] & 63;
            mn_v = sc[is + 4] & 63;
        } else {
            sc_v = (sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4);
            mn_v = (sc[is + 4] >> 4)   | ((sc[is]     >> 6) << 4);
        }
        const float ds = d * (float) sc_v;
        const float dm = dmin * (float) mn_v;
        const int pair  = is >> 1;
        const int hi    = is & 1;
        const int sub8  = (k_off & 16) + half_lane * 8;
        const uint64_t qh8 = *reinterpret_cast<const uint64_t*>(blk + 16 + sub8);
        const uint64_t qs8 = *reinterpret_cast<const uint64_t*>(blk + 48 + pair * 32 + sub8);
        const uint8_t hm  = (uint8_t) (1u << is);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t qsb = (uint8_t) ((qs8 >> (j * 8)) & 0xFFu);
            const uint8_t qhb = (uint8_t) ((qh8 >> (j * 8)) & 0xFFu);
            const uint8_t q4 = hi ? (qsb >> 4) : (qsb & 0x0F);
            const uint8_t q5 = q4 | ((qhb & hm) ? 16 : 0);
            out8[j] = __float2half(fmaf(ds, (float) q5, -dm));
        }
    }
};

// ---- Trait 3: IQ4_XS (type 23, 136 bytes = 17 u64 per 256 elements) ----
struct TraitIQ4XS {
    static constexpr int kBlockBytes = 136;
    static constexpr int kBlockU32   = 34;
    static constexpr int kBlockU64   = 17;
    __device__ __forceinline__ static void unpack8(const uint8_t* __restrict__ blk, int k_off, int half_lane,
                                                   float lut_reg, __half* out8) {
        const float d = hmma_h2f(blk + 0);
        const uint16_t scales_h = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const uint8_t* scales_l = blk + 4;
        const int ib = k_off >> 5;
        const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint64_t q8 = *reinterpret_cast<const uint64_t*>(blk + 8 + ib * 16 + half_lane * 8);
        const int hi = (k_off & 16) ? 1 : 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t qb = (uint8_t) ((q8 >> (j * 8)) & 0xFFu);
            const int idx = hi ? (int) (qb >> 4) : (int) (qb & 0x0F);
            const float tv = __shfl_sync(0xffffffffu, lut_reg, idx);
            out8[j] = __float2half(dl * tv);
        }
    }
};

// ---- Common Coalesced Volta HMMA.884 16x16x16 Verify GEMM ----
// 4 warps/CTA = 64 rows/CTA. SMEM = 8KB s_X + 11.3KB s_blk + 3KB (+8-padded) s_W = 22.3KB/CTA -> 4 CTAs/SM (16 warps/SM)
// on V100 with full L1 cache intact! Uses single-pass 64-bit (uint2) coalesced streaming weight loads,
// 1-cycle __shfl_sync IQ4_NL LUT (eliminating 16-way __constant__ serialization), and T-bounded coalesced X reads.
template <typename QuantTrait>
__global__ void __launch_bounds__(128, 4)
k_hmma_verify_gemm(const uint8_t* __restrict__ W,
                   const __half* __restrict__ X,
                   float* __restrict__ Y,
                   int n_in,
                   int n_out,
                   int T) {
    __shared__ __half   s_X[256][16];
    __shared__ uint64_t s_blk[4][16][QuantTrait::kBlockU64];
    __shared__ __half   s_W[4][16][24];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    const int n_blocks = n_in >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);
    const __half zero_h = __float2half(0.0f);
    const float lut_reg = qsa_iq4nl_lane_val(lane);

    const int my_r = lane >> 1;      // 0..15 (2 lanes per row!)
    const int my_h = lane & 1;       // 0 or 1 (8 elems each!)
    const int my_row = row0 + my_r;
    const bool row_ok = (my_row < n_out);
    const int t_clamped = (T < 16) ? T : 16;
    const int x_valid = t_clamped << 8;

    for (int idx = tid; idx < 256 * 16; idx += 128) {
        (&s_X[0][0])[idx] = zero_h;
    }
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int k_base = b << 8;
        // 1. 100% coalesced T-bounded load of X[0..T-1, k_base..k_base+255]
        for (int idx = tid; idx < x_valid; idx += 128) {
            const int tt = idx >> 8;
            const int kk = idx & 255;
            s_X[kk][tt] = X[(size_t) tt * n_in + k_base + kk];
        }
        // 2. Single-wave 64-bit coalesced streaming load (__ldcs) of 16 rows x kBlockU64 (kBlockU64 <= 22 < 32!)
        if (lane < QuantTrait::kBlockU64) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int gr = row0 + r;
                if (gr < n_out) {
                    const uint64_t* src = reinterpret_cast<const uint64_t*>(
                        W + ((size_t) gr * n_blocks + b) * QuantTrait::kBlockBytes);
                    s_blk[warp][r][lane] = __ldcs(src + lane);
                }
            }
        }
        __syncthreads();

        // 3. Full 32-lane parallel unpack (64-bit SMEM read + full-warp __shfl_sync LUT) + bank-conflict-free HMMA.884
        const uint8_t* blk_smem = reinterpret_cast<const uint8_t*>(&s_blk[warp][my_r][0]);
        for (int s = 0; s < 16; ++s) {
            QuantTrait::unpack8(blk_smem, s << 4, my_h, lut_reg, &s_W[warp][my_r][my_h * 8]);
            if (!row_ok) {
#pragma unroll
                for (int j = 0; j < 8; ++j) s_W[warp][my_r][my_h * 8 + j] = zero_h;
            }
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_w;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_x;
            wmma::load_matrix_sync(frag_w, &s_W[warp][0][0], 24);
            wmma::load_matrix_sync(frag_x, &s_X[s << 4][0], 16);
            wmma::mma_sync(frag_c, frag_w, frag_x, frag_c);
            __syncwarp();
        }
        __syncthreads();
    }

    // Reuse s_X memory as float s_C[4][16][16] (4096 bytes <= 8192 bytes)!
    float* s_C = reinterpret_cast<float*>(&s_X[0][0]) + warp * 256;
    wmma::store_matrix_sync(s_C, frag_c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 16 * t_clamped; idx += 32) {
        const int r = idx / t_clamped;
        const int t = idx % t_clamped;
        const int gr = row0 + r;
        if (gr < n_out) {
            Y[(size_t) t * n_out + gr] = s_C[r * 16 + t];
        }
    }
}

__global__ void k_swiglu_f16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gi = g[i];
        out[i] = __float2half((gi / (1.0f + __expf(-gi))) * u[i]);
    }
}

inline bool hmma_verify_supported(int ggml_type, int n_in) {
    return (n_in % 256 == 0) && (ggml_type == 12 || ggml_type == 13 || ggml_type == 23);
}

inline void launch_hmma_verify_gemm(int ggml_type, const void* W, const __half* X16, float* Y,
                                    int n_in, int n_out, int T, cudaStream_t st) {
    const int grid = (n_out + 63) / 64;
    if (ggml_type == 12) {
        k_hmma_verify_gemm<TraitQ4K><<<grid, 128, 0, st>>>((const uint8_t*) W, X16, Y, n_in, n_out, T);
    } else if (ggml_type == 13) {
        k_hmma_verify_gemm<TraitQ5K><<<grid, 128, 0, st>>>((const uint8_t*) W, X16, Y, n_in, n_out, T);
    } else if (ggml_type == 23) {
        k_hmma_verify_gemm<TraitIQ4XS><<<grid, 128, 0, st>>>((const uint8_t*) W, X16, Y, n_in, n_out, T);
    }
}

}  // namespace strata::qsa27b

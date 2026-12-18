#pragma once

#include "strata/mistral5/engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>

namespace strata::mistral5::kernels {

__constant__ float c_mxfp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float clamp_sqreluf(float x, float clamp_scale) {
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

__device__ __forceinline__ float ue8m0_f32(uint8_t e) {
    // OCP/ggml E8M0: byte 0 encodes 2^-127 (subnormal 0x00400000), not zero.
    if (e == 0u) return __uint_as_float(0x00400000u);
    return (e == 255u) ? 0.0f : __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float clamp_f16_range(float v) {
    // fminf/fmaxf return the non-NaN operand, which would turn NaN into -65504.
    // Keep NaN as NaN; finite values and +/-Inf saturate to +/-65504.
    if (v != v) return v;
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

// Store 4 floats as clamped round-to-nearest FP16 (matches f32_to_f16_kernel rounding).
__device__ __forceinline__ void store_f16x4(__half* dst, float4 v) {
    const __half2 h01 = __floats2half2_rn(clamp_f16_range(v.x), clamp_f16_range(v.y));
    const __half2 h23 = __floats2half2_rn(clamp_f16_range(v.z), clamp_f16_range(v.w));
    uint2 pk;
    pk.x = *reinterpret_cast<const unsigned int*>(&h01);
    pk.y = *reinterpret_cast<const unsigned int*>(&h23);
    *reinterpret_cast<uint2*>(dst) = pk;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    // Order all reads of the previous reduction result before this call writes sh[].
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0u) sh[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float s = (lane < nwarps) ? sh[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0u) sh[0] = s;
    }
    __syncthreads();
    return sh[0];
}

// ---- Cast helpers for V100 FP16 Tensor Core prefill ----
__global__ void f32_to_f16_kernel(__half* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t n4 = n >> 2;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        const __half2 h01 = __floats2half2_rn(clamp_f16_range(v.x), clamp_f16_range(v.y));
        const __half2 h23 = __floats2half2_rn(clamp_f16_range(v.z), clamp_f16_range(v.w));
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&h01);
        packed.y = *reinterpret_cast<const unsigned int*>(&h23);
        reinterpret_cast<uint2*>(dst)[i] = packed;
    }
    if (i == 0u) {
        for (size_t k = n4 * 4u; k < n; ++k) dst[k] = __float2half_rn(clamp_f16_range(src[k]));
    }
}

__global__ void add_vec_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ---- 1. Embed replicate from host-uploaded FP32 rows [T, E] -> R[T, WR, E] ----
__global__ void embed_replicate_f32_kernel(float* __restrict__ R_out,
                                           const float* __restrict__ emb_in,
                                           uint32_t T, uint32_t E, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    const float v = emb_in[(uint64_t)t * E + d];
    for (uint32_t s = 0; s < WR; ++s) {
        R_out[((uint64_t)t * WR + s) * E + d] = v;
    }
}

// ---- 1b. Embed replicate directly from raw u16 (FP16 or BF16) rows [T, E] -> R[T, WR, E] (#57) ----
template <bool IsF16>
__global__ void embed_replicate_u16_kernel(float* __restrict__ R_out,
                                           const uint16_t* __restrict__ emb_u16,
                                           uint32_t T, uint32_t E, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    const uint16_t u = emb_u16[(uint64_t)t * E + d];
    const float v = IsF16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t)u << 16);
    for (uint32_t s = 0; s < WR; ++s) {
        R_out[((uint64_t)t * WR + s) * E + d] = v;
    }
}

// ---- 2. Wide Residual fused reader + RMSNorm ----
__global__ void wr_read_rms_kernel(float* __restrict__ out,
                                   const float* __restrict__ R,
                                   const float* __restrict__ read_logit,
                                   const float* __restrict__ norm_w,
                                   uint32_t T, uint32_t E, uint32_t WR, float eps,
                                   __half* __restrict__ out_f16 = nullptr) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sw[8];
    __shared__ float sh_sum[32];
    if (threadIdx.x < WR) sw[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();

    const float4* Rt4 = reinterpret_cast<const float4*>(R + (uint64_t)t * WR * E);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* yt4 = reinterpret_cast<float4*>(out + (uint64_t)t * E);
    const uint32_t E4 = E >> 2;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    const uint32_t d4 = threadIdx.x;
    if (d4 < E4) {
        for (uint32_t s = 0; s < WR; ++s) {
            const float w = sw[s];
            const float4 v = Rt4[(uint64_t)s * E4 + d4];
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
        ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
    if (d4 < E4) {
        const float4 nw = nw4[d4];
        const float4 y = make_float4(acc.x * inv * nw.x, acc.y * inv * nw.y,
                                     acc.z * inv * nw.z, acc.w * inv * nw.w);
        yt4[d4] = y;
        if (out_f16) store_f16x4(out_f16 + (uint64_t)t * E + (uint64_t)d4 * 4u, y);
    }
}

// ---- 3. Wide Residual writer (+ optional u_add) ----
__global__ void wr_write_kernel(float* __restrict__ R,
                                const float* __restrict__ u,
                                const float* __restrict__ u_add,
                                const float* __restrict__ write_logit,
                                const float* __restrict__ retain_logit,
                                uint32_t T, uint32_t E, uint32_t WR, float max_forget) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    __shared__ float ww[8];
    __shared__ float disc[8];
    if (threadIdx.x < WR) {
        const uint32_t s = threadIdx.x;
        ww[s] = 2.0f * sigmoidf(write_logit[s]);
        disc[s] = 1.0f - max_forget * sigmoidf(-retain_logit[s]);
    }
    __syncthreads();
    const float val = u[(uint64_t)t * E + d] + (u_add ? u_add[(uint64_t)t * E + d] : 0.0f);
    float* Rt = R + (uint64_t)t * WR * E;
    for (uint32_t s = 0; s < WR; ++s) {
        const uint64_t idx = (uint64_t)s * E + d;
        Rt[idx] = disc[s] * Rt[idx] + ww[s] * val;
    }
}

// ---- 3b. Fused Wide Residual write (+ optional u_add) + immediate next-sublayer read + RMSNorm ----
// Eliminates global HBM2 round-trip of R[T, WR, E] between mixer write and FFN/shared_experts read.
__global__ void wr_write_and_read_rms_kernel(float* __restrict__ out,
                                             float* __restrict__ R,
                                             const float* __restrict__ u,
                                             const float* __restrict__ u_add,
                                             const float* __restrict__ write_logit,
                                             const float* __restrict__ retain_logit,
                                             const float* __restrict__ read_logit,
                                             const float* __restrict__ norm_w,
                                             uint32_t T, uint32_t E, uint32_t WR,
                                             float max_forget, float eps,
                                             __half* __restrict__ out_f16 = nullptr) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float ww[8];
    __shared__ float disc[8];
    __shared__ float rw[8];
    __shared__ float sh_sum[32];
    if (threadIdx.x < WR) {
        const uint32_t s = threadIdx.x;
        ww[s] = 2.0f * sigmoidf(write_logit[s]);
        disc[s] = 1.0f - max_forget * sigmoidf(-retain_logit[s]);
        rw[s] = sigmoidf(read_logit[s]);
    }
    __syncthreads();

    float4* Rt4 = reinterpret_cast<float4*>(R + (uint64_t)t * WR * E);
    const float4* u4 = reinterpret_cast<const float4*>(u + (uint64_t)t * E);
    const float4* ua4 = u_add ? reinterpret_cast<const float4*>(u_add + (uint64_t)t * E) : nullptr;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* yt4 = reinterpret_cast<float4*>(out + (uint64_t)t * E);
    const uint32_t E4 = E >> 2;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    const uint32_t d4 = threadIdx.x;
    if (d4 < E4) {
        float4 val = u4[d4];
        if (ua4) {
            const float4 a = ua4[d4];
            val.x += a.x; val.y += a.y; val.z += a.z; val.w += a.w;
        }
        for (uint32_t s = 0; s < WR; ++s) {
            const uint64_t idx = (uint64_t)s * E4 + d4;
            const float4 old_v = Rt4[idx];
            const float d_s = disc[s];
            const float w_s = ww[s];
            const float4 new_v = make_float4(
                fmaf(w_s, val.x, d_s * old_v.x),
                fmaf(w_s, val.y, d_s * old_v.y),
                fmaf(w_s, val.z, d_s * old_v.z),
                fmaf(w_s, val.w, d_s * old_v.w));
            Rt4[idx] = new_v;
            const float r_s = rw[s];
            acc.x = fmaf(r_s, new_v.x, acc.x);
            acc.y = fmaf(r_s, new_v.y, acc.y);
            acc.z = fmaf(r_s, new_v.z, acc.z);
            acc.w = fmaf(r_s, new_v.w, acc.w);
        }
        ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
    if (d4 < E4) {
        const float4 nw = nw4[d4];
        const float4 y = make_float4(acc.x * inv * nw.x, acc.y * inv * nw.y,
                                     acc.z * inv * nw.z, acc.w * inv * nw.w);
        yt4[d4] = y;
        if (out_f16) store_f16x4(out_f16 + (uint64_t)t * E + (uint64_t)d4 * 4u, y);
    }
}

// ---- 4. RMSNorm / LayerNorm / Clamped SqReLU ----
__global__ void rmsnorm_kernel(float* __restrict__ out,
                               const float* __restrict__ x,
                               const float* __restrict__ w,
                               uint32_t T, uint32_t D, float eps,
                               __half* __restrict__ out_f16 = nullptr) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[32];
    const float* xt = x + (uint64_t)t * D;
    float* yt = out + (uint64_t)t * D;
    // Issue #32 (voltamaxxing 2-stage FP32 RMSNorm for rows >= 256): register-cached float4 loads avoid 2nd HBM2 pass!
    if (T >= 256u && blockDim.x == 256u && (D & 3u) == 0u && D <= 3072u) {
        const uint32_t D4 = D >> 2;
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* yt4 = reinterpret_cast<float4*>(yt);
        float4 r0 = make_float4(0, 0, 0, 0), r1 = make_float4(0, 0, 0, 0), r2 = make_float4(0, 0, 0, 0);
        float ss = 0.0f;
        if (threadIdx.x < D4) {
            r0 = xt4[threadIdx.x];
            ss = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
        }
        if (threadIdx.x + 256u < D4) {
            r1 = xt4[threadIdx.x + 256u];
            ss = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, ss))));
        }
        if (threadIdx.x + 512u < D4) {
            r2 = xt4[threadIdx.x + 512u];
            ss = fmaf(r2.x, r2.x, fmaf(r2.y, r2.y, fmaf(r2.z, r2.z, fmaf(r2.w, r2.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float)D + eps);
        if (threadIdx.x < D4) {
            const float4 gw = w4[threadIdx.x];
            const float4 y = make_float4(r0.x * inv * gw.x, r0.y * inv * gw.y, r0.z * inv * gw.z, r0.w * inv * gw.w);
            yt4[threadIdx.x] = y;
            if (out_f16) store_f16x4(out_f16 + (uint64_t)t * D + (uint64_t)threadIdx.x * 4u, y);
        }
        if (threadIdx.x + 256u < D4) {
            const float4 gw = w4[threadIdx.x + 256u];
            const float4 y = make_float4(r1.x * inv * gw.x, r1.y * inv * gw.y, r1.z * inv * gw.z, r1.w * inv * gw.w);
            yt4[threadIdx.x + 256u] = y;
            if (out_f16) store_f16x4(out_f16 + (uint64_t)t * D + (uint64_t)(threadIdx.x + 256u) * 4u, y);
        }
        if (threadIdx.x + 512u < D4) {
            const float4 gw = w4[threadIdx.x + 512u];
            const float4 y = make_float4(r2.x * inv * gw.x, r2.y * inv * gw.y, r2.z * inv * gw.z, r2.w * inv * gw.w);
            yt4[threadIdx.x + 512u] = y;
            if (out_f16) store_f16x4(out_f16 + (uint64_t)t * D + (uint64_t)(threadIdx.x + 512u) * 4u, y);
        }
        return;
    }
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float yv = xt[d] * inv * w[d];
        yt[d] = yv;
        if (out_f16) out_f16[(uint64_t)t * D + d] = __float2half_rn(clamp_f16_range(yv));
    }
}

__global__ void layernorm_kernel(float* __restrict__ out,
                                 const float* __restrict__ x,
                                 const float* __restrict__ g,
                                 const float* __restrict__ b,
                                 uint32_t T, uint32_t D, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[32];
    const float* xt = x + (uint64_t)t * D;
    float* yt = out + (uint64_t)t * D;
    // Issue #184: keep each thread's strided row values in registers across mean/var/write.
    // The strided element assignment and summation order are unchanged, so mean/var and output stay bit-identical.
    if (blockDim.x == 256u && D <= 3072u) {
        float v[12];
        #pragma unroll
        for (uint32_t k = 0u; k < 12u; ++k) {
            const uint32_t d = threadIdx.x + k * 256u;
            v[k] = (d < D) ? xt[d] : 0.0f;
        }
        float s1 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 12u; ++k) {
            const uint32_t d = threadIdx.x + k * 256u;
            if (d < D) s1 += v[k];
        }
        const float mean = block_sum(s1, sh) / (float)D;
        float s2 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 12u; ++k) {
            const uint32_t d = threadIdx.x + k * 256u;
            if (d < D) {
                const float diff = v[k] - mean;
                s2 += diff * diff;
            }
        }
        const float inv = rsqrtf(block_sum(s2, sh) / (float)D + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 12u; ++k) {
            const uint32_t d = threadIdx.x + k * 256u;
            if (d < D) yt[d] = (v[k] - mean) * inv * g[d] + b[d];
        }
        return;
    }
    float s1 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, sh) / (float)D;
    float s2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = (xt[d] - mean) * inv * g[d] + b[d];
    }
}

// LayerNorm storing directly into FP16 DSA Indexer K cache at [pos0 + t, D].
// If d_pos != nullptr, reads pos0 from *d_pos (for CUDA Graph compatibility).
__global__ void layernorm_to_fp16_cache_kernel(__half* __restrict__ cache,
                                               const float* __restrict__ x,
                                               const float* __restrict__ g,
                                               const float* __restrict__ b,
                                               uint32_t T, uint32_t D, uint32_t pos0,
                                               const int32_t* __restrict__ d_pos, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    __shared__ float sh[32];
    const float* xt = x + (uint64_t)t * D;
    __half* yt = cache + (uint64_t)(base_pos + t) * D;
    float s1 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, sh) / (float)D;
    float s2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = __float2half_rn((xt[d] - mean) * inv * g[d] + b[d]);
    }
}

__global__ void sqrelu_kernel(float* __restrict__ x, uint32_t count, float clamp_scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamp_sqreluf(x[i], clamp_scale);
}

// ---- 5. V100 HBM2-saturated FP16 GEMV (for T=1 decode; T>1 uses cuBLAS Tensor Cores) ----
// W: [out_dim, in_dim] FP16 row-major, x: [T, in_dim] FP32, out: [T, out_dim] FP32.
// Grid: (ceil(out_dim / 8), T), blockDim = 128 (4 warps x 2 rows/warp).
__global__ void fp16_gemv_kernel(float* __restrict__ out,
                                 const __half* __restrict__ W,
                                 const float* __restrict__ x,
                                 uint32_t out_dim, uint32_t in_dim) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t t = blockIdx.y;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;

    const __half* w0 = W + (uint64_t)row0 * in_dim;
    const __half* w1 = has1 ? (w0 + in_dim) : w0;
    const float* xt = x + (uint64_t)t * in_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if ((in_dim & 7u) == 0u) {
        const uint32_t n8 = in_dim >> 3;
        const float4* w0_8 = reinterpret_cast<const float4*>(w0);
        const float4* w1_8 = reinterpret_cast<const float4*>(w1);
        const float4* x4 = reinterpret_cast<const float4*>(xt);
        for (uint32_t i = lane; i < n8; i += 32u) {
            const float4 xv0 = x4[2u * i];
            const float4 xv1 = x4[2u * i + 1u];

            const float4 raw0 = __ldcs(w0_8 + i);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            float2 a0 = __half22float2(h0[0]);
            float2 a1 = __half22float2(h0[1]);
            float2 a2 = __half22float2(h0[2]);
            float2 a3 = __half22float2(h0[3]);
            acc0 = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, acc0))));
            acc0 = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, acc0))));

            if (has1) {
                const float4 raw1 = __ldcs(w1_8 + i);
                const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
                float2 b0 = __half22float2(h1[0]);
                float2 b1 = __half22float2(h1[1]);
                float2 b2 = __half22float2(h1[2]);
                float2 b3 = __half22float2(h1[3]);
                acc1 = fmaf(b0.x, xv0.x, fmaf(b0.y, xv0.y, fmaf(b1.x, xv0.z, fmaf(b1.y, xv0.w, acc1))));
                acc1 = fmaf(b2.x, xv1.x, fmaf(b2.y, xv1.y, fmaf(b3.x, xv1.z, fmaf(b3.y, xv1.w, acc1))));
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float xv = xt[i];
            acc0 = fmaf(__half2float(w0[i]), xv, acc0);
            if (has1) acc1 = fmaf(__half2float(w1[i]), xv, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    if (lane == 0u) {
        out[(uint64_t)t * out_dim + row0] = acc0;
        if (has1) out[(uint64_t)t * out_dim + row0 + 1u] = acc1;
    }
}

// Batched FP16 GEMV for small decode/MTP-verify batches (Rows = 2, 3, 4):
// Loads each FP16 weight row ONCE via 128-bit float4 and reuses it across all Rows tokens.
// Eliminates f32_to_f16 conversion, 16x16 WMMA zero-padding, and cuBLAS splitKreduce!
// Grid: (ceil(out_dim / 8), 1), blockDim = 128 (4 warps x 2 rows/warp).
template <int Rows>
__global__ void fp16_gemv_batch_kernel(float* __restrict__ out,
                                       const __half* __restrict__ W,
                                       const float* __restrict__ x,
                                       uint32_t out_dim, uint32_t in_dim) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;

    const __half* w0 = W + (uint64_t)row0 * in_dim;
    const __half* w1 = has1 ? (w0 + in_dim) : w0;

    float acc0[Rows];
    float acc1[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    if ((in_dim & 7u) == 0u) {
        const uint32_t n8 = in_dim >> 3;
        const float4* w0_8 = reinterpret_cast<const float4*>(w0);
        const float4* w1_8 = reinterpret_cast<const float4*>(w1);
        for (uint32_t i = lane; i < n8; i += 32u) {
            const float4 raw0 = __ldcs(w0_8 + i);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const float2 a0 = __half22float2(h0[0]);
            const float2 a1 = __half22float2(h0[1]);
            const float2 a2 = __half22float2(h0[2]);
            const float2 a3 = __half22float2(h0[3]);

            float2 b0, b1, b2, b3;
            if (has1) {
                const float4 raw1 = __ldcs(w1_8 + i);
                const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
                b0 = __half22float2(h1[0]);
                b1 = __half22float2(h1[1]);
                b2 = __half22float2(h1[2]);
                b3 = __half22float2(h1[3]);
            }

            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (uint64_t)r * in_dim);
                const float4 xv0 = __ldg(x4 + 2u * i);
                const float4 xv1 = __ldg(x4 + 2u * i + 1u);
                acc0[r] = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, acc0[r]))));
                acc0[r] = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, acc0[r]))));
                if (has1) {
                    acc1[r] = fmaf(b0.x, xv0.x, fmaf(b0.y, xv0.y, fmaf(b1.x, xv0.z, fmaf(b1.y, xv0.w, acc1[r]))));
                    acc1[r] = fmaf(b2.x, xv1.x, fmaf(b2.y, xv1.y, fmaf(b3.x, xv1.z, fmaf(b3.y, xv1.w, acc1[r]))));
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float fw0 = __half2float(__ldg(w0 + i));
            const float fw1 = has1 ? __half2float(__ldg(w1 + i)) : 0.0f;
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float xv = __ldg(x + (uint64_t)r * in_dim + i);
                acc0[r] = fmaf(fw0, xv, acc0[r]);
                if (has1) acc1[r] = fmaf(fw1, xv, acc1[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc0[r] = warp_sum(acc0[r]);
        if (has1) acc1[r] = warp_sum(acc1[r]);
        if (lane == 0u) {
            out[(uint64_t)r * out_dim + row0] = acc0[r];
            if (has1) out[(uint64_t)r * out_dim + row0 + 1u] = acc1[r];
        }
    }
}

// One output row per warp (4 rows/block instead of 8): halves per-thread accumulators (Rows vs
// 2*Rows) and doubles the block grid, lifting occupancy on small/medium decode GEMV shapes whose
// grid otherwise leaves V100 SMs under-filled. Same per-row FMA order as fp16_gemv_batch_kernel
// (bit-identical for the count-gated small-shape path).
template <int Rows>
__global__ void fp16_gemv_batch_1r_kernel(float* __restrict__ out,
                                          const __half* __restrict__ W,
                                          const float* __restrict__ x,
                                          uint32_t out_dim, uint32_t in_dim) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    const __half* w = W + (uint64_t)row * in_dim;
    float acc[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    if ((in_dim & 7u) == 0u) {
        const uint32_t n8 = in_dim >> 3;
        const float4* w8 = reinterpret_cast<const float4*>(w);
        for (uint32_t i = lane; i < n8; i += 32u) {
            const float4 raw0 = __ldg(w8 + i);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const float2 a0 = __half22float2(h0[0]);
            const float2 a1 = __half22float2(h0[1]);
            const float2 a2 = __half22float2(h0[2]);
            const float2 a3 = __half22float2(h0[3]);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (uint64_t)r * in_dim);
                const float4 xv0 = __ldg(x4 + 2u * i);
                const float4 xv1 = __ldg(x4 + 2u * i + 1u);
                acc[r] = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, acc[r]))));
                acc[r] = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, acc[r]))));
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float fw = __half2float(__ldg(w + i));
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                acc[r] = fmaf(fw, __ldg(x + (uint64_t)r * in_dim + i), acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = warp_sum(acc[r]);
        if (lane == 0u) out[(uint64_t)r * out_dim + row] = acc[r];
    }
}

// Horizontal Fused Multi-Output FP16 GEMV for T <= 4 (Issue #46):
// Fuses NM projections sharing the exact same input x into 1 single kernel launch (zero extra VRAM, zero weight copy!).
template <int NM>
struct FusedGemvSpec {
    const __half* W[NM];
    float* out[NM];
    uint32_t out_dim[NM];
    uint32_t blk_end[NM]; // prefix sum of ceil(out_dim[m] / 8)
};

template <int Rows, int NM>
__global__ void fp16_gemv_batch_fused_kernel(FusedGemvSpec<NM> spec,
                                             const float* __restrict__ x,
                                             uint32_t in_dim) {
    uint32_t bx = blockIdx.x;
    int m = 0;
    uint32_t prev = 0u;
    #pragma unroll
    for (int i = 0; i < NM; ++i) {
        if (bx < spec.blk_end[i]) { m = i; break; }
        prev = spec.blk_end[i];
    }
    const uint32_t local_bx = bx - prev;
    const uint32_t out_dim = spec.out_dim[m];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (local_bx * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;

    const __half* w0 = spec.W[m] + (uint64_t)row0 * in_dim;
    const __half* w1 = has1 ? (w0 + in_dim) : w0;
    float* out = spec.out[m];

    float acc0[Rows];
    float acc1[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    const uint32_t n8 = in_dim >> 3;
    const float4* w0_8 = reinterpret_cast<const float4*>(w0);
    const float4* w1_8 = reinterpret_cast<const float4*>(w1);
    for (uint32_t i = lane; i < n8; i += 32u) {
        const float4 raw0 = __ldcs(w0_8 + i);
        const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
        const float2 a0 = __half22float2(h0[0]), a1 = __half22float2(h0[1]);
        const float2 a2 = __half22float2(h0[2]), a3 = __half22float2(h0[3]);
        float2 b0, b1, b2, b3;
        if (has1) {
            const float4 raw1 = __ldcs(w1_8 + i);
            const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
            b0 = __half22float2(h1[0]); b1 = __half22float2(h1[1]);
            b2 = __half22float2(h1[2]); b3 = __half22float2(h1[3]);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float4* x4 = reinterpret_cast<const float4*>(x + (uint64_t)r * in_dim);
            const float4 xv0 = __ldg(x4 + 2u * i);
            const float4 xv1 = __ldg(x4 + 2u * i + 1u);
            acc0[r] = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, acc0[r]))));
            acc0[r] = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, acc0[r]))));
            if (has1) {
                acc1[r] = fmaf(b0.x, xv0.x, fmaf(b0.y, xv0.y, fmaf(b1.x, xv0.z, fmaf(b1.y, xv0.w, acc1[r]))));
                acc1[r] = fmaf(b2.x, xv1.x, fmaf(b2.y, xv1.y, fmaf(b3.x, xv1.z, fmaf(b3.y, xv1.w, acc1[r]))));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc0[r] = warp_sum(acc0[r]);
        if (has1) acc1[r] = warp_sum(acc1[r]);
        if (lane == 0u) {
            out[(uint64_t)r * out_dim + row0] = acc0[r];
            if (has1) out[(uint64_t)r * out_dim + row0 + 1u] = acc1[r];
        }
    }
}

// One output row per warp variant of the horizontal fused GEMV (doubles block grid, halves
// per-thread accumulators; bit-identical math for small row-count specs like gate+down_proj).
template <int Rows, int NM>
__global__ void fp16_gemv_batch_fused_1r_kernel(FusedGemvSpec<NM> spec,
                                                const float* __restrict__ x,
                                                uint32_t in_dim) {
    uint32_t bx = blockIdx.x;
    int m = 0;
    uint32_t prev = 0u;
    #pragma unroll
    for (int i = 0; i < NM; ++i) {
        const uint32_t nb4 = (spec.out_dim[i] + 3u) / 4u;
        if (bx < prev + nb4) { m = i; break; }
        prev += nb4;
    }
    const uint32_t local_bx = bx - prev;
    const uint32_t out_dim = spec.out_dim[m];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = local_bx * 4u + warp;
    if (row >= out_dim) return;
    const __half* w = spec.W[m] + (uint64_t)row * in_dim;
    float acc[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    if ((in_dim & 7u) == 0u) {
        const uint32_t n8 = in_dim >> 3;
        const float4* w8 = reinterpret_cast<const float4*>(w);
        for (uint32_t i = lane; i < n8; i += 32u) {
            const float4 raw0 = __ldg(w8 + i);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const float2 a0 = __half22float2(h0[0]);
            const float2 a1 = __half22float2(h0[1]);
            const float2 a2 = __half22float2(h0[2]);
            const float2 a3 = __half22float2(h0[3]);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (uint64_t)r * in_dim);
                const float4 xv0 = __ldg(x4 + 2u * i);
                const float4 xv1 = __ldg(x4 + 2u * i + 1u);
                acc[r] = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, acc[r]))));
                acc[r] = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, acc[r]))));
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float fw = __half2float(__ldg(w + i));
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                acc[r] = fmaf(fw, __ldg(x + (uint64_t)r * in_dim + i), acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = warp_sum(acc[r]);
        if (lane == 0u) spec.out[m][(uint64_t)r * out_dim + row] = acc[r];
    }
}

// Per-row symmetric INT8 quantization of FP16 LMHead for MTP Draft (Issue #46, 2x less HBM2 traffic, 100% lossless via FP16 Verify!)
__global__ void fp16_to_int8_rowwise_kernel(int8_t* __restrict__ dst_q,
                                            float* __restrict__ dst_scale,
                                            const __half* __restrict__ src,
                                            uint32_t out_dim, uint32_t in_dim) {
    const uint32_t row = blockIdx.x;
    if (row >= out_dim) return;
    const uint32_t tid = threadIdx.x;
    const __half* rptr = src + (uint64_t)row * in_dim;
    float mx = 0.0f;
    for (uint32_t i = tid; i < in_dim; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(__half2float(rptr[i])));
    }
    __shared__ float sh[8];
    // block max
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) sh[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sh[w]);
        sh[0] = (m > 1e-8f) ? (m / 127.0f) : 1.0f;
        dst_scale[row] = sh[0];
    }
    __syncthreads();
    const float inv = 1.0f / sh[0];
    int8_t* dptr = dst_q + (uint64_t)row * in_dim;
    for (uint32_t i = tid; i < in_dim; i += blockDim.x) {
        float v = rintf(__half2float(rptr[i]) * inv);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        dptr[i] = (int8_t)(int)v;
    }
}

// Fast T=1 INT8 GEMV (128-bit int4 loads = 16 weights/load -> 2x faster MTP Draft LMHead!)
__global__ void int8_gemv_kernel(float* __restrict__ out,
                                 const int8_t* __restrict__ W,
                                 const float* __restrict__ scales,
                                 const float* __restrict__ x,
                                 uint32_t out_dim, uint32_t in_dim) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;

    const int4* w0_16 = reinterpret_cast<const int4*>(W + (uint64_t)row0 * in_dim);
    const int4* w1_16 = has1 ? reinterpret_cast<const int4*>(W + (uint64_t)(row0 + 1u) * in_dim) : w0_16;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t n16 = in_dim >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t i = lane; i < n16; i += 32u) {
        const float4 xv0 = __ldg(x4 + 4u * i + 0u);
        const float4 xv1 = __ldg(x4 + 4u * i + 1u);
        const float4 xv2 = __ldg(x4 + 4u * i + 2u);
        const float4 xv3 = __ldg(x4 + 4u * i + 3u);
        auto dot16 = [&](int4 q) -> float {
            const int8_t* b = reinterpret_cast<const int8_t*>(&q);
            float s = 0.0f;
            s = fmaf((float)b[0], xv0.x, fmaf((float)b[1], xv0.y, fmaf((float)b[2], xv0.z, fmaf((float)b[3], xv0.w, s))));
            s = fmaf((float)b[4], xv1.x, fmaf((float)b[5], xv1.y, fmaf((float)b[6], xv1.z, fmaf((float)b[7], xv1.w, s))));
            s = fmaf((float)b[8], xv2.x, fmaf((float)b[9], xv2.y, fmaf((float)b[10], xv2.z, fmaf((float)b[11], xv2.w, s))));
            s = fmaf((float)b[12], xv3.x, fmaf((float)b[13], xv3.y, fmaf((float)b[14], xv3.z, fmaf((float)b[15], xv3.w, s))));
            return s;
        };
        acc0 += dot16(__ldcs(w0_16 + i));
        if (has1) acc1 += dot16(__ldcs(w1_16 + i));
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    if (lane == 0u) {
        out[row0] = acc0 * __ldg(scales + row0);
        if (has1) out[row0 + 1u] = acc1 * __ldg(scales + row0 + 1u);
    }
}

// Batched (T=2..4) INT8 per-row GEMV using the same rowwise-quantized LM head as the MTP draft.
// Opt-in approximate verify path (two FP16 weights rows -> int4 loads, weights read once per verify).
template <int Rows>
__global__ void int8_gemv_batch_kernel(float* __restrict__ out,
                                       const int8_t* __restrict__ W,
                                       const float* __restrict__ scales,
                                       const float* __restrict__ x,
                                       uint32_t out_dim, uint32_t in_dim) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;
    const int4* w0_16 = reinterpret_cast<const int4*>(W + (uint64_t)row0 * in_dim);
    const int4* w1_16 = has1 ? reinterpret_cast<const int4*>(W + (uint64_t)(row0 + 1u) * in_dim) : w0_16;
    const uint32_t n16 = in_dim >> 4;
    float acc0[Rows], acc1[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint32_t i = lane; i < n16; i += 32u) {
        const int4 q0 = __ldg(w0_16 + i);
        const int4 q1 = has1 ? __ldg(w1_16 + i) : q0;
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float4* x4 = reinterpret_cast<const float4*>(x + (uint64_t)r * in_dim);
            const float4 xv0 = __ldg(x4 + 4u * i + 0u);
            const float4 xv1 = __ldg(x4 + 4u * i + 1u);
            const float4 xv2 = __ldg(x4 + 4u * i + 2u);
            const float4 xv3 = __ldg(x4 + 4u * i + 3u);
            auto dot16 = [&](int4 q) -> float {
                const int8_t* b = reinterpret_cast<const int8_t*>(&q);
                float s = 0.0f;
                s = fmaf((float)b[0], xv0.x, fmaf((float)b[1], xv0.y, fmaf((float)b[2], xv0.z, fmaf((float)b[3], xv0.w, s))));
                s = fmaf((float)b[4], xv1.x, fmaf((float)b[5], xv1.y, fmaf((float)b[6], xv1.z, fmaf((float)b[7], xv1.w, s))));
                s = fmaf((float)b[8], xv2.x, fmaf((float)b[9], xv2.y, fmaf((float)b[10], xv2.z, fmaf((float)b[11], xv2.w, s))));
                s = fmaf((float)b[12], xv3.x, fmaf((float)b[13], xv3.y, fmaf((float)b[14], xv3.z, fmaf((float)b[15], xv3.w, s))));
                return s;
            };
            acc0[r] += dot16(q0);
            if (has1) acc1[r] += dot16(q1);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc0[r] = warp_sum(acc0[r]);
        if (has1) acc1[r] = warp_sum(acc1[r]);
        if (lane == 0u) {
            out[(uint64_t)r * out_dim + row0] = acc0[r] * __ldg(scales + row0);
            if (has1) out[(uint64_t)r * out_dim + row0 + 1u] = acc1[r] * __ldg(scales + row0 + 1u);
        }
    }
}

// 2D-parallel Conv1d + SiLU for Prefill (T >= 64, snap_hist == nullptr):
// Grid: (ceil(C / 256), ceil(T / 64)), blockDim = 256 -> saturates all 80 SMs on V100!
// Bit-exact with conv1d_silu_kernel; blockIdx.y == last_chunk updates hist[0..ht-1].
__global__ void conv1d_silu_2d_kernel(float* __restrict__ out,
                                      float* __restrict__ hist,
                                      const float* __restrict__ x,
                                      const float* __restrict__ cw,
                                      uint32_t T, uint32_t C, uint32_t K,
                                      uint32_t x_stride = 0u, uint32_t x_col_off = 0u) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t xs = (x_stride > 0u) ? x_stride : C;
    const uint32_t xc = x_col_off + c;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    const uint32_t t0 = blockIdx.y * 64u;
    if (t0 >= T) return;
    const uint32_t t1 = (t0 + 64u < T) ? (t0 + 64u) : T;

    const float* wc = cw + (uint64_t)c * K;
    if (K == 4u) {
        const int32_t st0 = (int32_t)t0 - 3;
        const int32_t st1 = (int32_t)t0 - 2;
        const int32_t st2 = (int32_t)t0 - 1;
        float h0 = (st0 < 0) ? hist[(uint64_t)t0 * C + c] : x[(uint64_t)st0 * xs + xc];
        float h1 = (st1 < 0) ? hist[(uint64_t)(t0 + 1u) * C + c] : x[(uint64_t)st1 * xs + xc];
        float h2 = (st2 < 0) ? hist[(uint64_t)(t0 + 2u) * C + c] : x[(uint64_t)st2 * xs + xc];
        const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
        for (uint32_t t = t0; t < t1; ++t) {
            const float cur = x[(uint64_t)t * xs + xc];
            float acc = 0.0f;
            acc += h0 * w0;
            acc += h1 * w1;
            acc += h2 * w2;
            acc += cur * w3;
            out[(uint64_t)t * C + c] = siluf(acc);
            h0 = h1; h1 = h2; h2 = cur;
        }
        if (t1 == T) {
            hist[(uint64_t)0 * C + c] = h0;
            hist[(uint64_t)1 * C + c] = h1;
            hist[(uint64_t)2 * C + c] = h2;
        }
        return;
    }
    float hbuf[8];
    for (uint32_t j = 0; j < ht; ++j) {
        int32_t src_t = (int32_t)t0 - (int32_t)(ht - j);
        if (src_t < 0) {
            hbuf[j] = hist[(uint64_t)(ht + src_t) * C + c];
        } else {
            hbuf[j] = x[(uint64_t)src_t * xs + xc];
        }
    }
    float wreg[8];
    for (uint32_t j = 0; j < K; ++j) wreg[j] = __ldg(wc + j);

    for (uint32_t t = t0; t < t1; ++t) {
        const float cur = x[(uint64_t)t * xs + xc];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; ++j) acc += hbuf[j] * wreg[j];
        acc += cur * wreg[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; ++j) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
    }
    if (t1 == T) {
        for (uint32_t j = 0; j < ht; ++j) hist[(uint64_t)j * C + c] = hbuf[j];
    }
}

__global__ void gdp_unpack_gdb_kernel(float* __restrict__ d_gate,
                                      float* __restrict__ d_dec,
                                      float* __restrict__ d_beta,
                                      const float* __restrict__ fused,
                                      uint32_t T, uint32_t stride,
                                      uint32_t gate_off, uint32_t v_dim,
                                      uint32_t dec_dim, uint32_t beta_dim) {
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = v_dim + dec_dim + beta_dim;
    if (t >= T || i >= tot) return;
    const float v = fused[(uint64_t)t * stride + gate_off + i];
    if (i < v_dim) {
        d_gate[(uint64_t)t * v_dim + i] = v;
    } else if (i < v_dim + dec_dim) {
        d_dec[(uint64_t)t * dec_dim + (i - v_dim)] = v;
    } else {
        d_beta[(uint64_t)t * beta_dim + (i - v_dim - dec_dim)] = v;
    }
}

// ---- 6. Gated DeltaProduct (GDP) ----
// If snap_hist != nullptr (size [T, ht, C]), saves post-step history at each t for MTP rollback.
__global__ void conv1d_silu_kernel(float* __restrict__ out,
                                   float* __restrict__ hist,
                                   const float* __restrict__ x,
                                   const float* __restrict__ cw,
                                   uint32_t T, uint32_t C, uint32_t K,
                                   float* __restrict__ snap_hist = nullptr,
                                   uint64_t snap_t_stride = 0) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; ++j) hbuf[j] = hist[(uint64_t)j * C + c];
    const float* wc = cw + (uint64_t)c * K;
    for (uint32_t t = 0; t < T; ++t) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; ++j) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; ++j) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (snap_hist && t + 1u < T) {
            float* sh_t = snap_hist + (uint64_t)t * (snap_t_stride ? snap_t_stride : (uint64_t)ht * C);
            for (uint32_t j = 0; j < ht; ++j) sh_t[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; ++j) hist[(uint64_t)j * C + c] = hbuf[j];
}

// Fused Q/K/V Conv1d + SiLU for Decode/MTP (1 launch instead of 3, skips dead t==T-1 snapshot write!)
// Grid: (ceil((Cq + Ck + Cv) / 256)), blockDim = 256 (Cq=3072, Ck=9216, Cv=4608 are multiples of 256 -> 0 divergence!)
__global__ void conv1d_silu_qkv_kernel(
    float* __restrict__ out_q, float* __restrict__ hist_q, const float* __restrict__ x_q, const float* __restrict__ cw_q, float* __restrict__ snap_q, uint32_t Cq,
    float* __restrict__ out_k, float* __restrict__ hist_k, const float* __restrict__ x_k, const float* __restrict__ cw_k, float* __restrict__ snap_k, uint32_t Ck,
    float* __restrict__ out_v, float* __restrict__ hist_v, const float* __restrict__ x_v, const float* __restrict__ cw_v, float* __restrict__ snap_v, uint32_t Cv,
    uint32_t T, uint32_t K, uint64_t snap_t_stride = 0) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    float *out, *hist, *snap_hist;
    const float *x, *cw;
    uint32_t c, C;
    if (g < Cq) {
        c = g; C = Cq; out = out_q; hist = hist_q; x = x_q; cw = cw_q; snap_hist = snap_q;
    } else if (g < Cq + Ck) {
        c = g - Cq; C = Ck; out = out_k; hist = hist_k; x = x_k; cw = cw_k; snap_hist = snap_k;
    } else if (g < Cq + Ck + Cv) {
        c = g - Cq - Ck; C = Cv; out = out_v; hist = hist_v; x = x_v; cw = cw_v; snap_hist = snap_v;
    } else {
        return;
    }
    const float* wc = cw + (uint64_t)c * K;
    if (K == 4u) {
        const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
        float h0 = hist[(uint64_t)0 * C + c];
        float h1 = hist[(uint64_t)1 * C + c];
        float h2 = hist[(uint64_t)2 * C + c];
        for (uint32_t t = 0; t < T; ++t) {
            const float cur = x[(uint64_t)t * C + c];
            float acc = 0.0f;
            acc = fmaf(h0, w0, acc);
            acc = fmaf(h1, w1, acc);
            acc = fmaf(h2, w2, acc);
            acc = fmaf(cur, w3, acc);
            out[(uint64_t)t * C + c] = siluf(acc);
            h0 = h1; h1 = h2; h2 = cur;
            if (snap_hist && t + 1u < T) {
                float* sh_t = snap_hist + (uint64_t)t * (snap_t_stride ? snap_t_stride : 3u * C);
                sh_t[(uint64_t)0 * C + c] = h0;
                sh_t[(uint64_t)1 * C + c] = h1;
                sh_t[(uint64_t)2 * C + c] = h2;
            }
        }
        hist[(uint64_t)0 * C + c] = h0;
        hist[(uint64_t)1 * C + c] = h1;
        hist[(uint64_t)2 * C + c] = h2;
        return;
    }
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; ++j) hbuf[j] = hist[(uint64_t)j * C + c];
    for (uint32_t t = 0; t < T; ++t) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; ++j) acc = fmaf(hbuf[j], wc[j], acc);
        acc = fmaf(cur, wc[ht], acc);
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; ++j) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (snap_hist && t + 1u < T) {
            float* sh_t = snap_hist + (uint64_t)t * (snap_t_stride ? snap_t_stride : (uint64_t)ht * C);
            for (uint32_t j = 0; j < ht; ++j) sh_t[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; ++j) hist[(uint64_t)j * C + c] = hbuf[j];
}

// If snap_S != nullptr (size [T, v_heads, qk_d, v_d]), saves post-step S at each t for MTP rollback.
__global__ void gdp_scan_kernel(float* __restrict__ o_out,
                                float* __restrict__ S_buf,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ dec_raw,
                                const float* __restrict__ beta_raw,
                                const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias,
                                uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                                uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb,
                                float* __restrict__ snap_S = nullptr,
                                uint64_t snap_t_stride = 0) {
    const uint32_t hv = blockIdx.x;
    const uint32_t dv = threadIdx.x;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf((float)qk_d);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    const uint64_t S_layer_el = (uint64_t)v_heads * qk_d * v_d;
    float* Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[128];
    for (uint32_t dk = 0; dk < qk_d; ++dk) s_col[dk] = Sh[(uint64_t)dk * v_d + dv];

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[8];

    for (uint32_t t = 0; t < T; ++t) {
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        for (uint32_t dk = 0; dk < qk_d; ++dk) s_col[dk] *= alpha;

        for (uint32_t step = 0; step < nh; ++step) {
            const float* kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            float kn2 = 0.0f;
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
                float kv = kt[dk];
                k_sh[dk] = kv;
                kn2 += kv * kv;
            }
            const float kinv = rsqrtf(block_sum(kn2, red) + 1e-6f);
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) k_sh[dk] *= kinv;
            __syncthreads();

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk = 0.0f;
            for (uint32_t dk = 0; dk < qk_d; ++dk) sk += s_col[dk] * k_sh[dk];
            const float delta = beta * (vt - sk);
            for (uint32_t dk = 0; dk < qk_d; ++dk) s_col[dk] += k_sh[dk] * delta;
            __syncthreads();
        }

        const float* qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        float qn2 = 0.0f;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
            float qv = qt[dk];
            q_sh[dk] = qv;
            qn2 += qv * qv;
        }
        const float qinv = rsqrtf(block_sum(qn2, red) + 1e-6f) * q_scale;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) q_sh[dk] *= qinv;
        __syncthreads();

        float acc = 0.0f;
        for (uint32_t dk = 0; dk < qk_d; ++dk) acc += s_col[dk] * q_sh[dk];
        o_out[(uint64_t)t * v_dim + (uint64_t)hv * v_d + dv] = acc;

        if (snap_S && t + 1u < T) {
            float* dst_t = snap_S + (uint64_t)t * (snap_t_stride ? snap_t_stride : S_layer_el) + (uint64_t)hv * qk_d * v_d;
            for (uint32_t dk = 0; dk < qk_d; ++dk) dst_t[(uint64_t)dk * v_d + dv] = s_col[dk];
        }
        __syncthreads();
    }

    for (uint32_t dk = 0; dk < qk_d; ++dk) Sh[(uint64_t)dk * v_d + dv] = s_col[dk];
}

// Column-split warp GDP scan (V100 2-thread/col + 4-way unroll, bit-exact FP32):
// COLS columns per block (2 lane threads/column: dk 0..63 and 64..127).
// COLS=8 (default): grid (v_heads=24, 8) = 192 blocks, blockDim = 16 (32B row = one DRAM sector).
// COLS=16:          grid (v_heads=24, 4) = 96 blocks, blockDim = 32 (legacy path).
// COLS=4:           grid (v_heads=24, 16) = 384 blocks, blockDim = 8 (slower; A/B only).
// The 32-lane K/Q norm reduction tree is reproduced exactly with fewer active lanes so the
// per-column FP32 state update (and every stored value) is bit-identical to the legacy layout.
// HAS_SNAP=false compiles out the MTP rollback state snapshots (avoids local-stack spill).
template <uint32_t COLS, bool SCALE>
__device__ __forceinline__ void gdp_cols_load_norm(float* __restrict__ sh,
                                                   const float* __restrict__ src,
                                                   uint32_t lane, uint32_t mask,
                                                   float post_scale) {
    if constexpr (COLS == 16u) {
        float v = 0.0f;
        for (uint32_t dk = lane; dk < 128u; dk += 32u) {
            float x = src[dk];
            sh[dk] = x;
            v = fmaf(x, x, v);
        }
        float s = warp_sum(v);
        s = __shfl_sync(mask, s, 0);
        const float inv = SCALE ? (rsqrtf(s + 1e-6f) * post_scale) : rsqrtf(s + 1e-6f);
        for (uint32_t dk = lane; dk < 128u; dk += 32u) sh[dk] *= inv;
    } else if constexpr (COLS == 8u) {
        const uint32_t i = lane; // 0..15: emulates legacy lanes i and i+16
        float vals[8];
        float pa = 0.0f, pb = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t dk = i + j * 32u;
            vals[j] = src[dk];
            pa = fmaf(vals[j], vals[j], pa);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t dk = i + 16u + j * 32u;
            vals[4u + j] = src[dk];
            pb = fmaf(vals[4u + j], vals[4u + j], pb);
        }
        float s = pa + pb; // legacy shfl_down(16): p_i + p_{i+16}
        #pragma unroll
        for (uint32_t off = 8u; off > 0u; off >>= 1) s += __shfl_down_sync(mask, s, off);
        s = __shfl_sync(mask, s, 0);
        const float inv = SCALE ? (rsqrtf(s + 1e-6f) * post_scale) : rsqrtf(s + 1e-6f);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) sh[i + j * 32u] = vals[j] * inv;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) sh[i + 16u + j * 32u] = vals[4u + j] * inv;
    } else { // COLS == 4: 8 active lanes, each emulates legacy lanes i, i+8, i+16, i+24
        const uint32_t i = lane; // 0..7
        float vals[16];
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t base[4] = {0u, 16u, 8u, 24u};
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t dk = i + base[g] + j * 32u;
                vals[g * 4u + j] = src[dk];
                p[g] = fmaf(vals[g * 4u + j], vals[g * 4u + j], p[g]);
            }
        }
        const float q0 = p[0] + p[1];
        const float q1 = p[2] + p[3];
        float s = q0 + q1; // legacy shfl_down(16) then shfl_down(8)
        #pragma unroll
        for (uint32_t off = 4u; off > 0u; off >>= 1) s += __shfl_down_sync(mask, s, off);
        s = __shfl_sync(mask, s, 0);
        const float inv = SCALE ? (rsqrtf(s + 1e-6f) * post_scale) : rsqrtf(s + 1e-6f);
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                sh[i + base[g] + j * 32u] = vals[g * 4u + j] * inv;
            }
        }
    }
}

template <uint32_t COLS, bool HAS_SNAP>
__global__ void __launch_bounds__(32, 4)
gdp_scan_cols_kernel_t(float* __restrict__ o_out,
                       float* __restrict__ S_buf,
                       const float* __restrict__ q,
                       const float* __restrict__ k,
                       const float* __restrict__ v,
                       const float* __restrict__ dec_raw,
                       const float* __restrict__ beta_raw,
                       const float* __restrict__ a_log,
                       const float* __restrict__ dt_bias,
                       uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                       uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb,
                       float* __restrict__ snap_S = nullptr,
                       uint64_t snap_t_stride = 0) {
    constexpr uint32_t kBlockThreads = 2u * COLS;
    constexpr uint32_t kMask = (kBlockThreads == 32u) ? 0xffffffffu : ((1u << kBlockThreads) - 1u);
    const uint32_t hv = blockIdx.x;
    const uint32_t lane = threadIdx.x;        // 0..2*COLS-1
    const uint32_t col_in_blk = lane >> 1;    // 0..COLS-1
    const uint32_t half_dk = lane & 1u;       // 0: dk=0..63, 1: dk=64..127
    const uint32_t dv = blockIdx.y * COLS + col_in_blk;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf((float)qk_d);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const uint32_t dk0 = half_dk * 64u;
    const uint64_t S_layer_el = (uint64_t)v_heads * qk_d * v_d;

    float* Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[64];
    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) s_col[i] = Sh[(uint64_t)(dk0 + i) * v_d + dv];

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];

    for (uint32_t t = 0; t < T; ++t) {
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        #pragma unroll
        for (uint32_t i = 0; i < 64u; ++i) s_col[i] *= alpha;

        for (uint32_t step = 0; step < nh; ++step) {
            const float* kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            gdp_cols_load_norm<COLS, false>(k_sh, kt, lane, kMask, 1.0f);
            __syncwarp(kMask);

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 64u; i += 4u) {
                sk0 = fmaf(s_col[i + 0], k_sh[dk0 + i + 0], sk0);
                sk1 = fmaf(s_col[i + 1], k_sh[dk0 + i + 1], sk1);
                sk2 = fmaf(s_col[i + 2], k_sh[dk0 + i + 2], sk2);
                sk3 = fmaf(s_col[i + 3], k_sh[dk0 + i + 3], sk3);
            }
            float sk = (sk0 + sk1) + (sk2 + sk3);
            sk += __shfl_xor_sync(kMask, sk, 1);

            const float delta = beta * (vt - sk);
            #pragma unroll
            for (uint32_t i = 0; i < 64u; ++i) s_col[i] = fmaf(k_sh[dk0 + i], delta, s_col[i]);
            __syncwarp(kMask);
        }

        const float* qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        gdp_cols_load_norm<COLS, true>(q_sh, qt, lane, kMask, q_scale);
        __syncwarp(kMask);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 64u; i += 4u) {
            a0 = fmaf(s_col[i + 0], q_sh[dk0 + i + 0], a0);
            a1 = fmaf(s_col[i + 1], q_sh[dk0 + i + 1], a1);
            a2 = fmaf(s_col[i + 2], q_sh[dk0 + i + 2], a2);
            a3 = fmaf(s_col[i + 3], q_sh[dk0 + i + 3], a3);
        }
        float acc = (a0 + a1) + (a2 + a3);
        acc += __shfl_xor_sync(kMask, acc, 1);
        if (half_dk == 0u) o_out[(uint64_t)t * v_dim + (uint64_t)hv * v_d + dv] = acc;
        if constexpr (HAS_SNAP) {
            if (snap_S && t + 1u < T) {
                const uint64_t base_t = (uint64_t)t * (snap_t_stride ? snap_t_stride : S_layer_el);
                float* dst = snap_S + base_t + (uint64_t)hv * qk_d * v_d;
                #pragma unroll
                for (uint32_t i = 0; i < 64u; ++i) dst[(uint64_t)(dk0 + i) * v_d + dv] = s_col[i];
            }
        }
        __syncwarp(kMask);
    }

    #pragma unroll
    for (uint32_t i = 0; i < 64u; ++i) Sh[(uint64_t)(dk0 + i) * v_d + dv] = s_col[i];
}

inline int gdp_scan_cols_env_cols() {
    const char* e = std::getenv("STRATA_GDP_SCAN_COLS");
    if (!e || !*e) return 8;
    const int v = std::atoi(e);
    if (v == 4 || v == 8 || v == 16) return v;
    return 8;
}

inline void launch_gdp_scan_cols(float* o_out, float* S_buf, const float* q, const float* k,
                                 const float* v, const float* dec_raw, const float* beta_raw,
                                 const float* a_log, const float* dt_bias,
                                 uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                                 uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb,
                                 float* snap_S, uint64_t snap_t_stride, cudaStream_t stream) {
    const bool has_snap = (snap_S != nullptr);
    if (v_d == 64u && qk_d == 128u) {
        const int cols = gdp_scan_cols_env_cols();
        if (cols == 8) {
            if (has_snap)
                gdp_scan_cols_kernel_t<8, true><<<dim3(v_heads, 8u), 16u, 0, stream>>>(
                    o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
                    qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
            else
                gdp_scan_cols_kernel_t<8, false><<<dim3(v_heads, 8u), 16u, 0, stream>>>(
                    o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
                    qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
            return;
        }
        if (cols == 4) {
            if (has_snap)
                gdp_scan_cols_kernel_t<4, true><<<dim3(v_heads, 16u), 8u, 0, stream>>>(
                    o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
                    qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
            else
                gdp_scan_cols_kernel_t<4, false><<<dim3(v_heads, 16u), 8u, 0, stream>>>(
                    o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
                    qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
            return;
        }
    }
    if (has_snap)
        gdp_scan_cols_kernel_t<16, true><<<dim3(v_heads, 4u), 32u, 0, stream>>>(
            o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
            qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
    else
        gdp_scan_cols_kernel_t<16, false><<<dim3(v_heads, 4u), 32u, 0, stream>>>(
            o_out, S_buf, q, k, v, dec_raw, beta_raw, a_log, dt_bias, T, qk_heads, v_heads,
            qk_d, v_d, nh, decay_lb, snap_S, snap_t_stride);
}

// Chunkwise WY FP16 Tensor Core GDP Prefill kernel for V100 (sm_70) (Issue #24):
// Batched GDP rollback: copy snapshot[snap_idx] -> live state for every GDP layer of one GPU stage
// in a single launch (replaces 4*N_layers tiny cudaMemcpyAsync calls + per-layer cudaSetDevice!).
struct GdpSnapRestoreArgs {
    const float* src_S[32];
    float* dst_S[32];
    const float* src_q[32];
    float* dst_q[32];
    const float* src_k[32];
    float* dst_k[32];
    const float* src_v[32];
    float* dst_v[32];
    uint32_t n_layers;
    uint32_t s_el;
    uint32_t q_el;
    uint32_t k_el;
    uint32_t v_el;
    uint32_t snap_idx;
};

__global__ void gdp_snap_restore_kernel(GdpSnapRestoreArgs a) {
    constexpr uint32_t kChunks = 64u;
    const uint32_t layer = blockIdx.x / kChunks;
    const uint32_t chunk = blockIdx.x % kChunks;
    if (layer >= a.n_layers) return;
    const uint32_t tid = chunk * blockDim.x + threadIdx.x;
    const uint32_t stride = kChunks * blockDim.x;
    const float* ss = a.src_S[layer] + (uint64_t)a.snap_idx * (uint64_t)a.s_el;
    float* ds = a.dst_S[layer];
    for (uint32_t i = tid; i < a.s_el; i += stride) ds[i] = ss[i];
    const float* sq = a.src_q[layer] + (uint64_t)a.snap_idx * (uint64_t)a.q_el;
    float* dq = a.dst_q[layer];
    for (uint32_t i = tid; i < a.q_el; i += stride) dq[i] = sq[i];
    const float* sk = a.src_k[layer] + (uint64_t)a.snap_idx * (uint64_t)a.k_el;
    float* dk = a.dst_k[layer];
    for (uint32_t i = tid; i < a.k_el; i += stride) dk[i] = sk[i];
    const float* sv = a.src_v[layer] + (uint64_t)a.snap_idx * (uint64_t)a.v_el;
    float* dv = a.dst_v[layer];
    for (uint32_t i = tid; i < a.v_el; i += stride) dv[i] = sv[i];
}

// Chunkwise WY FP16 Tensor Core GDP Prefill kernel for V100 (sm_70) (Issue #24):
// Exact WY representation of NH=3 Gated DeltaProduct using chunk CT=16 tokens (C=48 virtual steps).
// Offloads K@K^T, W=T@K, U=T@V, U_corr=U-W@S, O_inter=Q@S, O_intra=A@U_corr, and S_next=K_dec^T@U_corr
// to Volta FP16 WMMA Tensor Cores with FP32 accumulation, keeping FP32 state S[128][32] resident in SMEM!
// Grid: (v_heads=24, 2), blockDim = 256 (8 warps), dynamic SMEM = sizeof(GdpChunkSmem) (~89.25 KiB, 91,392 B).
struct GdpChunkSmem {
    float  sS[128][32];     // 16.00 KiB: FP32 recurrent state S[dk, dv0..dv0+31]
    __half sS_h[128][40];   // 10.24 KiB: FP16 view of S for WMMA
    __half sK[48][136];     // 13.06 KiB: L2-normalized K[48, 128]
    union {
        __half sW[48][136];    // 13.06 KiB: W[48, 128] (reused for K_dec[48, 128])
        float  sT_tmp[48][48]; //  9.22 KiB: FP32 block-inv scratch (16B aligned for WMMA)
    };
    float  sM[48][48];      //  9.22 KiB: K@K^T -> M -> T_mat[48, 48] (reused for A[16, 48])
    __half sTh[48][56];     //  5.38 KiB: FP16 T_mat / A_h
    __half sThExp[48][48];  //  4.61 KiB: FP16 T_exp = T * exp(G[j])
    float  sU[48][32];      //  6.14 KiB: U -> U_corr (reused for O[16, 32])
    __half sUh[48][40];     //  3.84 KiB: FP16 V / U_corr
    __half sQ[16][136];     //  4.35 KiB: FP16 normalized Q
    __half sQe[16][136];    //  4.35 KiB: FP16 Q_exp = Q * exp(G)
    float  sG[48];          //  0.19 KiB: cumulative log-decay G[0..47]
    float  sBeta[48];       //  0.19 KiB: beta[0..47]
    float  sExpG[48];       //  0.19 KiB: exp(G[0..47])
    float  sExpNegG[48];    //  0.19 KiB: exp(-G[0..47])
};
static_assert(sizeof(GdpChunkSmem) == 91392u, "GdpChunkSmem size changed; revisit SMEM comment/launch config");

__device__ __forceinline__ void gdp_store_half4(__half* dst, float a, float b, float c, float d, bool clamp_range) {
    __half2 h01, h23;
    if (clamp_range) {
        h01 = __floats2half2_rn(clamp_f16_range(a), clamp_f16_range(b));
        h23 = __floats2half2_rn(clamp_f16_range(c), clamp_f16_range(d));
    } else {
        h01 = __floats2half2_rn(a, b);
        h23 = __floats2half2_rn(c, d);
    }
    *reinterpret_cast<__half2*>(dst + 0) = h01;
    *reinterpret_cast<__half2*>(dst + 2) = h23;
}

__device__ __forceinline__ uint4 gdp_pack_half8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    __half2 h0 = __floats2half2_rn(clamp_f16_range(a0), clamp_f16_range(a1));
    __half2 h1 = __floats2half2_rn(clamp_f16_range(a2), clamp_f16_range(a3));
    __half2 h2 = __floats2half2_rn(clamp_f16_range(a4), clamp_f16_range(a5));
    __half2 h3 = __floats2half2_rn(clamp_f16_range(a6), clamp_f16_range(a7));
    uint4 pk;
    pk.x = *reinterpret_cast<const unsigned int*>(&h0);
    pk.y = *reinterpret_cast<const unsigned int*>(&h1);
    pk.z = *reinterpret_cast<const unsigned int*>(&h2);
    pk.w = *reinterpret_cast<const unsigned int*>(&h3);
    return pk;
}

// One warp converts a 16x16 FP32 tile (src_base/ld_src) to clamped FP16 (dst_base/ld_dst);
// each lane handles 8 contiguous elements (half a row). Optional negate / in-place FP32 rewrite.
template <bool Neg, bool StoreSrc>
__device__ __forceinline__ void gdp_tile_convert(__half* dst_base, uint32_t ld_dst, float* src_base, uint32_t ld_src, uint32_t lane) {
    const uint32_t row = lane >> 1;
    const uint32_t col0 = (lane & 1u) * 8u;
    float* sp = src_base + row * ld_src + col0;
    float4* s4 = reinterpret_cast<float4*>(sp);
    float4 a = s4[0];
    float4 b = s4[1];
    if (Neg) {
        a.x = -a.x; a.y = -a.y; a.z = -a.z; a.w = -a.w;
        b.x = -b.x; b.y = -b.y; b.z = -b.z; b.w = -b.w;
    }
    if (StoreSrc) { s4[0] = a; s4[1] = b; }
    uint4 pk = gdp_pack_half8(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    *reinterpret_cast<uint4*>(dst_base + row * ld_dst + col0) = pk;
}

__device__ __forceinline__ void gdp_tile_negate(float* src_base, uint32_t ld_src, uint32_t lane) {
    const uint32_t row = lane >> 1;
    const uint32_t col0 = (lane & 1u) * 8u;
    float4* s4 = reinterpret_cast<float4*>(src_base + row * ld_src + col0);
    float4 a = s4[0];
    float4 b = s4[1];
    a.x = -a.x; a.y = -a.y; a.z = -a.z; a.w = -a.w;
    b.x = -b.x; b.y = -b.y; b.z = -b.z; b.w = -b.w;
    s4[0] = a; s4[1] = b;
}
__device__ __forceinline__ void gdp_ucorr_tile(float* u_base, uint32_t ld_u, __half* uh_base, uint32_t ld_uh,
                                               const float* tmp, uint32_t ld_tmp, uint32_t r0, uint32_t L, uint32_t lane) {
    const uint32_t row = lane >> 1;
    const uint32_t col0 = (lane & 1u) * 8u;
    const uint32_t r = r0 + row;
    const float4* t4 = reinterpret_cast<const float4*>(tmp + row * ld_tmp + col0);
    float4 ta = t4[0];
    float4 tb = t4[1];
    float* up = u_base + row * ld_u + col0;
    float4* u4 = reinterpret_cast<float4*>(up);
    __half* uh = uh_base + row * ld_uh + col0;
    if (r < L) {
        float4 ua = u4[0];
        float4 ub = u4[1];
        ua.x -= ta.x; ua.y -= ta.y; ua.z -= ta.z; ua.w -= ta.w;
        ub.x -= tb.x; ub.y -= tb.y; ub.z -= tb.z; ub.w -= tb.w;
        u4[0] = ua; u4[1] = ub;
        uint4 pk = gdp_pack_half8(ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w);
        *reinterpret_cast<uint4*>(uh) = pk;
    } else {
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        u4[0] = z; u4[1] = z;
        uint4 zp; __half2 zh = __floats2half2_rn(0.0f, 0.0f);
        zp.x = *reinterpret_cast<const unsigned int*>(&zh);
        zp.y = zp.x; zp.z = zp.x; zp.w = zp.x;
        *reinterpret_cast<uint4*>(uh) = zp;
    }
}
__device__ __forceinline__ void gdp_mask_A_tile(const float* a_base, uint32_t ld_a, __half* th_base, uint32_t ld_th,
                                               uint32_t bn, uint32_t ct, bool safe_exp, const float* sG,
                                               const float* sExpG, const float* sExpNegG, uint32_t lane) {
    const uint32_t t = lane >> 1;
    const uint32_t col0 = (lane & 1u) * 8u;
    const uint32_t j0 = bn + col0;
    const float4* a4 = reinterpret_cast<const float4*>(a_base + t * ld_a + col0);
    float4 a = a4[0];
    float4 b = a4[1];
    float vals[8];
    vals[0] = a.x; vals[1] = a.y; vals[2] = a.z; vals[3] = a.w;
    vals[4] = b.x; vals[5] = b.y; vals[6] = b.z; vals[7] = b.w;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t j = j0 + u;
        float val = 0.0f;
        if (t < ct && j <= t * 3u + 2u) {
            float dec = safe_exp ? (sExpG[t * 3u + 2u] * sExpNegG[j]) : expf(sG[t * 3u + 2u] - sG[j]);
            val = vals[u] * dec;
        }
        vals[u] = val;
    }
    uint4 pk = gdp_pack_half8(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]);
    *reinterpret_cast<uint4*>(th_base + t * ld_th + col0) = pk;
}


__global__ void __launch_bounds__(256, 1)
gdp_chunkwise_wmma_kernel(float* __restrict__ o_out,
                                          float* __restrict__ S_buf,
                                          const float* __restrict__ q,
                                          const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          const float* __restrict__ dec_raw,
                                          const float* __restrict__ beta_raw,
                                          const float* __restrict__ a_log,
                                          const float* __restrict__ dt_bias,
                                          uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                                          float decay_lb) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    GdpChunkSmem& sm = *reinterpret_cast<GdpChunkSmem*>(smem_raw);

    const uint32_t hv = blockIdx.x;
    const uint32_t dv0 = blockIdx.y * 32u;
    if (hv >= v_heads || dv0 >= 64u) return;

    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * 128u;
    const uint32_t v_dim = v_heads * 64u;
    constexpr float q_scale = 0.08838834764831845f; // rsqrtf(128.0f)
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float* Sh = S_buf + (uint64_t)hv * 128u * 64u;
    // Load initial FP32 state S[128][32] into SMEM once
    for (uint32_t idx = tid; idx < 128u * 32u; idx += 256u) {
        uint32_t dk = idx >> 5;
        uint32_t dv = idx & 31u;
        sm.sS[dk][dv] = Sh[(uint64_t)dk * 64u + (dv0 + dv)];
    }
    __syncthreads();

    for (uint32_t t0 = 0u; t0 < T; t0 += 16u) {
        const uint32_t ct = (T - t0 < 16u) ? (T - t0) : 16u;
        const uint32_t L = ct * 3u;

        // Issue all global loads for this chunk up front (K/V for warp's 2 tokens + Q for the 2 rows
        // this warp will normalize in phase B + dec/beta), then overlap the decay computation with their latency.
        float dec_reg = 0.0f;
        if (warp == 0u && lane < ct) dec_reg = dec_raw[(uint64_t)(t0 + lane) * v_heads + hv];
        float beta_reg = 0.0f;
        if (tid < 48u && tid < L) {
            uint32_t tb = tid / 3u;
            uint32_t sb = tid % 3u;
            beta_reg = beta_raw[(uint64_t)(t0 + tb) * 3u * v_heads + (uint64_t)hv * 3u + sb];
        }
        float4 kvreg[6];
        float vvreg[6];
        float4 qreg[2];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 2u; ++tt) {
            const uint32_t t = warp * 2u + tt;
            const bool t_ok = (t < ct);
            #pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint32_t slot = tt * 3u + s;
                if (t_ok) {
                    const float4* kt4 = reinterpret_cast<const float4*>(
                        k + (uint64_t)(t0 + t) * 3u * qk_dim + (uint64_t)(hqk * 3u + s) * 128u);
                    kvreg[slot] = __ldg(kt4 + lane);
                    vvreg[slot] = v[(uint64_t)(t0 + t) * 3u * v_dim + (uint64_t)(hv * 3u + s) * 64u + (dv0 + lane)];
                } else {
                    kvreg[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    vvreg[slot] = 0.0f;
                }
            }
        }
        {
            const uint32_t tq0 = (warp < 6u) ? (warp * 2u) : (12u + (warp - 6u) * 2u);
            #pragma unroll
            for (uint32_t tt = 0u; tt < 2u; ++tt) {
                const uint32_t t = tq0 + tt;
                if (t < ct) {
                    const float4* qt4 = reinterpret_cast<const float4*>(
                        q + ((uint64_t)(t0 + t) * qk_dim + (uint64_t)hqk * 128u));
                    qreg[tt] = __ldg(qt4 + lane);
                } else {
                    qreg[tt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        // 1. cumulative log-decay G[0..47], exp(G), exp(-G) in parallel (warp 0) + beta[0..47]
        if (warp == 0u) {
            float ld = 0.0f;
            if (lane < ct) {
                ld = -a_exp * softplusf(dec_reg + dt_b);
                if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
            }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float up = __shfl_up_sync(0xffffffffu, ld, off);
                if (lane >= (uint32_t)off) ld += up;
            }
            if (lane < 16u) {
                float eg = expf(ld);
                float eng = (ld > -60.0f) ? expf(-ld) : 0.0f;
                sm.sG[lane * 3u + 0u] = ld;
                sm.sG[lane * 3u + 1u] = ld;
                sm.sG[lane * 3u + 2u] = ld;
                sm.sExpG[lane * 3u + 0u] = eg;
                sm.sExpG[lane * 3u + 1u] = eg;
                sm.sExpG[lane * 3u + 2u] = eg;
                sm.sExpNegG[lane * 3u + 0u] = eng;
                sm.sExpNegG[lane * 3u + 1u] = eng;
                sm.sExpNegG[lane * 3u + 2u] = eng;
            }
        }
        if (tid < 48u) {
            sm.sBeta[tid] = (tid < L) ? sigmoidf(beta_reg) : 0.0f;
        }
        // Normalize K rows and store V into shared memory
        #pragma unroll
        for (uint32_t tt = 0u; tt < 2u; ++tt) {
            const uint32_t t = warp * 2u + tt;
            const bool t_ok = (t < ct);
            #pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint32_t i = t * 3u + s;
                const uint32_t slot = tt * 3u + s;
                if (t_ok) {
                    float4 kv = kvreg[slot];
                    float kn2 = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
                    float ksum = warp_sum(kn2);
                    ksum = __shfl_sync(0xffffffffu, ksum, 0);
                    float kinv = rsqrtf(ksum + 1e-6f);
                    gdp_store_half4(&sm.sK[i][lane * 4u], kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv, false);
                    sm.sUh[i][lane] = __float2half_rn(clamp_f16_range(vvreg[slot]));
                } else {
                    *reinterpret_cast<uint2*>(&sm.sK[i][lane * 4u]) = make_uint2(0, 0);
                    sm.sUh[i][lane] = __float2half_rn(0.0f);
                }
            }
        }
        // Cast S -> S_h (half2 vectorized)
        {
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t p = tid + k * 256u;
                uint32_t dk = p >> 4;
                uint32_t cp = p & 15u;
                float2 sv = *reinterpret_cast<const float2*>(&sm.sS[dk][cp * 2u]);
                __half2 h2 = __floats2half2_rn(clamp_f16_range(sv.x), clamp_f16_range(sv.y));
                *reinterpret_cast<__half2*>(&sm.sS_h[dk][cp * 2u]) = h2;
            }
        }
        __syncthreads();

        // 2. sM[48, 48] = K[48, 128] @ K[48, 128]^T via FP16 WMMA (only lower-triangle 6 tiles needed!)
        //    Warps 0..5 compute the K@K^T tiles, then all 8 warps normalize 2 Q rows each into Q / Q_exp.
        if (warp < 6u) {
            const uint32_t bm_lut[6] = {0u, 1u, 1u, 2u, 2u, 2u};
            const uint32_t bn_lut[6] = {0u, 0u, 1u, 0u, 1u, 2u};
            const uint32_t bm = bm_lut[warp] * 16u;
            const uint32_t bn = bn_lut[warp] * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                wmma::load_matrix_sync(fa, &sm.sK[bm][kk], 136);
                wmma::load_matrix_sync(fb, &sm.sK[bn][kk], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&sm.sM[bm][bn], acc, 48, wmma::mem_row_major);
        }
        {
            const uint32_t tq0 = (warp < 6u) ? (warp * 2u) : (12u + (warp - 6u) * 2u);
            #pragma unroll
            for (uint32_t tt = 0u; tt < 2u; ++tt) {
                const uint32_t t = tq0 + tt;
                if (t < ct) {
                    float4 qv = qreg[tt];
                    float qn2 = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
                    float qsum = warp_sum(qn2);
                    qsum = __shfl_sync(0xffffffffu, qsum, 0);
                    float qinv = rsqrtf(qsum + 1e-6f) * q_scale;
                    float eg = sm.sExpG[t * 3u + 2u];
                    float qx = qv.x * qinv, qy = qv.y * qinv, qz = qv.z * qinv, qw = qv.w * qinv;
                    *reinterpret_cast<__half2*>(&sm.sQ[t][lane * 4u + 0u]) = __floats2half2_rn(qx, qy);
                    *reinterpret_cast<__half2*>(&sm.sQ[t][lane * 4u + 2u]) = __floats2half2_rn(qz, qw);
                    *reinterpret_cast<__half2*>(&sm.sQe[t][lane * 4u + 0u]) = __floats2half2_rn(qx * eg, qy * eg);
                    *reinterpret_cast<__half2*>(&sm.sQe[t][lane * 4u + 2u]) = __floats2half2_rn(qz * eg, qw * eg);
                } else {
                    *reinterpret_cast<uint2*>(&sm.sQ[t][lane * 4u]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&sm.sQe[t][lane * 4u]) = make_uint2(0, 0);
                }
            }
        }
        __syncthreads();

        // Scale strict lower triangle by beta[i] * exp(G[i] - G[j]) using precomputed sExpG * sExpNegG (overflow-safe)
        const bool safe_exp = (sm.sG[L - 1u] > -60.0f);
        {
            const uint32_t cp = lane;
            const bool cp_ok = (cp < 24u); // 24 column pairs per row
            const uint32_t j0 = cp * 2u;
            const float en0 = cp_ok ? sm.sExpNegG[j0] : 0.0f;
            const float en1 = cp_ok ? sm.sExpNegG[j0 + 1u] : 0.0f;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 6u; ++rr) {
                const uint32_t i = warp * 6u + rr;
                if (!cp_ok) continue;
                float mv0 = 0.0f, mv1 = 0.0f;
                if (i < L) {
                    const float b = sm.sBeta[i];
                    float2 m2 = *reinterpret_cast<const float2*>(&sm.sM[i][j0]);
                    if (safe_exp) {
                        const float eg = sm.sExpG[i];
                        if (j0 < i) mv0 = (b * (eg * en0)) * m2.x;
                        if (j0 + 1u < i) mv1 = (b * (eg * en1)) * m2.y;
                    } else {
                        const float g = sm.sG[i];
                        if (j0 < i) mv0 = (b * expf(g - sm.sG[j0])) * m2.x;
                        if (j0 + 1u < i) mv1 = (b * expf(g - sm.sG[j0 + 1u])) * m2.y;
                    }
                }
                *reinterpret_cast<float2*>(&sm.sM[i][j0]) = make_float2(mv0, mv1);
            }
        }
        __syncthreads();

        // 2b. Parallel 3x(16x16) Block Lower-Triangular Inversion + WMMA Schur Complement (Issue #50):
        {
            if (tid < 48u) {
                const uint32_t b = tid >> 4;
                const uint32_t j = tid & 15u;
                const uint32_t base = b * 16u;
                float tcol[16];
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) tcol[i] = (i == j) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t i = 1u; i < 16u; ++i) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t m = 0u; m < i; ++m) {
                        if (m >= j) sum = fmaf(sm.sM[base + i][base + m], tcol[m], sum);
                    }
                    if (i > j) tcol[i] = -sum;
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) sm.sT_tmp[base + i][base + j] = tcol[i];
            }
            __syncthreads();

            // Stage A00, A11, A22 (from sT_tmp) and M10, M20, M21 (from sM) into sTh (FP16); save M21 copy at sTh[0..15][32..47]
            {
                const uint32_t cp = lane;
                const bool cp_ok = (cp < 24u);
                const uint32_t j0 = cp * 2u;
                const uint32_t bj = j0 >> 4;
                #pragma unroll
                for (uint32_t rr = 0u; rr < 6u; ++rr) {
                    const uint32_t i = warp * 6u + rr;
                    if (!cp_ok) continue;
                    const uint32_t bi = i >> 4;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (bi == bj) {
                        float2 t2 = *reinterpret_cast<const float2*>(&sm.sT_tmp[i][j0]);
                        v0 = t2.x; v1 = t2.y;
                    } else if (bi > bj) {
                        float2 m2 = *reinterpret_cast<const float2*>(&sm.sM[i][j0]);
                        v0 = m2.x; v1 = m2.y;
                    } else if (bi == 0u && bj == 2u) {
                        float2 m2 = *reinterpret_cast<const float2*>(&sm.sM[i + 32u][j0 - 16u]);
                        v0 = m2.x; v1 = m2.y;
                    }
                    *reinterpret_cast<__half2*>(&sm.sTh[i][j0]) = __floats2half2_rn(clamp_f16_range(v0), clamp_f16_range(v1));
                }
            }
            __syncthreads();

            // Pass 1 (3 warps): X10 = M10@A00, X21 = M21@A11, X20 = M20@A00
            if (warp < 3u) {
                const uint32_t a_r[3] = {16u, 32u, 32u};
                const uint32_t a_c[3] = { 0u, 16u,  0u};
                const uint32_t b_rc[3] = {0u, 16u, 0u};
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sm.sTh[a_r[warp]][a_c[warp]], 56);
                wmma::load_matrix_sync(fb, &sm.sTh[b_rc[warp]][b_rc[warp]], 56);
                wmma::mma_sync(acc, fa, fb, acc);
                wmma::store_matrix_sync(&sm.sT_tmp[a_r[warp]][a_c[warp]], acc, 48, wmma::mem_row_major);
                __syncwarp();
                gdp_tile_convert<false, false>(&sm.sTh[a_r[warp]][a_c[warp]], 56, &sm.sT_tmp[a_r[warp]][a_c[warp]], 48, lane);
            }
            __syncthreads();

            // Pass 2 (2 warps): A10 = -A11@X10, A21 = -A22@X21
            if (warp < 2u) {
                const uint32_t ar = (warp == 0u) ? 16u : 32u;
                const uint32_t ac = (warp == 0u) ?  0u : 16u;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sm.sTh[ar][ar], 56);
                wmma::load_matrix_sync(fb, &sm.sTh[ar][ac], 56);
                wmma::mma_sync(acc, fa, fb, acc);
                wmma::store_matrix_sync(&sm.sT_tmp[ar][ac], acc, 48, wmma::mem_row_major);
                __syncwarp();
                gdp_tile_convert<true, true>(&sm.sTh[ar][ac], 56, &sm.sT_tmp[ar][ac], 48, lane);
            }
            __syncthreads();

            // Pass 3+4 (warp 0): Y20 = X20 + M21@A10, then A20 = -A22@Y20
            if (warp == 0u) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, &sm.sT_tmp[32][0], 48, wmma::mem_row_major);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sm.sTh[0][32], 56);
                wmma::load_matrix_sync(fb, &sm.sTh[16][0], 56);
                wmma::mma_sync(acc, fa, fb, acc);
                wmma::store_matrix_sync(&sm.sT_tmp[32][0], acc, 48, wmma::mem_row_major);
                __syncwarp();
                gdp_tile_convert<false, false>(&sm.sTh[32][0], 56, &sm.sT_tmp[32][0], 48, lane);
                __syncwarp();
                // Pass 4
                wmma::fill_fragment(acc, 0.0f);
                wmma::load_matrix_sync(fa, &sm.sTh[32][32], 56);
                wmma::load_matrix_sync(fb, &sm.sTh[32][0], 56);
                wmma::mma_sync(acc, fa, fb, acc);
                wmma::store_matrix_sync(&sm.sT_tmp[32][0], acc, 48, wmma::mem_row_major);
                __syncwarp();
                gdp_tile_negate(&sm.sT_tmp[32][0], 48, lane);
            }
            __syncthreads();

            // Scale T[i][j] = A[i][j] * beta[j] for i < L && j <= i, and precompute T_exp = T * exp(G[j]) in sThExp
            {
                const uint32_t cp = lane;
                const bool cp_ok = (cp < 24u);
                const uint32_t j0 = cp * 2u;
                #pragma unroll
                for (uint32_t rr = 0u; rr < 6u; ++rr) {
                    const uint32_t i = warp * 6u + rr;
                    if (!cp_ok) continue;
                    float tv0 = 0.0f, tv1 = 0.0f, te0 = 0.0f, te1 = 0.0f;
                    if (i < L) {
                        if (j0 <= i) {
                            tv0 = sm.sT_tmp[i][j0] * sm.sBeta[j0];
                            te0 = tv0 * sm.sExpG[j0];
                        }
                        if (j0 + 1u <= i) {
                            tv1 = sm.sT_tmp[i][j0 + 1u] * sm.sBeta[j0 + 1u];
                            te1 = tv1 * sm.sExpG[j0 + 1u];
                        }
                    }
                    *reinterpret_cast<__half2*>(&sm.sTh[i][j0]) =
                        __floats2half2_rn(clamp_f16_range(tv0), clamp_f16_range(tv1));
                    *reinterpret_cast<__half2*>(&sm.sThExp[i][j0]) =
                        __floats2half2_rn(clamp_f16_range(te0), clamp_f16_range(te1));
                }
            }
        }
        __syncthreads();

        // 3+4. U[48, 32] = T[48, 48] @ V[48, 32] (warps 0..5) and W[48, 128] = T_exp[48, 48] @ K[48, 128] (all 8 warps)
        {
            const uint32_t bn = warp * 16u;
            #pragma unroll
            for (uint32_t bm = 0u; bm < 48u; bm += 16u) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                #pragma unroll
                for (uint32_t kk = 0u; kk < 48u; kk += 16u) {
                    wmma::load_matrix_sync(fa, &sm.sThExp[bm][kk], 48);
                    wmma::load_matrix_sync(fb, &sm.sK[kk][bn], 136);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
                float* tmp = &sm.sM[0][0] + warp * 256u;
                wmma::store_matrix_sync(tmp, acc, 16, wmma::mem_row_major);
                __syncwarp();
                gdp_tile_convert<false, false>(&sm.sW[bm][bn], 136, tmp, 16, lane);
                __syncwarp();
            }
            if (warp < 6u) {
                const uint32_t bm = (warp >> 1) * 16u;
                const uint32_t bnu = (warp & 1u) * 16u;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                #pragma unroll
                for (uint32_t kk = 0u; kk < 48u; kk += 16u) {
                    wmma::load_matrix_sync(fa, &sm.sTh[bm][kk], 56);
                    wmma::load_matrix_sync(fb, &sm.sUh[kk][bnu], 40);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
                wmma::store_matrix_sync(&sm.sU[bm][bnu], acc, 32, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // 5. U_corr[48, 32] = U[48, 32] - W[48, 128] @ S[128, 32] via FP16 WMMA (6 tiles -> warps 0..5)
        if (warp < 6u) {
            const uint32_t bm = (warp >> 1) * 16u;
            const uint32_t bn = (warp & 1u) * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                wmma::load_matrix_sync(fa, &sm.sW[bm][kk], 136);
                wmma::load_matrix_sync(fb, &sm.sS_h[kk][bn], 40);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            float* tmp = &sm.sM[0][0] + warp * 256u;
            wmma::store_matrix_sync(tmp, acc, 16, wmma::mem_row_major);
            __syncwarp();
            gdp_ucorr_tile(&sm.sU[bm][bn], 32, &sm.sUh[bm][bn], 40, tmp, 16, bm, L, lane);
        }
        __syncthreads();

        // 7. A[16, 48] = Q[16, 128] @ K[48, 128]^T (warps 0..2), O_inter[16, 32] = Q_exp @ S (warps 3..4),
        //    and K_dec[48, 128] = K * exp(G_end - G[j]) into sW (warps 5..7).
        const float g_end = sm.sG[L - 1u];
        const float alpha_end = sm.sExpG[L - 1u];
        if (warp < 3u) {
            const uint32_t bn = warp * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                wmma::load_matrix_sync(fa, &sm.sQ[0][kk], 136);
                wmma::load_matrix_sync(fb, &sm.sK[bn][kk], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&sm.sM[0][bn], acc, 48, wmma::mem_row_major);
            __syncwarp();
            // Causal mask & decay A[t, j] -> sTh[16][48] using precomputed sExpG * sExpNegG (overflow-safe)
            gdp_mask_A_tile(&sm.sM[0][bn], 48, &sm.sTh[0][bn], 56, bn, ct, safe_exp, sm.sG, sm.sExpG, sm.sExpNegG, lane);
        } else if (warp < 5u) {
            const uint32_t bn = (warp - 3u) * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                wmma::load_matrix_sync(fa, &sm.sQe[0][kk], 136);
                wmma::load_matrix_sync(fb, &sm.sS_h[kk][bn], 40);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&sm.sU[0][bn], acc, 32, wmma::mem_row_major);
        } else {
            // K_dec rows j = (warp-5) + 3*rr
            for (uint32_t j = warp - 5u; j < 48u; j += 3u) {
                const float sc = (j < L) ? (safe_exp ? (alpha_end * sm.sExpNegG[j]) : expf(g_end - sm.sG[j])) : 0.0f;
                const __half2 dh = __half2half2(__float2half_rn(sc));
                const __half2* kh = reinterpret_cast<const __half2*>(&sm.sK[j][0]);
                __half2* wh = reinterpret_cast<__half2*>(&sm.sW[j][0]);
                if (j < L) {
                    wh[lane] = __hmul2(kh[lane], dh);
                    wh[lane + 32u] = __hmul2(kh[lane + 32u], dh);
                } else {
                    wh[lane] = __float2half2_rn(0.0f);
                    wh[lane + 32u] = __float2half2_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // 8. O[16, 32] = O_inter[16, 32] + A[16, 48] @ U_corr[48, 32] (warps 0..1)
        if (warp < 2u) {
            const uint32_t bn = warp * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &sm.sU[0][bn], 32, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 48u; kk += 16u) {
                wmma::load_matrix_sync(fa, &sm.sTh[0][kk], 56);
                wmma::load_matrix_sync(fb, &sm.sUh[kk][bn], 40);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&sm.sU[0][bn], acc, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // Write O[0..ct-1, dv0..dv0+31] to global memory
        for (uint32_t idx = tid; idx < ct * 32u; idx += 256u) {
            uint32_t t = idx >> 5;
            uint32_t dv = idx & 31u;
            o_out[(uint64_t)(t0 + t) * v_dim + (uint64_t)hv * 64u + (dv0 + dv)] = sm.sU[t][dv];
        }

        // 9. S[128, 32] = exp(G_end) * S[128, 32] + K_dec[48, 128]^T @ U_corr[48, 32] — ALL 8 warps active
        {
            const uint32_t bm = warp * 16u;
            #pragma unroll
            for (uint32_t bn = 0u; bn < 32u; bn += 16u) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, &sm.sS[bm][bn], 32, wmma::mem_row_major);
                #pragma unroll
                for (int e = 0; e < acc.num_elements; ++e) acc.x[e] *= alpha_end;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                #pragma unroll
                for (uint32_t kk = 0u; kk < 48u; kk += 16u) {
                    wmma::load_matrix_sync(fa, &sm.sW[kk][bm], 136);
                    wmma::load_matrix_sync(fb, &sm.sUh[kk][bn], 40);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
                wmma::store_matrix_sync(&sm.sS[bm][bn], acc, 32, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // Store final FP32 state S[128][32] back to global memory
    for (uint32_t idx = tid; idx < 128u * 32u; idx += 256u) {
        uint32_t dk = idx >> 5;
        uint32_t dv = idx & 31u;
        Sh[(uint64_t)dk * 64u + (dv0 + dv)] = sm.sS[dk][dv];
    }
}

__global__ void gdp_gated_rms_kernel(float* __restrict__ out,
                                     const float* __restrict__ o,
                                     const float* __restrict__ gate,
                                     const float* __restrict__ w,
                                     uint32_t T, uint32_t n_groups, uint32_t group_size, float eps) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || g >= n_groups) return;
    __shared__ float sh[8];
    const uint32_t total = n_groups * group_size;
    const uint64_t base = (uint64_t)t * total + (uint64_t)g * group_size;
    const float* wg = w + (uint64_t)g * group_size;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = o[base + i] * siluf(gate[base + i]);
        out[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)group_size + eps);
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[base + i] = out[base + i] * inv * wg[i];
    }
}

// ---- 7. FP16 KV Cache + DSA Top-2048 Indexer + NoPE MQA ----
__global__ void kv_store_fp16_kernel(__half* __restrict__ kv_k,
                                     __half* __restrict__ kv_v,
                                     const float* __restrict__ k_in,
                                     const float* __restrict__ v_in,
                                     uint32_t T, uint32_t kv_dim, uint32_t pos0,
                                     const int32_t* __restrict__ d_pos = nullptr) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint64_t dst = (uint64_t)(base_pos + t) * kv_dim + d;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    kv_k[dst] = __float2half_rn(k_in[src]);
    kv_v[dst] = __float2half_rn(v_in[src]);
}

__global__ void dsa_scores_fp16_kernel(float* __restrict__ scores,
                                       const float* __restrict__ qi,
                                       const float* __restrict__ wi,
                                       const __half* __restrict__ idx_k,
                                       uint32_t T, uint32_t pos0,
                                       const int32_t* __restrict__ d_pos,
                                       uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    if (seq_len <= top_k) return;
    const float* qt = qi + (uint64_t)t * IH * ID;
    const float* wt = wi + (uint64_t)t * IH;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const __half* kj = idx_k + (uint64_t)j * ID;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ++ih) {
            const float* qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t d = 0; d < ID; ++d) dotp += qh[d] * __half2float(kj[d]);
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}

__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// 4-pass IEEE-754 radix top-k selection for DSA top-2048 at ctx > 2048.
__global__ void dsa_topk_kernel(int32_t* __restrict__ sel,
                                const float* __restrict__ scores,
                                uint32_t T, uint32_t pos0,
                                const int32_t* __restrict__ d_pos,
                                uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    if (seq_len <= top_k) return;
    const float* st = scores + (uint64_t)t * stride;
    int32_t* out = sel + (uint64_t)t * top_k;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem;
    __shared__ uint32_t sh_cnt;

    if (threadIdx.x == 0u) { sh_prefix = 0u; sh_rem = top_k; }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const uint32_t shift = (uint32_t)pass * 8u;
        const uint32_t pmask = (pass == 3) ? 0u : (~((1u << (shift + 8u)) - 1u));
        hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t pref = sh_prefix;
        for (uint32_t j = threadIdx.x; j < seq_len; j += blockDim.x) {
            uint32_t ord = f32_to_ord(st[j]);
            if ((ord & pmask) == pref) {
                atomicAdd(&hist[(ord >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            uint32_t rem = sh_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            sh_prefix = pref | (chosen << shift);
            sh_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    if (threadIdx.x == 0u) sh_cnt = 0u;
    __syncthreads();

    // First collect strictly greater than threshold, then equal up to top_k.
    for (uint32_t j = threadIdx.x; j < seq_len; j += blockDim.x) {
        if (f32_to_ord(st[j]) > thresh) {
            uint32_t idx = atomicAdd(&sh_cnt, 1u);
            if (idx < top_k) out[idx] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < seq_len; j += blockDim.x) {
        if (f32_to_ord(st[j]) == thresh) {
            uint32_t idx = atomicAdd(&sh_cnt, 1u);
            if (idx < top_k) out[idx] = (int32_t)j;
        }
    }
}

// Exact top-k: one vectorized global load of the score row into shared-memory ordinals,
// 4x8-bit radix passes entirely in smem, and warp-aggregated output compaction (one atomic
// per warp per 32 elements instead of one per selected element). Threshold is the exact
// 32-bit kth-largest order statistic (same f32_to_ord mapping incl. NaN); every strictly
// greater element plus a valid tie subset (first encountered in warp-compacted scan order)
// is emitted. (Baseline shared-atomic emission order is nondeterministic run-to-run and on
// tied rows even changes the chosen subset, so only set semantics are well-defined there.)
// Dynamic smem layout: ords[cap_entries] uint32, hist[256] uint32, ctr[8] uint32.
// Rows longer than cap_entries (very long contexts / fixed-smem decode graphs) fall back to
// the original 4-pass global radix path inside the same kernel.
__global__ void dsa_topk_smem_v2_kernel(int32_t* __restrict__ sel,
                                        const float* __restrict__ scores,
                                        uint32_t T, uint32_t pos0,
                                        const int32_t* __restrict__ d_pos,
                                        uint32_t top_k, uint32_t stride,
                                        uint32_t cap_entries) {
    extern __shared__ uint32_t smem[];
    uint32_t* ords = smem;
    uint32_t* hist = smem + cap_entries;
    uint32_t* ctr = hist + 256;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    if (seq_len <= top_k) return;
    const float* st = scores + (uint64_t)t * stride;
    int32_t* out = sel + (uint64_t)t * top_k;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t lanemask_lt = (1u << lane) - 1u;

    if (seq_len <= cap_entries) {
        const bool vec4_ok = ((stride & 3u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(st) & 15u) == 0u);
        if (vec4_ok) {
            const uint32_t n4 = seq_len >> 2;
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                const float4 v = reinterpret_cast<const float4*>(st)[i4];
                const uint32_t b = i4 << 2;
                ords[b + 0] = f32_to_ord(v.x);
                ords[b + 1] = f32_to_ord(v.y);
                ords[b + 2] = f32_to_ord(v.z);
                ords[b + 3] = f32_to_ord(v.w);
            }
            for (uint32_t i = (n4 << 2) + tid; i < seq_len; i += blockDim.x) ords[i] = f32_to_ord(st[i]);
        } else {
            for (uint32_t i = tid; i < seq_len; i += blockDim.x) ords[i] = f32_to_ord(st[i]);
        }
        __syncthreads();
        if (tid == 0u) { ctr[0] = 0u; ctr[1] = top_k; }
        __syncthreads();
        for (int pass = 3; pass >= 0; --pass) {
            const uint32_t shift = (uint32_t)pass * 8u;
            const uint32_t pmask = (pass == 3) ? 0u : (~((1u << (shift + 8u)) - 1u));
            for (uint32_t b = tid; b < 256u; b += blockDim.x) hist[b] = 0u;
            __syncthreads();
            const uint32_t pref = ctr[0];
            for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
                const uint32_t ord = ords[j];
                if ((ord & pmask) == pref) atomicAdd(&hist[(ord >> shift) & 0xffu], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = ctr[1], chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = hist[b];
                    if (c >= rem) { chosen = (uint32_t)b; break; }
                    rem -= c;
                }
                ctr[0] = pref | (chosen << shift);
                ctr[1] = rem;
            }
            __syncthreads();
        }
        const uint32_t thresh = ctr[0];
        if (tid == 0u) ctr[2] = 0u;
        __syncthreads();
        for (uint32_t jb = 0; jb < seq_len; jb += blockDim.x) {
            const uint32_t j = jb + tid;
            const bool cond = (j < seq_len) && (ords[j] > thresh);
            const uint32_t mask = __ballot_sync(0xffffffffu, cond);
            uint32_t base = 0u;
            if (lane == 0u && mask) base = atomicAdd(&ctr[2], (uint32_t)__popc(mask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (cond) {
                uint32_t idx = base + (uint32_t)__popc(mask & lanemask_lt);
                if (idx < top_k) out[idx] = (int32_t)j;
            }
        }
        __syncthreads();
        for (uint32_t jb = 0; jb < seq_len; jb += blockDim.x) {
            const uint32_t j = jb + tid;
            const bool cond = (j < seq_len) && (ords[j] == thresh);
            const uint32_t mask = __ballot_sync(0xffffffffu, cond);
            uint32_t base = 0u;
            if (lane == 0u && mask) base = atomicAdd(&ctr[2], (uint32_t)__popc(mask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (cond) {
                uint32_t idx = base + (uint32_t)__popc(mask & lanemask_lt);
                if (idx < top_k) out[idx] = (int32_t)j;
            }
        }
        return;
    }

    // Fallback for rows longer than smem cache: exact 32-bit ordinal radix over global scores.
    if (tid == 0u) { ctr[0] = 0u; ctr[1] = top_k; }
    __syncthreads();
    if (cap_entries >= 2048u) {
        // Issue #144: 11/11/10-bit split computes the same exact kth-largest ordinal with 3 global
        // score reads instead of 4. The unused ords[] region holds the 2048-bin histogram. The
        // selection emission loops below are unchanged (same order/tie behavior as before).
        uint32_t* wh = ords;
        for (int pass = 0; pass < 3; ++pass) {
            const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
            const uint32_t nb = (pass == 2) ? 1024u : 2048u;
            const uint32_t bmask = nb - 1u;
            const uint32_t pmask = (pass == 0) ? 0u
                                : (~((1u << ((pass == 1) ? 21u : 10u)) - 1u));
            for (uint32_t b = tid; b < nb; b += blockDim.x) wh[b] = 0u;
            __syncthreads();
            const uint32_t pref = ctr[0];
            for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
                const uint32_t ord = f32_to_ord(st[j]);
                if ((ord & pmask) == pref) atomicAdd(&wh[(ord >> shift) & bmask], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = ctr[1], chosen = 0u;
                for (int b = (int)nb - 1; b >= 0; --b) {
                    const uint32_t c = wh[b];
                    if (c >= rem) { chosen = (uint32_t)b; break; }
                    rem -= c;
                }
                ctr[0] = pref | (chosen << shift);
                ctr[1] = rem;
            }
            __syncthreads();
        }
    } else {
        for (int pass = 3; pass >= 0; --pass) {
            const uint32_t shift = (uint32_t)pass * 8u;
            const uint32_t pmask = (pass == 3) ? 0u : (~((1u << (shift + 8u)) - 1u));
            for (uint32_t b = tid; b < 256u; b += blockDim.x) hist[b] = 0u;
            __syncthreads();
            const uint32_t pref = ctr[0];
            for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
                uint32_t ord = f32_to_ord(st[j]);
                if ((ord & pmask) == pref) atomicAdd(&hist[(ord >> shift) & 0xffu], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = ctr[1], chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = hist[b];
                    if (c >= rem) { chosen = (uint32_t)b; break; }
                    rem -= c;
                }
                ctr[0] = pref | (chosen << shift);
                ctr[1] = rem;
            }
            __syncthreads();
        }
    }
    const uint32_t thresh = ctr[0];
    if (tid == 0u) ctr[2] = 0u;
    __syncthreads();
    for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
        if (f32_to_ord(st[j]) > thresh) { uint32_t idx = atomicAdd(&ctr[2], 1u); if (idx < top_k) out[idx] = (int32_t)j; }
    }
    __syncthreads();
    for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
        if (f32_to_ord(st[j]) == thresh) { uint32_t idx = atomicAdd(&ctr[2], 1u); if (idx < top_k) out[idx] = (int32_t)j; }
    }
}

__global__ void attn_nope_mqa_fp16_kernel(float* __restrict__ out,
                                          const float* __restrict__ q,
                                          const __half* __restrict__ kv_k,
                                          const __half* __restrict__ kv_v,
                                          const int32_t* __restrict__ sel,
                                          uint32_t T, uint32_t pos0,
                                          const int32_t* __restrict__ d_pos,
                                          uint32_t n_heads, uint32_t n_kv_heads,
                                          uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);

    const float qd = q[((uint64_t)t * n_heads + h) * head_dim + d];
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    __shared__ float sh[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;

    for (uint32_t it = 0; it < n_iter; ++it) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * head_dim + d;
        const float kv_kf = __half2float(kv_k[kv_off]);
        const float score = block_sum(qd * kv_kf, sh) * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);
        acc = acc * e_old + e_new * __half2float(kv_v[kv_off]);
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }
    out[((uint64_t)t * n_heads + h) * head_dim + d] = (l_run > 0.0f) ? (acc / l_run) : 0.0f;
}

// Fast 8-warp-per-block MQA NoPE Attention for head_dim == 256:
// - Each warp (32 lanes x 8 elems = 256) holds Q[h, 0..255] in registers and loads K/V via 128-bit uint4.
// - Dot product uses pure warp __shfl_xor_sync (ZERO __syncthreads() inside the KV loop!).
// - 8 warps process KV positions in parallel, then perform one exact FP32 online-softmax merge.
__global__ void attn_nope_mqa_fp16_d256_kernel(float* __restrict__ out,
                                               const float* __restrict__ q,
                                               const __half* __restrict__ kv_k,
                                               const __half* __restrict__ kv_v,
                                               const int32_t* __restrict__ sel,
                                               uint32_t T, uint32_t pos0,
                                               const int32_t* __restrict__ d_pos,
                                               uint32_t n_heads, uint32_t n_kv_heads,
                                               uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || h >= n_heads) return;

    const uint32_t tid = threadIdx.x; // 0..255 (8 warps x 32 lanes)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    constexpr float scale = 0.0625f; // rsqrtf(256.0f)

    const float* q_ptr = q + ((uint64_t)t * n_heads + h) * 256u + d0;
    float4 q0 = reinterpret_cast<const float4*>(q_ptr)[0];
    float4 q1 = reinterpret_cast<const float4*>(q_ptr)[1];
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t it = warp; it < n_iter; it += 8u) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * 256u + d0;

        const uint4 ku = reinterpret_cast<const uint4*>(kv_k + kv_off)[0];
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
        float2 k0 = __half22float2(kh2[0]);
        float2 k1 = __half22float2(kh2[1]);
        float2 k2 = __half22float2(kh2[2]);
        float2 k3 = __half22float2(kh2[3]);

        float dot = qv[0] * k0.x + qv[1] * k0.y
                  + qv[2] * k1.x + qv[3] * k1.y
                  + qv[4] * k2.x + qv[5] * k2.y
                  + qv[6] * k3.x + qv[7] * k3.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);

        const uint4 vu = reinterpret_cast<const uint4*>(kv_v + kv_off)[0];
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
        float2 v0 = __half22float2(vh2[0]);
        float2 v1 = __half22float2(vh2[1]);
        float2 v2 = __half22float2(vh2[2]);
        float2 v3 = __half22float2(vh2[3]);

        acc[0] = acc[0] * e_old + e_new * v0.x;
        acc[1] = acc[1] * e_old + e_new * v0.y;
        acc[2] = acc[2] * e_old + e_new * v1.x;
        acc[3] = acc[3] * e_old + e_new * v1.y;
        acc[4] = acc[4] * e_old + e_new * v2.x;
        acc[5] = acc[5] * e_old + e_new * v2.y;
        acc[6] = acc[6] * e_old + e_new * v3.x;
        acc[7] = acc[7] * e_old + e_new * v3.y;
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_acc[8][256];
    if (lane == 0u) {
        sh_m[warp] = m_run;
        sh_l[warp] = l_run;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sh_acc[warp][d0 + (uint32_t)i] = acc[i];
    }
    __syncthreads();

    float m_all = -3.4e38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) {
            float sc = expf(sh_m[w] - m_all);
            l_all += sh_l[w] * sc;
            o_all += sh_acc[w][tid] * sc;
        }
    }
    out[((uint64_t)t * n_heads + h) * 256u + tid] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
}

// FlashDecoding Split-KV MQA NoPE Attention for head_dim == 256 (Issue #43):
// Saturates all 80 V100 SMs for T=1 (S=16 -> 256 blocks) and T=4 (S=8 -> 512 blocks)!
// Scratch layout: part[((t * n_heads + h) * S + s) * 258 + {0..255: acc, 256: m, 257: l}]
__global__ void attn_nope_mqa_fp16_d256_splitkv_kernel(float* __restrict__ part,
                                                       const float* __restrict__ q,
                                                       const __half* __restrict__ kv_k,
                                                       const __half* __restrict__ kv_v,
                                                       const int32_t* __restrict__ sel,
                                                       uint32_t T, uint32_t pos0,
                                                       const int32_t* __restrict__ d_pos,
                                                       uint32_t n_heads, uint32_t n_kv_heads,
                                                       uint32_t dsa_top_k, uint32_t S) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (t >= T || h >= n_heads || s >= S) return;

    const uint32_t tid = threadIdx.x; // 0..127 (4 warps x 32 lanes)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    constexpr float scale = 0.0625f;

    const uint32_t chunk = (n_iter + S - 1u) / S;
    const uint32_t it_beg = s * chunk;
    const uint32_t it_end = (it_beg + chunk < n_iter) ? (it_beg + chunk) : n_iter;

    float* p_out = part + (uint64_t)((t * n_heads + h) * S + s) * 258u;
    if (it_beg >= it_end) {
        if (tid == 0u) { p_out[256] = -3.4e38f; p_out[257] = 0.0f; }
        return;
    }

    const float* q_ptr = q + ((uint64_t)t * n_heads + h) * 256u + d0;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 0);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 1);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t it = it_beg + warp; it < it_end; it += 4u) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * 256u + d0;

        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kv_k + kv_off));
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
        const float2 k0 = __half22float2(kh2[0]), k1 = __half22float2(kh2[1]);
        const float2 k2 = __half22float2(kh2[2]), k3 = __half22float2(kh2[3]);

        float dot = fmaf(qv[0], k0.x, fmaf(qv[1], k0.y, fmaf(qv[2], k1.x, fmaf(qv[3], k1.y,
                    fmaf(qv[4], k2.x, fmaf(qv[5], k2.y, fmaf(qv[6], k3.x, qv[7] * k3.y)))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);

        const uint4 vu = __ldg(reinterpret_cast<const uint4*>(kv_v + kv_off));
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
        const float2 v0 = __half22float2(vh2[0]), v1 = __half22float2(vh2[1]);
        const float2 v2 = __half22float2(vh2[2]), v3 = __half22float2(vh2[3]);

        acc[0] = fmaf(acc[0], e_old, e_new * v0.x);
        acc[1] = fmaf(acc[1], e_old, e_new * v0.y);
        acc[2] = fmaf(acc[2], e_old, e_new * v1.x);
        acc[3] = fmaf(acc[3], e_old, e_new * v1.y);
        acc[4] = fmaf(acc[4], e_old, e_new * v2.x);
        acc[5] = fmaf(acc[5], e_old, e_new * v2.y);
        acc[6] = fmaf(acc[6], e_old, e_new * v3.x);
        acc[7] = fmaf(acc[7], e_old, e_new * v3.y);
        l_run = fmaf(l_run, e_old, e_new);
        m_run = m_new;
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4][256];
    if (lane == 0u) { sh_m[warp] = m_run; sh_l[warp] = l_run; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_acc[warp][d0 + (uint32_t)i] = acc[i];
    __syncthreads();

    float m_all = -3.4e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) { if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]); }
    float l_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) { if (sh_l[w] > 0.0f) l_all += sh_l[w] * expf(sh_m[w] - m_all); }
    for (uint32_t d = tid; d < 256u; d += 128u) {
        float o_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f) o_all += sh_acc[w][d] * expf(sh_m[w] - m_all);
        }
        p_out[d] = o_all;
    }
    if (tid == 0u) { p_out[256] = m_all; p_out[257] = l_all; }
}

__global__ void attn_nope_mqa_splitkv_reduce_kernel(float* __restrict__ out,
                                                    const float* __restrict__ part,
                                                    uint32_t T, uint32_t n_heads, uint32_t S) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..255
    if (t >= T || h >= n_heads || d >= 256u) return;

    const float* base = part + (uint64_t)(t * n_heads + h) * S * 258u;
    __shared__ float s_scale[64];
    __shared__ float s_lw[64];
    float m_all = -3.4e38f;
    for (uint32_t s = 0; s < S; ++s) {
        if (base[s * 258u + 257u] > 0.0f) m_all = fmaxf(m_all, base[s * 258u + 256u]);
    }
    if (d < S && d < 64u) {
        const float ls = base[d * 258u + 257u];
        if (ls > 0.0f) {
            const float sc = expf(base[d * 258u + 256u] - m_all);
            s_scale[d] = sc;
            s_lw[d] = ls * sc;
        } else {
            s_scale[d] = 0.0f;
            s_lw[d] = 0.0f;
        }
    }
    __syncthreads();
    float l_all = 0.0f;
    for (uint32_t s = 0; s < S && s < 64u; ++s) l_all += s_lw[s];
    for (uint32_t s = 64u; s < S; ++s) {
        const float ls = base[s * 258u + 257u];
        if (ls > 0.0f) l_all += ls * expf(base[s * 258u + 256u] - m_all);
    }
    float o_all = 0.0f;
    for (uint32_t s = 0; s < S; ++s) {
        const float ls = base[s * 258u + 257u];
        if (ls > 0.0f) {
            const float sc = (s < 64u) ? s_scale[s] : expf(base[s * 258u + 256u] - m_all);
            o_all += base[s * 258u + d] * sc;
        }
    }
    out[((uint64_t)t * n_heads + h) * 256u + d] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
}

// FlashAttention-style FP16 WMMA Tensor Core MQA NoPE Prefill kernel for head_dim == 256 (Issue #23).
// Used when T >= 64 and sel == nullptr (dense causal). FP16 inputs + FP32 accumulation + exact FP32 online softmax.
// Grid: (n_heads, ceil(T / 16)), blockDim = 128 (4 warps).
__global__ void attn_nope_mqa_fp16_wmma_prefill_kernel(float* __restrict__ out,
                                                       const float* __restrict__ q,
                                                       const __half* __restrict__ kv_k,
                                                       const __half* __restrict__ kv_v,
                                                       uint32_t T, uint32_t pos0,
                                                       uint32_t n_heads, uint32_t n_kv_heads) {
    using namespace nvcuda;
    const uint32_t h = blockIdx.x;
    const uint32_t t0 = blockIdx.y * 16u;
    if (h >= n_heads || t0 >= T) return;

    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t m_valid = (T - t0 < 16u) ? (T - t0) : 16u;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t max_k = pos0 + t0 + m_valid;
    constexpr float scale = 0.0625f; // rsqrtf(256.0f)

    __shared__ __half sQ[16][264];    // 8.45 KiB
    __shared__ __half sKV[32][264];   // 16.90 KiB (reused for K then V)
    __shared__ float  sO[16][256];    // 16.00 KiB
    __shared__ float  sS[16][32];     // 2.00 KiB
    __shared__ __half sP[16][40];     // 1.28 KiB
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_resc[16];

    // Load Q[t0..t0+15, 0..255] once into sQ (FP16) and zero sO
    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        uint32_t r = idx >> 8;
        uint32_t d = idx & 255u;
        sO[r][d] = 0.0f;
        if (r < m_valid) {
            float qv = q[((uint64_t)(t0 + r) * n_heads + h) * 256u + d];
            sQ[r][d] = __float2half_rn(clamp_f16_range(qv));
        } else {
            sQ[r][d] = __float2half_rn(0.0f);
        }
    }
    if (tid < 16u) {
        s_m[tid] = -3.4e38f;
        s_l[tid] = 0.0f;
        s_resc[tid] = 0.0f;
    }
    __syncthreads();

    for (uint32_t j0 = 0u; j0 < max_k; j0 += 32u) {
        // 1. Load K[j0..j0+31, 0..255] via 128-bit uint4 into sKV
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            uint32_t r = idx8 >> 5;
            uint32_t d8 = (idx8 & 31u) << 3;
            uint32_t kp = j0 + r;
            uint4* dst = reinterpret_cast<uint4*>(&sKV[r][d8]);
            if (kp < max_k) {
                const uint64_t off = (uint64_t)kp * kv_dim + (uint64_t)kh * 256u + d8;
                dst[0] = __ldg(reinterpret_cast<const uint4*>(kv_k + off));
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. S[16, 32] = Q[16, 256] @ K[32, 256]^T using FP16 WMMA Tensor Cores
        // Warps 0,1 compute cols 0..15 / 16..31 (16 k-steps each)
        if (warp < 2u) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll 4
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                wmma::load_matrix_sync(fq, &sQ[0][k0], 264);
                wmma::load_matrix_sync(fk, &sKV[warp * 16u][k0], 264);
                wmma::mma_sync(acc_s, fq, fk, acc_s);
            }
            wmma::store_matrix_sync(&sS[0][warp * 16u], acc_s, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Exact FP32 online softmax over 32 KV columns per row (16 rows) -> sP[16][32] FP16
        if (tid < m_valid) {
            const uint32_t r = tid;
            const uint32_t q_pos = pos0 + t0 + r;
            float m_tile = -3.4e38f;
            float sc[32];
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t kp = j0 + c;
                float v = (kp <= q_pos && kp < max_k) ? (sS[r][c] * scale) : -3.4e38f;
                sc[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, m_tile);
            const float resc = (s_l[r] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float p = (sc[c] > -1e30f) ? expf(sc[c] - m_new) : 0.0f;
                l_tile += p;
                sP[r][c] = __float2half_rn(p);
            }
            s_resc[r] = resc;
            s_l[r] = s_l[r] * resc + l_tile;
            s_m[r] = m_new;
        }
        __syncthreads();

        // 4. Rescale sO by s_resc[r] AND load V[j0..j0+31, 0..255] via uint4 into sKV
        for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
            uint32_t r = idx >> 8;
            uint32_t d = idx & 255u;
            if (r < m_valid) sO[r][d] *= s_resc[r];
        }
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            uint32_t r = idx8 >> 5;
            uint32_t d8 = (idx8 & 31u) << 3;
            uint32_t kp = j0 + r;
            uint4* dst = reinterpret_cast<uint4*>(&sKV[r][d8]);
            if (kp < max_k) {
                const uint64_t off = (uint64_t)kp * kv_dim + (uint64_t)kh * 256u + d8;
                dst[0] = __ldg(reinterpret_cast<const uint4*>(kv_v + off));
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. O[16, 256] += P[16, 32] @ V[32, 256] — all 4 warps active (64 cols/warp = 4 WMMA tiles)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
            wmma::load_matrix_sync(fp0, &sP[0][0], 40);
            wmma::load_matrix_sync(fp1, &sP[0][16], 40);
            #pragma unroll
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t col = warp * 64u + dt * 16u;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
                wmma::load_matrix_sync(acc_o, &sO[0][col], 256, wmma::mem_row_major);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
                wmma::load_matrix_sync(fv0, &sKV[0][col], 264);
                wmma::load_matrix_sync(fv1, &sKV[16][col], 264);
                wmma::mma_sync(acc_o, fp0, fv0, acc_o);
                wmma::mma_sync(acc_o, fp1, fv1, acc_o);
                wmma::store_matrix_sync(&sO[0][col], acc_o, 256, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // Final normalization and writeout
    for (uint32_t idx = tid; idx < m_valid * 256u; idx += 128u) {
        uint32_t r = idx >> 8;
        uint32_t d = idx & 255u;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        out[((uint64_t)(t0 + r) * n_heads + h) * 256u + d] = sO[r][d] * inv_l;
    }
}

// ---- 8. MoE Router + Strata VRAM Residency Split ----
__global__ void moe_router_split_kernel(int32_t* __restrict__ top_idx,
                                        int32_t* __restrict__ top_slot,
                                        float* __restrict__ top_w,
                                        uint32_t* __restrict__ d_hits,
                                        const int32_t* __restrict__ slot_of,
                                        const float* __restrict__ logits,
                                        const float* __restrict__ bias,
                                        uint32_t T, uint32_t NE, uint32_t K,
                                        bool bias_logit, float routed_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const float* lt = logits + (uint64_t)t * NE;

    // Fast 1-warp (blockDim==32) zero-barrier register Top-K path for NE == 512 (Issue #44)!
    if (blockDim.x == 32u && NE == 512u) {
        float sc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t e = lane + (uint32_t)(i << 5);
            float lv = __ldg(lt + e);
            float s = (bias_logit ? lv : sigmoidf(lv)) + __ldg(bias + e);
            sc[i] = isfinite(s) ? s : -INFINITY;
        }
        uint32_t picked[16];
        uint32_t used = 0u;
        for (uint32_t k = 0; k < K; ++k) {
            float best = -INFINITY;
            uint32_t best_e = 0xffffffffu;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (used & (1u << i)) continue;
                uint32_t e = lane + (uint32_t)(i << 5);
                if (sc[i] > best || (sc[i] == best && e < best_e)) { best = sc[i]; best_e = e; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
            }
            if (best_e >= NE) best_e = k % NE;
            picked[k] = best_e;
            if ((best_e & 31u) == lane) used |= (1u << (best_e >> 5));
        }
        if (lane == 0u) {
            float ls[16];
            float mx = -3.402823466e+38f;
            for (uint32_t k = 0; k < K; ++k) {
                ls[k] = logsigmoidf(lt[picked[k]]);
                if (ls[k] > mx) mx = ls[k];
            }
            float denom = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ls[k] = expf(ls[k] - mx);
                denom += ls[k];
            }
            const float inv = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t e = picked[k];
                const uint64_t out_i = (uint64_t)t * K + k;
                top_idx[out_i] = (int32_t)e;
                top_slot[out_i] = slot_of ? slot_of[e] : -1;
                top_w[out_i] = ls[k] * inv;
                if (d_hits) atomicAdd(&d_hits[e], 1u);
            }
        }
        return;
    }

    __shared__ float sh_sc[512];
    __shared__ uint8_t picked_mask[512];
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    __shared__ uint32_t picked[16];

    for (uint32_t e = tid; e < NE; e += blockDim.x) {
        float lv = lt[e];
        float s = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
        sh_sc[e] = isfinite(s) ? s : -INFINITY;
        picked_mask[e] = 0;
    }
    __syncthreads();

    for (uint32_t k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint32_t best_e = 0xffffffffu;
        for (uint32_t e = tid; e < NE; e += blockDim.x) {
            if (picked_mask[e]) continue;
            float s = sh_sc[e];
            if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, off);
            uint32_t oi = __shfl_down_sync(0xffffffffu, best_e, off);
            if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
        }
        if (lane == 0u) { sh_v[warp] = best; sh_i[warp] = best_e; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sh_v[0];
            uint32_t be = sh_i[0];
            for (uint32_t w = 1; w < nwarps; ++w) {
                if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < be)) { bv = sh_v[w]; be = sh_i[w]; }
            }
            if (be >= NE) be = k % NE;
            picked[k] = be;
            picked_mask[be] = 1;
            sh_sc[be] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float ls[16];
        float mx = -3.402823466e+38f;
        for (uint32_t k = 0; k < K; ++k) {
            ls[k] = logsigmoidf(lt[picked[k]]);
            if (ls[k] > mx) mx = ls[k];
        }
        float denom = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = picked[k];
            top_idx[(uint64_t)t * K + k] = (int32_t)e;
            top_slot[(uint64_t)t * K + k] = slot_of ? slot_of[e] : -1;
            top_w[(uint64_t)t * K + k] = ls[k] * mult;
            if (d_hits) atomicAdd(&d_hits[e], 1u);
        }
    }
}

// ---- 9. V100 Native MXFP4 Expert Kernels (VRAM-resident slots only; misses skipped -> CPU) ----
// Branchless register-only FP4 E2M1 decode (2x-scaled integer magnitude -> float, zero __constant__ serialization!).
__device__ __forceinline__ float fp4_e2m1_2x(uint32_t q) {
    const uint32_t k = q & 7u;
    const uint32_t word = (k < 4u) ? 0x03020100u : 0x0C080604u;
    const float mag = (float)((word >> ((k & 3u) << 3)) & 0xFFu);
    return (q & 8u) ? -mag : mag;
}

// Direct register-only FP4 E2M1 (2x-scaled) -> IEEE-754 FP16 half2 via 1-cycle Volta PTX prmt.b32!
// Byte 0 of lo4 (0x42403C00) is 0x00, so prmt.b32 packs [0x00, hi(n0), 0x00, hi(n1)] in ONE instruction!
// Exact FP16 high-bytes for {0,1,2,3,4,6,8,12} are {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}.
__device__ __forceinline__ __half2 fp4_byte_to_h2(uint32_t b) {
    const uint32_t sel = ((b & 7u) << 4) | ((b & 0x70u) << 8);
    uint32_t h2;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h2) : "r"(0x42403C00u), "r"(0x4A484644u), "r"(sel));
    h2 |= ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    return *reinterpret_cast<const __half2*>(&h2);
}

// Load-time MXFP4 AOS (17B/blk) -> SOA (16B-aligned uint4 quants + uint8_t scales, +0B VRAM!) repack kernel (Issue #45)
// Grid: (ceil(total_blocks / 256)), blockDim = 256. Converts 1 matrix of (n_rows x nb_per_row) blocks.
__global__ void mxfp4_aos_to_soa_kernel(uint8_t* __restrict__ dst_soa,
                                        const uint8_t* __restrict__ src_aos,
                                        uint64_t total_blocks) {
    const uint64_t bi = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total_blocks) return;
    const uint8_t* blk = src_aos + bi * 17ull;
    uint8_t* dst_q = dst_soa + bi * 16ull;
    uint8_t* dst_s = dst_soa + total_blocks * 16ull + bi;
    dst_s[0] = blk[0];
    // Read 16 quant bytes via aligned 32-bit loads + funnelshift and write 16B aligned uint4!
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk + 1);
    const uint32_t shift = (uint32_t)(addr & 3u) * 8u;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    uint32_t r0 = p32[0], r1 = p32[1], r2 = p32[2], r3 = p32[3];
    uint4 out_q;
    if (shift == 0u) {
        out_q = make_uint4(r0, r1, r2, r3);
    } else {
        uint32_t r4 = p32[4];
        out_q = make_uint4(__funnelshift_r(r0, r1, shift),
                           __funnelshift_r(r1, r2, shift),
                           __funnelshift_r(r2, r3, shift),
                           __funnelshift_r(r3, r4, shift));
    }
    *reinterpret_cast<uint4*>(dst_q) = out_q;
}

// 16B-aligned SOA MXFP4 single-block dot product: 1x LDG.128 (uint4) + 1x LDG.8 + PTX prmt.b32 + HFMA2!
// ZERO __funnelshift_r, ZERO 5th word load, ZERO +17.6% over-fetch!
__device__ __forceinline__ float mxfp4_dot1_blk_soa_prmt_h2(const uint4* __restrict__ q16,
                                                            const uint8_t* __restrict__ sc,
                                                            const __half2* __restrict__ hx) {
    const uint4 q = __ldg(q16);
    const float d = ue8m0_f32(__ldg(sc)) * 0.5f;
    __half2 s2 = __floats2half2_rn(0.0f, 0.0f);
    s2 = __hfma2(fp4_byte_to_h2(q.x & 0xffu),         hx[0],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.x >> 8) & 0xffu),  hx[1],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.x >> 16) & 0xffu), hx[2],  s2);
    s2 = __hfma2(fp4_byte_to_h2(q.x >> 24),           hx[3],  s2);
    s2 = __hfma2(fp4_byte_to_h2(q.y & 0xffu),         hx[4],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.y >> 8) & 0xffu),  hx[5],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.y >> 16) & 0xffu), hx[6],  s2);
    s2 = __hfma2(fp4_byte_to_h2(q.y >> 24),           hx[7],  s2);
    s2 = __hfma2(fp4_byte_to_h2(q.z & 0xffu),         hx[8],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.z >> 8) & 0xffu),  hx[9],  s2);
    s2 = __hfma2(fp4_byte_to_h2((q.z >> 16) & 0xffu), hx[10], s2);
    s2 = __hfma2(fp4_byte_to_h2(q.z >> 24),           hx[11], s2);
    s2 = __hfma2(fp4_byte_to_h2(q.w & 0xffu),         hx[12], s2);
    s2 = __hfma2(fp4_byte_to_h2((q.w >> 8) & 0xffu),  hx[13], s2);
    s2 = __hfma2(fp4_byte_to_h2((q.w >> 16) & 0xffu), hx[14], s2);
    s2 = __hfma2(fp4_byte_to_h2(q.w >> 24),           hx[15], s2);
    const float2 sf = __half22float2(s2);
    return d * (sf.x + sf.y);
}

// Load-time FP16 -> MXFP4 SOA conversion for a draft-only LM head (428 MiB at V=262144, D=3072).
// Layout matches the expert SOA quants: [total_blocks * 16B nibble pairs][total_blocks scale bytes].
__global__ void fp16_to_mxfp4_soa_kernel(uint8_t* __restrict__ dst_soa,
                                         const __half* __restrict__ src,
                                         uint64_t local_blocks,
                                         uint64_t block_off,
                                         uint64_t full_blocks) {
    const uint64_t bi = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= local_blocks) return;
    const uint64_t gbi = block_off + bi;
    const __half* row = src + bi * 32ull;
    float v[32];
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __half2float(row[i]);
        mx = fmaxf(mx, fabsf(v[i]));
    }
    int E = 0;
    if (mx > 0.0f) {
        const float r = mx / 6.0f;
        const uint32_t bits = __float_as_uint(r);
        int exp2 = (int)((bits >> 23) & 0xffu) - 127;
        const bool exact_pow2 = ((bits & 0x7fffffu) == 0u);
        E = exp2 + (exact_pow2 ? 0 : 1);
        if (E < -126) E = -126;
        if (E > 127) E = 127;
    }
    dst_soa[full_blocks * 16ull + gbi] = (uint8_t)(E + 127);
    const float inv_scale = ldexpf(1.0f, -E);
    uint8_t packed[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint32_t nib[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float t = v[j * 2 + k] * inv_scale;
            const float a = fabsf(t);
            uint32_t c = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u
                       : (a < 1.75f) ? 3u : (a < 2.5f) ? 4u : (a < 3.5f) ? 5u
                       : (a < 5.0f) ? 6u : 7u;
            if (c != 0u && t < 0.0f) c |= 8u;
            nib[k] = c;
        }
        packed[j] = (uint8_t)((nib[0] & 0xfu) | ((nib[1] & 0xfu) << 4));
    }
    *reinterpret_cast<uint4*>(dst_soa + gbi * 16ull) = *reinterpret_cast<const uint4*>(packed);
}

// T=1 MXFP4 SOA GEMV for the standard MTP draft LM head (half the HBM2 traffic of INT8, 4x less than FP16).
// Draft-only: the FP16 verified target path is untouched, so greedy output stays bit-exact.
__global__ void mxfp4_lmhead_gemv_kernel(float* __restrict__ out,
                                         const uint8_t* __restrict__ W_soa,
                                         const float* __restrict__ x,
                                         uint32_t out_dim, uint32_t in_dim) {
    __shared__ __half2 sh_xh[2048];
    const uint32_t half_in = in_dim >> 1;
    for (uint32_t i = threadIdx.x; i < half_in; i += blockDim.x) {
        sh_xh[i] = __floats2half2_rn(x[2u * i], x[2u * i + 1u]);
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;
    const uint32_t n_blocks = in_dim >> 5;
    const uint64_t total_blocks = (uint64_t)out_dim * n_blocks;
    const uint4* q_rows = reinterpret_cast<const uint4*>(W_soa) + (uint64_t)row0 * n_blocks;
    const uint8_t* s_rows = W_soa + total_blocks * 16ull + (uint64_t)row0 * n_blocks;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const __half2* hx = sh_xh + b * 16u;
        acc0 += mxfp4_dot1_blk_soa_prmt_h2(q_rows + b, s_rows + b, hx);
        if (has1) acc1 += mxfp4_dot1_blk_soa_prmt_h2(q_rows + n_blocks + b, s_rows + n_blocks + b, hx);
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    if (lane == 0u) {
        out[row0] = acc0;
        if (has1) out[row0 + 1u] = acc1;
    }
}

// Batched (Rows=2..4) MXFP4 SOA single-block dot: decodes 16 weight half2 pairs ONCE and reuses across Rows tokens.
template <int Rows>
__device__ __forceinline__ void mxfp4_dot1_blk_soa_prmt_h2_batch(
        const uint4* __restrict__ q16, const uint8_t* __restrict__ sc,
        const __half2* const hx[Rows], float out[Rows]) {
    const uint4 q = __ldg(q16);
    const float d = ue8m0_f32(__ldg(sc)) * 0.5f;
    __half2 s2[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) s2[r] = __floats2half2_rn(0.0f, 0.0f);
    auto step = [&](uint32_t byte, int idx) {
        const __half2 w = fp4_byte_to_h2(byte);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) s2[r] = __hfma2(w, hx[r][idx], s2[r]);
    };
    step(q.x & 0xffu, 0);         step((q.x >> 8) & 0xffu, 1);
    step((q.x >> 16) & 0xffu, 2); step(q.x >> 24, 3);
    step(q.y & 0xffu, 4);         step((q.y >> 8) & 0xffu, 5);
    step((q.y >> 16) & 0xffu, 6); step(q.y >> 24, 7);
    step(q.z & 0xffu, 8);         step((q.z >> 8) & 0xffu, 9);
    step((q.z >> 16) & 0xffu, 10); step(q.z >> 24, 11);
    step(q.w & 0xffu, 12);        step((q.w >> 8) & 0xffu, 13);
    step((q.w >> 16) & 0xffu, 14); step(q.w >> 24, 15);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float2 sf = __half22float2(s2[r]);
        out[r] += d * (sf.x + sf.y);
    }
}

template <int Rows>
__global__ void mxfp4_lmhead_gemv_batch_kernel(float* __restrict__ out,
                                               const uint8_t* __restrict__ W_soa,
                                               const float* __restrict__ x,
                                               uint32_t out_dim, uint32_t in_dim) {
    __shared__ __half2 sh_xh[Rows][2048];
    const uint32_t half_in = in_dim >> 1;
    for (uint32_t i = threadIdx.x; i < half_in; i += blockDim.x) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float* xr = x + (uint64_t)r * in_dim;
            sh_xh[r][i] = __floats2half2_rn(xr[2u * i], xr[2u * i + 1u]);
        }
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 2u;
    if (row0 >= out_dim) return;
    const bool has1 = (row0 + 1u) < out_dim;
    const uint32_t n_blocks = in_dim >> 5;
    const uint64_t total_blocks = (uint64_t)out_dim * n_blocks;
    const uint4* q0 = reinterpret_cast<const uint4*>(W_soa) + (uint64_t)row0 * n_blocks;
    const uint8_t* s0 = W_soa + total_blocks * 16ull + (uint64_t)row0 * n_blocks;
    float acc0[Rows], acc1[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const __half2* hx[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) hx[r] = &sh_xh[r][b * 16u];
        mxfp4_dot1_blk_soa_prmt_h2_batch<Rows>(q0 + b, s0 + b, hx, acc0);
        if (has1) mxfp4_dot1_blk_soa_prmt_h2_batch<Rows>(q0 + n_blocks + b, s0 + n_blocks + b, hx, acc1);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc0[r] = warp_sum(acc0[r]);
        if (has1) acc1[r] = warp_sum(acc1[r]);
        if (lane == 0u) {
            out[(uint64_t)r * out_dim + row0] = acc0[r];
            if (has1) out[(uint64_t)r * out_dim + row0 + 1u] = acc1[r];
        }
    }
}

// Same 16B SOA block dot, but decoding the FP4 byte via a 256-entry shared-memory LUT
// (built from fp4_byte_to_h2, so bit-identical to the prmt path) instead of ~10 ALU ops/byte.
// Decode MXFP4 MoE kernels are ALU-issue limited at ~55-60% HBM2 peak; replacing the
// prmt+mask+shift+sign sequence with 1 LDS.32 raises occupancy/bandwidth at +1 KiB SMEM.
__device__ __forceinline__ float mxfp4_dot1_blk_soa_lut_h2(const uint4* __restrict__ q16,
                                                           const uint8_t* __restrict__ sc,
                                                           const __half2* __restrict__ hx,
                                                           const __half2* __restrict__ lut) {
    const uint4 q = __ldg(q16);
    const float d = ue8m0_f32(__ldg(sc)) * 0.5f;
    __half2 s2 = __floats2half2_rn(0.0f, 0.0f);
    s2 = __hfma2(lut[q.x & 0xffu],         hx[0],  s2);
    s2 = __hfma2(lut[(q.x >> 8) & 0xffu],  hx[1],  s2);
    s2 = __hfma2(lut[(q.x >> 16) & 0xffu], hx[2],  s2);
    s2 = __hfma2(lut[q.x >> 24],           hx[3],  s2);
    s2 = __hfma2(lut[q.y & 0xffu],         hx[4],  s2);
    s2 = __hfma2(lut[(q.y >> 8) & 0xffu],  hx[5],  s2);
    s2 = __hfma2(lut[(q.y >> 16) & 0xffu], hx[6],  s2);
    s2 = __hfma2(lut[q.y >> 24],           hx[7],  s2);
    s2 = __hfma2(lut[q.z & 0xffu],         hx[8],  s2);
    s2 = __hfma2(lut[(q.z >> 8) & 0xffu],  hx[9],  s2);
    s2 = __hfma2(lut[(q.z >> 16) & 0xffu], hx[10], s2);
    s2 = __hfma2(lut[q.z >> 24],           hx[11], s2);
    s2 = __hfma2(lut[q.w & 0xffu],         hx[12], s2);
    s2 = __hfma2(lut[(q.w >> 8) & 0xffu],  hx[13], s2);
    s2 = __hfma2(lut[(q.w >> 16) & 0xffu], hx[14], s2);
    s2 = __hfma2(lut[q.w >> 24],           hx[15], s2);
    const float2 sf = __half22float2(s2);
    return d * (sf.x + sf.y);
}

// 17-byte MXFP4 single-block dot product using 5x aligned 32-bit __ldg + 1-cycle PTX prmt.b32 + native Volta HFMA2!
// Accumulates 16 pairs in FP16x2 within each 32-elem block, then scales & accumulates in FP32 across blocks.
__device__ __forceinline__ float mxfp4_dot1_blk_prmt_h2(const uint8_t* __restrict__ blk,
                                                        const __half2* __restrict__ hx,
                                                        bool split_half) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
    const uint32_t shift = (uint32_t)(addr & 3u) * 8u;
    const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    const uint32_t r0 = __ldg(base + 0);
    const uint32_t r1 = __ldg(base + 1);
    const uint32_t r2 = __ldg(base + 2);
    const uint32_t r3 = __ldg(base + 3);
    const uint32_t r4 = __ldg(base + 4);
    const float d = ue8m0_f32((uint8_t)((r0 >> shift) & 0xffu)) * 0.5f;
    const uint32_t s8 = (shift + 8u) & 31u;
    const uint32_t q0 = (shift == 24u) ? r1 : __funnelshift_r(r0, r1, s8);
    const uint32_t q1 = (shift == 24u) ? r2 : __funnelshift_r(r1, r2, s8);
    const uint32_t q2 = (shift == 24u) ? r3 : __funnelshift_r(r2, r3, s8);
    const uint32_t q3 = (shift == 24u) ? r4 : __funnelshift_r(r3, r4, s8);
    if (!split_half) {
        __half2 s2 = __floats2half2_rn(0.0f, 0.0f);
        s2 = __hfma2(fp4_byte_to_h2(q0 & 0xffu),         hx[0],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q0 >> 8) & 0xffu),  hx[1],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q0 >> 16) & 0xffu), hx[2],  s2);
        s2 = __hfma2(fp4_byte_to_h2(q0 >> 24),           hx[3],  s2);
        s2 = __hfma2(fp4_byte_to_h2(q1 & 0xffu),         hx[4],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q1 >> 8) & 0xffu),  hx[5],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q1 >> 16) & 0xffu), hx[6],  s2);
        s2 = __hfma2(fp4_byte_to_h2(q1 >> 24),           hx[7],  s2);
        s2 = __hfma2(fp4_byte_to_h2(q2 & 0xffu),         hx[8],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q2 >> 8) & 0xffu),  hx[9],  s2);
        s2 = __hfma2(fp4_byte_to_h2((q2 >> 16) & 0xffu), hx[10], s2);
        s2 = __hfma2(fp4_byte_to_h2(q2 >> 24),           hx[11], s2);
        s2 = __hfma2(fp4_byte_to_h2(q3 & 0xffu),         hx[12], s2);
        s2 = __hfma2(fp4_byte_to_h2((q3 >> 8) & 0xffu),  hx[13], s2);
        s2 = __hfma2(fp4_byte_to_h2((q3 >> 16) & 0xffu), hx[14], s2);
        s2 = __hfma2(fp4_byte_to_h2(q3 >> 24),           hx[15], s2);
        const float2 sf = __half22float2(s2);
        return d * (sf.x + sf.y);
    } else {
        float s = 0.0f;
        const __half* h1 = reinterpret_cast<const __half*>(hx);
        const uint32_t qs[4] = {q0, q1, q2, q3};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t ww = qs[wi];
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                int j = wi * 4 + jj;
                uint32_t b = (ww >> (jj * 8)) & 0xffu;
                s = fmaf(fp4_e2m1_2x(b & 15u), __half2float(h1[j]), s);
                s = fmaf(fp4_e2m1_2x(b >> 4),  __half2float(h1[j + 16]), s);
            }
        }
        return d * s;
    }
}

// Grid: (ceil(FE / 16), T * K), blockDim = 128 (4 warps x 4 rows/warp = 16 rows/block, PRMT + HFMA2)
__global__ void mxfp4_moe_up_sqrelu_kernel(__half* __restrict__ h_out,
                                           const float* __restrict__ latent,
                                           const int32_t* __restrict__ top_slot,
                                           const uint8_t* __restrict__ expert_cache,
                                           uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
                                           uint64_t w1_row_bytes, uint64_t expert_stride_bytes,
                                           float clamp_scale, bool split_half, bool use_soa = false) {
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K) return;
    const int32_t slot = top_slot[tk];
    if (slot < 0) return; // CPU-offloaded miss: skip on GPU!

    // Cache latent[t, 0..LD-1] pre-converted to __half2 in __shared__ (only 1.5 KB for LD=768!)
    __shared__ __align__(16) __half2 sh_xh[512];
    const uint32_t t = tk / K;
    const float2* lat2 = reinterpret_cast<const float2*>(latent + (uint64_t)t * LD);
    const uint32_t half_ld = LD >> 1;
    for (uint32_t d = threadIdx.x; d < half_ld; d += blockDim.x) {
        const float2 v = lat2[d];
        sh_xh[d] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 4u;
    if (row0 >= FE) return;

    const uint32_t n_blocks = LD >> 5;
    // Fast 8-lane sub-warp path for LD == 768 (n_blocks == 24): 4 sub-warps x 8 lanes = 4 rows/warp, 0% idle lanes!
    if (n_blocks == 24u) {
        const uint32_t sub = lane >> 3;     // 0..3 -> row0 + sub
        const uint32_t l8  = lane & 7u;     // 0..7 -> blocks l8, l8+8, l8+16
        const uint32_t row = row0 + sub;
        if (row >= FE) return;
        const uint8_t* exp_base = expert_cache + (uint64_t)slot * expert_stride_bytes;
        float acc = 0.0f;
        if (use_soa) {
            const uint64_t total_blks = (uint64_t)FE * 24ull;
            const uint4* q_row = reinterpret_cast<const uint4*>(exp_base) + (uint64_t)row * 24ull;
            const uint8_t* s_row = exp_base + total_blks * 16ull + (uint64_t)row * 24ull;
            #pragma unroll
            for (uint32_t step = 0; step < 3u; ++step) {
                const uint32_t b = l8 + step * 8u;
                __half2 hx[16];
                const uint4* x4 = reinterpret_cast<const uint4*>(sh_xh + b * 16u);
                uint4* h4 = reinterpret_cast<uint4*>(hx);
                h4[0] = x4[0]; h4[1] = x4[1]; h4[2] = x4[2]; h4[3] = x4[3];
                acc += mxfp4_dot1_blk_soa_prmt_h2(q_row + b, s_row + b, hx);
            }
        } else {
            const uint8_t* wr = exp_base + (uint64_t)row * w1_row_bytes;
            #pragma unroll
            for (uint32_t step = 0; step < 3u; ++step) {
                const uint32_t b = l8 + step * 8u;
                __half2 hx[16];
                const uint4* x4 = reinterpret_cast<const uint4*>(sh_xh + b * 16u);
                uint4* h4 = reinterpret_cast<uint4*>(hx);
                h4[0] = x4[0]; h4[1] = x4[1]; h4[2] = x4[2]; h4[3] = x4[3];
                acc += mxfp4_dot1_blk_prmt_h2(wr + (uint64_t)b * 17u, hx, split_half);
            }
        }
        // 3-step 8-lane sub-warp reduction (no cross-subwarp interference!)
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (l8 == 0u) {
            h_out[(uint64_t)tk * FE + row] = __float2half_rn(clamp_sqreluf(acc, clamp_scale));
        }
        return;
    }

    const uint8_t* exp_base = expert_cache + (uint64_t)slot * expert_stride_bytes;
    const uint8_t* wb = exp_base + (uint64_t)row0 * w1_row_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (use_soa) {
        const uint64_t total_blks = (uint64_t)FE * (uint64_t)n_blocks;
        const uint4* q_base = reinterpret_cast<const uint4*>(exp_base) + (uint64_t)row0 * (uint64_t)n_blocks;
        const uint8_t* s_base = exp_base + total_blks * 16ull + (uint64_t)row0 * (uint64_t)n_blocks;
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            __half2 hx[16];
            const uint4* x4 = reinterpret_cast<const uint4*>(sh_xh + b * 16u);
            uint4* h4 = reinterpret_cast<uint4*>(hx);
            h4[0] = x4[0]; h4[1] = x4[1]; h4[2] = x4[2]; h4[3] = x4[3];
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {
                if (row0 + r < FE) {
                    acc[r] += mxfp4_dot1_blk_soa_prmt_h2(
                        q_base + (uint64_t)r * n_blocks + b,
                        s_base + (uint64_t)r * n_blocks + b, hx);
                }
            }
        }
    } else {
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            __half2 hx[16];
            const uint4* x4 = reinterpret_cast<const uint4*>(sh_xh + b * 16u);
            uint4* h4 = reinterpret_cast<uint4*>(hx);
            h4[0] = x4[0]; h4[1] = x4[1]; h4[2] = x4[2]; h4[3] = x4[3];
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {
                if (row0 + r < FE) {
                    acc[r] += mxfp4_dot1_blk_prmt_h2(wb + (uint64_t)r * w1_row_bytes + (uint64_t)b * 17u, hx, split_half);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0u && (row0 + r) < FE) {
            h_out[(uint64_t)tk * FE + row0 + r] = __float2half_rn(clamp_sqreluf(v, clamp_scale));
        }
    }
}

// Grid: (ceil(LD / 4), T), blockDim = 320 (10 warps x 4 rows/warp -> 1 full wave for K=10!)
__global__ void mxfp4_moe_down_accum_kernel(float* __restrict__ out,
                                            const __half* __restrict__ h_in,
                                            const int32_t* __restrict__ top_slot,
                                            const float* __restrict__ top_w,
                                            const uint8_t* __restrict__ expert_cache,
                                            uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
                                            uint64_t w1_bytes, uint64_t w2_row_bytes,
                                            uint64_t expert_stride_bytes, bool split_half, bool use_soa = false) {
    const uint32_t row0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    if (t >= T || row0 >= LD) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nwarps = blockDim.x >> 5;
    const uint32_t n_blocks = FE >> 5;
    __shared__ __align__(16) __half2 s_fp4_lut[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        s_fp4_lut[i] = fp4_byte_to_h2(i);
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = warp; k < K; k += nwarps) {
        const uint32_t tk = t * K + k;
        const int32_t slot = top_slot[tk];
        if (slot < 0) continue; // CPU miss!
        const float wk = top_w[tk];
        const uint8_t* w2_base = expert_cache + (uint64_t)slot * expert_stride_bytes + w1_bytes;
        const __half* xk = h_in + (uint64_t)tk * FE;
        float kacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (use_soa) {
            const uint64_t total_blks = (uint64_t)LD * (uint64_t)n_blocks;
            const uint4* q_base = reinterpret_cast<const uint4*>(w2_base) + (uint64_t)row0 * n_blocks;
            const uint8_t* s_base = w2_base + total_blks * 16ull + (uint64_t)row0 * n_blocks;
            for (uint32_t b = lane; b < n_blocks; b += 32u) {
                __half2 hx[16];
                const uint4* x4 = reinterpret_cast<const uint4*>(xk + (uint64_t)b * 32u);
                uint4* h4 = reinterpret_cast<uint4*>(hx);
                h4[0] = __ldg(x4 + 0); h4[1] = __ldg(x4 + 1); h4[2] = __ldg(x4 + 2); h4[3] = __ldg(x4 + 3);
                #pragma unroll
                for (uint32_t r = 0; r < 4; ++r) {
                    if (row0 + r < LD) {
                kacc[r] += mxfp4_dot1_blk_soa_prmt_h2(q_base + (uint64_t)r * n_blocks + b,
                                                      s_base + (uint64_t)r * n_blocks + b, hx);
                    }
                }
            }
        } else {
            const uint8_t* wb = w2_base + (uint64_t)row0 * w2_row_bytes;
            for (uint32_t b = lane; b < n_blocks; b += 32u) {
                __half2 hx[16];
                const uint4* x4 = reinterpret_cast<const uint4*>(xk + (uint64_t)b * 32u);
                uint4* h4 = reinterpret_cast<uint4*>(hx);
                h4[0] = __ldg(x4 + 0); h4[1] = __ldg(x4 + 1); h4[2] = __ldg(x4 + 2); h4[3] = __ldg(x4 + 3);
                #pragma unroll
                for (uint32_t r = 0; r < 4; ++r) {
                    if (row0 + r < LD) {
                        kacc[r] += mxfp4_dot1_blk_prmt_h2(wb + (uint64_t)r * w2_row_bytes + (uint64_t)b * 17u, hx, split_half);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) acc[r] = fmaf(wk, kacc[r], acc[r]);
    }
    __shared__ float sh[4][10];
    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0u) sh[r][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint64_t off = (uint64_t)t * LD + row0;
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            if (row0 + r < LD) {
                float s = 0.0f;
                #pragma unroll
                for (uint32_t w = 0; w < 10u; ++w) {
                    if (w < nwarps) s += sh[r][w];
                }
                out[off + r] = s;
            }
        }
    }
}

// Specialized SOA decode up kernel for the model's LD=768 (24 MXFP4 blocks/row) shape.
// The generic kernel keeps AOS + non-24-block paths live (56 regs -> 9 blocks/SM); this one
// compiles to 40 regs -> 12 blocks/SM (48 warps = 75% occupancy) with identical math/output.
__global__ void mxfp4_moe_up_sqrelu_soa768_kernel(
    __half* __restrict__ h_out,
    const float* __restrict__ latent,
    const int32_t* __restrict__ top_slot,
    const uint8_t* __restrict__ expert_cache,
    uint32_t T, uint32_t K, uint32_t FE,
    uint64_t expert_stride_bytes, float clamp_scale) {
    constexpr uint32_t LD = 768u;
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K) return;
    const int32_t slot = top_slot[tk];
    if (slot < 0) return;
    __shared__ __align__(16) __half2 sh_xh[512];
    const uint32_t t = tk / K;
    const float2* lat2 = reinterpret_cast<const float2*>(latent + (uint64_t)t * LD);
    for (uint32_t d = threadIdx.x; d < (LD >> 1); d += blockDim.x) {
        const float2 v = lat2[d];
        sh_xh[d] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * 4u;
    if (row0 >= FE) return;
    const uint32_t sub = lane >> 3;
    const uint32_t l8 = lane & 7u;
    const uint32_t row = row0 + sub;
    if (row >= FE) return;
    const uint8_t* exp_base = expert_cache + (uint64_t)slot * expert_stride_bytes;
    const uint64_t total_blks = (uint64_t)FE * 24ull;
    const uint4* q_row = reinterpret_cast<const uint4*>(exp_base) + (uint64_t)row * 24ull;
    const uint8_t* s_row = exp_base + total_blks * 16ull + (uint64_t)row * 24ull;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t b = l8 + step * 8u;
        __half2 hx[16];
        const uint4* x4 = reinterpret_cast<const uint4*>(sh_xh + b * 16u);
        uint4* h4 = reinterpret_cast<uint4*>(hx);
        h4[0] = x4[0]; h4[1] = x4[1]; h4[2] = x4[2]; h4[3] = x4[3];
        acc += mxfp4_dot1_blk_soa_prmt_h2(q_row + b, s_row + b, hx);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (l8 == 0u) h_out[(uint64_t)tk * FE + row] = __float2half_rn(clamp_sqreluf(acc, clamp_scale));
}

// SOA-only decode down kernel split into a template over output rows/block (ROWS) and warps/block
// (WARPS). The monolithic kernel above kept both AOS and SOA paths live, costing 96 regs/thread
// (2 blocks x 10 warps = 20 warps/SM). Separating the SOA path drops to 54-72 regs and enables
// 25-35 warps/SM. WARPS=10 preserves the original expert/warp summation order bit-for-bit;
// ROWS=2 halves per-block row work and doubles the grid.
template <int ROWS, int WARPS>
__global__ void mxfp4_moe_down_accum_soa_kernel(
    float* __restrict__ out,
    const __half* __restrict__ h_in,
    const int32_t* __restrict__ top_slot,
    const float* __restrict__ top_w,
    const uint8_t* __restrict__ expert_cache,
    uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
    uint64_t w1_bytes, uint64_t expert_stride_bytes) {
    const uint32_t row0 = blockIdx.x * (uint32_t)ROWS;
    const uint32_t t = blockIdx.y;
    if (t >= T || row0 >= LD) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = FE >> 5;
    __shared__ __align__(16) __half2 s_fp4_lut[256];
    __shared__ float sh[ROWS][WARPS];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) s_fp4_lut[i] = fp4_byte_to_h2(i);
    __syncthreads();
    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint32_t k = warp; k < K; k += (uint32_t)WARPS) {
        const uint32_t tk = t * K + k;
        const int32_t slot = top_slot[tk];
        if (slot < 0) continue;
        const float wk = top_w[tk];
        const uint8_t* w2_base = expert_cache + (uint64_t)slot * expert_stride_bytes + w1_bytes;
        const __half* xk = h_in + (uint64_t)tk * FE;
        float kacc[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) kacc[r] = 0.0f;
        const uint64_t total_blks = (uint64_t)LD * (uint64_t)n_blocks;
        const uint4* q_base = reinterpret_cast<const uint4*>(w2_base) + (uint64_t)row0 * n_blocks;
        const uint8_t* s_base = w2_base + total_blks * 16ull + (uint64_t)row0 * n_blocks;
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            __half2 hx[16];
            const uint4* x4 = reinterpret_cast<const uint4*>(xk + (uint64_t)b * 32u);
            uint4* h4 = reinterpret_cast<uint4*>(hx);
            h4[0] = __ldg(x4 + 0); h4[1] = __ldg(x4 + 1);
            h4[2] = __ldg(x4 + 2); h4[3] = __ldg(x4 + 3);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (row0 + (uint32_t)r < LD) {
                    kacc[r] += mxfp4_dot1_blk_soa_lut_h2(
                        q_base + (uint64_t)r * n_blocks + b,
                        s_base + (uint64_t)r * n_blocks + b, hx, s_fp4_lut);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = fmaf(wk, kacc[r], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0u) sh[r][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < (uint32_t)ROWS) {
        const uint32_t r = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < (uint32_t)WARPS; ++w) s += sh[r][w];
        if (row0 + r < LD) out[(uint64_t)t * LD + row0 + r] = s;
    }
}

// ---- 9b. V100 FP16 Tensor Core Batched MXFP4 MoE Prefill Kernels (Inkling-2-Mini style) ----
__global__ void moe_gather_f32_to_f16_kernel(__half* __restrict__ dst,
                                             const float* __restrict__ latent,
                                             const int32_t* __restrict__ tok_idx,
                                             uint32_t n_pairs, uint32_t LD) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = blockIdx.y;
    if (i >= n_pairs || d >= LD) return;
    const int32_t t = tok_idx[i];
    dst[(uint64_t)i * LD + d] = __float2half_rn(clamp_f16_range(latent[(uint64_t)t * LD + d]));
}

// Issue #190: LD%4==0 vectorized path (float4 load -> uint2 half store, 4 rows/block worth of work
// per thread-block wave). Same per-element clamp_f16_range + round-to-nearest as the scalar kernel.
__global__ void moe_gather_f32_to_f16_vec4_kernel(__half* __restrict__ dst,
                                                  const float* __restrict__ latent,
                                                  const int32_t* __restrict__ tok_idx,
                                                  uint32_t LD4, uint32_t total4) {
    constexpr uint32_t kItems = 4u;
    const uint32_t base = blockIdx.x * (blockDim.x * kItems) + threadIdx.x;
    const float4* lat4 = reinterpret_cast<const float4*>(latent);
    #pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t idx = base + k * blockDim.x;
        if (idx >= total4) return;
        const uint32_t i = idx / LD4;
        const uint32_t d4 = idx - i * LD4;
        const int32_t t = __ldg(tok_idx + i);
        const float4 v = lat4[(uint64_t)t * LD4 + d4];
        store_f16x4(dst + ((uint64_t)i * LD4 + d4) * 4u, v);
    }
}

inline void launch_moe_gather_f32_to_f16(__half* dst, const float* latent, const int32_t* tok_idx,
                                         uint32_t n_pairs, uint32_t LD, cudaStream_t stream) {
    if (n_pairs == 0u || LD == 0u) return;
    if ((LD & 3u) == 0u) {
        const uint32_t LD4 = LD >> 2;
        const uint64_t total64 = (uint64_t)n_pairs * (uint64_t)LD4;
        if (total64 <= 0xffffffffull) {
            const uint32_t total4 = (uint32_t)total64;
            const uint32_t grid = (total4 + 1023u) / 1024u;
            moe_gather_f32_to_f16_vec4_kernel<<<grid, 256u, 0, stream>>>(
                dst, latent, tok_idx, LD4, total4);
            return;
        }
    }
    dim3 gg((uint32_t)((LD + 255u) / 256u), (uint32_t)n_pairs);
    moe_gather_f32_to_f16_kernel<<<gg, 256u, 0, stream>>>(dst, latent, tok_idx, n_pairs, LD);
}

__global__ void sqrelu_f32_to_f16_kernel(__half* __restrict__ dst,
                                         const float* __restrict__ src,
                                         uint32_t count, float clamp_scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2half_rn(clamp_f16_range(clamp_sqreluf(src[i], clamp_scale)));
}

struct MoETile {
    uint64_t blob_off; // byte offset from blob_base (d_expert_cache or d_pp_stage[b])
    int32_t  x_off;    // starting row in d_moe_x_f16 / d_moe_y_f32
    int32_t  h_off;    // starting row in d_moe_h_f16 (sub-batch local)
    int32_t  cnt;      // total rows for this expert
    int32_t  m_local;  // row offset within this expert (multiple of 32)
    int32_t  n_tile;   // N tile index (multiple of 64)
};

// Issue #142: shared output epilogue for grouped MXFP4 GEMMs.
//   IS_W1: H_f16[row, col] = half(clamp_f16_range(clamp_sqreluf(v, clamp_scale)))
//   W2 with tok_idx: routed_out[tok_idx[row], col] += v * tok_w[row]  (weighted atomic scatter fusion)
//   W2 without tok_idx: Y_f32[row, col] = v  (legacy staging path)
template <bool IS_W1>
__device__ __forceinline__ void moe_grouped_write_out(void* __restrict__ out_ptr,
                                                      int out_row0, int m_loc, int N, int n_abs,
                                                      float v, float clamp_scale,
                                                      const int32_t* __restrict__ tok_idx,
                                                      const float* __restrict__ tok_w) {
    const uint64_t row = (uint64_t)(out_row0 + m_loc);
    if constexpr (IS_W1) {
        __half* ho = static_cast<__half*>(out_ptr);
        ho[row * (uint64_t)N + (uint64_t)n_abs] =
            __float2half_rn(clamp_f16_range(clamp_sqreluf(v, clamp_scale)));
    } else if (tok_idx != nullptr) {
        const int32_t t = __ldg(tok_idx + row);
        const float w = __ldg(tok_w + row);
        atomicAdd(static_cast<float*>(out_ptr) + (uint64_t)t * (uint64_t)N + (uint64_t)n_abs, v * w);
    } else {
        static_cast<float*>(out_ptr)[row * (uint64_t)N + (uint64_t)n_abs] = v;
    }
}

// Persistent Grouped Fused MXFP4 -> FP16 WMMA GEMM for V100 (sm_70):
//   M_TILE = 32, N_TILE = 128 (2x4 warps, 2 WMMA tiles/warp), K_TILE = 256 (8 MXFP4 blocks = 136 B/row)
//   100% COALESCED 32-lane warp-per-row HBM2 load into sRaw[128][35] (odd stride = zero bank conflict!)
//   1-cycle Volta PTX prmt.b32 (fp4_byte_to_h2) + native HMUL2 (__hmul2): 2.2x-2.75x faster Prefill MoE!
//   IS_W1 == true:  H_f16[h_off + m, N] = half(clamp_sqrelu(X_f16[x_off + m, K] @ W1_mxfp4[N, K]^T))
//   IS_W1 == false: Y_f32[x_off + m, N] = H_f16[h_off + m, K] @ W2_mxfp4[N, K]^T
template <bool IS_W1>
__global__ void __launch_bounds__(256, 3)
mxfp4_moe_grouped_wmma_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint32_t row_bytes,
    uint64_t w_byte_offset,
    float clamp_scale,
    bool split_half,
    bool use_soa = false,
    const int16_t* __restrict__ row_exp_in = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    using namespace nvcuda;
    __shared__ union {
        struct {
            uint32_t sRaw[128][35]; // 17.92 KiB (AOS: 136B+pad; SOA: [0..31]=128B quants, [32..33]=8B scales!)
            uint8_t  sOff[128];     // 128 B
            __half   sA[32][40];    // 2.56 KiB
            __half   sB[128][40];   // 10.24 KiB
        } ab;                       // Total = 30.85 KiB -> 3 blocks/SM on V100 (96 KiB SMEM)!
        float sC[32][128];          // 16.38 KiB
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1 (16 rows each)
    const int wn = warp & 3;     // 0..3 (32 cols each -> 128 cols total!)
    const int nb_k = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;

    for (int t_idx = blockIdx.x; t_idx < n_tiles; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * 128;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < 32 ? m_rem : 32;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        for (int kb0 = 0; kb0 < nb_k; kb0 += 8) {
            const int n_sub = (nb_k - kb0 < 8) ? (nb_k - kb0) : 8;
            // 1. 100% COALESCED warp-per-row HBM2 load of 8 MXFP4 blocks into sRaw[128][35]!
            if (use_soa) {
                const uint32_t* q32_base = reinterpret_cast<const uint32_t*>(w_base);
                const uint8_t* sc_base = w_base + soa_s_off;
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 16 + ri;
                    const bool row_ok = (n0 + r < N);
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) {
                        smem.ab.sRaw[r][lane] = row_ok ? __ldg(q32_base + blk_off * 4ull + (uint64_t)lane) : 0u;
                    }
                    if (lane < n_sub) {
                        reinterpret_cast<uint8_t*>(&smem.ab.sRaw[r][32])[lane] =
                            row_ok ? __ldg(sc_base + blk_off + (uint64_t)lane) : 0u;
                    }
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 16 + ri;
                    const bool row_ok = (n0 + r < N);
                    if (row_ok) {
                        const uint8_t* src = w_base + (uint64_t)(n0 + r) * (uint64_t)row_bytes + (uint64_t)kb0 * 17u;
                        const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
                        const uint32_t off = (uint32_t)(addr & 3u);
                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
                        const uint32_t n_words = (uint32_t)((n_sub * 17 + (int)off + 3) >> 2);
                        if ((uint32_t)lane < n_words) {
                            smem.ab.sRaw[r][lane] = __ldg(p32 + lane);
                        }
                        if (lane < 3 && (uint32_t)(32 + lane) < n_words) {
                            smem.ab.sRaw[r][32 + lane] = __ldg(p32 + 32 + lane);
                        }
                        if (lane == 0) smem.ab.sOff[r] = (uint8_t)off;
                    } else {
                        if (lane < 32) smem.ab.sRaw[r][lane] = 0u;
                        if (lane < 3) smem.ab.sRaw[r][32 + lane] = 0u;
                        if (lane == 0) smem.ab.sOff[r] = 0u;
                    }
                }
            }
            __syncthreads();

            // 2. Inner loop: 8 sub-blocks (32 elems = 2 WMMA k=16 steps each), 32-bit SMEM reads + PTX prmt.b32!
            for (int sub = 0; sub < n_sub; ++sub) {
                const int kb = kb0 + sub;
                // 2a. Load sA[32][32]: 256 threads x 4 halfs each (coalesced!)
                {
                    const int r = tid >> 3;
                    const int c4 = (tid & 7) << 2;
                    if (r < m_valid) {
                        const uint64_t base = (uint64_t)(in_row0 + r) * (uint64_t)K + (uint64_t)(kb << 5) + c4;
                        const uint2* src2 = reinterpret_cast<const uint2*>(in_ptr + base);
                        *reinterpret_cast<uint2*>(&smem.ab.sA[r][c4]) = __ldg(src2);
                    } else {
                        *reinterpret_cast<uint2*>(&smem.ab.sA[r][c4]) = make_uint2(0, 0);
                    }
                }
                // 2b. Decode sB[128][32] from sRaw in SMEM: 256 threads = 128 rows x 2 halves (8 bytes = 16 fp4/thread!)
                {
                    const int row = tid >> 1;
                    const int half_i = tid & 1;
                    const int j0 = half_i << 3;
                    uint8_t sc_byte;
                    uint32_t w0, w1;
                    if (use_soa) {
                        sc_byte = reinterpret_cast<const uint8_t*>(&smem.ab.sRaw[row][32])[sub];
                        w0 = smem.ab.sRaw[row][sub * 4 + half_i * 2 + 0];
                        w1 = smem.ab.sRaw[row][sub * 4 + half_i * 2 + 1];
                    } else {
                        const uint8_t* blk = reinterpret_cast<const uint8_t*>(smem.ab.sRaw[row]) + smem.ab.sOff[row] + sub * 17;
                        sc_byte = blk[0];
                        const uintptr_t qa = reinterpret_cast<uintptr_t>(blk + 1 + j0);
                        const uint32_t qs = (uint32_t)(qa & 3u) * 8u;
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(qa & ~uintptr_t(3u));
                        const uint32_t r0 = qp[0], r1 = qp[1];
                        if (qs == 0u) {
                            w0 = r0; w1 = r1;
                        } else {
                            const uint32_t r2 = qp[2];
                            w0 = __funnelshift_r(r0, r1, qs);
                            w1 = __funnelshift_r(r1, r2, qs);
                        }
                    }
                    float df = ue8m0_f32(sc_byte) * 0.5f;
                    if (df > 5456.0f) df = 5456.0f;
                    const __half2 dh2 = __half2half2(__float2half_rn(df));
                    if (!split_half) {
                        __half2* dst2 = reinterpret_cast<__half2*>(&smem.ab.sB[row][j0 << 1]);
                        dst2[0] = __hmul2(fp4_byte_to_h2(w0 & 0xffu), dh2);
                        dst2[1] = __hmul2(fp4_byte_to_h2((w0 >> 8) & 0xffu), dh2);
                        dst2[2] = __hmul2(fp4_byte_to_h2((w0 >> 16) & 0xffu), dh2);
                        dst2[3] = __hmul2(fp4_byte_to_h2(w0 >> 24), dh2);
                        dst2[4] = __hmul2(fp4_byte_to_h2(w1 & 0xffu), dh2);
                        dst2[5] = __hmul2(fp4_byte_to_h2((w1 >> 8) & 0xffu), dh2);
                        dst2[6] = __hmul2(fp4_byte_to_h2((w1 >> 16) & 0xffu), dh2);
                        dst2[7] = __hmul2(fp4_byte_to_h2(w1 >> 24), dh2);
                    } else {
                        const uint32_t ws[2] = {w0, w1};
                        #pragma unroll
                        for (int wi = 0; wi < 2; ++wi) {
                            uint32_t ww = ws[wi];
                            #pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                int j = j0 + wi * 4 + jj;
                                __half2 hv = __hmul2(fp4_byte_to_h2((ww >> (jj * 8)) & 0xffu), dh2);
                                smem.ab.sB[row][j]      = __low2half(hv);
                                smem.ab.sB[row][j + 16] = __high2half(hv);
                            }
                        }
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::load_matrix_sync(fa, &smem.ab.sA[wm * 16][ks * 16], 40);
                    wmma::load_matrix_sync(fb0, &smem.ab.sB[wn * 32][ks * 16], 40);
                    wmma::load_matrix_sync(fb1, &smem.ab.sB[wn * 32 + 16][ks * 16], 40);
                    wmma::mma_sync(acc0, fa, fb0, acc0);
                    wmma::mma_sync(acc1, fa, fb1, acc1);
                }
                __syncthreads();
            }
        }

        wmma::store_matrix_sync(&smem.sC[wm * 16][wn * 32], acc0, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sC[wm * 16][wn * 32 + 16], acc1, 128, wmma::mem_row_major);
        __syncthreads();

        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        for (int idx = tid; idx < m_valid * 128; idx += 256) {
            int r = idx >> 7;
            int c = idx & 127;
            if (n0 + c >= N) continue;
            float v = smem.sC[r][c];
            if (row_exp_in) {
                const int shift = (int)((uint32_t)(uint16_t)row_exp_in[in_row0 + r] & 0x0fffu) - 512;
                v = ldexpf(v, shift);
            }
            moe_grouped_write_out<IS_W1>(out_ptr, out_row0, r, N, n0 + c, v, clamp_scale, tok_idx, tok_w);
        }
        __syncthreads();
    }
}

// Volta native PTX mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (HMMA.884)
__device__ __forceinline__ void mma_m8n8k4_row_col(
    float d[8], const uint32_t a[2], const uint32_t b[2], const float c[8]) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7])
    );
}

// Persistent Grouped Register-Direct Volta PTX m8n8k4 MXFP4 SOA GEMM (Issue #47):
//   M_TILE = 32, N_TILE = 128, K_TILE = 256 (8 MXFP4 SOA blocks)
//   ZERO sB[128][40] SMEM write/readback! ZERO sC[32][128] SMEM! 20.5 KiB SMEM -> 4 blocks/SM on V100!
//   Decodes FP4 -> half2 via 1-cycle PTX prmt.b32 + HMUL2 straight into m8n8k4 B-operand registers!
//   Verified max_abs_err = 0.000000 vs FP32 reference; 6.32 ms/layer on V100 (271 GB/s eff, 1.33x faster than WMMA!).
template <bool IS_W1>
__global__ void __launch_bounds__(256, 4)
mxfp4_moe_grouped_m8n8k4_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint64_t w_byte_offset,
    float clamp_scale,
    const int* __restrict__ n_tiles_ptr = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    __shared__ uint32_t sRaw[128][35]; // 17.92 KiB: [0..31]=128B quants, [32..33]=8B scales (odd stride = 0 bank conflict)
    __shared__ __half   sA[2][32][40]; //  5.12 KiB double-buffered -> Total = 23.04 KiB (4 blocks/SM on Volta 96 KiB SMEM!)

    const int nt_tot = n_tiles_ptr ? *n_tiles_ptr : n_tiles;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int h    = lane >> 4;
    const int t_qp = (lane & 3) + (h << 2); // 0..7
    const int wm   = warp >> 2;             // 0..1 -> M rows wm*16 .. wm*16+15
    const int wn   = warp & 3;              // 0..3 -> N cols wn*32 .. wn*32+31
    const int r_my = wn * 32 + qp * 8 + t_qp; // 0..127
    const int ar   = tid >> 3;              // 0..31
    const int ac4  = (tid & 7) << 2;        // 0,4,..,28
    const int nb_k = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;

    for (int t_idx = blockIdx.x; t_idx < nt_tot; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * 128;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < 32 ? m_rem : 32;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;
        const uint32_t* q32_base = reinterpret_cast<const uint32_t*>(w_base);
        const uint8_t* sc_base = w_base + soa_s_off;

        float acc0[8] = {0,0,0,0,0,0,0,0};
        float acc1[8] = {0,0,0,0,0,0,0,0};

        for (int kb0 = 0; kb0 < nb_k; kb0 += 8) {
            const int n_sub = (nb_k - kb0 < 8) ? (nb_k - kb0) : 8;
            // 1. 100% COALESCED warp-per-row HBM2 load of 8 SOA blocks (128B quants + 8B scales) + preload sA[0]
            if (n0 + 128 <= N) {
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 16 + ri;
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = __ldg(q32_base + blk_off * 4ull + (uint64_t)lane);
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] = __ldg(sc_base + blk_off + (uint64_t)lane);
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 16 + ri;
                    const bool row_ok = (n0 + r < N);
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = row_ok ? __ldg(q32_base + blk_off * 4ull + (uint64_t)lane) : 0u;
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] = row_ok ? __ldg(sc_base + blk_off + (uint64_t)lane) : 0u;
                }
            }
            if (ar < m_valid) {
                const uint64_t base = (uint64_t)(in_row0 + ar) * (uint64_t)K + (uint64_t)(kb0 << 5) + ac4;
                *reinterpret_cast<uint2*>(&sA[0][ar][ac4]) = __ldg(reinterpret_cast<const uint2*>(in_ptr + base));
            } else {
                *reinterpret_cast<uint2*>(&sA[0][ar][ac4]) = make_uint2(0, 0);
            }
            __syncthreads();

            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur = sub & 1;
                if (sub + 1 < n_sub) {
                    const int kb_nxt = kb0 + sub + 1;
                    if (ar < m_valid) {
                        const uint64_t base = (uint64_t)(in_row0 + ar) * (uint64_t)K + (uint64_t)(kb_nxt << 5) + ac4;
                        *reinterpret_cast<uint2*>(&sA[cur ^ 1][ar][ac4]) = __ldg(reinterpret_cast<const uint2*>(in_ptr + base));
                    } else {
                        *reinterpret_cast<uint2*>(&sA[cur ^ 1][ar][ac4]) = make_uint2(0, 0);
                    }
                }

                // Decode this lane's 32 FP4 weights straight into registers + issue 8x m8n8k4 MMA
                const uint32_t qw[4] = {
                    sRaw[r_my][sub * 4 + 0], sRaw[r_my][sub * 4 + 1],
                    sRaw[r_my][sub * 4 + 2], sRaw[r_my][sub * 4 + 3]
                };
                const uint8_t sc_byte = reinterpret_cast<const uint8_t*>(&sRaw[r_my][32])[sub];
                float df = ue8m0_f32(sc_byte) * 0.5f;
                if (df > 5456.0f) df = 5456.0f;
                const __half2 dh2 = __half2half2(__float2half_rn(df));

                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = qw[wi];
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int k_off = wi * 8 + kh * 4;
                        const uint32_t byte0 = (w >> (kh * 16)) & 0xffu;
                        const uint32_t byte1 = (w >> (kh * 16 + 8)) & 0xffu;
                        __half2 hb0 = __hmul2(fp4_byte_to_h2(byte0), dh2);
                        __half2 hb1 = __hmul2(fp4_byte_to_h2(byte1), dh2);
                        uint32_t b_reg[2] = { *reinterpret_cast<uint32_t*>(&hb0), *reinterpret_cast<uint32_t*>(&hb1) };

                        const uint2 a0_raw = *reinterpret_cast<const uint2*>(&sA[cur][wm * 16 + t_qp][k_off]);
                        const uint2 a1_raw = *reinterpret_cast<const uint2*>(&sA[cur][wm * 16 + 8 + t_qp][k_off]);
                        uint32_t a0_reg[2] = { a0_raw.x, a0_raw.y };
                        uint32_t a1_reg[2] = { a1_raw.x, a1_raw.y };

                        mma_m8n8k4_row_col(acc0, a0_reg, b_reg, acc0);
                        mma_m8n8k4_row_col(acc1, a1_reg, b_reg, acc1);
                    }
                }
                __syncthreads();
            }
        }

        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float* ac = (mi == 0) ? acc0 : acc1;
            #pragma unroll
            for (int e_i = 0; e_i < 8; ++e_i) {
                const int m_loc = wm * 16 + mi * 8 + (lane & 1) + 2 * ((e_i >> 1) & 1) + 4 * h;
                const int n_loc = wn * 32 + qp * 8 + 2 * ((lane >> 1) & 1) + (e_i & 1) + 4 * (e_i >> 2);
                if (m_loc < m_valid && n0 + n_loc < N) {
                    moe_grouped_write_out<IS_W1>(out_ptr, out_row0, m_loc, N, n0 + n_loc,
                                                 ac[e_i], clamp_scale, tok_idx, tok_w);
                }
            }
        }
    }
}

// Dedicated M=16 tile kernel (Issue #51): 128 threads (4 warps), zero wasted warps for m_valid <= 16,
// 12.0 KiB SMEM (sRaw[128][19] + sA[2][16][40]) -> 7-8 blocks/SM on Volta (2x concurrent tile occupancy!).
template <bool IS_W1>
__global__ void __launch_bounds__(128, 7)
mxfp4_moe_grouped_m8n8k4_m16_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint64_t w_byte_offset,
    float clamp_scale,
    const int* __restrict__ n_tiles_ptr = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    __shared__ uint32_t sRaw[128][19]; //  9.73 KiB: [0..15]=64B quants (4 SOA blocks), [16]=4B scales (odd stride = 0 bank conflict)
    __shared__ __half   sA[2][16][40]; //  2.56 KiB double-buffered -> Total = 12.29 KiB (7 blocks/SM on Volta 96 KiB!)

    const int nt_tot = n_tiles_ptr ? *n_tiles_ptr : n_tiles;
    const int tid   = threadIdx.x; // 0..127
    const int warp  = tid >> 5;    // 0..3 -> wn = warp (all 4 warps cover N=128, M=0..15!)
    const int lane  = tid & 31;
    const int qp    = (lane >> 2) & 3;
    const int h     = lane >> 4;
    const int t_qp  = (lane & 3) + (h << 2); // 0..7
    const int r_my  = warp * 32 + qp * 8 + t_qp; // 0..127
    const int l_row = lane >> 4;             // 0..1 (2 rows per warp per iteration, all 32 lanes active!)
    const int l_col = lane & 15;             // 0..15 (16 uint32 = 64B coalesced per half-warp)
    const int ar    = tid >> 3;              // 0..15
    const int ac4   = (tid & 7) << 2;        // 0,4,..,28
    const int nb_k  = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;

    for (int t_idx = blockIdx.x; t_idx < nt_tot; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * 128;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < 16 ? m_rem : 16;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;
        const uint32_t* q32_base = reinterpret_cast<const uint32_t*>(w_base);
        const uint8_t* sc_base = w_base + soa_s_off;

        float acc0[8] = {0,0,0,0,0,0,0,0};
        float acc1[8] = {0,0,0,0,0,0,0,0};

        for (int kb0 = 0; kb0 < nb_k; kb0 += 4) {
            const int n_sub = (nb_k - kb0 < 4) ? (nb_k - kb0) : 4;
            if (n0 + 128 <= N) {
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 32 + ri * 2 + l_row;
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (l_col < n_sub * 4) sRaw[r][l_col] = __ldg(q32_base + blk_off * 4ull + (uint64_t)l_col);
                    if (l_col < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][16])[l_col] = __ldg(sc_base + blk_off + (uint64_t)l_col);
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp * 32 + ri * 2 + l_row;
                    const bool row_ok = (n0 + r < N);
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (l_col < n_sub * 4) sRaw[r][l_col] = row_ok ? __ldg(q32_base + blk_off * 4ull + (uint64_t)l_col) : 0u;
                    if (l_col < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][16])[l_col] = row_ok ? __ldg(sc_base + blk_off + (uint64_t)l_col) : 0u;
                }
            }
            if (ar < m_valid) {
                const uint64_t base = (uint64_t)(in_row0 + ar) * (uint64_t)K + (uint64_t)(kb0 << 5) + ac4;
                *reinterpret_cast<uint2*>(&sA[0][ar][ac4]) = __ldg(reinterpret_cast<const uint2*>(in_ptr + base));
            } else {
                *reinterpret_cast<uint2*>(&sA[0][ar][ac4]) = make_uint2(0, 0);
            }
            __syncthreads();

            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur = sub & 1;
                if (sub + 1 < n_sub) {
                    const int kb_nxt = kb0 + sub + 1;
                    if (ar < m_valid) {
                        const uint64_t base = (uint64_t)(in_row0 + ar) * (uint64_t)K + (uint64_t)(kb_nxt << 5) + ac4;
                        *reinterpret_cast<uint2*>(&sA[cur ^ 1][ar][ac4]) = __ldg(reinterpret_cast<const uint2*>(in_ptr + base));
                    } else {
                        *reinterpret_cast<uint2*>(&sA[cur ^ 1][ar][ac4]) = make_uint2(0, 0);
                    }
                }

                const uint32_t qw[4] = {
                    sRaw[r_my][sub * 4 + 0], sRaw[r_my][sub * 4 + 1],
                    sRaw[r_my][sub * 4 + 2], sRaw[r_my][sub * 4 + 3]
                };
                const uint8_t sc_byte = reinterpret_cast<const uint8_t*>(&sRaw[r_my][16])[sub];
                float df = ue8m0_f32(sc_byte) * 0.5f;
                if (df > 5456.0f) df = 5456.0f;
                const __half2 dh2 = __half2half2(__float2half_rn(df));

                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = qw[wi];
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int k_off = wi * 8 + kh * 4;
                        const uint32_t byte0 = (w >> (kh * 16)) & 0xffu;
                        const uint32_t byte1 = (w >> (kh * 16 + 8)) & 0xffu;
                        __half2 hb0 = __hmul2(fp4_byte_to_h2(byte0), dh2);
                        __half2 hb1 = __hmul2(fp4_byte_to_h2(byte1), dh2);
                        uint32_t b_reg[2] = { *reinterpret_cast<uint32_t*>(&hb0), *reinterpret_cast<uint32_t*>(&hb1) };

                        const uint2 a0_raw = *reinterpret_cast<const uint2*>(&sA[cur][t_qp][k_off]);
                        const uint2 a1_raw = *reinterpret_cast<const uint2*>(&sA[cur][8 + t_qp][k_off]);
                        uint32_t a0_reg[2] = { a0_raw.x, a0_raw.y };
                        uint32_t a1_reg[2] = { a1_raw.x, a1_raw.y };

                        mma_m8n8k4_row_col(acc0, a0_reg, b_reg, acc0);
                        mma_m8n8k4_row_col(acc1, a1_reg, b_reg, acc1);
                    }
                }
                __syncthreads();
            }
        }

        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float* ac = (mi == 0) ? acc0 : acc1;
            #pragma unroll
            for (int e_i = 0; e_i < 8; ++e_i) {
                const int m_loc = mi * 8 + (lane & 1) + 2 * ((e_i >> 1) & 1) + 4 * h;
                const int n_loc = warp * 32 + qp * 8 + 2 * ((lane >> 1) & 1) + (e_i & 1) + 4 * (e_i >> 2);
                if (m_loc < m_valid && n0 + n_loc < N) {
                    moe_grouped_write_out<IS_W1>(out_ptr, out_row0, m_loc, N, n0 + n_loc,
                                                 ac[e_i], clamp_scale, tok_idx, tok_w);
                }
            }
        }
    }
}

// Issue #171: aligned uint4 (8 half = 16 B) sA staging helper shared by the 4-warp
// M32/M64 fallback kernel and the 8-warp N_TILE=256 M64 kernel.
template <int M_TILE, int NTHREADS>
__device__ __forceinline__ void moe_load_sA_u4(
    __half* __restrict__ dst, const __half* __restrict__ in_ptr,
    int in_row0, int K, int kb, int m_valid, int tid)
{
    #pragma unroll
    for (int i = tid; i < M_TILE * 4; i += NTHREADS) {
        const int ar = i >> 2;
        const int col = (i & 3) << 3; // 8 half = 16 B
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ar < m_valid) {
            const uint64_t base = (uint64_t)(in_row0 + ar) * (uint64_t)K +
                                  (uint64_t)(kb << 5) + (uint64_t)col;
            v = __ldg(reinterpret_cast<const uint4*>(in_ptr + base));
        }
        *reinterpret_cast<uint4*>(dst + ar * 40 + col) = v;
    }
}

// ---- 9a-2. 4-warp all-M-row 8-block coalesced MXFP4 SOA grouped M32 kernel (opt-moe-prefill) ----
// One 4-warp/128-thread block computes an M32 x N128 tile: each warp owns 32 N columns and
// accumulates all 32 M rows (4 m8 row groups), so every decoded weight is reused across 32 rows
// (the baseline 8-warp M32 kernel decodes the same weights independently in both wm warp groups).
// Each staging chunk loads 8 SOA blocks (128B = one full contiguous row slice) per row with all
// 32 lanes of a warp issuing one coalesced 128B load; the odd 35-word shared row stride stores
// [0..31]=quants and [32..33]=8 scale bytes with no bank conflicts. 23 KiB static smem -> 4 blocks/SM.
template <bool IS_W1, int MG = 4>
__global__ void __launch_bounds__(128, MG == 4 ? 4 : 2)
mxfp4_moe_grouped_m8n8k4_4w8b_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint64_t w_byte_offset,
    float clamp_scale,
    const int* __restrict__ n_tiles_ptr = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    constexpr int M_TILE = MG * 8;
    __shared__ uint32_t sRaw[128][35]; // [0..31]=8 blocks*4 words (128B), [32..33]=8 scale bytes
    __shared__ __align__(16) __half sA[2][M_TILE][40]; // double-buffered A [M_TILE, K32], pad 40 for bank-conflict-free reads
    const int nt_tot = n_tiles_ptr ? *n_tiles_ptr : n_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int h = lane >> 4;
    const int t_qp = (lane & 3) + (h << 2); // 0..7
    const int wn = warp;                    // 0..3 -> N cols wn*32..wn*32+31
    const int r_my = wn * 32 + qp * 8 + t_qp; // 0..127
    const int nb_k = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;
    for (int t_idx = blockIdx.x; t_idx < nt_tot; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * 128;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < M_TILE ? m_rem : M_TILE;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;
        const uint32_t* q32_base = reinterpret_cast<const uint32_t*>(w_base);
        const uint8_t* sc_base = w_base + soa_s_off;
        float acc[MG][8];
        #pragma unroll
        for (int g = 0; g < MG; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
        }
        for (int kb0 = 0; kb0 < nb_k; kb0 += 8) {
            const int n_sub = (nb_k - kb0 < 8) ? (nb_k - kb0) : 8;
            if (n0 + 128 <= N) {
                #pragma unroll
                for (int ri = 0; ri < 32; ++ri) {
                    const int r = warp * 32 + ri;
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = __ldg(q32_base + blk_off * 4ull + (uint64_t)lane);
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] = __ldg(sc_base + blk_off + (uint64_t)lane);
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 32; ++ri) {
                    const int r = warp * 32 + ri;
                    const bool row_ok = (n0 + r < N);
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = row_ok ? __ldg(q32_base + blk_off * 4ull + (uint64_t)lane) : 0u;
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] =
                        row_ok ? __ldg(sc_base + blk_off + (uint64_t)lane) : 0u;
                }
            }
            moe_load_sA_u4<M_TILE, 128>(&sA[0][0][0], in_ptr, in_row0, K, kb0, m_valid, tid);
            __syncthreads();
            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur = sub & 1;
                if (sub + 1 < n_sub) {
                    moe_load_sA_u4<M_TILE, 128>(&sA[cur ^ 1][0][0], in_ptr, in_row0, K, kb0 + sub + 1, m_valid, tid);
                }
                const uint32_t qw[4] = {sRaw[r_my][sub * 4 + 0], sRaw[r_my][sub * 4 + 1],
                                        sRaw[r_my][sub * 4 + 2], sRaw[r_my][sub * 4 + 3]};
                const uint8_t sc_byte = reinterpret_cast<const uint8_t*>(&sRaw[r_my][32])[sub];
                float df = ue8m0_f32(sc_byte) * 0.5f;
                if (df > 5456.0f) df = 5456.0f;
                const __half2 dh2 = __half2half2(__float2half_rn(df));
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = qw[wi];
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int k_off = wi * 8 + kh * 4;
                        const uint32_t byte0 = (w >> (kh * 16)) & 0xffu;
                        const uint32_t byte1 = (w >> (kh * 16 + 8)) & 0xffu;
                        __half2 hb0 = __hmul2(fp4_byte_to_h2(byte0), dh2);
                        __half2 hb1 = __hmul2(fp4_byte_to_h2(byte1), dh2);
                        uint32_t b_reg[2] = {*reinterpret_cast<uint32_t*>(&hb0),
                                             *reinterpret_cast<uint32_t*>(&hb1)};
                        #pragma unroll
                        for (int g = 0; g < MG; ++g) {
                            const uint2 a_raw = *reinterpret_cast<const uint2*>(&sA[cur][g * 8 + t_qp][k_off]);
                            uint32_t a_reg[2] = {a_raw.x, a_raw.y};
                            mma_m8n8k4_row_col(acc[g], a_reg, b_reg, acc[g]);
                        }
                    }
                }
                __syncthreads();
            }
        }
        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        #pragma unroll
        for (int g = 0; g < MG; ++g) {
            #pragma unroll
            for (int e_i = 0; e_i < 8; ++e_i) {
                const int m_loc = g * 8 + (lane & 1) + 2 * ((e_i >> 1) & 1) + 4 * h;
                const int n_loc = wn * 32 + qp * 8 + 2 * ((lane >> 1) & 1) + (e_i & 1) + 4 * (e_i >> 2);
                if (m_loc < m_valid && n0 + n_loc < N) {
                    moe_grouped_write_out<IS_W1>(out_ptr, out_row0, m_loc, N, n0 + n_loc,
                                                 acc[g][e_i], clamp_scale, tok_idx, tok_w);
                }
            }
        }
    }
}

// Issue #171: N_TILE=256 / 8-warp grouped MXFP4 SOA GEMM (M64 tier, default on).
// Each warp owns 32 N columns (8 warps cover 256) and accumulates all MG*8 M rows, so A (sA)
// is loaded once per 256 N columns instead of twice and the N-tile count halves. The K loop,
// decoded weights, MMA sequence and FP32 accumulation order are identical to the 128-wide
// 4-warp kernels (bit-exact output). sA is staged with aligned uint4 (8 half) loads; for
// M_TILE=64 one 16B load per thread covers a 32-K sub-block.
template <bool IS_W1, int MG>
__global__ void __launch_bounds__(256, 2)
mxfp4_moe_grouped_m8n8k4_8w8b_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint64_t w_byte_offset,
    float clamp_scale,
    const int* __restrict__ n_tiles_ptr = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    constexpr int M_TILE = MG * 8;
    constexpr int N_TILE = 256;
    __shared__ uint32_t sRaw[256][35]; // 35.84 KiB: [0..31]=128B quants, [32..33]=8B scales
    __shared__ __align__(16) __half sA[2][M_TILE][40]; // M16..M64 -> total 38.4..46.1 KiB/block
    const int nt_tot = n_tiles_ptr ? *n_tiles_ptr : n_tiles;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int h = lane >> 4;
    const int t_qp = (lane & 3) + (h << 2); // 0..7
    const int wn = warp;                     // 0..7 -> N cols wn*32..wn*32+31
    const int r_my = wn * 32 + qp * 8 + t_qp; // 0..255
    const int nb_k = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;
    for (int t_idx = blockIdx.x; t_idx < nt_tot; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * N_TILE;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < M_TILE ? m_rem : M_TILE;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;
        const uint32_t* q32_base = reinterpret_cast<const uint32_t*>(w_base);
        const uint8_t* sc_base = w_base + soa_s_off;
        float acc[MG][8];
        #pragma unroll
        for (int g = 0; g < MG; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
        }
        for (int kb0 = 0; kb0 < nb_k; kb0 += 8) {
            const int n_sub = (nb_k - kb0 < 8) ? (nb_k - kb0) : 8;
            if (n0 + N_TILE <= N) {
                #pragma unroll
                for (int ri = 0; ri < 32; ++ri) {
                    const int r = warp * 32 + ri;
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = __ldg(q32_base + blk_off * 4ull + (uint64_t)lane);
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] =
                        __ldg(sc_base + blk_off + (uint64_t)lane);
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 32; ++ri) {
                    const int r = warp * 32 + ri;
                    const bool row_ok = (n0 + r < N);
                    const uint64_t blk_off = (uint64_t)(n0 + r) * (uint64_t)nb_k + (uint64_t)kb0;
                    if (lane < n_sub * 4) sRaw[r][lane] = row_ok ? __ldg(q32_base + blk_off * 4ull + (uint64_t)lane) : 0u;
                    if (lane < n_sub) reinterpret_cast<uint8_t*>(&sRaw[r][32])[lane] =
                        row_ok ? __ldg(sc_base + blk_off + (uint64_t)lane) : 0u;
                }
            }
            moe_load_sA_u4<M_TILE, 256>(&sA[0][0][0], in_ptr, in_row0, K, kb0, m_valid, tid);
            __syncthreads();
            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur = sub & 1;
                if (sub + 1 < n_sub) {
                    moe_load_sA_u4<M_TILE, 256>(&sA[cur ^ 1][0][0], in_ptr, in_row0, K, kb0 + sub + 1, m_valid, tid);
                }
                const uint32_t qw[4] = {sRaw[r_my][sub * 4 + 0], sRaw[r_my][sub * 4 + 1],
                                        sRaw[r_my][sub * 4 + 2], sRaw[r_my][sub * 4 + 3]};
                const uint8_t sc_byte = reinterpret_cast<const uint8_t*>(&sRaw[r_my][32])[sub];
                float df = ue8m0_f32(sc_byte) * 0.5f;
                if (df > 5456.0f) df = 5456.0f;
                const __half2 dh2 = __half2half2(__float2half_rn(df));
                #pragma unroll 1
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = qw[wi];
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int k_off = wi * 8 + kh * 4;
                        const uint32_t byte0 = (w >> (kh * 16)) & 0xffu;
                        const uint32_t byte1 = (w >> (kh * 16 + 8)) & 0xffu;
                        __half2 hb0 = __hmul2(fp4_byte_to_h2(byte0), dh2);
                        __half2 hb1 = __hmul2(fp4_byte_to_h2(byte1), dh2);
                        uint32_t b_reg[2] = {*reinterpret_cast<uint32_t*>(&hb0),
                                             *reinterpret_cast<uint32_t*>(&hb1)};
                        #pragma unroll
                        for (int g = 0; g < MG; ++g) {
                            const uint2 a_raw = *reinterpret_cast<const uint2*>(&sA[cur][g * 8 + t_qp][k_off]);
                            uint32_t a_reg[2] = {a_raw.x, a_raw.y};
                            mma_m8n8k4_row_col(acc[g], a_reg, b_reg, acc[g]);
                        }
                    }
                }
                __syncthreads();
            }
        }
        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        #pragma unroll
        for (int g = 0; g < MG; ++g) {
            #pragma unroll
            for (int e_i = 0; e_i < 8; ++e_i) {
                const int m_loc = g * 8 + (lane & 1) + 2 * ((e_i >> 1) & 1) + 4 * h;
                const int n_loc = wn * 32 + qp * 8 + 2 * ((lane >> 1) & 1) + (e_i & 1) + 4 * (e_i >> 2);
                if (m_loc < m_valid && n0 + n_loc < N) {
                    moe_grouped_write_out<IS_W1>(out_ptr, out_row0, m_loc, N, n0 + n_loc,
                                                 acc[g][e_i], clamp_scale, tok_idx, tok_w);
                }
            }
        }
    }
}

// ---- 9b. GPU-resident MoE tile builder (Issue #52): zero D2H / zero host sync / zero H2D! ----
__device__ __forceinline__ int block_excl_scan_512(int orig, int* s_wsum, int* s_woff, int& total_out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int v = orig;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += u;
    }
    if (lane == 31) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int x = (lane < 16) ? s_wsum[lane] : 0;
        int y = x;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int u = __shfl_up_sync(0xffffffffu, y, off);
            if (lane >= off) y += u;
        }
        if (lane < 16) {
            s_woff[lane] = y - x;
            if (lane == 15) s_woff[16] = y;
        }
    }
    __syncthreads();
    total_out = s_woff[16];
    return (v - orig) + s_woff[warp];
}

// Single-CTA (512 threads) histogram + prefix sum + M16/M32 MoETile list builder for all-VRAM layers.
__global__ void moe_gpu_hist_and_plan_kernel(
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ layer_slots,
    int32_t* __restrict__ d_cursors,
    int32_t* __restrict__ d_tile_cnts,
    MoETile* __restrict__ tl_w1_16,
    MoETile* __restrict__ tl_w1_32,
    MoETile* __restrict__ tl_w2_16,
    MoETile* __restrict__ tl_w2_32,
    int n_pairs, int NE, int n_tiles_w1, int n_tiles_w2, uint64_t expert_bytes)
{
    __shared__ int s_cnt[512];
    __shared__ int s_wsum[16];
    __shared__ int s_woff[17];

    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int tk = tid; tk < n_pairs; tk += 512) {
        int e = top_idx[tk];
        if (e < 0 || e >= NE) e = 0;
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < NE) ? s_cnt[tid] : 0;
    int tot_pairs = 0;
    const int x_off = block_excl_scan_512(c, s_wsum, s_woff, tot_pairs);
    if (tid < NE) d_cursors[tid] = x_off;

    const int rem = c & 31;
    const int n_m32 = (c >> 5) + ((rem > 16) ? 1 : 0);
    const int n_m16 = (rem > 0 && rem <= 16) ? 1 : 0;

    int tot_m16 = 0, tot_m32 = 0;
    const int off_m16 = block_excl_scan_512(n_m16, s_wsum, s_woff, tot_m16);
    const int off_m32 = block_excl_scan_512(n_m32, s_wsum, s_woff, tot_m32);

    if (tid == 0) {
        d_tile_cnts[0] = tot_m16 * n_tiles_w1;
        d_tile_cnts[1] = tot_m32 * n_tiles_w1;
        d_tile_cnts[2] = tot_m16 * n_tiles_w2;
        d_tile_cnts[3] = tot_m32 * n_tiles_w2;
    }

    if (tid < NE && c > 0) {
        const uint64_t boff = (uint64_t)layer_slots[tid] * expert_bytes;
        for (int k = 0; k < n_m32; ++k) {
            const int ml = k * 32;
            const int base1 = (off_m32 + k) * n_tiles_w1;
            const int base2 = (off_m32 + k) * n_tiles_w2;
            for (int nt = 0; nt < n_tiles_w1; ++nt) tl_w1_32[base1 + nt] = {boff, x_off, x_off, c, ml, nt};
            for (int nt = 0; nt < n_tiles_w2; ++nt) tl_w2_32[base2 + nt] = {boff, x_off, x_off, c, ml, nt};
        }
        if (n_m16) {
            const int ml = n_m32 * 32;
            const int base1 = off_m16 * n_tiles_w1;
            const int base2 = off_m16 * n_tiles_w2;
            for (int nt = 0; nt < n_tiles_w1; ++nt) tl_w1_16[base1 + nt] = {boff, x_off, x_off, c, ml, nt};
            for (int nt = 0; nt < n_tiles_w2; ++nt) tl_w2_16[base2 + nt] = {boff, x_off, x_off, c, ml, nt};
        }
    }
}

// 3-tier M16 / M32 / M64 GPU-resident MoE planner (for T >= 1024 prefill):
// Experts with c in [33..64] run in ONE single M64 tile (halving MXFP4 weight reads & dequant ops!).
__global__ void moe_gpu_hist_and_plan_m64_kernel(
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ layer_slots,
    int32_t* __restrict__ d_cursors,
    int32_t* __restrict__ d_tile_cnts, // [6]: w1_16, w1_32, w2_16, w2_32, w1_64, w2_64
    MoETile* __restrict__ tl_w1_16,
    MoETile* __restrict__ tl_w1_32,
    MoETile* __restrict__ tl_w1_64,
    MoETile* __restrict__ tl_w2_16,
    MoETile* __restrict__ tl_w2_32,
    MoETile* __restrict__ tl_w2_64,
    int n_pairs, int NE, int n_tiles_w1, int n_tiles_w2,
    int n_tiles_w1_64, int n_tiles_w2_64, uint64_t expert_bytes)
{
    __shared__ int s_cnt[512];
    __shared__ int s_wsum[16];
    __shared__ int s_woff[17];

    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int tk = tid; tk < n_pairs; tk += 512) {
        int e = top_idx[tk];
        if (e < 0 || e >= NE) e = 0;
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < NE) ? s_cnt[tid] : 0;
    int tot_pairs = 0;
    const int x_off = block_excl_scan_512(c, s_wsum, s_woff, tot_pairs);
    if (tid < NE) d_cursors[tid] = x_off;

    const int rem64 = c & 63;
    const int n_m64 = (c >> 6) + ((rem64 > 32) ? 1 : 0);
    const int n_m32 = (rem64 > 16 && rem64 <= 32) ? 1 : 0;
    const int n_m16 = (rem64 > 0 && rem64 <= 16) ? 1 : 0;

    int tot_m16 = 0, tot_m32 = 0, tot_m64 = 0;
    const int off_m16 = block_excl_scan_512(n_m16, s_wsum, s_woff, tot_m16);
    const int off_m32 = block_excl_scan_512(n_m32, s_wsum, s_woff, tot_m32);
    const int off_m64 = block_excl_scan_512(n_m64, s_wsum, s_woff, tot_m64);

    if (tid == 0) {
        d_tile_cnts[0] = tot_m16 * n_tiles_w1;
        d_tile_cnts[1] = tot_m32 * n_tiles_w1;
        d_tile_cnts[2] = tot_m16 * n_tiles_w2;
        d_tile_cnts[3] = tot_m32 * n_tiles_w2;
        d_tile_cnts[4] = tot_m64 * n_tiles_w1_64;
        d_tile_cnts[5] = tot_m64 * n_tiles_w2_64;
    }

    if (tid < NE && c > 0) {
        const uint64_t boff = (uint64_t)layer_slots[tid] * expert_bytes;
        for (int k = 0; k < n_m64; ++k) {
            const int ml = k * 64;
            const int base1 = (off_m64 + k) * n_tiles_w1_64;
            const int base2 = (off_m64 + k) * n_tiles_w2_64;
            for (int nt = 0; nt < n_tiles_w1_64; ++nt) tl_w1_64[base1 + nt] = {boff, x_off, x_off, c, ml, nt};
            for (int nt = 0; nt < n_tiles_w2_64; ++nt) tl_w2_64[base2 + nt] = {boff, x_off, x_off, c, ml, nt};
        }
        const int tail_ml = n_m64 * 64;
        if (n_m32) {
            const int base1 = off_m32 * n_tiles_w1;
            const int base2 = off_m32 * n_tiles_w2;
            for (int nt = 0; nt < n_tiles_w1; ++nt) tl_w1_32[base1 + nt] = {boff, x_off, x_off, c, tail_ml, nt};
            for (int nt = 0; nt < n_tiles_w2; ++nt) tl_w2_32[base2 + nt] = {boff, x_off, x_off, c, tail_ml, nt};
        }
        if (n_m16) {
            const int base1 = off_m16 * n_tiles_w1;
            const int base2 = off_m16 * n_tiles_w2;
            for (int nt = 0; nt < n_tiles_w1; ++nt) tl_w1_16[base1 + nt] = {boff, x_off, x_off, c, tail_ml, nt};
            for (int nt = 0; nt < n_tiles_w2; ++nt) tl_w2_16[base2 + nt] = {boff, x_off, x_off, c, tail_ml, nt};
        }
    }
}

__global__ void moe_gpu_scatter_pairs_kernel(
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    int32_t* __restrict__ d_cursors,
    int32_t* __restrict__ out_tok_idx,
    float* __restrict__ out_tok_w,
    int n_pairs, int NE, int K)
{
    const int tk = blockIdx.x * blockDim.x + threadIdx.x;
    if (tk >= n_pairs) return;
    int e = top_idx[tk];
    if (e < 0 || e >= NE) e = 0;
    const int dst = atomicAdd(&d_cursors[e], 1);
    out_tok_idx[dst] = tk / K;
    out_tok_w[dst] = top_w[tk];
}

__global__ void moe_scatter_accum_kernel(float* __restrict__ out,
                                         const float* __restrict__ y_in,
                                         const int32_t* __restrict__ tok_idx,
                                         const float* __restrict__ tok_w,
                                         uint32_t n_pairs, uint32_t LD) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = blockIdx.y;
    if (i >= n_pairs || d >= LD) return;
    const int32_t t = tok_idx[i];
    atomicAdd(&out[(uint64_t)t * LD + d], y_in[(uint64_t)i * LD + d] * tok_w[i]);
}

// ---- 10. MTP helpers: WR readout without RMSNorm, concat RMSNorm, residual add, GPU argmax ----
__global__ void wr_read_only_kernel(float* __restrict__ out,
                                    const float* __restrict__ R,
                                    const float* __restrict__ read_logit,
                                    uint32_t T, uint32_t E, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    __shared__ float sw[8];
    if (threadIdx.x < WR) sw[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();
    const float* Rt = R + (uint64_t)t * WR * E;
    float acc = 0.0f;
    for (uint32_t s = 0; s < WR; ++s) acc += sw[s] * Rt[(uint64_t)s * E + d];
    out[(uint64_t)t * E + d] = acc;
}

__global__ void add_vec2_kernel(float* __restrict__ dst,
                                const float* __restrict__ a,
                                const float* __restrict__ b,
                                size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i];
}

__global__ void mtp_concat_norm_kernel(float* __restrict__ out,
                                       const float* __restrict__ emb,
                                       const float* __restrict__ hid,
                                       const float* __restrict__ e_norm,
                                       const float* __restrict__ h_norm,
                                       uint32_t T, uint32_t E, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[32];
    const float* et = emb + (uint64_t)t * E;
    const float* ht = hid + (uint64_t)t * E;
    float* yt = out + (uint64_t)t * (2u * E);

    float se = 0.0f, sh2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        float ev = et[d], hv = ht[d];
        se += ev * ev;
        sh2 += hv * hv;
    }
    const float inv_e = rsqrtf(block_sum(se, sh) / (float)E + eps);
    const float inv_h = rsqrtf(block_sum(sh2, sh) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        yt[d] = et[d] * inv_e * e_norm[d];
        yt[E + d] = ht[d] * inv_h * h_norm[d];
    }
}

// Raw u16 (FP16 or BF16) embedding variant of mtp_concat_norm_kernel (#57: halves H2D & skips CPU conversion)
template <bool IsF16>
__global__ void mtp_concat_norm_u16_kernel(float* __restrict__ out,
                                           const uint16_t* __restrict__ emb_u16,
                                           const float* __restrict__ hid,
                                           const float* __restrict__ e_norm,
                                           const float* __restrict__ h_norm,
                                           uint32_t T, uint32_t E, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[32];
    const uint16_t* et = emb_u16 + (uint64_t)t * E;
    const float* ht = hid + (uint64_t)t * E;
    float* yt = out + (uint64_t)t * (2u * E);

    float se = 0.0f, sh2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        const uint16_t u = et[d];
        const float ev = IsF16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t)u << 16);
        const float hv = ht[d];
        se += ev * ev;
        sh2 += hv * hv;
    }
    const float inv_e = rsqrtf(block_sum(se, sh) / (float)E + eps);
    const float inv_h = rsqrtf(block_sum(sh2, sh) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        const uint16_t u = et[d];
        const float ev = IsF16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t)u << 16);
        yt[d] = ev * inv_e * e_norm[d];
        yt[E + d] = ht[d] * inv_h * h_norm[d];
    }
}

// FP16-output variant: identical math/rounding to mtp_concat_norm_u16_kernel followed by
// f32_to_f16_kernel (clamp_f16_range + __float2half_rn), letting prefill feed cuBLAS directly
// from d_x_f16 without a [T, 2E] FP32 staging buffer.
template <bool IsF16>
__global__ void mtp_concat_norm_u16_f16_kernel(__half* __restrict__ out,
                                               const uint16_t* __restrict__ emb_u16,
                                               const float* __restrict__ hid,
                                               const float* __restrict__ e_norm,
                                               const float* __restrict__ h_norm,
                                               uint32_t T, uint32_t E, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh[32];
    const uint16_t* et = emb_u16 + (uint64_t)t * E;
    const float* ht = hid + (uint64_t)t * E;
    __half* yt = out + (uint64_t)t * (2u * E);
    float se = 0.0f, sh2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        const uint16_t u = et[d];
        const float ev = IsF16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t)u << 16);
        const float hv = ht[d];
        se += ev * ev;
        sh2 += hv * hv;
    }
    const float inv_e = rsqrtf(block_sum(se, sh) / (float)E + eps);
    const float inv_h = rsqrtf(block_sum(sh2, sh) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        const uint16_t u = et[d];
        const float ev = IsF16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t)u << 16);
        yt[d] = __float2half_rn(clamp_f16_range(ev * inv_e * e_norm[d]));
        yt[E + d] = __float2half_rn(clamp_f16_range(ht[d] * inv_h * h_norm[d]));
    }
}

// Single-block parallel greedy argmax over [T, V] -> out_tok[T] (avoids 1 MiB D2H per MTP draft step!)
__global__ void argmax_f32_kernel(int32_t* __restrict__ out_tok,
                                  const float* __restrict__ logits,
                                  uint32_t T, uint32_t V) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float* lt = logits + (uint64_t)t * V;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(lt);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            const uint32_t base = i4 << 2;
            if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
            if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = __ldg(lt + i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        out_tok[t] = (int32_t)bi;
    }
}

// ---- 11. Pixtral Vision Kernels (Mistral native interleaved 2D RoPE, bidirectional attn, SwiGLU, PatchMerge, GELU) ----
__global__ void vis_rope_2d_kernel(float* __restrict__ q,
                                   float* __restrict__ k,
                                   uint32_t N, uint32_t gh, uint32_t gw,
                                   uint32_t n_heads, uint32_t head_dim, float theta) {
    const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_pairs = head_dim >> 1;
    const uint32_t total_pairs = n_heads * n_pairs;
    const uint32_t idx = blockIdx.y;
    if (idx >= N || pair >= total_pairs) return;

    const uint32_t h_idx = pair / n_pairs;
    const uint32_t p = pair % n_pairs;
    const uint32_t half_p = n_pairs >> 1; // 32 for head_dim=128
    const uint32_t row = idx / gw;
    const uint32_t col = idx % gw;

    // Mistral Pixtral native 2D RoPE:
    // First half_p pairs use row * inv_freq[2*p], second half_p pairs use col * inv_freq[2*(p-half_p)+1]
    float angle;
    if (p < half_p) {
        float exp_val = -2.0f * (float)(2u * p) / (float)head_dim;
        angle = (float)row * powf(theta, exp_val);
    } else {
        uint32_t q_idx = p - half_p;
        float exp_val = -2.0f * (float)(2u * q_idx + 1u) / (float)head_dim;
        angle = (float)col * powf(theta, exp_val);
    }
    float c, s;
    sincosf(angle, &s, &c);

    const uint64_t off = ((uint64_t)idx * n_heads + h_idx) * head_dim + 2u * p;
    float q0 = q[off], q1 = q[off + 1u];
    q[off]      = q0 * c - q1 * s;
    q[off + 1u] = q0 * s + q1 * c;

    float k0 = k[off], k1 = k[off + 1u];
    k[off]      = k0 * c - k1 * s;
    k[off + 1u] = k0 * s + k1 * c;
}

// Bidirectional full self-attention for Pixtral Vision.
// Issue #104: one block processes Q queries of the same head (grid: query-group x, head y), loading
// each K/V element once per block and reusing it across the Q queries. Per-query arithmetic order
// (kj ascending, block_sum reduction order, softmax update) is unchanged -> bit-identical results.
static constexpr uint32_t kVisAttnQueriesPerBlock = 8u;
template <uint32_t Q>
__global__ void vis_attn_fp32_kernel(float* __restrict__ out,
                                     const float* __restrict__ q,
                                     const float* __restrict__ k,
                                     const float* __restrict__ v,
                                     uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t q_base = blockIdx.x * Q;
    const uint32_t h = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (q_base >= N || h >= n_heads || d >= head_dim) return;

    const float scale = rsqrtf((float)head_dim);
    const uint64_t stride = (uint64_t)n_heads * head_dim;
    const uint64_t head_off = (uint64_t)h * head_dim + d;

    __shared__ float sh[8];
    float qd[Q];
    float m_run[Q];
    float l_run[Q];
    float acc[Q];
#pragma unroll
    for (uint32_t i = 0; i < Q; ++i) {
        const uint32_t qi = q_base + i;
        qd[i] = (qi < N) ? q[(uint64_t)qi * stride + head_off] : 0.0f;
        m_run[i] = -3.4e38f;
        l_run[i] = 0.0f;
        acc[i] = 0.0f;
    }

    for (uint32_t kj = 0; kj < N; ++kj) {
        const uint64_t koff = (uint64_t)kj * stride + head_off;
        const float kd = k[koff];
        const float vd = v[koff];
#pragma unroll
        for (uint32_t i = 0; i < Q; ++i) {
            const float score = block_sum(qd[i] * kd, sh) * scale;
            const float m_new = fmaxf(m_run[i], score);
            const float e_old = expf(m_run[i] - m_new);
            const float e_new = expf(score - m_new);
            acc[i] = acc[i] * e_old + e_new * vd;
            l_run[i] = l_run[i] * e_old + e_new;
            m_run[i] = m_new;
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < Q; ++i) {
        const uint32_t qi = q_base + i;
        if (qi < N) {
            out[(uint64_t)qi * stride + head_off] = (l_run[i] > 0.0f) ? (acc[i] / l_run[i]) : 0.0f;
        }
    }
}

__global__ void swiglu_kernel(float* __restrict__ out,
                              const float* __restrict__ w1_out,
                              const float* __restrict__ w3_out,
                              size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf(w1_out[i]) * w3_out[i];
}

// Pixtral PatchMerger 2x2 spatial merge: channel-major (N/4, D, 4) matching F.unfold / _merge_patches_by_index.
__global__ void vis_patch_merge_concat_kernel(float* __restrict__ out,
                                              const float* __restrict__ in,
                                              uint32_t gh, uint32_t gw, uint32_t D) {
    const uint32_t hm = gh >> 1;
    const uint32_t wm = gw >> 1;
    const uint32_t m_idx = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m_idx >= hm * wm || d >= D) return;
    const uint32_t mr = m_idx / wm;
    const uint32_t mc = m_idx % wm;
    const uint32_t p00 = (2u * mr) * gw + (2u * mc);
    const uint32_t p01 = p00 + 1u;
    const uint32_t p10 = (2u * mr + 1u) * gw + (2u * mc);
    const uint32_t p11 = p10 + 1u;
    float* dst = out + (uint64_t)m_idx * (4u * D) + (uint64_t)d * 4u;
    dst[0] = in[(uint64_t)p00 * D + d];
    dst[1] = in[(uint64_t)p01 * D + d];
    dst[2] = in[(uint64_t)p10 * D + d];
    dst[3] = in[(uint64_t)p11 * D + d];
}

// Exact GELU (approximate="none"), matching Pixtral VisionLanguageAdapter nn.GELU().
__global__ void gelu_exact_kernel(float* __restrict__ x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

// ---- 12. Issue #32: voltamaxxing Techniques (Scaled FP16 Packing + FP64 Repair, 32B GPU Verify, QGEMM4-TC, Chunked Argmax) ----
__device__ __forceinline__ int16_t encode_row_exp(int shift, bool corrupt) {
    const uint32_t u = ((uint32_t)(shift + 512) & 0x0fffu) | (corrupt ? 0x4000u : 0u);
    return (int16_t)u;
}
__device__ __forceinline__ int decode_row_shift(int16_t code) {
    return (int)((uint32_t)(uint16_t)code & 0x0fffu) - 512;
}
__device__ __forceinline__ bool is_row_corrupt(int16_t code) {
    return (((uint32_t)(uint16_t)code) & 0x4000u) != 0u;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    v = warp_max(v);
    if (lane == 0u) sh[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < nwarps) ? sh[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0u) sh[0] = m;
    }
    __syncthreads();
    return sh[0];
}

// Power-of-2 row-scaled FP16 packing (optional fused clamped SqReLU when apply_sqrelu == true).
// Maps finite row max |x| strictly into [4096, 8192) via shift = ilogbf(row_max) - 12 (zero FP16 overflow/underflow).
// Grid: (pad_rows), blockDim = 256.
template <bool APPLY_SQRELU>
__global__ void pack_scaled_f16_rows_kernel(__half* __restrict__ dst,
                                            int16_t* __restrict__ row_exp,
                                            const float* __restrict__ src,
                                            uint32_t rows, uint32_t cols, uint32_t pad_rows,
                                            float clamp_scale,
                                            Mistral5VerifyState* __restrict__ vst) {
    const uint32_t r = blockIdx.x;
    if (r >= pad_rows) return;
    __half* dst_r = dst + (uint64_t)r * cols;
    if (r >= rows) {
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) dst_r[c] = __float2half_rn(0.0f);
        if (threadIdx.x == 0u && row_exp) row_exp[r] = encode_row_exp(0, false);
        return;
    }

    __shared__ float sh[32];
    __shared__ uint32_t sh_bad;
    __shared__ int sh_shift;
    if (threadIdx.x == 0u) sh_bad = 0u;
    __syncthreads();

    const float* src_r = src + (uint64_t)r * cols;
    float lmax = 0.0f;
    uint32_t lbad = 0u;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = src_r[c];
        if constexpr (APPLY_SQRELU) {
            if (isfinite(v)) v = clamp_sqreluf(v, clamp_scale);
        }
        if (!isfinite(v)) {
            ++lbad;
        } else {
            lmax = fmaxf(lmax, fabsf(v));
        }
    }
    if (lbad > 0u) atomicAdd(&sh_bad, lbad);
    const float rmax = block_max(lmax, sh);

    if (threadIdx.x == 0u) {
        int shift = 0;
        if (sh_bad == 0u && rmax > 0.0f) {
            int e = ilogbf(rmax) - 12;
            shift = e < -126 ? -126 : (e > 127 ? 127 : e);
        }
        sh_shift = shift;
        if (vst) {
            if (sh_bad > 0u) atomicAdd(&vst->nonfinite_count, sh_bad);
            atomicMax(&vst->max_abs_bits, __float_as_uint(rmax));
            if (rmax > 65504.0f) atomicAdd(&vst->overflow_rows, 1u);
        }
    }
    __syncthreads();

    const int shift = sh_shift;
    const bool pre_bad = (sh_bad > 0u);
    uint32_t rt_bad = 0u;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = src_r[c];
        if constexpr (APPLY_SQRELU) {
            if (isfinite(v)) v = clamp_sqreluf(v, clamp_scale);
        }
        if (pre_bad || !isfinite(v)) {
            dst_r[c] = __float2half_rn(0.0f); // Prevent NaN/Inf poison in Tensor Core GEMM tile!
        } else {
            __half h = __float2half_rn(ldexpf(v, -shift));
            if (!isfinite(__half2float(h))) ++rt_bad;
            dst_r[c] = h;
        }
    }
    if (rt_bad > 0u) atomicAdd(&sh_bad, rt_bad);
    __syncthreads();
    if (threadIdx.x == 0u && row_exp) {
        row_exp[r] = encode_row_exp(shift, sh_bad > 0u);
    }
}

// Gather + power-of-2 row-scaled FP16 packing for routed MoE inputs d_latent[tok_idx[i], :] -> d_moe_x_f16[i, :].
// Grid: (n_pairs), blockDim = 256.
__global__ void moe_gather_scaled_f16_kernel(__half* __restrict__ dst,
                                             int16_t* __restrict__ row_exp,
                                             const float* __restrict__ latent,
                                             const int32_t* __restrict__ tok_idx,
                                             uint32_t n_pairs, uint32_t LD,
                                             Mistral5VerifyState* __restrict__ vst) {
    const uint32_t i = blockIdx.x;
    if (i >= n_pairs) return;
    const int32_t t = tok_idx[i];
    const float* src_r = latent + (uint64_t)t * LD;
    __half* dst_r = dst + (uint64_t)i * LD;

    __shared__ float sh[32];
    __shared__ uint32_t sh_bad;
    __shared__ int sh_shift;
    if (threadIdx.x == 0u) sh_bad = 0u;
    __syncthreads();

    float lmax = 0.0f;
    uint32_t lbad = 0u;
    for (uint32_t d = threadIdx.x; d < LD; d += blockDim.x) {
        float v = src_r[d];
        if (!isfinite(v)) ++lbad;
        else lmax = fmaxf(lmax, fabsf(v));
    }
    if (lbad > 0u) atomicAdd(&sh_bad, lbad);
    const float rmax = block_max(lmax, sh);

    if (threadIdx.x == 0u) {
        int shift = 0;
        if (sh_bad == 0u && rmax > 0.0f) {
            int e = ilogbf(rmax) - 12;
            shift = e < -126 ? -126 : (e > 127 ? 127 : e);
        }
        sh_shift = shift;
        if (vst) {
            if (sh_bad > 0u) atomicAdd(&vst->nonfinite_count, sh_bad);
            atomicMax(&vst->max_abs_bits, __float_as_uint(rmax));
            if (rmax > 65504.0f) atomicAdd(&vst->overflow_rows, 1u);
        }
    }
    __syncthreads();

    const int shift = sh_shift;
    const bool pre_bad = (sh_bad > 0u);
    uint32_t rt_bad = 0u;
    for (uint32_t d = threadIdx.x; d < LD; d += blockDim.x) {
        float v = src_r[d];
        if (pre_bad || !isfinite(v)) {
            dst_r[d] = __float2half_rn(0.0f);
        } else {
            __half h = __float2half_rn(ldexpf(v, -shift));
            if (!isfinite(__half2float(h))) ++rt_bad;
            dst_r[d] = h;
        }
    }
    if (rt_bad > 0u) atomicAdd(&sh_bad, rt_bad);
    __syncthreads();
    if (threadIdx.x == 0u) row_exp[i] = encode_row_exp(shift, sh_bad > 0u);
}

// Unscale GEMM FP32 output rows [rows, out_dim] by 2^{shift[r]}; flags row_exp[r] |= 0x4000 if unscaled output overflows.
// Grid: (ceil(out_dim / 256), rows), blockDim = 256.
__global__ void unscale_pow2_rows_kernel(float* __restrict__ out,
                                         int16_t* __restrict__ row_exp,
                                         uint32_t rows, uint32_t out_dim) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows || o >= out_dim) return;
    const int16_t code = row_exp[r];
    if (is_row_corrupt(code)) return; // Will be recomputed in FP64 FMA by repair kernel
    const int shift = decode_row_shift(code);
    const uint64_t idx = (uint64_t)r * out_dim + o;
    const float u = ldexpf(out[idx], shift);
    out[idx] = u;
    if (!isfinite(u)) {
        uint32_t* w32 = reinterpret_cast<uint32_t*>(&row_exp[r & ~1u]);
        atomicOr(w32, (r & 1u) ? 0x40000000u : 0x00004000u);
    }
}

// Selective IEEE-754 FP64 FMA row repair for corrupted rows (voltamaxxing repair path).
// Healthy rows return immediately on line 1 (~1.5 us no-op across whole batch!).
// Grid: (rows), blockDim = 256 (8 warps).
template <bool APPLY_SQRELU>
__global__ void repair_corrupted_rows_f64_f16w_kernel(float* __restrict__ out,
                                                      const int16_t* __restrict__ row_exp,
                                                      const float* __restrict__ x_f32,
                                                      const __half* __restrict__ W_f16,
                                                      uint32_t rows, uint32_t out_dim, uint32_t in_dim,
                                                      float clamp_scale,
                                                      Mistral5VerifyState* __restrict__ vst) {
    const uint32_t r = blockIdx.x;
    if (r >= rows || !is_row_corrupt(row_exp[r])) return;
    if (threadIdx.x == 0u && vst) atomicAdd(&vst->repair_rows, 1u);

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nwarps = blockDim.x >> 5;
    const float* xr = x_f32 + (uint64_t)r * in_dim;
    float* yr = out + (uint64_t)r * out_dim;

    for (uint32_t o = warp; o < out_dim; o += nwarps) {
        const __half* wo = W_f16 + (uint64_t)o * in_dim;
        double acc = 0.0;
        for (uint32_t k = lane; k < in_dim; k += 32u) {
            float xv = xr[k];
            if constexpr (APPLY_SQRELU) {
                if (isfinite(xv)) xv = clamp_sqreluf(xv, clamp_scale);
            }
            acc = fma((double)xv, (double)__half2float(wo[k]), acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0u) yr[o] = (float)acc;
    }
}

// Selective FP64 repair for row-scaled routed MoE inputs: rows marked corrupt in
// row_exp (the gather zero-masked them to protect the Tensor Core W1 GEMM) are
// recomputed from the original latent row with the MXFP4 W1 weights and sqrelu, then
// written into h_out before the W2 grouped GEMM runs. Mirrors the non-scaled path's
// clamp_f16_range -> FP16 latent input and FP16 dequantized weight values, accumulated
// in FP64. Only the corrupt rows do any work; healthy batches return immediately per row.
// Grid: (n_tiles_w1), blockDim = 128. K is the latent dim (LD <= 1024 by validate_config).
__global__ void repair_corrupted_moe_w1_f64_kernel(__half* __restrict__ h_out,
                                                   const uint8_t* __restrict__ blob_base,
                                                   const MoETile* __restrict__ tiles,
                                                   int n_tiles,
                                                   const int16_t* __restrict__ row_exp,
                                                   const int32_t* __restrict__ tok_idx,
                                                   const float* __restrict__ latent,
                                                   uint32_t N, uint32_t K,
                                                   uint64_t row_bytes,
                                                   float clamp_scale,
                                                   bool use_soa,
                                                   bool split_half,
                                                   int tile_cols,
                                                   int m_cap,
                                                   Mistral5VerifyState* __restrict__ vst) {
    const int t_idx = blockIdx.x;
    if (t_idx >= n_tiles) return;
    const MoETile tl = tiles[t_idx];
    const int m_rem = tl.cnt - tl.m_local;
    const int m_valid = m_rem < m_cap ? m_rem : m_cap;
    const int n0 = tl.n_tile * tile_cols;
    const uint32_t c = threadIdx.x;
    const uint32_t out_c = (uint32_t)(n0 + (int)c);
    const bool col_ok = ((int)c < tile_cols) && (out_c < N);
    const uint32_t nb_k = K >> 5;
    const uint64_t soa_s_off = (uint64_t)N * (uint64_t)nb_k * 16ull;
    const uint8_t* w_base = blob_base + tl.blob_off;
    const uint32_t out_row0 = (uint32_t)(tl.h_off + tl.m_local);
    __shared__ __half sh_xh[1024];

    for (int r = 0; r < m_valid; ++r) {
        const int xrow = tl.x_off + tl.m_local + r;
        if (!is_row_corrupt(row_exp[xrow])) continue;
        const int32_t tok = tok_idx[xrow];
        const float* xr = latent + (uint64_t)tok * K;
        for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
            sh_xh[k] = __float2half_rn(clamp_f16_range(__ldg(xr + k)));
        }
        __syncthreads();
        if (col_ok) {
            double acc = 0.0;
            for (uint32_t b = 0; b < nb_k; ++b) {
                uint8_t sc;
                uint8_t qb[16];
                if (use_soa) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(w_base) +
                                          (uint64_t)out_c * (uint64_t)nb_k + b);
                    sc = __ldg(w_base + soa_s_off + (uint64_t)out_c * (uint64_t)nb_k + b);
                    qb[0] = (uint8_t)(qv.x & 0xffu); qb[1] = (uint8_t)((qv.x >> 8) & 0xffu);
                    qb[2] = (uint8_t)((qv.x >> 16) & 0xffu); qb[3] = (uint8_t)(qv.x >> 24);
                    qb[4] = (uint8_t)(qv.y & 0xffu); qb[5] = (uint8_t)((qv.y >> 8) & 0xffu);
                    qb[6] = (uint8_t)((qv.y >> 16) & 0xffu); qb[7] = (uint8_t)(qv.y >> 24);
                    qb[8] = (uint8_t)(qv.z & 0xffu); qb[9] = (uint8_t)((qv.z >> 8) & 0xffu);
                    qb[10] = (uint8_t)((qv.z >> 16) & 0xffu); qb[11] = (uint8_t)(qv.z >> 24);
                    qb[12] = (uint8_t)(qv.w & 0xffu); qb[13] = (uint8_t)((qv.w >> 8) & 0xffu);
                    qb[14] = (uint8_t)((qv.w >> 16) & 0xffu); qb[15] = (uint8_t)(qv.w >> 24);
                } else {
                    const uint8_t* blk = w_base + (uint64_t)out_c * row_bytes + (uint64_t)b * 17ull;
                    sc = __ldg(blk);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) qb[j] = __ldg(blk + 1 + j);
                }
                float df = ue8m0_f32(sc) * 0.5f;
                if (df > 5456.0f) df = 5456.0f;
                const __half2 dh2 = __half2half2(__float2half_rn(df));
                const uint32_t kb = b << 5;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const __half2 hv = __hmul2(fp4_byte_to_h2((uint32_t)qb[j]), dh2);
                    const float2 wf = __half22float2(hv);
                    const uint32_t k0 = kb + (split_half ? (uint32_t)j : (uint32_t)(j << 1));
                    const uint32_t k1 = kb + (split_half ? (uint32_t)(j + 16) : (uint32_t)((j << 1) + 1));
                    acc = fma((double)__half2float(sh_xh[k0]), (double)wf.x, acc);
                    acc = fma((double)__half2float(sh_xh[k1]), (double)wf.y, acc);
                }
            }
            const float v = (float)acc;
            h_out[(uint64_t)(out_row0 + (uint32_t)r) * (uint64_t)N + out_c] =
                __float2half_rn(clamp_f16_range(clamp_sqreluf(v, clamp_scale)));
            if (tl.n_tile == 0 && c == 0u && vst) atomicAdd(&vst->repair_rows, 1u);
        }
        __syncthreads();
    }
}

// 32-Byte GPU-Resident Verify State kernels (voltamaxxing vm_step_state ABI, zero D2H sync, CUDA Graph safe).
__global__ void verify_init_kernel(Mistral5VerifyState* __restrict__ st) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        st->token_fnv1a = 2166136261u;
        st->nonfinite_count = 0u;
        st->max_abs_bits = 0u;
        st->overflow_rows = 0u;
        st->step_count = 0u;
        st->expert_vram_hits = 0u;
        st->expert_ram_misses = 0u;
        st->repair_rows = 0u;
    }
}

// Updates rolling 32-bit FNV-1a token hash, activation max_abs & nonfinite counters, and expert hit/miss stats on-GPU.
// Grid: (1), blockDim = 256 (fully capturable inside decode / verify / MTP CUDA Graphs!).
__global__ void verify_inspect_and_hash_kernel(Mistral5VerifyState* __restrict__ st,
                                               const float* __restrict__ act, uint32_t n_act,
                                               const int32_t* __restrict__ toks, uint32_t n_toks,
                                               const int32_t* __restrict__ top_slot, uint32_t n_slots) {
    if (!st) return;
    __shared__ float sh[32];
    float lmax = 0.0f;
    uint32_t lbad = 0u;
    for (uint32_t i = threadIdx.x; i < n_act; i += blockDim.x) {
        float v = act[i];
        if (!isfinite(v)) ++lbad;
        else lmax = fmaxf(lmax, fabsf(v));
    }
    if (lbad > 0u) atomicAdd(&st->nonfinite_count, lbad);
    const float bmax = block_max(lmax, sh);

    uint32_t hits = 0u, miss = 0u;
    if (top_slot) {
        for (uint32_t i = threadIdx.x; i < n_slots; i += blockDim.x) {
            if (top_slot[i] >= 0) ++hits;
            else ++miss;
        }
        for (int off = 16; off > 0; off >>= 1) {
            hits += __shfl_down_sync(0xffffffffu, hits, off);
            miss += __shfl_down_sync(0xffffffffu, miss, off);
        }
        if ((threadIdx.x & 31u) == 0u) {
            if (hits > 0u) atomicAdd(&st->expert_vram_hits, hits);
            if (miss > 0u) atomicAdd(&st->expert_ram_misses, miss);
        }
    }

    if (threadIdx.x == 0u) {
        atomicMax(&st->max_abs_bits, __float_as_uint(bmax));
        if (bmax > 65504.0f) atomicAdd(&st->overflow_rows, 1u);
        if (toks && n_toks > 0u) {
            uint32_t h = st->token_fnv1a;
            for (uint32_t t = 0u; t < n_toks; ++t) {
                h ^= (uint32_t)toks[t];
                h *= 16777619u;
            }
            st->token_fnv1a = h;
            st->step_count += n_toks;
        }
    }
}

// voltamaxxing vm_unpack4 (MXFP4 group-32 E2M1 + UE8M0) 17-byte block unpacker -> 32 FP16 elements.
__device__ __forceinline__ void mxfp4_vm_unpack4_half16(__half* __restrict__ dst32,
                                                        const uint8_t* __restrict__ blk17,
                                                        int half_i,
                                                        bool split_half) {
    float df = ue8m0_f32(__ldg(blk17)) * 0.5f;
    if (df > 5456.0f) df = 5456.0f;
    const __half2 dh2 = __half2half2(__float2half_rn(df));
    const int j0 = half_i << 3; // 0 or 8 (8 packed bytes = 16 E2M1 values)
    if (!split_half) {
        __half2* out2 = reinterpret_cast<__half2*>(dst32 + (j0 << 1));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out2[j] = __hmul2(fp4_byte_to_h2(__ldg(blk17 + 1 + j0 + j)), dh2);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            __half2 hv = __hmul2(fp4_byte_to_h2(__ldg(blk17 + 1 + j0 + j)), dh2);
            dst32[j0 + j]      = __low2half(hv);
            dst32[j0 + j + 16] = __high2half(hv);
        }
    }
}

// voltamaxxing vm_qgemm4_tc-style 4-bit Tensor Core Reference Kernel (Issue #32 A/B vs mxfp4_moe_grouped_wmma_kernel):
//   M_TILE = 64, N_TILE = 64, K_TILE = 32 (4 warps = 2x2 warps, each warp computes 32x32 via 2x2 WMMA 16x16x16),
//   fusing MXFP4 group-32 E2M1 unpack directly from global memory into FP16 shared memory tiles sB[64][40].
template <bool IS_W1>
__global__ void __launch_bounds__(128, 4)
mxfp4_qgemm4_tc_ref_kernel(
    void* __restrict__ out_ptr,
    const __half* __restrict__ in_ptr,
    const uint8_t* __restrict__ blob_base,
    const MoETile* __restrict__ tiles,
    int n_tiles,
    int N, int K,
    uint32_t row_bytes,
    uint64_t w_byte_offset,
    float clamp_scale,
    bool split_half,
    const int16_t* __restrict__ row_exp_in = nullptr,
    const int32_t* __restrict__ tok_idx = nullptr,
    const float* __restrict__ tok_w = nullptr)
{
    using namespace nvcuda;
    __shared__ union {
        struct {
            __half sA[64][40]; // 5.12 KiB
            __half sB[64][40]; // 5.12 KiB
        } ab;
        float sC[64][64];      // 16.38 KiB
    } smem;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int wm = warp >> 1;    // 0..1 (32 M rows/warp)
    const int wn = warp & 1;     // 0..1 (32 N cols/warp)
    const int nb_k = K >> 5;

    for (int t_idx = blockIdx.x; t_idx < n_tiles; t_idx += gridDim.x) {
        const MoETile tl = tiles[t_idx];
        const int n0 = tl.n_tile * 64;
        const int m_rem = tl.cnt - tl.m_local;
        const int m_valid = m_rem < 64 ? m_rem : 64;
        const int in_row0 = (IS_W1 ? tl.x_off : tl.h_off) + tl.m_local;
        const uint8_t* w_base = blob_base + tl.blob_off + w_byte_offset;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                wmma::fill_fragment(acc[mi][ni], 0.0f);

        for (int kb = 0; kb < nb_k; ++kb) {
            // Load sA[64][32]: 128 threads x 4 uint2 (16 halfs/thread)
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid; // 0..511
                const int r = idx >> 3;           // 0..63
                const int c4 = (idx & 7) << 2;    // 0..28
                if (r < m_valid) {
                    const uint64_t base = (uint64_t)(in_row0 + r) * (uint64_t)K + (uint64_t)(kb << 5) + c4;
                    *reinterpret_cast<uint2*>(&smem.ab.sA[r][c4]) =
                        __ldg(reinterpret_cast<const uint2*>(in_ptr + base));
                } else {
                    *reinterpret_cast<uint2*>(&smem.ab.sA[r][c4]) = make_uint2(0, 0);
                }
            }
            // Fused global MXFP4 unpack -> sB[64][32]: 128 threads = 64 rows x 2 halves
            {
                const int row = tid >> 1;
                const int half_i = tid & 1;
                if (n0 + row < N) {
                    const uint8_t* blk = w_base + (uint64_t)(n0 + row) * (uint64_t)row_bytes + (uint64_t)kb * 17u;
                    mxfp4_vm_unpack4_half16(smem.ab.sB[row], blk, half_i, split_half);
                } else {
                    __half2* z2 = reinterpret_cast<__half2*>(&smem.ab.sB[row][half_i << 4]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) z2[j] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::load_matrix_sync(fa[0], &smem.ab.sA[wm * 32 + 0][ks * 16], 40);
                wmma::load_matrix_sync(fa[1], &smem.ab.sA[wm * 32 + 16][ks * 16], 40);
                wmma::load_matrix_sync(fb[0], &smem.ab.sB[wn * 32 + 0][ks * 16], 40);
                wmma::load_matrix_sync(fb[1], &smem.ab.sB[wn * 32 + 16][ks * 16], 40);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni)
                        wmma::mma_sync(acc[mi][ni], fa[mi], fb[ni], acc[mi][ni]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                wmma::store_matrix_sync(&smem.sC[wm * 32 + mi * 16][wn * 32 + ni * 16],
                                        acc[mi][ni], 64, wmma::mem_row_major);
        __syncthreads();

        const int out_row0 = (IS_W1 ? tl.h_off : tl.x_off) + tl.m_local;
        for (int idx = tid; idx < m_valid * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            if (n0 + c >= N) continue;
            float v = smem.sC[r][c];
            if (row_exp_in) {
                const int shift = decode_row_shift(row_exp_in[in_row0 + r]);
                v = ldexpf(v, shift);
            }
            moe_grouped_write_out<IS_W1>(out_ptr, out_row0, r, N, n0 + c, v, clamp_scale, tok_idx, tok_w);
        }
        __syncthreads();
    }
}

// Chunked greedy argmax over [T, V_chunk] at vocabulary offset v_offset (Issue #32: shrinks d_logits residency by 8x-16x).
// Notice: linear_fp16 stores [T, V_chunk] row-major (token t at chunk_logits + t * V_chunk).
// Grid: (T), blockDim = 1024.
__global__ void argmax_f32_chunk_kernel(int32_t* __restrict__ out_tok,
                                        float* __restrict__ run_best_v,
                                        const float* __restrict__ chunk_logits,
                                        uint32_t T, uint32_t V_chunk, uint32_t v_offset) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const float* lt = chunk_logits + (uint64_t)t * V_chunk;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = v_offset;
    if ((V_chunk & 3u) == 0u) {
        const uint32_t V4 = V_chunk >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(lt);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            const uint32_t base = v_offset + (i4 << 2);
            if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
            if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V_chunk; i += blockDim.x) {
            float v = __ldg(lt + i);
            uint32_t gi = v_offset + i;
            if (v > best_v || (v == best_v && gi < best_i)) { best_v = v; best_i = gi; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        if (v_offset == 0u || bv > run_best_v[t] || (bv == run_best_v[t] && (int32_t)bi < out_tok[t])) {
            run_best_v[t] = bv;
            out_tok[t] = (int32_t)bi;
        }
    }
}

// ============================================================================
// MTP Draft Confidence Early-Exit & GPU-Resident Verify (Greedy & Stochastic)
// ============================================================================
struct MtpDraftSample {
    int32_t tok;
    float prob;
};

struct ArgmaxConfPart {
    float max_v;
    float sum_e;
    int32_t tok;
};

// Multi-CTA greedy argmax + exact top-1 probability for MTP confidence early-exit.
// The single-CTA kernel read all V=262144 logits twice through one SM (~68 us/draft).
// Split into NB>1 contiguous slices processed in parallel, then one tiny merge kernel.
__global__ void argmax_conf_part_f32_kernel(ArgmaxConfPart* __restrict__ parts,
                                            const float* __restrict__ logits,
                                            uint32_t V) {
    const uint32_t b = blockIdx.x;
    const uint32_t nb = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const uint32_t V4 = V >> 2;
    const uint32_t per = (V4 + nb - 1u) / nb;
    const uint32_t i0 = b * per;
    const uint32_t i1 = (i0 + per < V4) ? (i0 + per) : V4;
    const bool has_tail = ((V & 3u) != 0u) && (b == nb - 1u);

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    const float4* lt4 = reinterpret_cast<const float4*>(logits);
    for (uint32_t i4 = i0 + tid; i4 < i1; i4 += blockDim.x) {
        const float4 v = __ldg(lt4 + i4);
        const uint32_t base = i4 << 2;
        if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
        if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
    }
    if (has_tail) {
        for (uint32_t i = (V4 << 2) + tid; i < V; i += blockDim.x) {
            const float v = __ldg(logits + i);
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    __shared__ float sh_max;
    __shared__ uint32_t sh_tok;
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0]; uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        sh_max = bv; sh_tok = bi;
    }
    __syncthreads();
    const float max_v = sh_max;
    float s = 0.0f;
    for (uint32_t i4 = i0 + tid; i4 < i1; i4 += blockDim.x) {
        const float4 v = __ldg(lt4 + i4);
        s += __expf(v.x - max_v) + __expf(v.y - max_v) + __expf(v.z - max_v) + __expf(v.w - max_v);
    }
    if (has_tail) {
        for (uint32_t i = (V4 << 2) + tid; i < V; i += blockDim.x) {
            s += __expf(__ldg(logits + i) - max_v);
        }
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0u) sh_v[warp] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) tot += sh_v[w];
        parts[b].max_v = max_v;
        parts[b].sum_e = tot;
        parts[b].tok = (int32_t)sh_tok;
    }
}

__global__ void argmax_conf_merge_kernel(MtpDraftSample* __restrict__ out_sample,
                                         const ArgmaxConfPart* __restrict__ parts,
                                         uint32_t nb) {
    if (threadIdx.x != 0u) return;
    float gmax = -3.402823466e+38f;
    int32_t gtok = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        const float mv = parts[b].max_v;
        const int32_t tk = parts[b].tok;
        if (mv > gmax || (mv == gmax && tk < gtok)) { gmax = mv; gtok = tk; }
    }
    float tot = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        tot += parts[b].sum_e * __expf(parts[b].max_v - gmax);
    }
    out_sample->tok = gtok;
    out_sample->prob = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
}

struct MtpVerifyResult {
    int32_t n_accept;
    int32_t bonus;
};

// Split LM-head partial reduction state (exact greedy argmax over half of the vocabulary).
// best_v/best_i match the full-vocab argmax_f32_kernel tie-breaking (smaller index).
struct LmHeadPartial {
    float best_v;
    int32_t best_i;
    float sum_exp;
    float pad;
};

// One block per row (grid.x = rows, blockDim = 1024): max logit over V rows of logits.
// Bit-identical maximum/index to argmax_f32_kernel over the same rows.
__global__ void lm_head_partial_max_kernel(LmHeadPartial* __restrict__ out,
                                           const float* __restrict__ logits,
                                           uint32_t V, uint32_t rows) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const float* lt = logits + (uint64_t)row * (uint64_t)V;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(lt);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            const uint32_t base = i4 << 2;
            if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
            if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = __ldg(lt + i);
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        out[row].best_v = bv;
        out[row].best_i = (int32_t)bi;
        out[row].sum_exp = 0.0f;
        out[row].pad = 0.0f;
    }
}

// Merge two half-vocab argmax partials into global token ids (rows <= 4).
__global__ void lm_head_merge_argmax_kernel(int32_t* __restrict__ out_idx,
                                            const LmHeadPartial* __restrict__ lo,
                                            const LmHeadPartial* __restrict__ hi,
                                            uint32_t rows, uint32_t v_split) {
    const uint32_t r = threadIdx.x;
    if (r >= rows) return;
    const float lv = __ldg(&lo[r].best_v);
    const float hv = __ldg(&hi[r].best_v);
    const int32_t li = __ldg(&lo[r].best_i);
    const int32_t hi_i = __ldg(&hi[r].best_i) + (int32_t)v_split;
    out_idx[r] = (hv > lv) ? hi_i : li;
}

// Single-slice draft partial with top-1 probability (Issue #140 opt-in): exact half-vocab argmax
// with the same smaller-index tie-breaking as argmax_conf_f32_kernel, plus sum(exp(x-max)) over
// this contiguous slice. Merge rescales each slice's sum by exp(slice_max - global_max); the
// resulting probability differs from the full-vocab sum only by FP32 summation grouping.
__global__ void lm_head_partial_conf_kernel(LmHeadPartial* __restrict__ out,
                                            const float* __restrict__ logits,
                                            uint32_t V, uint32_t rows) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const float* lt = logits + (uint64_t)row * (uint64_t)V;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(lt);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            const uint32_t base = i4 << 2;
            if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
            if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            const float v = __ldg(lt + i);
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    __shared__ float sh_max;
    __shared__ uint32_t sh_tok;
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        sh_max = bv;
        sh_tok = bi;
    }
    __syncthreads();
    const float max_v = sh_max;
    float s = 0.0f;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(lt);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            s += __expf(v.x - max_v) + __expf(v.y - max_v) + __expf(v.z - max_v) + __expf(v.w - max_v);
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            s += __expf(__ldg(lt + i) - max_v);
        }
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0u) sh_v[warp] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) tot += sh_v[w];
        out[row].best_v = max_v;
        out[row].best_i = (int32_t)sh_tok;
        out[row].sum_exp = tot;
        out[row].pad = 0.0f;
    }
}

// Merge half-vocab argmax + sum-exp partials into one draft sample (Issue #140 opt-in).
__global__ void lm_head_merge_conf_kernel(MtpDraftSample* __restrict__ out_sample,
                                          const LmHeadPartial* __restrict__ lo,
                                          const LmHeadPartial* __restrict__ hi,
                                          uint32_t v_split) {
    if (threadIdx.x != 0u) return;
    const float lv = __ldg(&lo[0].best_v);
    const float hv = __ldg(&hi[0].best_v);
    const int32_t li = __ldg(&lo[0].best_i);
    const int32_t hi_i = __ldg(&hi[0].best_i) + (int32_t)v_split;
    const float lsum = __ldg(&lo[0].sum_exp);
    const float hsum = __ldg(&hi[0].sum_exp);
    const bool take_hi = (hv > lv);
    const float gmax = take_hi ? hv : lv;
    const float tot = lsum * __expf(lv - gmax) + hsum * __expf(hv - gmax);
    out_sample->tok = take_hi ? hi_i : li;
    out_sample->prob = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
}

__device__ __forceinline__ float splitmix64_f01(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// Single-CTA (1024 threads) greedy argmax + exact top-1 softmax probability for MTP confidence early-exit.
__global__ void argmax_conf_f32_kernel(MtpDraftSample* __restrict__ out_sample,
                                       const float* __restrict__ logits,
                                       uint32_t V) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(logits);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            const uint32_t base = i4 << 2;
            if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
            if (v.y > best_v || (v.y == best_v && base + 1u < best_i)) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v || (v.z == best_v && base + 2u < best_i)) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v || (v.w == best_v && base + 3u < best_i)) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = __ldg(logits + i);
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[32];
    __shared__ uint32_t sh_i[32];
    __shared__ float sh_max;
    __shared__ uint32_t sh_tok;
    if (lane == 0u) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        sh_max = bv;
        sh_tok = bi;
    }
    __syncthreads();
    const float max_v = sh_max;

    // Pass 2: sum_exp(x - max_v)
    float s = 0.0f;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(logits);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            s += __expf(v.x - max_v) + __expf(v.y - max_v) + __expf(v.z - max_v) + __expf(v.w - max_v);
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            s += __expf(__ldg(logits + i) - max_v);
        }
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0u) sh_v[warp] = s;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) tot += sh_v[w];
        out_sample->tok = (int32_t)sh_tok;
        out_sample->prob = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

// Single-CTA (1024 threads) GPU-resident temperature + min_p sampling (top_p >= 1.0, top_k == 0).
// Optionally saves logits to out_logits_save (coalesced float4) for exact GPU residual verify!
__global__ void sample_minp_f32_kernel(MtpDraftSample* __restrict__ out_sample,
                                       float* __restrict__ out_logits_save,
                                       const float* __restrict__ logits,
                                       const uint64_t* __restrict__ d_seed,
                                       float temp, float min_p, uint32_t V) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    if ((V & 3u) == 0u) {
        const uint32_t V4 = V >> 2;
        const float4* lt4 = reinterpret_cast<const float4*>(logits);
        float4* sv4 = reinterpret_cast<float4*>(out_logits_save);
        for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
            const float4 v = __ldg(lt4 + i4);
            if (sv4) sv4[i4] = v;
            const uint32_t base = i4 << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = __ldg(logits + i);
            if (out_logits_save) out_logits_save[i] = v;
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_w[32];
    __shared__ uint32_t sh_wi[32];
    __shared__ float sh_t[1024];
    __shared__ float sh_max;
    __shared__ uint32_t sh_argmax;
    __shared__ float sh_tot;
    __shared__ uint32_t sh_win_tid;
    __shared__ float sh_rem;
    if (lane == 0u) { sh_w[warp] = best_v; sh_wi[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_w[0];
        uint32_t bi = sh_wi[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_w[w] > bv || (sh_w[w] == bv && sh_wi[w] < bi)) { bv = sh_w[w]; bi = sh_wi[w]; }
        }
        sh_max = bv;
        sh_argmax = bi;
    }
    __syncthreads();

    const float max_v = sh_max;
    const float inv_t = 1.0f / temp;
    const float thresh = (min_p > 0.0f) ? (max_v + temp * logf(min_p)) : -3.402823466e+38f;

    float t_sum = 0.0f;
    for (uint32_t i = tid; i < V; i += blockDim.x) {
        float v = __ldg(logits + i);
        if (v >= thresh) t_sum += __expf((v - max_v) * inv_t);
    }
    sh_t[tid] = t_sum;
    float w_sum = t_sum;
    for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_down_sync(0xffffffffu, w_sum, off);
    if (lane == 0u) sh_w[warp] = w_sum;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) tot += sh_w[w];
        sh_tot = tot;
        float u = splitmix64_f01(*d_seed);
        float target = u * tot;
        float acc = 0.0f;
        uint32_t win_w = nwarps - 1u;
        for (uint32_t w = 0; w < nwarps; ++w) {
            if (acc + sh_w[w] >= target) { win_w = w; break; }
            acc += sh_w[w];
        }
        uint32_t win_t = win_w * 32u + 31u;
        for (uint32_t l = 0; l < 32u; ++l) {
            uint32_t idx = win_w * 32u + l;
            if (acc + sh_t[idx] >= target) { win_t = idx; break; }
            acc += sh_t[idx];
        }
        sh_win_tid = win_t;
        sh_rem = target - acc;
    }
    __syncthreads();

    if (tid == sh_win_tid) {
        float tot = sh_tot;
        if (tot <= 0.0f) {
            out_sample->tok = (int32_t)sh_argmax;
            out_sample->prob = 1.0f;
        } else {
            float acc = 0.0f;
            float rem = sh_rem;
            int32_t chosen = (int32_t)sh_argmax;
            float chosen_w = 0.0f;
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                float v = __ldg(logits + i);
                if (v >= thresh) {
                    float w = __expf((v - max_v) * inv_t);
                    chosen = (int32_t)i;
                    chosen_w = w;
                    acc += w;
                    if (acc >= rem) break;
                }
            }
            out_sample->tok = chosen;
            out_sample->prob = (chosen_w > 0.0f) ? (chosen_w / tot) : 0.0f;
        }
    }
}

__device__ __forceinline__ uint32_t logit_ordered_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Single-CTA general GPU sampler (Issue #149 opt-in): temp > 0 with min_p, top_p and top_k.
// Matches build_sampling_dist() semantically: min_p prefilter, top_k truncation, then top_p
// nucleus over the descending-sorted remaining candidates, weights exp((logit - max) / temp).
// Cutoff thresholds are selected with 8-bit radix passes over ordered float keys, so only the
// 8-byte sampled token result crosses PCIe instead of V*4 bytes of logits.
__global__ void sample_general_f32_kernel(MtpDraftSample* __restrict__ out_sample,
                                          const float* __restrict__ logits,
                                          const uint64_t* __restrict__ d_seed,
                                          float temp, float min_p, float top_p, int top_k,
                                          uint32_t V) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;

    __shared__ float sh_w[32];
    __shared__ uint32_t sh_wi[32];
    __shared__ float sh_t[1024];
    __shared__ uint32_t sh_hist_c[2048];
    __shared__ float sh_hist_w[2048];
    __shared__ float sh_max, sh_tot, sh_rem;
    __shared__ uint32_t sh_argmax, sh_cut_k, sh_cut_p, sh_win_tid;
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_use_k, sh_use_p;

    // 1. max + argmax (smaller-index tie-breaking, matching the CPU path)
    float bv = -3.402823466e+38f;
    uint32_t bi = 0u;
    for (uint32_t i = tid; i < V; i += blockDim.x) {
        const float v = __ldg(logits + i);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sh_w[warp] = bv; sh_wi[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float mv = sh_w[0]; uint32_t mi = sh_wi[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sh_w[w] > mv || (sh_w[w] == mv && sh_wi[w] < mi)) { mv = sh_w[w]; mi = sh_wi[w]; }
        }
        sh_max = mv; sh_argmax = mi;
        sh_use_k = 0; sh_use_p = 0;
        sh_cut_k = 0u; sh_cut_p = 0u;
        sh_prefix = 0u;
    }
    __syncthreads();
    const float max_v = sh_max;
    const float inv_t = 1.0f / temp;
    const bool use_minp = (min_p > 0.0f && min_p < 1.0f);
    const float thresh = use_minp ? (max_v + temp * logf(min_p)) : -3.402823466e+38f;
    auto eligible = [&](float v) -> bool { return (!use_minp) || (v >= thresh); };

    // 2. eligible count + total weight
    uint32_t c_cell = 0u;
    float w_cell = 0.0f;
    for (uint32_t i = tid; i < V; i += blockDim.x) {
        const float v = __ldg(logits + i);
        if (eligible(v)) { ++c_cell; w_cell += __expf((v - max_v) * inv_t); }
    }
    for (int off = 16; off > 0; off >>= 1) c_cell += __shfl_down_sync(0xffffffffu, c_cell, off);
    for (int off = 16; off > 0; off >>= 1) w_cell += __shfl_down_sync(0xffffffffu, w_cell, off);
    if (lane == 0u) { sh_wi[warp] = c_cell; sh_w[warp] = w_cell; }
    __syncthreads();
    if (tid == 0u) {
        uint32_t ec = 0u;
        float es = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) { ec += sh_wi[w]; es += sh_w[w]; }
        sh_tot = es;
        sh_use_k = (top_k > 0 && (uint32_t)top_k < ec) ? 1 : 0;
        sh_use_p = (top_p > 0.0f && top_p < 1.0f) ? 1 : 0;
    }
    __syncthreads();

    // 3. top_k cutoff key (k-th largest eligible logit) via 11-11-10 bit radix passes on ordered keys.
    if (sh_use_k) {
        uint32_t prefix = 0u;
        uint32_t rank = (uint32_t)top_k;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
            const int bits = (pass == 2) ? 10 : 11;
            const uint32_t nbin = 1u << bits;
            for (uint32_t b = tid; b < 2048u; b += blockDim.x) sh_hist_c[b] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                const float v = __ldg(logits + i);
                if (!eligible(v)) continue;
                const uint32_t key = logit_ordered_key(v);
                if (pass > 0 && ((key >> (shift + bits)) != (prefix >> (shift + bits)))) continue;
                const uint32_t bin = (key >> shift) & (nbin - 1u);
                atomicAdd(&sh_hist_c[bin], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                for (int b = (int)nbin - 1; b >= 0; --b) {
                    const uint32_t c = sh_hist_c[b];
                    if (acc + c >= rank) { chosen = (uint32_t)b; rank -= acc; break; }
                    acc += c;
                }
                prefix |= (chosen << shift);
                sh_prefix = prefix;
                sh_wi[0] = rank;
            }
            __syncthreads();
            prefix = sh_prefix;
            rank = sh_wi[0];
        }
        if (tid == 0u) sh_cut_k = prefix;
        __syncthreads();
    }
    const bool use_k = (sh_use_k != 0);
    const uint32_t cut_k = sh_cut_k;

    // Recompute total weight over the top_k-truncated set when top_p also applies.
    if (use_k && sh_use_p) {
        float s = 0.0f;
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            const float v = __ldg(logits + i);
            if (!eligible(v)) continue;
            if (logit_ordered_key(v) < cut_k) continue;
            s += __expf((v - max_v) * inv_t);
        }
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0u) sh_w[warp] = s;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0; w < nwarps; ++w) tot += sh_w[w];
            sh_tot = tot;
        }
        __syncthreads();
    }

    // 4. top_p cutoff key via 11-11-10 bit radix weight-histogram passes (descending cumulative weights).
    if (sh_use_p) {
        const float target = top_p * sh_tot;
        float greater = 0.0f;
        uint32_t prefix = 0u;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
            const int bits = (pass == 2) ? 10 : 11;
            const uint32_t nbin = 1u << bits;
            for (uint32_t b = tid; b < 2048u; b += blockDim.x) sh_hist_w[b] = 0.0f;
            __syncthreads();
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                const float v = __ldg(logits + i);
                if (!eligible(v)) continue;
                const uint32_t key = logit_ordered_key(v);
                if (use_k && key < cut_k) continue;
                if (pass > 0 && ((key >> (shift + bits)) != (prefix >> (shift + bits)))) continue;
                const uint32_t bin = (key >> shift) & (nbin - 1u);
                atomicAdd(&sh_hist_w[bin], __expf((v - max_v) * inv_t));
            }
            __syncthreads();
            if (tid == 0u) {
                float acc = greater;
                uint32_t chosen = 0u;
                bool found = false;
                for (int b = (int)nbin - 1; b >= 0; --b) {
                    const float nv = acc + sh_hist_w[b];
                    if (nv >= target) { chosen = (uint32_t)b; greater = acc; found = true; break; }
                    acc = nv;
                }
                if (!found) { chosen = 0u; greater = acc; }
                prefix |= (chosen << shift);
                sh_prefix = prefix;
                sh_w[0] = greater;
            }
            __syncthreads();
            prefix = sh_prefix;
            greater = sh_w[0];
        }
        if (tid == 0u) sh_cut_p = prefix;
        __syncthreads();
    }
    const bool use_p = (sh_use_p != 0);
    const uint32_t cut_p = sh_cut_p;

    // 5. Inverse-CDF sampling over the final included set (weights renormalized).
    float t_sum = 0.0f;
    for (uint32_t i = tid; i < V; i += blockDim.x) {
        const float v = __ldg(logits + i);
        if (!eligible(v)) continue;
        const uint32_t key = logit_ordered_key(v);
        if (use_k && key < cut_k) continue;
        if (use_p && key < cut_p) continue;
        t_sum += __expf((v - max_v) * inv_t);
    }
    sh_t[tid] = t_sum;
    float w_sum = t_sum;
    for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_down_sync(0xffffffffu, w_sum, off);
    if (lane == 0u) sh_w[warp] = w_sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0; w < nwarps; ++w) tot += sh_w[w];
        sh_tot = tot;
        const float u = splitmix64_f01(*d_seed);
        const float target = u * tot;
        float acc = 0.0f;
        uint32_t win_w = nwarps - 1u;
        for (uint32_t w = 0; w < nwarps; ++w) {
            if (acc + sh_w[w] >= target) { win_w = w; break; }
            acc += sh_w[w];
        }
        uint32_t win_t = win_w * 32u + 31u;
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t idx = win_w * 32u + l;
            if (acc + sh_t[idx] >= target) { win_t = idx; break; }
            acc += sh_t[idx];
        }
        sh_win_tid = win_t;
        sh_rem = target - acc;
    }
    __syncthreads();
    if (tid == sh_win_tid) {
        const float tot = sh_tot;
        if (tot <= 0.0f) {
            out_sample->tok = (int32_t)sh_argmax;
            out_sample->prob = 1.0f;
        } else {
            float acc = 0.0f;
            const float rem = sh_rem;
            int32_t chosen = (int32_t)sh_argmax;
            float chosen_w = 0.0f;
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                const float v = __ldg(logits + i);
                if (!eligible(v)) continue;
                const uint32_t key = logit_ordered_key(v);
                if (use_k && key < cut_k) continue;
                if (use_p && key < cut_p) continue;
                const float w = __expf((v - max_v) * inv_t);
                chosen = (int32_t)i;
                chosen_w = w;
                acc += w;
                if (acc >= rem) break;
            }
            out_sample->tok = chosen;
            out_sample->prob = (chosen_w > 0.0f) ? (chosen_w / tot) : 0.0f;
        }
    }
}

// GPU-resident Greedy MTP Verify + d_mtp_h[n_accept] -> d_mtp_h[0] shift (+ optional 32B FNV-1a verify state hash).
// Grid: 1 CTA of 256 threads. Runs inside Verify CUDA Graph!
__global__ void mtp_verify_greedy_gpu_kernel(MtpVerifyResult* __restrict__ out_res,
                                             float* __restrict__ d_mtp_h,
                                             const int32_t* __restrict__ d_draft_toks,
                                             const int32_t* __restrict__ d_argmax,
                                             Mistral5VerifyState* __restrict__ d_verify_state,
                                             uint32_t D, uint32_t E) {
    __shared__ int32_t sh_n;
    if (threadIdx.x == 0u) {
        int32_t n = 0;
        while (n < (int32_t)D && d_draft_toks[n] == d_argmax[n]) ++n;
        int32_t bonus = d_argmax[n];
        out_res->n_accept = n;
        out_res->bonus = bonus;
        sh_n = n;
        if (d_verify_state != nullptr) {
            uint32_t h = d_verify_state->token_fnv1a;
            for (int32_t i = 0; i < n; ++i) {
                h ^= (uint32_t)d_draft_toks[i];
                h *= 16777619u;
            }
            h ^= (uint32_t)bonus;
            h *= 16777619u;
            d_verify_state->token_fnv1a = h;
            d_verify_state->step_count += (uint32_t)(n + 1);
        }
    }
    __syncthreads();
    const int32_t n = sh_n;
    if (n > 0 && d_mtp_h != nullptr) {
        const float* src = d_mtp_h + (uint64_t)n * E;
        for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
            d_mtp_h[i] = src[i];
        }
    }
}

// GPU-resident Stochastic Speculative Rejection Sampling Verify (temp > 0, min_p, top_p >= 1.0, top_k == 0).
// Exact lossless rejection sampling + exact residual norm(max(0, p - q)) sampling on GPU + d_mtp_h shift!
// Grid: 1 CTA of 1024 threads. Runs inside Verify CUDA Graph!
__global__ void mtp_verify_stochastic_minp_gpu_kernel(MtpVerifyResult* __restrict__ out_res,
                                                      float* __restrict__ d_mtp_h,
                                                      const float* __restrict__ d_logits,
                                                      const float* __restrict__ d_draft_logits_save,
                                                      const int32_t* __restrict__ d_draft_toks,
                                                      const float* __restrict__ d_draft_probs,
                                                      const uint64_t* __restrict__ d_seed,
                                                      float temp, float min_p,
                                                      uint32_t D, uint32_t V, uint32_t E) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const float inv_t = 1.0f / temp;

    __shared__ float sh_w[32];
    __shared__ uint32_t sh_wi[32];
    __shared__ float sh_t[1024];
    __shared__ float sh_pmax, sh_psum, sh_qmax, sh_qsum;
    __shared__ uint32_t sh_parg;
    __shared__ int32_t sh_n_accept, sh_bonus, sh_rejected;
    __shared__ uint32_t sh_win_tid;
    __shared__ float sh_rem, sh_rtot;

    if (tid == 0u) { sh_n_accept = 0; sh_bonus = 0; sh_rejected = 0; }
    __syncthreads();

    auto row_max_sum = [&](const float* row, float& out_max, uint32_t& out_arg, float& out_sum) {
        float bv = -3.402823466e+38f;
        uint32_t bi = 0u;
        if ((V & 3u) == 0u) {
            const uint32_t V4 = V >> 2;
            const float4* r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t i4 = tid; i4 < V4; i4 += blockDim.x) {
                const float4 v = __ldg(r4 + i4);
                const uint32_t b = i4 << 2;
                if (v.x > bv) { bv = v.x; bi = b; }
                if (v.y > bv) { bv = v.y; bi = b + 1u; }
                if (v.z > bv) { bv = v.z; bi = b + 2u; }
                if (v.w > bv) { bv = v.w; bi = b + 3u; }
            }
        } else {
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                float v = __ldg(row + i);
                if (v > bv) { bv = v; bi = i; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sh_w[warp] = bv; sh_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float mv = sh_w[0]; uint32_t mi = sh_wi[0];
            for (uint32_t w = 1; w < nwarps; ++w) {
                if (sh_w[w] > mv || (sh_w[w] == mv && sh_wi[w] < mi)) { mv = sh_w[w]; mi = sh_wi[w]; }
            }
            out_max = mv; out_arg = mi;
        }
        __syncthreads();
        const float mv = out_max;
        const float thr = (min_p > 0.0f) ? (mv + temp * logf(min_p)) : -3.402823466e+38f;
        float ts = 0.0f;
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = __ldg(row + i);
            if (v >= thr) ts += __expf((v - mv) * inv_t);
        }
        sh_t[tid] = ts;
        float ws = ts;
        for (int off = 16; off > 0; off >>= 1) ws += __shfl_down_sync(0xffffffffu, ws, off);
        if (lane == 0u) sh_w[warp] = ws;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0; w < nwarps; ++w) tot += sh_w[w];
            out_sum = tot;
        }
        __syncthreads();
    };

    for (uint32_t d = 0; d < D; ++d) {
        const float* p_row = d_logits + (uint64_t)d * V;
        row_max_sum(p_row, sh_pmax, sh_parg, sh_psum);

        if (tid == 0u) {
            const float pmax = sh_pmax;
            const float psum = sh_psum;
            const float pthr = (min_p > 0.0f) ? (pmax + temp * logf(min_p)) : -3.402823466e+38f;
            const int32_t x = d_draft_toks[d];
            const float lx = (x >= 0 && (uint32_t)x < V) ? p_row[x] : -3.402823466e+38f;
            const float px = (psum > 0.0f && lx >= pthr) ? (__expf((lx - pmax) * inv_t) / psum) : 0.0f;
            const float qx = d_draft_probs[d];
            const float u = splitmix64_f01(*d_seed + (uint64_t)d * 0x9e3779b97f4a7c15ULL);
            if (qx > 0.0f && u * qx <= px) {
                sh_n_accept = (int32_t)(d + 1u);
            } else {
                sh_rejected = 1;
            }
        }
        __syncthreads();
        if (sh_rejected) {
            // Sample bonus from exact residual norm(max(0, p - q))!
            const float* q_row = d_draft_logits_save + (uint64_t)d * V;
            uint32_t qarg_unused = 0u;
            row_max_sum(q_row, sh_qmax, qarg_unused, sh_qsum);
            const float pmax = sh_pmax, psum = sh_psum;
            const float qmax = sh_qmax, qsum = sh_qsum;
            const float pthr = (min_p > 0.0f) ? (pmax + temp * logf(min_p)) : -3.402823466e+38f;
            const float qthr = (min_p > 0.0f) ? (qmax + temp * logf(min_p)) : -3.402823466e+38f;
            const float inv_psum = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
            const float inv_qsum = (qsum > 0.0f) ? (1.0f / qsum) : 0.0f;

            float ts = 0.0f;
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                float pv = __ldg(p_row + i);
                float pi = (pv >= pthr) ? (__expf((pv - pmax) * inv_t) * inv_psum) : 0.0f;
                if (pi > 0.0f) {
                    float qv = __ldg(q_row + i);
                    float qi = (qv >= qthr) ? (__expf((qv - qmax) * inv_t) * inv_qsum) : 0.0f;
                    float r = pi - qi;
                    if (r > 0.0f) ts += r;
                }
            }
            sh_t[tid] = ts;
            float ws = ts;
            for (int off = 16; off > 0; off >>= 1) ws += __shfl_down_sync(0xffffffffu, ws, off);
            if (lane == 0u) sh_w[warp] = ws;
            __syncthreads();
            if (tid == 0u) {
                float rtot = 0.0f;
                for (uint32_t w = 0; w < nwarps; ++w) rtot += sh_w[w];
                sh_rtot = rtot;
                float u = splitmix64_f01(*d_seed + 0x517cc1b727220a95ULL + (uint64_t)d);
                float target = u * rtot;
                float acc = 0.0f;
                uint32_t win_w = nwarps - 1u;
                for (uint32_t w = 0; w < nwarps; ++w) {
                    if (acc + sh_w[w] >= target) { win_w = w; break; }
                    acc += sh_w[w];
                }
                uint32_t win_t = win_w * 32u + 31u;
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint32_t idx = win_w * 32u + l;
                    if (acc + sh_t[idx] >= target) { win_t = idx; break; }
                    acc += sh_t[idx];
                }
                sh_win_tid = win_t;
                sh_rem = target - acc;
            }
            __syncthreads();
            if (tid == sh_win_tid) {
                if (sh_rtot <= 1e-12f) {
                    sh_bonus = (int32_t)sh_parg;
                } else {
                    float acc = 0.0f;
                    float rem = sh_rem;
                    int32_t chosen = (int32_t)sh_parg;
                    for (uint32_t i = tid; i < V; i += blockDim.x) {
                        float pv = __ldg(p_row + i);
                        float pi = (pv >= pthr) ? (__expf((pv - pmax) * inv_t) * inv_psum) : 0.0f;
                        if (pi > 0.0f) {
                            float qv = __ldg(q_row + i);
                            float qi = (qv >= qthr) ? (__expf((qv - qmax) * inv_t) * inv_qsum) : 0.0f;
                            float r = pi - qi;
                            if (r > 0.0f) {
                                chosen = (int32_t)i;
                                acc += r;
                                if (acc >= rem) break;
                            }
                        }
                    }
                    sh_bonus = chosen;
                }
            }
            __syncthreads();
            break;
        }
    }

    if (!sh_rejected) {
        // All D draft tokens accepted -> sample bonus from d_logits + D * V!
        const float* b_row = d_logits + (uint64_t)D * V;
        row_max_sum(b_row, sh_pmax, sh_parg, sh_psum);
        const float pmax = sh_pmax, psum = sh_psum;
        const float pthr = (min_p > 0.0f) ? (pmax + temp * logf(min_p)) : -3.402823466e+38f;
        if (tid == 0u) {
            float u = splitmix64_f01(*d_seed + (uint64_t)D * 0x9e3779b97f4a7c15ULL);
            float target = u * psum;
            float acc = 0.0f;
            uint32_t win_w = nwarps - 1u;
            for (uint32_t w = 0; w < nwarps; ++w) {
                if (acc + sh_w[w] >= target) { win_w = w; break; }
                acc += sh_w[w];
            }
            uint32_t win_t = win_w * 32u + 31u;
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t idx = win_w * 32u + l;
                if (acc + sh_t[idx] >= target) { win_t = idx; break; }
                acc += sh_t[idx];
            }
            sh_win_tid = win_t;
            sh_rem = target - acc;
        }
        __syncthreads();
        if (tid == sh_win_tid) {
            if (psum <= 0.0f) {
                sh_bonus = (int32_t)sh_parg;
            } else {
                float acc = 0.0f;
                float rem = sh_rem;
                int32_t chosen = (int32_t)sh_parg;
                for (uint32_t i = tid; i < V; i += blockDim.x) {
                    float v = __ldg(b_row + i);
                    if (v >= pthr) {
                        float w = __expf((v - pmax) * inv_t);
                        chosen = (int32_t)i;
                        acc += w;
                        if (acc >= rem) break;
                    }
                }
                sh_bonus = chosen;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        out_res->n_accept = sh_n_accept;
        out_res->bonus = sh_bonus;
    }
    const int32_t n = sh_n_accept;
    if (n > 0 && d_mtp_h != nullptr) {
        const float* src = d_mtp_h + (uint64_t)n * E;
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            d_mtp_h[i] = src[i];
        }
    }
}

// Tanh-approximate GELU used when params.json requests projector_gelu_tanh_approximate.
__global__ void gelu_tanh_kernel(float* __restrict__ x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        const float k = 0.7978845608028654f;
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
}

// ============================================================================
// Q8_0 (block-32 INT8 + FP16 scale, SOA) KV Cache + DSA K Cache + NoPE MQA
// (~2x VRAM reduction -> enables 1,048,576 (1M) ctx on 2x 32GB V100!)
// ============================================================================
__global__ void kv_store_q8_kernel(int8_t* __restrict__ kv_k_q8,
                                   __half* __restrict__ kv_k_s,
                                   int8_t* __restrict__ kv_v_q8,
                                   __half* __restrict__ kv_v_s,
                                   const float* __restrict__ k_in,
                                   const float* __restrict__ v_in,
                                   uint32_t T, uint32_t kv_dim, uint32_t pos0,
                                   const int32_t* __restrict__ d_pos = nullptr) {
    const uint32_t b = blockIdx.x; // 0..(kv_dim/32 - 1)
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t nb = kv_dim >> 5;
    if (t >= T || b >= nb) return;
    const uint32_t d = (b << 5) + lane;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    const float kv = k_in[src];
    const float vv = v_in[src];
    float kmax = fabsf(kv), vmax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    }
    const float ks = kmax * (1.0f / 127.0f);
    const float vs = vmax * (1.0f / 127.0f);
    const float ik = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    const float iv = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
    const uint64_t dst = (uint64_t)(base_pos + t) * kv_dim + d;
    kv_k_q8[dst] = (int8_t)max(-127, min(127, __float2int_rn(kv * ik)));
    kv_v_q8[dst] = (int8_t)max(-127, min(127, __float2int_rn(vv * iv)));
    if (lane == 0u) {
        const uint64_t sdst = (uint64_t)(base_pos + t) * nb + b;
        kv_k_s[sdst] = __float2half_rn(ks);
        kv_v_s[sdst] = __float2half_rn(vs);
    }
}

// Grid: (T), blockDim = 128 (for ID = 128 = 4 Q8_0 blocks).
__global__ void layernorm_to_q8_cache_kernel(int8_t* __restrict__ cache_q8,
                                             __half* __restrict__ cache_s,
                                             const float* __restrict__ x,
                                             const float* __restrict__ w,
                                             const float* __restrict__ b,
                                             uint32_t T, uint32_t D, uint32_t pos0,
                                             const int32_t* __restrict__ d_pos, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const float* xt = x + (uint64_t)t * D;

    __shared__ float sh_s[8];
    float sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) sum += xt[i];
    const float mean = block_sum(sum, sh_s) / (float)D;
    float var = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        float diff = xt[i] - mean;
        var += diff * diff;
    }
    const float inv_std = rsqrtf(block_sum(var, sh_s) / (float)D + eps);

    const uint32_t nb = D >> 5;
    int8_t* dst_q = cache_q8 + (uint64_t)(base_pos + t) * D;
    __half* dst_s = cache_s + (uint64_t)(base_pos + t) * nb;
    for (uint32_t blk = warp; blk < nb; blk += (blockDim.x >> 5)) {
        const uint32_t d = (blk << 5) + lane;
        const float y = (xt[d] - mean) * inv_std * w[d] + b[d];
        float amax = fabsf(y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = amax * (1.0f / 127.0f);
        const float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_q[d] = (int8_t)max(-127, min(127, __float2int_rn(y * isc)));
        if (lane == 0u) dst_s[blk] = __float2half_rn(sc);
    }
}

// Warp-cooperative coalesced DSA scoring for Q8 index-K (ID == 128, IH == 4).
// Each warp loads one 128-byte index-K row per key with fully coalesced 32-bit loads (lane owns 4 dims)
// instead of the old per-thread 128-byte-strided byte loop (which was ~20x slower due to uncoalesced L1 traffic).
template <int IH_T>
__global__ void dsa_scores_q8_coalesced_kernel(float* __restrict__ scores,
                                              const float* __restrict__ qi,
                                              const float* __restrict__ wi,
                                              const int8_t* __restrict__ idx_k_q8,
                                              const __half* __restrict__ idx_k_s,
                                              uint32_t T, uint32_t pos0,
                                              const int32_t* __restrict__ d_pos,
                                              uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    if (seq_len <= top_k) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    const uint32_t d4 = lane * 4u;
    const uint32_t blk = lane >> 3;
    const float* qt = qi + (uint64_t)t * IH_T * 128u;
    const float* wt = wi + (uint64_t)t * IH_T;

    float qv[IH_T][4];
    float wv[IH_T];
    #pragma unroll
    for (int ih = 0; ih < IH_T; ++ih) {
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + (uint64_t)ih * 128u + d4));
        qv[ih][0] = q4.x; qv[ih][1] = q4.y; qv[ih][2] = q4.z; qv[ih][3] = q4.w;
        wv[ih] = __ldg(wt + ih);
    }

    const uint32_t gwarp = blockIdx.x * nwarps + warp;
    const uint32_t n_total_warps = gridDim.x * nwarps;
    for (uint32_t j = gwarp; j < seq_len; j += n_total_warps) {
        const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(idx_k_q8 + (uint64_t)j * 128u) + lane);
        const float ks = __half2float(__ldg(idx_k_s + (uint64_t)j * 4u + blk));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&k4);
        const float kf0 = (float)kb[0];
        const float kf1 = (float)kb[1];
        const float kf2 = (float)kb[2];
        const float kf3 = (float)kb[3];
        float dot[IH_T];
        #pragma unroll
        for (int ih = 0; ih < IH_T; ++ih) {
            float d = qv[ih][0] * kf0;
            d = fmaf(qv[ih][1], kf1, d);
            d = fmaf(qv[ih][2], kf2, d);
            d = fmaf(qv[ih][3], kf3, d);
            dot[ih] = d * ks;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int ih = 0; ih < IH_T; ++ih) {
                dot[ih] += __shfl_xor_sync(0xffffffffu, dot[ih], off);
            }
        }
        if (lane == 0u) {
            float s = 0.0f;
            #pragma unroll
            for (int ih = 0; ih < IH_T; ++ih) {
                if (dot[ih] > 0.0f) s = fmaf(wv[ih], dot[ih], s);
            }
            scores[(uint64_t)t * stride + j] = s;
        }
    }
}

// Pre-dequantize a contiguous prefix [0, seq_len) of the Q8_0 KV cache into FP16 K/V scratch (used by
// prefill sparse attention when the FP16 working set fits in the free d_dsa_scores scratch buffer).
// Grid: ceil(seq_len / 8) blocks, blockDim = 256 (32 lanes per token, 8 dims per lane).
__global__ void kv_dequant_q8_to_f16_kernel(__half* __restrict__ k16,
                                            __half* __restrict__ v16,
                                            const int8_t* __restrict__ kv_k_q8,
                                            const __half* __restrict__ kv_k_s,
                                            const int8_t* __restrict__ kv_v_q8,
                                            const __half* __restrict__ kv_v_s,
                                            uint32_t seq_len) {
    const uint32_t tid = threadIdx.x;
    const uint32_t tok = blockIdx.x * 8u + (tid >> 5);
    if (tok >= seq_len) return;
    const uint32_t d8 = (tid & 31u) << 3;
    const uint64_t off = (uint64_t)tok * 256u + d8;
    const uint64_t soff = (uint64_t)tok * 8u + (d8 >> 5);
    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + off));
    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + off));
    const __half2 ks2 = __half2half2(__ldg(kv_k_s + soff));
    const __half2 vs2 = __half2half2(__ldg(kv_v_s + soff));
    const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
    const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
    __half2 hk[4], hv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        hk[k] = __hmul2(__floats2half2_rn((float)kb[2 * k], (float)kb[2 * k + 1]), ks2);
        hv[k] = __hmul2(__floats2half2_rn((float)vb[2 * k], (float)vb[2 * k + 1]), vs2);
    }
    *reinterpret_cast<uint4*>(k16 + off) = *reinterpret_cast<const uint4*>(hk);
    *reinterpret_cast<uint4*>(v16 + off) = *reinterpret_cast<const uint4*>(hv);
}

__global__ void dsa_scores_q8_kernel(float* __restrict__ scores,
                                     const float* __restrict__ qi,
                                     const float* __restrict__ wi,
                                     const int8_t* __restrict__ idx_k_q8,
                                     const __half* __restrict__ idx_k_s,
                                     uint32_t T, uint32_t pos0,
                                     const int32_t* __restrict__ d_pos,
                                     uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    if (seq_len <= top_k) return;
    const float* qt = qi + (uint64_t)t * IH * ID;
    const float* wt = wi + (uint64_t)t * IH;
    const uint32_t nb = ID >> 5;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const int8_t* kj = idx_k_q8 + (uint64_t)j * ID;
        const __half* ks = idx_k_s + (uint64_t)j * nb;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ++ih) {
            const float* qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t blk = 0; blk < nb; ++blk) {
                const float sb = __half2float(__ldg(ks + blk));
                const uint32_t d0 = blk << 5;
                float bdot = 0.0f;
                for (uint32_t l = 0; l < 32u; ++l) bdot += qh[d0 + l] * (float)kj[d0 + l];
                dotp += bdot * sb;
            }
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}

// Coalesced, baseline-arithmetic-order DSA scorer for small T (decode/verify T<=4, IH=4, ID=128).
// Baseline dsa_scores_q8_kernel is thread-per-key with byte loads strided 128B across lanes
// (16-32x sector amplification, 100-200 us per layer). This version stages 32-key tiles
// coalesced (uint32 loads per lane) into conflict-free 132B-padded padded shared memory and lets
// each lane compute one key with the EXACT same FP32 operation order as the baseline kernel, so
// scores (and therefore top-k selections) are bitwise identical.
template <int NT>
__global__ void dsa_scores_q8_exact_warp_kernel(float* __restrict__ scores,
                                                const float* __restrict__ qi,
                                                const float* __restrict__ wi,
                                                const int8_t* __restrict__ idx_k_q8,
                                                const __half* __restrict__ idx_k_s,
                                                uint32_t T, uint32_t pos0,
                                                const int32_t* __restrict__ d_pos,
                                                uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    extern __shared__ char smem_raw[];
    float* q_s = reinterpret_cast<float*>(smem_raw);       // NT*IH*ID floats
    float* w_s = q_s + NT * 4 * 128;                       // NT*4 floats
    uintptr_t p = reinterpret_cast<uintptr_t>(w_s + NT * 4);
    p = (p + 15u) & ~uintptr_t(15u);
    char* warp_base = reinterpret_cast<char*>(p);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5;
    char* my_k = warp_base + (size_t)warp * 4480u;          // 32 rows * 132B
    __half* my_scale = reinterpret_cast<__half*>(my_k + 32u * 132u); // 32*4 halves

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t max_seq = base_pos + T;
    if (max_seq <= top_k) return;

    const uint32_t q_elems = T * IH * ID;
    for (uint32_t i = tid; i < q_elems; i += blockDim.x) q_s[i] = __ldg(qi + i);
    if (tid < T * IH) w_s[tid] = __ldg(wi + tid);
    __syncthreads();

    const uint32_t gwarp = blockIdx.x * nwarps + warp;
    const uint32_t total_warps = gridDim.x * nwarps;
    const uint32_t nchunks = (max_seq + 31u) >> 5;
    for (uint32_t ci = gwarp; ci < nchunks; ci += total_warps) {
        const uint32_t jbase = ci << 5;
        const uint32_t rem_keys = (max_seq - jbase < 32u) ? (max_seq - jbase) : 32u;
        if (rem_keys == 32u) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t j = jbase + r;
                const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(idx_k_q8 + (uint64_t)j * 128u + lane * 4u));
                *reinterpret_cast<uint32_t*>(my_k + r * 132u + lane * 4u) = ku;
            }
            const uint32_t* ks_src = reinterpret_cast<const uint32_t*>(idx_k_s + (uint64_t)jbase * 4u);
            uint32_t* ks_dst = reinterpret_cast<uint32_t*>(my_scale);
            ks_dst[lane] = __ldg(ks_src + lane);
            ks_dst[lane + 32u] = __ldg(ks_src + lane + 32u);
        } else {
            for (uint32_t r = 0u; r < rem_keys; ++r) {
                const uint32_t j = jbase + r;
                const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(idx_k_q8 + (uint64_t)j * 128u + lane * 4u));
                *reinterpret_cast<uint32_t*>(my_k + r * 132u + lane * 4u) = ku;
            }
            const uint32_t* ks_src = reinterpret_cast<const uint32_t*>(idx_k_s + (uint64_t)jbase * 4u);
            uint32_t* ks_dst = reinterpret_cast<uint32_t*>(my_scale);
            for (uint32_t i = lane; i < rem_keys * 2u; i += 32u) ks_dst[i] = __ldg(ks_src + i);
        }
        __syncwarp();
        const uint32_t j = jbase + lane;
        if (lane < rem_keys) {
            const int8_t* kj = reinterpret_cast<const int8_t*>(my_k + lane * 132u);
            const __half* ks = my_scale + lane * 4u;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if ((uint32_t)t >= T) break;
                const uint32_t seq_len = base_pos + (uint32_t)t + 1u;
                if (seq_len <= top_k || j >= seq_len) continue;
                const float* qt = q_s + (size_t)t * IH * ID;
                const float* wt = w_s + (size_t)t * IH;
                float s = 0.0f;
                for (uint32_t ih = 0u; ih < 4u; ++ih) {
                    const float* qh = qt + (size_t)ih * ID;
                    float dotp = 0.0f;
                    for (uint32_t blk = 0u; blk < 4u; ++blk) {
                        const float sb = __half2float(ks[blk]);
                        const uint32_t d0 = blk << 5;
                        float bdot = 0.0f;
                        for (uint32_t l = 0u; l < 32u; ++l) bdot += qh[d0 + l] * (float)kj[d0 + l];
                        dotp += bdot * sb;
                    }
                    if (dotp > 0.0f) s += wt[ih] * dotp;
                }
                scores[(uint64_t)t * stride + j] = s;
            }
        }
        __syncwarp();
    }
}

__global__ void attn_nope_mqa_q8_d256_splitkv_kernel(float* __restrict__ part,
                                                     const float* __restrict__ q,
                                                     const int8_t* __restrict__ kv_k_q8,
                                                     const __half* __restrict__ kv_k_s,
                                                     const int8_t* __restrict__ kv_v_q8,
                                                     const __half* __restrict__ kv_v_s,
                                                     const int32_t* __restrict__ sel,
                                                     uint32_t T, uint32_t pos0,
                                                     const int32_t* __restrict__ d_pos,
                                                     uint32_t n_heads, uint32_t n_kv_heads,
                                                     uint32_t dsa_top_k, uint32_t S) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (t >= T || h >= n_heads || s >= S) return;

    const uint32_t tid = threadIdx.x; // 0..127 (4 warps x 32 lanes)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t blk = lane >> 2;   // 0..7 (exact Q8_0 block for d0..d0+7!)

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t kv_nb = n_kv_heads * 8u;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    constexpr float scale = 0.0625f;

    const uint32_t chunk = (n_iter + S - 1u) / S;
    const uint32_t it_beg = s * chunk;
    const uint32_t it_end = (it_beg + chunk < n_iter) ? (it_beg + chunk) : n_iter;

    float* p_out = part + (uint64_t)((t * n_heads + h) * S + s) * 258u;
    if (it_beg >= it_end) {
        if (tid == 0u) { p_out[256] = -3.4e38f; p_out[257] = 0.0f; }
        return;
    }

    const float* q_ptr = q + ((uint64_t)t * n_heads + h) * 256u + d0;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 0);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 1);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t it = it_beg + warp; it < it_end; it += 4u) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * 256u + d0;
        const uint64_t sc_off = (uint64_t)pos * kv_nb + (uint64_t)kh * 8u + blk;

        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + kv_off));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
        const float ks = __half2float(__ldg(kv_k_s + sc_off));

        float dot = ks * fmaf(qv[0], (float)kb[0], fmaf(qv[1], (float)kb[1],
                         fmaf(qv[2], (float)kb[2], fmaf(qv[3], (float)kb[3],
                         fmaf(qv[4], (float)kb[4], fmaf(qv[5], (float)kb[5],
                         fmaf(qv[6], (float)kb[6], qv[7] * (float)kb[7])))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);

        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + kv_off));
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
        const float evs = e_new * __half2float(__ldg(kv_v_s + sc_off));

        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(acc[k], e_old, evs * (float)vb[k]);
        l_run = fmaf(l_run, e_old, e_new);
        m_run = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0u) { s_m[warp] = m_run; s_l[warp] = l_run; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_acc[warp][d0 + k] = acc[k];
    __syncthreads();

    float m_tot = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float e0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_tot) : 0.0f;
    float e1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_tot) : 0.0f;
    float e2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_tot) : 0.0f;
    float e3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_tot) : 0.0f;
    float l_tot = e0 * s_l[0] + e1 * s_l[1] + e2 * s_l[2] + e3 * s_l[3];
    for (uint32_t d = tid; d < 256u; d += 128u) {
        p_out[d] = e0 * s_acc[0][d] + e1 * s_acc[1][d] + e2 * s_acc[2][d] + e3 * s_acc[3][d];
    }
    if (tid == 0u) { p_out[256] = m_tot; p_out[257] = l_tot; }
}

// Multi-head shared-KV Flash-Decoding kernel for Q8_0 KV (n_heads == 16, n_kv_heads == 1, head_dim == 256).
// One block handles all 16 query heads of token t for split s: each selected K/V vector is loaded & dequantized
// ONCE for all 16 heads (16x less KV traffic than the per-head splitkv kernel) and K/V dequant is vectorized.
// Grid: (S, T), blockDim = 512 (16 warps, warp = head), static smem 32 KiB.
__global__ void attn_nope_mqa_q8_d256_mh_splitkv_kernel(float* __restrict__ part,
                                                        const float* __restrict__ q,
                                                        const int8_t* __restrict__ kv_k_q8,
                                                        const __half* __restrict__ kv_k_s,
                                                        const int8_t* __restrict__ kv_v_q8,
                                                        const __half* __restrict__ kv_v_s,
                                                        const int32_t* __restrict__ sel,
                                                        uint32_t T, uint32_t pos0,
                                                        const int32_t* __restrict__ d_pos,
                                                        uint32_t dsa_top_k, uint32_t S) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || s >= S) return;
    const uint32_t tid = threadIdx.x; // 0..511
    const uint32_t h = tid >> 5;      // head 0..15
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    constexpr float scale = 0.0625f;

    const uint32_t chunk = (n_iter + S - 1u) / S;
    const uint32_t it_beg = s * chunk;
    const uint32_t it_end = (it_beg + chunk < n_iter) ? (it_beg + chunk) : n_iter;
    float* p_out = part + (uint64_t)((t * 16u + h) * S + s) * 258u;
    if (it_beg >= it_end) {
        if (lane == 0u) { p_out[256] = -3.4e38f; p_out[257] = 0.0f; }
        return;
    }

    __shared__ __half sK[32][256];
    __shared__ __half sV[32][256];

    const float* q_ptr = q + ((uint64_t)t * 16u + h) * 256u + d0;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 0);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 1);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t it0 = it_beg; it0 < it_end; it0 += 32u) {
        const uint32_t tile_n = (it_end - it0 < 32u) ? (it_end - it0) : 32u;
        // Dequant 32 keys x 256 dims of K and V: 512 threads -> each thread does 16 dims of one key.
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        int32_t kp = -1;
        if (r < tile_n) {
            kp = sparse ? __ldg(sel_t + it0 + r) : (int32_t)(it0 + r);
            if (kp < 0 || (uint32_t)kp >= seq_len) kp = -1;
        }
        if (kp >= 0) {
            const uint64_t off = (uint64_t)kp * 256u + (c << 4);
            const uint64_t soff = (uint64_t)kp * 8u + (c >> 1);
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kv_k_q8 + off));
            const uint4 vu = __ldg(reinterpret_cast<const uint4*>(kv_v_q8 + off));
            const __half ks = __ldg(kv_k_s + soff);
            const __half vs = __ldg(kv_v_s + soff);
            const __half2 ks2 = __half2half2(ks);
            const __half2 vs2 = __half2half2(vs);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
            __half2* dk = reinterpret_cast<__half2*>(&sK[r][c << 4]);
            __half2* dv = reinterpret_cast<__half2*>(&sV[r][c << 4]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const __half2 hk = __floats2half2_rn((float)kb[2 * k], (float)kb[2 * k + 1]);
                const __half2 hv = __floats2half2_rn((float)vb[2 * k], (float)vb[2 * k + 1]);
                dk[k] = __hmul2(hk, ks2);
                dv[k] = __hmul2(hv, vs2);
            }
        } else {
            __half2 z = __float2half2_rn(0.0f);
            __half2* dk = reinterpret_cast<__half2*>(&sK[r][c << 4]);
            __half2* dv = reinterpret_cast<__half2*>(&sV[r][c << 4]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { dk[k] = z; dv[k] = z; }
        }
        __syncthreads();

        // QK for head h (warp h) over the tile keys; each lane owns 8 dims.
        float my_score = -3.4e38f;
        for (uint32_t key = 0; key < tile_n; ++key) {
            const uint4 kv = *reinterpret_cast<const uint4*>(&sK[key][d0]);
            const __half2* kh = reinterpret_cast<const __half2*>(&kv);
            const float2 f0 = __half22float2(kh[0]);
            const float2 f1 = __half22float2(kh[1]);
            const float2 f2 = __half22float2(kh[2]);
            const float2 f3 = __half22float2(kh[3]);
            float dot = qv[0] * f0.x;
            dot = fmaf(qv[1], f0.y, dot);
            dot = fmaf(qv[2], f1.x, dot);
            dot = fmaf(qv[3], f1.y, dot);
            dot = fmaf(qv[4], f2.x, dot);
            dot = fmaf(qv[5], f2.y, dot);
            dot = fmaf(qv[6], f3.x, dot);
            dot = fmaf(qv[7], f3.y, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == key) my_score = dot * scale;
        }

        int32_t my_kp = -1;
        if (lane < tile_n) {
            my_kp = sparse ? __ldg(sel_t + it0 + lane) : (int32_t)(it0 + lane);
            if (my_kp < 0 || (uint32_t)my_kp >= seq_len) my_kp = -1;
        }
        const float sc = (my_kp >= 0) ? my_score : -3.4e38f;
        float m_tile = sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
        const float m_new = fmaxf(m_run, m_tile);
        const float resc = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float e = (my_kp >= 0) ? expf(sc - m_new) : 0.0f;
        float l_tile = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
        l_run = l_run * resc + l_tile;
        m_run = m_new;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] *= resc;

        for (uint32_t key = 0; key < tile_n; ++key) {
            const float ek = __shfl_sync(0xffffffffu, e, key);
            const uint4 vv = *reinterpret_cast<const uint4*>(&sV[key][d0]);
            const __half2* vh = reinterpret_cast<const __half2*>(&vv);
            const float2 v0 = __half22float2(vh[0]);
            const float2 v1 = __half22float2(vh[1]);
            const float2 v2 = __half22float2(vh[2]);
            const float2 v3 = __half22float2(vh[3]);
            acc[0] = fmaf(ek, v0.x, acc[0]);
            acc[1] = fmaf(ek, v0.y, acc[1]);
            acc[2] = fmaf(ek, v1.x, acc[2]);
            acc[3] = fmaf(ek, v1.y, acc[3]);
            acc[4] = fmaf(ek, v2.x, acc[4]);
            acc[5] = fmaf(ek, v2.y, acc[5]);
            acc[6] = fmaf(ek, v3.x, acc[6]);
            acc[7] = fmaf(ek, v3.y, acc[7]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) p_out[d0 + k] = acc[k];
    if (lane == 0u) { p_out[256] = m_run; p_out[257] = l_run; }
}

__host__ inline uint32_t launch_attn_q8_decode_splitkv(float* out, float* part, const float* q,
                                                       const int8_t* kv_k_q8, const __half* kv_k_s,
                                                       const int8_t* kv_v_q8, const __half* kv_v_s,
                                                       const int32_t* sel, uint32_t T, uint32_t pos,
                                                       const int32_t* pos_dev, uint32_t n_heads, uint32_t n_kv_heads,
                                                       uint32_t dsa_top_k, cudaStream_t stream,
                                                       uint32_t mh_s_override = 0u) {
    uint32_t S;
    if (n_heads == 16u && n_kv_heads == 1u) {
        // Issue #189 opt-in: override S for A/B; default stays 32 at T=1 / 16 otherwise.
        S = (mh_s_override != 0u) ? mh_s_override : ((T == 1u) ? 32u : 16u);
        dim3 ag(S, T);
        attn_nope_mqa_q8_d256_mh_splitkv_kernel<<<ag, 512u, 0, stream>>>(
            part, q, kv_k_q8, kv_k_s, kv_v_q8, kv_v_s, sel, T, pos, pos_dev, dsa_top_k, S);
    } else {
        S = (T == 1u) ? 16u : 8u;
        dim3 ag(n_heads, T, S);
        attn_nope_mqa_q8_d256_splitkv_kernel<<<ag, 128u, 0, stream>>>(
            part, q, kv_k_q8, kv_k_s, kv_v_q8, kv_v_s, sel, T, pos, pos_dev, n_heads, n_kv_heads, dsa_top_k, S);
    }
    dim3 rg(n_heads, T);
    attn_nope_mqa_splitkv_reduce_kernel<<<rg, 256u, 0, stream>>>(out, part, T, n_heads, S);
    return S;
}

__global__ void attn_nope_mqa_q8_d256_kernel(float* __restrict__ out,
                                             const float* __restrict__ q,
                                             const int8_t* __restrict__ kv_k_q8,
                                             const __half* __restrict__ kv_k_s,
                                             const int8_t* __restrict__ kv_v_q8,
                                             const __half* __restrict__ kv_v_s,
                                             const int32_t* __restrict__ sel,
                                             uint32_t T, uint32_t pos0,
                                             const int32_t* __restrict__ d_pos,
                                             uint32_t n_heads, uint32_t n_kv_heads,
                                             uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || h >= n_heads) return;

    const uint32_t tid = threadIdx.x; // 0..255 (8 warps x 32 lanes)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t blk = lane >> 2;

    const uint32_t base_pos = d_pos ? (uint32_t)(*d_pos) : pos0;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t kv_nb = n_kv_heads * 8u;
    const uint32_t seq_len = base_pos + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    constexpr float scale = 0.0625f;

    const float* q_ptr = q + ((uint64_t)t * n_heads + h) * 256u + d0;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 0);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr) + 1);
    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t it = warp; it < n_iter; it += 8u) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * 256u + d0;
        const uint64_t sc_off = (uint64_t)pos * kv_nb + (uint64_t)kh * 8u + blk;

        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + kv_off));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
        const float ks = __half2float(__ldg(kv_k_s + sc_off));

        float dot = ks * fmaf(qv[0], (float)kb[0], fmaf(qv[1], (float)kb[1],
                         fmaf(qv[2], (float)kb[2], fmaf(qv[3], (float)kb[3],
                         fmaf(qv[4], (float)kb[4], fmaf(qv[5], (float)kb[5],
                         fmaf(qv[6], (float)kb[6], qv[7] * (float)kb[7])))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);

        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + kv_off));
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
        const float evs = e_new * __half2float(__ldg(kv_v_s + sc_off));
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(acc[k], e_old, evs * (float)vb[k]);
        l_run = fmaf(l_run, e_old, e_new);
        m_run = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0u) { s_m[warp] = m_run; s_l[warp] = l_run; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_acc[warp][d0 + k] = acc[k];
    __syncthreads();

    float m_tot = -3.4e38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, s_m[w]);
    float l_tot = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float ew = (s_l[w] > 0.0f) ? expf(s_m[w] - m_tot) : 0.0f;
        l_tot += ew * s_l[w];
        sum_d += ew * s_acc[w][tid];
    }
    out[((uint64_t)t * n_heads + h) * 256u + tid] = (l_tot > 0.0f) ? (sum_d / l_tot) : 0.0f;
}

__global__ void attn_nope_mqa_q8_wmma_prefill_kernel(float* __restrict__ out,
                                                     const float* __restrict__ q,
                                                     const int8_t* __restrict__ kv_k_q8,
                                                     const __half* __restrict__ kv_k_s,
                                                     const int8_t* __restrict__ kv_v_q8,
                                                     const __half* __restrict__ kv_v_s,
                                                     uint32_t T, uint32_t pos0,
                                                     uint32_t n_heads, uint32_t n_kv_heads) {
    using namespace nvcuda;
    const uint32_t h = blockIdx.x;
    const uint32_t t0 = blockIdx.y * 16u;
    if (h >= n_heads || t0 >= T) return;

    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t m_valid = (T - t0 < 16u) ? (T - t0) : 16u;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * 256u;
    const uint32_t kv_nb = n_kv_heads * 8u;
    const uint32_t max_k = pos0 + t0 + m_valid;
    constexpr float scale = 0.0625f;

    __shared__ __half sQ[16][264];
    __shared__ __half sKV[32][264];
    __shared__ float  sO[16][256];
    __shared__ float  sS[16][32];
    __shared__ __half sP[16][40];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_resc[16];

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        uint32_t r = idx >> 8;
        uint32_t d = idx & 255u;
        sO[r][d] = 0.0f;
        if (r < m_valid) {
            float qv = q[((uint64_t)(t0 + r) * n_heads + h) * 256u + d];
            sQ[r][d] = __float2half_rn(clamp_f16_range(qv));
        } else {
            sQ[r][d] = __float2half_rn(0.0f);
        }
    }
    if (tid < 16u) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_resc[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t j0 = 0u; j0 < max_k; j0 += 32u) {
        // 1. Load & dequant K[j0..j0+31, 0..255] from Q8_0 into sKV
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            uint32_t r = idx8 >> 5;
            uint32_t d8 = (idx8 & 31u) << 3;
            uint32_t kp = j0 + r;
            __half* dst = &sKV[r][d8];
            if (kp < max_k) {
                const uint64_t off = (uint64_t)kp * kv_dim + (uint64_t)kh * 256u + d8;
                const uint64_t soff = (uint64_t)kp * kv_nb + (uint64_t)kh * 8u + (d8 >> 5);
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + off));
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
                const float ks = __half2float(__ldg(kv_k_s + soff));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp < 2u) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll 4
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                wmma::load_matrix_sync(fq, &sQ[0][k0], 264);
                wmma::load_matrix_sync(fk, &sKV[warp * 16u][k0], 264);
                wmma::mma_sync(acc_s, fq, fk, acc_s);
            }
            wmma::store_matrix_sync(&sS[0][warp * 16u], acc_s, 32, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < m_valid) {
            const uint32_t r = tid;
            const uint32_t q_pos = pos0 + t0 + r;
            float m_tile = -3.4e38f;
            float sc[32];
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t kp = j0 + c;
                float v = (kp <= q_pos && kp < max_k) ? (sS[r][c] * scale) : -3.4e38f;
                sc[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, m_tile);
            const float resc = (s_l[r] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float e = (sc[c] > -1e30f) ? expf(sc[c] - m_new) : 0.0f;
                sP[r][c] = __float2half_rn(e);
                l_tile += e;
            }
            s_resc[r] = resc;
            s_l[r] = s_l[r] * resc + l_tile;
            s_m[r] = m_new;
        } else if (tid < 16u) {
            s_resc[tid] = 1.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) sP[tid][c] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // 4. Load & dequant V[j0..j0+31, 0..255] from Q8_0 into sKV
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            uint32_t r = idx8 >> 5;
            uint32_t d8 = (idx8 & 31u) << 3;
            uint32_t kp = j0 + r;
            __half* dst = &sKV[r][d8];
            if (kp < max_k) {
                const uint64_t off = (uint64_t)kp * kv_dim + (uint64_t)kh * 256u + d8;
                const uint64_t soff = (uint64_t)kp * kv_nb + (uint64_t)kh * 8u + (d8 >> 5);
                const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + off));
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
                const float vs = __half2float(__ldg(kv_v_s + soff));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)vb[k] * vs));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
            uint32_t r = idx >> 8;
            uint32_t d = idx & 255u;
            sO[r][d] *= s_resc[r];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
        wmma::load_matrix_sync(fp0, &sP[0][0], 40);
        wmma::load_matrix_sync(fp1, &sP[0][16], 40);
        #pragma unroll 4
        for (uint32_t d_tile = warp * 4u; d_tile < warp * 4u + 4u; ++d_tile) {
            uint32_t d0 = d_tile * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &sO[0][d0], 256, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fv0, &sKV[0][d0], 264);
            wmma::load_matrix_sync(fv1, &sKV[16][d0], 264);
            wmma::mma_sync(acc_o, fp0, fv0, acc_o);
            wmma::mma_sync(acc_o, fp1, fv1, acc_o);
            wmma::store_matrix_sync(&sO[0][d0], acc_o, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < m_valid * 256u; idx += 128u) {
        uint32_t r = idx >> 8;
        uint32_t d = idx & 255u;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        out[((uint64_t)(t0 + r) * n_heads + h) * 256u + d] = sO[r][d] * inv_l;
    }
}

// V100 FP16 Tensor Core WMMA DSA Indexer Scoring for Q8_0 idx_k (ID == 128, prefill dT >= 16).
// Tiles BM=32 queries x BN=64 keys per block, dequantizing each Q8_0 key tile ONCE across 32 queries x IH heads!
__global__ void dsa_scores_q8_wmma_prefill_kernel(float* __restrict__ scores,
                                                  const float* __restrict__ qi,
                                                  const float* __restrict__ wi,
                                                  const int8_t* __restrict__ idx_k_q8,
                                                  const __half* __restrict__ idx_k_s,
                                                  uint32_t T, uint32_t pos0,
                                                  uint32_t IH, uint32_t top_k, uint32_t stride) {
    using namespace nvcuda;
    const uint32_t j0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 32u;
    if (t0 >= T) return;
    const uint32_t m_valid = (T - t0 < 32u) ? (T - t0) : 32u;
    const uint32_t max_seq_len = pos0 + t0 + m_valid;
    if (max_seq_len <= top_k || j0 >= max_seq_len) return;
    const uint32_t n_valid = (max_seq_len - j0 < 64u) ? (max_seq_len - j0) : 64u;

    const uint32_t tid = threadIdx.x; // 0..127 (4 warps)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 1;    // 0..1 (m0 = wm * 16)
    const uint32_t wn = warp & 1u;    // 0..1 (n0 = wn * 32)
    const uint32_t m0 = wm * 16u;
    const uint32_t n0 = wn * 32u;

    __shared__ __half sK[64][136];
    __shared__ __half sQ[32][136];
    __shared__ float  sOut[32][64];
    __shared__ float  sTmp[4][256];

    // 1. Cooperatively load & dequant 64 Q8_0 keys [j0..j0+63, 0..127] ONCE (8 bytes/iter, 16 chunks/key)
    for (uint32_t idx8 = tid; idx8 < 64u * 16u; idx8 += 128u) {
        const uint32_t r = idx8 >> 4;
        const uint32_t d8 = (idx8 & 15u) << 3;
        __half* dst = &sK[r][d8];
        if (r < n_valid) {
            const uint32_t jp = j0 + r;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(idx_k_q8 + (uint64_t)jp * 128u + d8));
            const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
            const float ks = __half2float(__ldg(idx_k_s + (uint64_t)jp * 4u + (d8 >> 5)));
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) {
        sOut[idx >> 6][idx & 63u] = 0.0f;
    }
    __syncthreads();

    // 2. For each indexer head ih, compute 32x64 Q*K^T via FP16 WMMA and accumulate w[t, ih] * ReLU(dot)
    for (uint32_t ih = 0u; ih < IH; ++ih) {
        for (uint32_t idx4 = tid; idx4 < 32u * 32u; idx4 += 128u) {
            const uint32_t r = idx4 >> 5;
            const uint32_t d4 = (idx4 & 31u) << 2;
            __half* dst = &sQ[r][d4];
            if (r < m_valid) {
                const float4 qv = __ldg(reinterpret_cast<const float4*>(
                    qi + ((uint64_t)(t0 + r) * IH + ih) * 128u + d4));
                dst[0] = __float2half_rn(clamp_f16_range(qv.x));
                dst[1] = __float2half_rn(clamp_f16_range(qv.y));
                dst[2] = __float2half_rn(clamp_f16_range(qv.z));
                dst[3] = __float2half_rn(clamp_f16_range(qv.w));
            } else {
                dst[0] = __float2half_rn(0.0f); dst[1] = __float2half_rn(0.0f);
                dst[2] = __float2half_rn(0.0f); dst[3] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        wmma::fill_fragment(c1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk0, fk1;
        #pragma unroll
        for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
            wmma::load_matrix_sync(fq,  &sQ[m0][k0], 136);
            wmma::load_matrix_sync(fk0, &sK[n0][k0], 136);
            wmma::load_matrix_sync(fk1, &sK[n0 + 16u][k0], 136);
            wmma::mma_sync(c0, fq, fk0, c0);
            wmma::mma_sync(c1, fq, fk1, c1);
        }

        wmma::store_matrix_sync(&sTmp[warp][0], c0, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            const uint32_t lr = i >> 4;
            const uint32_t lc = i & 15u;
            const uint32_t r = m0 + lr;
            const float val = sTmp[warp][i];
            if (r < m_valid && val > 0.0f) {
                const float w = __ldg(wi + (uint64_t)(t0 + r) * IH + ih);
                sOut[r][n0 + lc] += w * val;
            }
        }
        __syncwarp();

        wmma::store_matrix_sync(&sTmp[warp][0], c1, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            const uint32_t lr = i >> 4;
            const uint32_t lc = i & 15u;
            const uint32_t r = m0 + lr;
            const float val = sTmp[warp][i];
            if (r < m_valid && val > 0.0f) {
                const float w = __ldg(wi + (uint64_t)(t0 + r) * IH + ih);
                sOut[r][n0 + 16u + lc] += w * val;
            }
        }
        __syncthreads();
    }

    // 3. Store valid causal scores
    for (uint32_t idx = tid; idx < m_valid * n_valid; idx += 128u) {
        const uint32_t r = idx / n_valid;
        const uint32_t c = idx - r * n_valid;
        const uint32_t seq_len = pos0 + t0 + r + 1u;
        const uint32_t jp = j0 + c;
        if (seq_len > top_k && jp < seq_len) {
            scores[(uint64_t)(t0 + r) * stride + jp] = sOut[r][c];
        }
    }
}

// Persistent query-tile WMMA DSA scorer for prefill (ID == 128, IH <= 4, T >= 16):
// 32 queries x 32-key tiles, 4 warps of 16x16 WMMA tiles. Each block owns a 32-query tile
// and a strided partition of key tiles, loading Q for all heads once into shared memory
// (the baseline kernel reloads FP32 Q per key-tile block). Shared footprint is 47,616 bytes
// (< 48 KiB), so with max shared carveout two blocks fit per SM (8 warps/SM). Per-head WMMA
// accumulation order matches the baseline kernel exactly (bitwise-identical scores).
__global__ void dsa_scores_q8_wmma_persist32_kernel(float* __restrict__ scores,
                                                    const float* __restrict__ qi,
                                                    const float* __restrict__ wi,
                                                    const int8_t* __restrict__ idx_k_q8,
                                                    const __half* __restrict__ idx_k_s,
                                                    uint32_t T, uint32_t pos0,
                                                    uint32_t IH, uint32_t top_k, uint32_t stride) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    __half* sQ = reinterpret_cast<__half*>(smem_raw);              // IH*32*136
    __half* sK = sQ + 4u * 32u * 136u;                             // 32*136
    float* sTmp = reinterpret_cast<float*>(sK + 32u * 136u);       // 4*256
    const uint32_t t0 = blockIdx.y * 32u;
    if (t0 >= T) return;
    const uint32_t m_valid = (T - t0 < 32u) ? (T - t0) : 32u;
    const uint32_t max_seq_len = pos0 + t0 + m_valid;
    if (max_seq_len <= top_k) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 1;      // rows 0/16
    const uint32_t wn = warp & 1u;      // cols 0/16
    const uint32_t m0 = wm * 16u;
    const uint32_t n0 = wn * 16u;

    for (uint32_t ih = 0u; ih < IH; ++ih) {
        __half* sq = sQ + ih * 32u * 136u;
        for (uint32_t idx4 = tid; idx4 < 32u * 32u; idx4 += 128u) {
            const uint32_t r = idx4 >> 5;
            const uint32_t d4 = (idx4 & 31u) << 2;
            __half* dst = sq + r * 136u + d4;
            if (r < m_valid) {
                const float4 qv = __ldg(reinterpret_cast<const float4*>(
                    qi + ((uint64_t)(t0 + r) * IH + ih) * 128u + d4));
                dst[0] = __float2half_rn(clamp_f16_range(qv.x));
                dst[1] = __float2half_rn(clamp_f16_range(qv.y));
                dst[2] = __float2half_rn(clamp_f16_range(qv.z));
                dst[3] = __float2half_rn(clamp_f16_range(qv.w));
            } else {
                dst[0] = __float2half_rn(0.0f); dst[1] = __float2half_rn(0.0f);
                dst[2] = __float2half_rn(0.0f); dst[3] = __float2half_rn(0.0f);
            }
        }
    }
    __syncthreads();

    const uint32_t n_ktiles = (max_seq_len + 31u) >> 5;
    for (uint32_t kt = blockIdx.x; kt < n_ktiles; kt += gridDim.x) {
        const uint32_t j0 = kt * 32u;
        const uint32_t n_valid = (max_seq_len - j0 < 32u) ? (max_seq_len - j0) : 32u;
        for (uint32_t idx8 = tid; idx8 < 32u * 16u; idx8 += 128u) {
            const uint32_t r = idx8 >> 4;
            const uint32_t d8 = (idx8 & 15u) << 3;
            __half* dst = &sK[r * 136u + d8];
            if (r < n_valid) {
                const uint32_t jp = j0 + r;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(idx_k_q8 + (uint64_t)jp * 128u + d8));
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
                const float ks = __half2float(__ldg(idx_k_s + (uint64_t)jp * 4u + (d8 >> 5)));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        float acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (uint32_t ih = 0u; ih < IH; ++ih) {
            const __half* sq = sQ + ih * 32u * 136u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll
            for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
                wmma::load_matrix_sync(fq, sq + m0 * 136u + k0, 136);
                wmma::load_matrix_sync(fk, sK + n0 * 136u + k0, 136);
                wmma::mma_sync(c, fq, fk, c);
            }
            float* stmp = sTmp + warp * 256u;
            wmma::store_matrix_sync(stmp, c, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                const uint32_t i = lane + rr * 32u;
                const uint32_t lr = i >> 4;
                const uint32_t r = m0 + lr;
                const float val = stmp[i];
                if (r < m_valid && val > 0.0f) {
                    const float w = __ldg(wi + (uint64_t)(t0 + r) * IH + ih);
                    acc[rr] += w * val;
                }
            }
            __syncwarp();
        }
        #pragma unroll
        for (uint32_t rr = 0u; rr < 8u; ++rr) {
            const uint32_t i = lane + rr * 32u;
            const uint32_t lr = i >> 4;
            const uint32_t lc = i & 15u;
            const uint32_t r = m0 + lr;
            if (r >= m_valid) continue;
            const uint32_t seq_len = pos0 + t0 + r + 1u;
            if (seq_len <= top_k) continue;
            const uint32_t jp = j0 + n0 + lc;
            if (jp < seq_len && jp < max_seq_len) scores[(uint64_t)(t0 + r) * stride + jp] = acc[rr];
        }
        __syncthreads();
    }
}

// V100 FP16 Tensor Core WMMA Sparse MQA Attention for Q8_0 KV (n_heads == 16, n_kv_heads == 1, head_dim == 256).
// Processes all 16 query heads of token `t` in 1 block so each selected K/V vector is loaded ONCE (16x less KV traffic!).
__global__ void attn_nope_mqa_q8_sparse_wmma_kernel(float* __restrict__ out,
                                                    const float* __restrict__ q,
                                                    const int8_t* __restrict__ kv_k_q8,
                                                    const __half* __restrict__ kv_k_s,
                                                    const int8_t* __restrict__ kv_v_q8,
                                                    const __half* __restrict__ kv_v_s,
                                                    const int32_t* __restrict__ sel,
                                                    uint32_t T, uint32_t pos0,
                                                    uint32_t dsa_top_k) {
    using namespace nvcuda;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid = threadIdx.x; // 0..127 (4 warps)
    const uint32_t warp = tid >> 5;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;
    constexpr float scale = 0.0625f;

    __shared__ __half sQ[16][264];
    __shared__ __half sKV[32][264];
    __shared__ float  sO[16][256];
    __shared__ float  sS[16][32];
    __shared__ __half sP[16][40];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_resc[16];
    __shared__ int32_t s_kp[32];

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        sO[h][d] = 0.0f;
        const float qv = q[((uint64_t)t * 16u + h) * 256u + d];
        sQ[h][d] = __float2half_rn(clamp_f16_range(qv));
    }
    if (tid < 16u) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_resc[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t it0 = 0u; it0 < n_iter; it0 += 32u) {
        const uint32_t tile_n = (n_iter - it0 < 32u) ? (n_iter - it0) : 32u;
        if (tid < 32u) {
            int32_t kp = -1;
            if (tid < tile_n) {
                kp = sparse ? __ldg(sel_t + it0 + tid) : (int32_t)(it0 + tid);
                if (kp < 0 || (uint32_t)kp >= seq_len) kp = -1;
            }
            s_kp[tid] = kp;
        }
        __syncthreads();

        // 1. Load & dequant 32 selected K vectors ONCE for all 16 heads
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            const uint32_t r = idx8 >> 5;
            const uint32_t d8 = (idx8 & 31u) << 3;
            const int32_t kp = s_kp[r];
            __half* dst = &sKV[r][d8];
            if (kp >= 0) {
                const uint64_t off = (uint64_t)kp * 256u + d8;
                const uint64_t soff = (uint64_t)kp * 8u + (d8 >> 5);
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + off));
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
                const float ks = __half2float(__ldg(kv_k_s + soff));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. QK^T via WMMA (16 heads x 32 keys, K=256)
        if (warp < 2u) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll 4
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                wmma::load_matrix_sync(fq, &sQ[0][k0], 264);
                wmma::load_matrix_sync(fk, &sKV[warp * 16u][k0], 264);
                wmma::mma_sync(acc_s, fq, fk, acc_s);
            }
            wmma::store_matrix_sync(&sS[0][warp * 16u], acc_s, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Online softmax per head (16 heads in parallel)
        if (tid < 16u) {
            const uint32_t h = tid;
            float m_tile = -3.4e38f;
            float sc[32];
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float v = (s_kp[c] >= 0) ? (sS[h][c] * scale) : -3.4e38f;
                sc[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_tile);
            const float resc = (s_l[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float e = (sc[c] > -1e30f) ? expf(sc[c] - m_new) : 0.0f;
                sP[h][c] = __float2half_rn(e);
                l_tile += e;
            }
            s_resc[h] = resc;
            s_l[h] = s_l[h] * resc + l_tile;
            s_m[h] = m_new;
        }
        __syncthreads();

        // 4. Load & dequant 32 selected V vectors ONCE for all 16 heads + rescale sO
        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            const uint32_t r = idx8 >> 5;
            const uint32_t d8 = (idx8 & 31u) << 3;
            const int32_t kp = s_kp[r];
            __half* dst = &sKV[r][d8];
            if (kp >= 0) {
                const uint64_t off = (uint64_t)kp * 256u + d8;
                const uint64_t soff = (uint64_t)kp * 8u + (d8 >> 5);
                const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + off));
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
                const float vs = __half2float(__ldg(kv_v_s + soff));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)vb[k] * vs));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
            const uint32_t h = idx >> 8;
            const uint32_t d = idx & 255u;
            sO[h][d] *= s_resc[h];
        }
        __syncthreads();

        // 5. P @ V via WMMA (16 heads x 256 dims, K=32)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
        wmma::load_matrix_sync(fp0, &sP[0][0], 40);
        wmma::load_matrix_sync(fp1, &sP[0][16], 40);
        #pragma unroll 4
        for (uint32_t d_tile = warp * 4u; d_tile < warp * 4u + 4u; ++d_tile) {
            const uint32_t d0 = d_tile * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &sO[0][d0], 256, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fv0, &sKV[0][d0], 264);
            wmma::load_matrix_sync(fv1, &sKV[16][d0], 264);
            wmma::mma_sync(acc_o, fp0, fv0, acc_o);
            wmma::mma_sync(acc_o, fp1, fv1, acc_o);
            wmma::store_matrix_sync(&sO[0][d0], acc_o, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        out[((uint64_t)t * 16u + h) * 256u + d] = sO[h][d] * inv_l;
    }
}

// 256-thread (8-warp) variant of the pre-dequantized FP16 sparse MQA kernel:
//  - 8 warps/SM (2 per scheduler) instead of 4, doubling copy/rescale/PV parallelism and hiding latency
//  - V copy overlapped with softmax (both run between QK and the next barrier)
//  - padded sS/sO strides to cut WMMA shared-memory bank conflicts
//  - Issue #172 opt-in REG_O: keep the PV accumulator in WMMA registers across key tiles
//    (rescale elementwise by row before each tile's MMA; removes sO shared-memory round-trips
//    and the rescale barrier while preserving the exact FP32 rescale/MMA order).
template <bool UseQ8, bool REG_O = false>
__global__ void attn_nope_mqa_f16_sparse_wmma256_kernel(float* __restrict__ out,
                                                        const float* __restrict__ q,
                                                        const __half* __restrict__ k16,
                                                        const __half* __restrict__ v16,
                                                        const int8_t* __restrict__ kv_k_q8,
                                                        const __half* __restrict__ kv_k_s,
                                                        const int8_t* __restrict__ kv_v_q8,
                                                        const __half* __restrict__ kv_v_s,
                                                        const int32_t* __restrict__ sel,
                                                        uint32_t T, uint32_t pos0,
                                                        uint32_t dsa_top_k) {
    using namespace nvcuda;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    constexpr bool kRegO = REG_O;
#else
    constexpr bool kRegO = false; // accumulator fragment layout is sm_70-specific
#endif
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid = threadIdx.x; // 0..255 (8 warps)
    const uint32_t warp = tid >> 5;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = (sel != nullptr && seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const int32_t* sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : nullptr;
    constexpr float scale = 0.0625f;

    __shared__ __half sQ[16][264];
    __shared__ __half sKV[32][264];
    __shared__ float  sO[16][264];
    __shared__ float  sS[16][40];
    __shared__ __half sP[16][40];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_resc[16];
    __shared__ int32_t s_kp[32];

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 256u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        if constexpr (!kRegO) sO[h][d] = 0.0f;
        const float qv = q[((uint64_t)t * 16u + h) * 256u + d];
        sQ[h][d] = __float2half_rn(clamp_f16_range(qv));
    }
    if (tid < 16u) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_resc[tid] = 0.0f; }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o_reg[2];
    if constexpr (kRegO) {
        wmma::fill_fragment(acc_o_reg[0], 0.0f);
        wmma::fill_fragment(acc_o_reg[1], 0.0f);
    }

    for (uint32_t it0 = 0u; it0 < n_iter; it0 += 32u) {
        const uint32_t tile_n = (n_iter - it0 < 32u) ? (n_iter - it0) : 32u;
        if (tid < 32u) {
            int32_t k = -1;
            if (tid < tile_n) {
                k = sparse ? __ldg(sel_t + it0 + tid) : (int32_t)(it0 + tid);
                if (k < 0 || (uint32_t)k >= seq_len) k = -1;
            }
            s_kp[tid] = k;
        }
        // 1. Copy 32 K rows: 256 threads = 32 rows x 8 chunks (32 half = 64B = 4 uint4 each)
        {
            const uint32_t r = tid >> 3;
            const uint32_t d0 = (tid & 7u) << 5;
            int32_t kp = -1;
            if (r < tile_n) {
                kp = sparse ? __ldg(sel_t + it0 + r) : (int32_t)(it0 + r);
                if (kp < 0 || (uint32_t)kp >= seq_len) kp = -1;
            }
            uint4* d4 = reinterpret_cast<uint4*>(&sKV[r][d0]);
            if (kp >= 0) {
                if constexpr (UseQ8) {
                    // Issue #145: dequantize only the selected row, bit-identical to kv_dequant_q8_to_f16_kernel
                    // (__hmul2(__floats2half2_rn(int8, int8), half2(scale)), no clamp).
                    const uint64_t row_off = (uint64_t)kp * 256u + d0;
                    const __half2 ks2 = __half2half2(__ldg(kv_k_s + (uint64_t)kp * 8u + (d0 >> 5)));
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + row_off + (uint32_t)(sub * 8)));
                        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
                        __half2 hk[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            hk[k] = __hmul2(__floats2half2_rn((float)qb[2 * k], (float)qb[2 * k + 1]), ks2);
                        }
                        d4[sub] = *reinterpret_cast<const uint4*>(hk);
                    }
                } else {
                    const uint4* s4 = reinterpret_cast<const uint4*>(k16 + (uint64_t)kp * 256u + d0);
                    uint4 v0 = __ldg(s4 + 0), v1 = __ldg(s4 + 1), v2 = __ldg(s4 + 2), v3 = __ldg(s4 + 3);
                    d4[0] = v0; d4[1] = v1; d4[2] = v2; d4[3] = v3;
                }
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
            }
        }
        __syncthreads();

        // 2. QK^T via WMMA (16 heads x 32 keys, K=256); warps 0,1 compute the two 16-key tiles
        if (warp < 2u) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll 4
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                wmma::load_matrix_sync(fq, &sQ[0][k0], 264);
                wmma::load_matrix_sync(fk, &sKV[warp * 16u][k0], 264);
                wmma::mma_sync(acc_s, fq, fk, acc_s);
            }
            wmma::store_matrix_sync(&sS[0][warp * 16u], acc_s, 40, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Softmax (16 threads) overlapped with V copy (threads 16..255)
        if (tid < 16u) {
            const uint32_t h = tid;
            float m_tile = -3.4e38f;
            float sc[32];
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float v = (c < tile_n && s_kp[c] >= 0) ? (sS[h][c] * scale) : -3.4e38f;
                sc[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_tile);
            const float resc = (s_l[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float e = (sc[c] > -1e30f) ? expf(sc[c] - m_new) : 0.0f;
                sP[h][c] = __float2half_rn(e);
                l_tile += e;
            }
            s_resc[h] = resc;
            s_l[h] = s_l[h] * resc + l_tile;
            s_m[h] = m_new;
        } else {
            // 240 threads copy 1024 uint4 (32 rows x 32 uint4)
            for (uint32_t i = tid - 16u; i < 1024u; i += 240u) {
                const uint32_t r = i >> 5;
                const uint32_t c = i & 31u;
                const int32_t kp = s_kp[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0) {
                    if constexpr (UseQ8) {
                        const __half2 vs2 = __half2half2(__ldg(kv_v_s + (uint64_t)kp * 8u + (c >> 2)));
                        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + (uint64_t)kp * 256u + (c << 3)));
                        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
                        __half2 hv[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            hv[k] = __hmul2(__floats2half2_rn((float)qb[2 * k], (float)qb[2 * k + 1]), vs2);
                        }
                        v = *reinterpret_cast<const uint4*>(hv);
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(v16 + (uint64_t)kp * 256u + (c << 3)));
                    }
                }
                *reinterpret_cast<uint4*>(&sKV[r][c << 3]) = v;
            }
        }
        __syncthreads();

        // 4. Rescale sO (256 threads, 16 floats each); skipped when O stays in registers
        if constexpr (!kRegO) {
            for (uint32_t idx = tid; idx < 16u * 256u; idx += 256u) {
                const uint32_t h = idx >> 8;
                const uint32_t d = idx & 255u;
                sO[h][d] *= s_resc[h];
            }
            __syncthreads();
        }

        // 5. P @ V via WMMA (16 heads x 256 dims, K=32); 8 warps x 2 d-tiles each
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
        if constexpr (kRegO) {
            // sm_70 WMMA 16x16x16 FP32 accumulator layout: each lane holds 8 elements
            // across two rows (row_base and row_base+2, selected by e bit 1).
            const uint32_t lane = tid & 31u;
            const uint32_t row0 = (lane & 1u) | (((lane >> 2) & 1u) << 3) | (((lane >> 4) & 1u) << 2);
            const float resc0 = s_resc[row0];
            const float resc1 = s_resc[row0 + 2u];
            #pragma unroll
            for (uint32_t dt = 0u; dt < 2u; ++dt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc_o_reg[dt].x[e] *= ((e & 2) ? resc1 : resc0);
                }
            }
        }
        wmma::load_matrix_sync(fp0, &sP[0][0], 40);
        wmma::load_matrix_sync(fp1, &sP[0][16], 40);
        #pragma unroll
        for (uint32_t dt = 0u; dt < 2u; ++dt) {
            const uint32_t d0 = (warp * 2u + dt) * 16u;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
            if constexpr (kRegO) {
                wmma::load_matrix_sync(fv0, &sKV[0][d0], 264);
                wmma::load_matrix_sync(fv1, &sKV[16][d0], 264);
                wmma::mma_sync(acc_o_reg[dt], fp0, fv0, acc_o_reg[dt]);
                wmma::mma_sync(acc_o_reg[dt], fp1, fv1, acc_o_reg[dt]);
            } else {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
                wmma::load_matrix_sync(acc_o, &sO[0][d0], 264, wmma::mem_row_major);
                wmma::load_matrix_sync(fv0, &sKV[0][d0], 264);
                wmma::load_matrix_sync(fv1, &sKV[16][d0], 264);
                wmma::mma_sync(acc_o, fp0, fv0, acc_o);
                wmma::mma_sync(acc_o, fp1, fv1, acc_o);
                wmma::store_matrix_sync(&sO[0][d0], acc_o, 264, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    if constexpr (kRegO) {
        #pragma unroll
        for (uint32_t dt = 0u; dt < 2u; ++dt) {
            const uint32_t d0 = (warp * 2u + dt) * 16u;
            wmma::store_matrix_sync(&sO[0][d0], acc_o_reg[dt], 264, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 256u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        out[((uint64_t)t * 16u + h) * 256u + d] = sO[h][d] * inv_l;
    }
}

// ---- 14. Exact FP32 P2P Spin-Wait AllReduce & Split-KV LSE Merge (Issue #66, TP=2) ----
__device__ __forceinline__ void p2p_st_rel_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t p2p_ld_acq_sys_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

// Zero-copy P2P Spin-Wait exact FP32 AllReduce (1 CTA, 256 threads, CUDA Graph safe!).
// Measured on Z170 PHB PCIe Gen3 x8/x8: 6.52 us (3 KB), 8.60 us (12 KB), 16.89 us (48 KB), max_abs_err = 0.
// Issue #168: a completion handshake ensures peer_recv is not overwritten before the peer's
// previous add loop has finished reading it.
__global__ void p2p_allreduce_fp32_kernel(
    float* __restrict__ local_buf,        // in-place local input/output [n_floats] (n_floats % 4 == 0)
    const float* __restrict__ local_recv, // remote GPU writes its partial sum here [n_floats]
    float* __restrict__ peer_recv,        // we write local_buf here on peer GPU [n_floats]
    uint32_t* __restrict__ local_flag,    // remote GPU writes seq here
    uint32_t* __restrict__ peer_flag,     // we write seq here on peer GPU
    uint32_t* __restrict__ local_seq,     // monotonic counter on this GPU (Graph-safe!)
    uint32_t* __restrict__ local_done,    // peer writes seq here after it finished reading its recv
    uint32_t* __restrict__ peer_done,     // we write seq here on peer GPU after reading our recv
    int n_floats)
{
    const int tid = threadIdx.x;
    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(local_buf);
    float4* dst_peer4 = reinterpret_cast<float4*>(peer_recv);

    uint32_t seq = 0u;
    if (tid == 0) {
        seq = (*local_seq) + 1u;
        const uint32_t need = (seq > 1u) ? (seq - 1u) : 0u;
        while (p2p_ld_acq_sys_u32(local_done) < need) {
            // wait until peer finished reading the previous data from its recv buffer
        }
        *local_seq = seq;
    }
    __syncthreads();

    for (int i = tid; i < n4; i += blockDim.x) {
        dst_peer4[i] = src4[i];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_flag, seq);
        while (p2p_ld_acq_sys_u32(local_flag) < seq) {
            // spin until peer P2P stores are visible
        }
    }
    __syncthreads();

    const float4* recv4 = reinterpret_cast<const float4*>(local_recv);
    float4* out4 = reinterpret_cast<float4*>(local_buf);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 a = out4[i];
        const float4 b = recv4[i];
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_done, seq);
    }
}

// Issue #94: split publish / wait-add pair for the spin-wait allreduce so independent work
// (Shared Expert) can run on the same stream between sending our partial and waiting for the peer.
// Sequence/handshake is identical to p2p_allreduce_fp32_kernel (one seq increment per allreduce).
__global__ void p2p_allreduce_publish_fp32_kernel(
    const float* __restrict__ local_buf,
    float* __restrict__ peer_recv,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ local_seq,
    uint32_t* __restrict__ local_done,
    int n_floats)
{
    const int tid = threadIdx.x;
    const int n4 = n_floats >> 2;
    uint32_t seq = 0u;
    if (tid == 0) {
        seq = (*local_seq) + 1u;
        const uint32_t need = (seq > 1u) ? (seq - 1u) : 0u;
        while (p2p_ld_acq_sys_u32(local_done) < need) {
            // wait until peer finished reading the previous data from its recv buffer
        }
        *local_seq = seq;
    }
    __syncthreads();
    const float4* src4 = reinterpret_cast<const float4*>(local_buf);
    float4* dst4 = reinterpret_cast<float4*>(peer_recv);
    for (int i = tid; i < n4; i += blockDim.x) dst4[i] = src4[i];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_flag, seq);
    }
}

__global__ void p2p_allreduce_wait_add_fp32_kernel(
    float* __restrict__ local_buf,
    const float* __restrict__ local_recv,
    uint32_t* __restrict__ local_flag,
    const uint32_t* __restrict__ local_seq,
    uint32_t* __restrict__ peer_done,
    int n_floats)
{
    const int tid = threadIdx.x;
    const int n4 = n_floats >> 2;
    uint32_t seq = 0u;
    if (tid == 0) {
        seq = *local_seq;
        while (p2p_ld_acq_sys_u32(local_flag) < seq) {}
    }
    __syncthreads();
    const float4* recv4 = reinterpret_cast<const float4*>(local_recv);
    float4* out4 = reinterpret_cast<float4*>(local_buf);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 a = out4[i];
        const float4 b = recv4[i];
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_done, seq);
    }
}

// Vectorized float4 exact FP32 in-place add for Prefill bidirectional cudaMemcpyPeerAsync AllReduce.
__global__ void p2p_add_fp32_kernel(float* __restrict__ a, const float* __restrict__ b, int n_floats) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int n4 = n_floats >> 2;
    if (i < n4) {
        const float4 x = reinterpret_cast<const float4*>(a)[i];
        const float4 y = reinterpret_cast<const float4*>(b)[i];
        reinterpret_cast<float4*>(a)[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
}

// Exact FlashDecoding online-softmax LSE merge for Split-KV MQA (TP=2, zero accuracy loss).
// Reads strided local heads directly (no head-packing copy) and a contiguous peer buffer.
// o0/m0/l0 base pointers already point at the local 8-head slice; row strides are per-token.
__global__ void p2p_lse_merge_kernel(
    float* __restrict__ out,
    const float* __restrict__ o0, const float* __restrict__ m0, const float* __restrict__ l0,
    int o0_row_stride, int m0_row_stride,
    const float* __restrict__ o1, const float* __restrict__ m1, const float* __restrict__ l1,
    int o1_row_stride, int m1_row_stride,
    int T, int H_loc, int D)
{
    const int th = (int)blockIdx.x;
    if (th >= T * H_loc) return;
    const int t = th / H_loc;
    const int h = th - t * H_loc;
    const int idx0 = t * m0_row_stride + h;
    const int idx1 = t * m1_row_stride + h;
    const float ma = m0[idx0], la = l0[idx0];
    const float mb = m1[idx1], lb = l1[idx1];
    const float m_max = fmaxf(ma, mb);
    const float wa = (la > 0.0f) ? (la * expf(ma - m_max)) : 0.0f;
    const float wb = (lb > 0.0f) ? (lb * expf(mb - m_max)) : 0.0f;
    const float inv_l = (wa + wb > 0.0f) ? (1.0f / (wa + wb)) : 0.0f;
    const float sa = wa * inv_l;
    const float sb = wb * inv_l;
    const uint64_t base0 = (uint64_t)t * (uint64_t)o0_row_stride + (uint64_t)h * (uint64_t)D;
    const uint64_t base1 = (uint64_t)t * (uint64_t)o1_row_stride + (uint64_t)h * (uint64_t)D;
    const uint64_t base = (uint64_t)th * (uint64_t)D;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        out[base + d] = sa * o0[base0 + d] + sb * o1[base1 + d];
    }
}

// Same exact LSE merge fused with the FP32->FP16 clamp+RN used by linear_rank's f32_to_f16 path
// (bit-identical to an FP32 merge into d_attn_o_merged followed by f32_to_f16_kernel).
__global__ void p2p_lse_merge_f16_kernel(
    __half* __restrict__ out,
    const float* __restrict__ o0, const float* __restrict__ m0, const float* __restrict__ l0,
    int o0_row_stride, int m0_row_stride,
    const float* __restrict__ o1, const float* __restrict__ m1, const float* __restrict__ l1,
    int o1_row_stride, int m1_row_stride,
    int T, int H_loc, int D)
{
    const int th = (int)blockIdx.x;
    if (th >= T * H_loc) return;
    const int t = th / H_loc;
    const int h = th - t * H_loc;
    const int idx0 = t * m0_row_stride + h;
    const int idx1 = t * m1_row_stride + h;
    const float ma = m0[idx0], la = l0[idx0];
    const float mb = m1[idx1], lb = l1[idx1];
    const float m_max = fmaxf(ma, mb);
    const float wa = (la > 0.0f) ? (la * expf(ma - m_max)) : 0.0f;
    const float wb = (lb > 0.0f) ? (lb * expf(mb - m_max)) : 0.0f;
    const float inv_l = (wa + wb > 0.0f) ? (1.0f / (wa + wb)) : 0.0f;
    const float sa = wa * inv_l;
    const float sb = wb * inv_l;
    const uint64_t base0 = (uint64_t)t * (uint64_t)o0_row_stride + (uint64_t)h * (uint64_t)D;
    const uint64_t base1 = (uint64_t)t * (uint64_t)o1_row_stride + (uint64_t)h * (uint64_t)D;
    const uint64_t base = (uint64_t)th * (uint64_t)D;
    for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
        out[base + d] = __float2half_rn(clamp_f16_range(sa * o0[base0 + d] + sb * o1[base1 + d]));
    }
}

// ---- 15. Split-KV (pos % 2 == rank) Q8_0 Store, Exact Global Top-2048 Merge, & LSE Attention (Issue #69) ----
__global__ void kv_store_q8_splitkv_kernel(
    int8_t* __restrict__ k_q8, __half* __restrict__ k_s,
    int8_t* __restrict__ v_q8, __half* __restrict__ v_s,
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    uint32_t T, uint32_t kv_dim, uint32_t pos0, const int32_t* __restrict__ d_pos, uint32_t rank)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    if ((p & 1u) != rank) return;
    const uint32_t slot = p >> 1;
    const uint32_t nblk = kv_dim >> 5; // 8 blocks for kv_dim=256
    const uint32_t tid = threadIdx.x;  // 256 threads = 8 warps = 1 warp per 32-elem block
    const uint32_t b = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (b >= nblk) return;

    const uint64_t in_off = (uint64_t)t * kv_dim + (uint64_t)(b << 5) + lane;
    const uint64_t out_off = (uint64_t)slot * kv_dim + (uint64_t)(b << 5) + lane;
    const uint64_t s_off = (uint64_t)slot * nblk + b;

    const float kv = k_in[in_off];
    float kmax = fabsf(kv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, o));
    const float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
    k_q8[out_off] = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, kv / ks)));
    if (lane == 0u) k_s[s_off] = __float2half_rn(ks);

    const float vv = v_in[in_off];
    float vmax = fabsf(vv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    const float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
    v_q8[out_off] = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, vv / vs)));
    if (lane == 0u) v_s[s_off] = __float2half_rn(vs);
}

__global__ void layernorm_to_q8_cache_splitkv_kernel(
    int8_t* __restrict__ k_q8, __half* __restrict__ k_s,
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    uint32_t T, uint32_t D, uint32_t pos0, const int32_t* __restrict__ d_pos, float eps, uint32_t rank)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    if ((p & 1u) != rank) return;
    const uint32_t slot = p >> 1;
    const uint32_t tid = threadIdx.x; // D=128 threads (4 warps = 4 Q8_0 blocks)
    if (tid >= D) return;

    const float v = x[(uint64_t)t * D + tid];
    __shared__ float s_sum[4], s_sq[4];
    float ws = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = ws;
    __syncthreads();
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)D;
    const float dv = v - mean;
    float wq = dv * dv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wq += __shfl_xor_sync(0xffffffffu, wq, o);
    if ((tid & 31u) == 0u) s_sq[tid >> 5] = wq;
    __syncthreads();
    const float inv_std = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)D + eps);
    const float y = dv * inv_std * w[tid] + b[tid];

    float amax = fabsf(y);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    k_q8[(uint64_t)slot * D + tid] = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, y / sc)));
    if ((tid & 31u) == 0u) k_s[(uint64_t)slot * (D >> 5) + (tid >> 5)] = __float2half_rn(sc);
}

// Split-KV DSA scorer (scores local slots j where global pos 2*j+rank <= p0+t), outputs FP16 scores [T, max_loc]
__global__ void dsa_scores_q8_splitkv_kernel(
    __half* __restrict__ scores,
    const float* __restrict__ q,       // [T, IH=4, ID=128]
    const float* __restrict__ w,       // [T, IH=4]
    const int8_t* __restrict__ k_q8,   // [max_ctx/2, 128]
    const __half* __restrict__ k_s,    // [max_ctx/2, 4]
    uint32_t T, uint32_t max_loc, uint32_t pos0, const int32_t* __restrict__ d_pos, uint32_t rank)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    const uint32_t n_loc = (p + 1u + (1u - rank)) >> 1;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < n_loc; j += stride) {
        const int8_t* kb = k_q8 + (uint64_t)j * 128u;
        const __half* ks = k_s + (uint64_t)j * 4u;
        float s_tot = 0.0f;
        #pragma unroll
        for (uint32_t ih = 0u; ih < 4u; ++ih) {
            const float* qh = q + ((uint64_t)t * 4u + ih) * 128u;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const float sc = __half2float(__ldg(ks + b));
                float bd = 0.0f;
                #pragma unroll
                for (uint32_t d = 0u; d < 32u; ++d) {
                    bd = fmaf(qh[b * 32u + d], (float)__ldg(kb + b * 32u + d), bd);
                }
                dot = fmaf(bd, sc, dot);
            }
            s_tot += fmaxf(0.0f, dot) * w[(uint64_t)t * 4u + ih];
        }
        scores[(uint64_t)t * max_loc + j] = __float2half_rn(fminf(65504.0f, s_tot));
    }
}

// Local Top-K extraction with scores (for Split-KV exact global Top-2048 merge):
// Extracts up to K_out (2048) local slots + FP16 scores per token using 16-bit radix pass.
__global__ void dsa_topk_f16_with_scores_kernel(
    int32_t* __restrict__ out_slots,   // [T, K_out] local slot indices (-1 if unused)
    __half* __restrict__ out_scores,   // [T, K_out] FP16 scores (-65504 if unused)
    const __half* __restrict__ scores, // [T, max_loc]
    uint32_t T, uint32_t max_loc, uint32_t pos0, const int32_t* __restrict__ d_pos, uint32_t K_out, uint32_t rank)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x; // 256 threads
    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    const uint32_t n_loc = (p + 1u + (1u - rank)) >> 1;
    const __half* sc_t = scores + (uint64_t)t * max_loc;
    int32_t* dst_idx = out_slots + (uint64_t)t * K_out;
    __half* dst_sc = out_scores + (uint64_t)t * K_out;

    if (n_loc <= K_out) {
        for (uint32_t i = tid; i < K_out; i += blockDim.x) {
            if (i < n_loc) { dst_idx[i] = (int32_t)i; dst_sc[i] = sc_t[i]; }
            else { dst_idx[i] = -1; dst_sc[i] = __float2half_rn(-65504.0f); }
        }
        return;
    }

    auto f16_ord = [](uint16_t bits) -> uint16_t {
        return (bits & 0x8000u) ? (uint16_t)(~bits) : (uint16_t)(bits ^ 0x8000u);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bin, s_lo_bin, s_gt_cnt, s_out_cnt;

    s_hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_loc; i += blockDim.x) {
        uint16_t o = f16_ord(__half_as_ushort(sc_t[i]));
        atomicAdd(&s_hist[o >> 8], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= K_out) { hb = (uint32_t)b; break; }
            acc += s_hist[b];
        }
        s_hi_bin = hb;
        s_gt_cnt = acc;
    }
    __syncthreads();

    const uint32_t hi_bin = s_hi_bin;
    s_hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_loc; i += blockDim.x) {
        uint16_t o = f16_ord(__half_as_ushort(sc_t[i]));
        if ((o >> 8) == hi_bin) atomicAdd(&s_hist[o & 0xffu], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = s_gt_cnt;
        uint32_t lb = 0u;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= K_out) { lb = (uint32_t)b; break; }
            acc += s_hist[b];
        }
        s_lo_bin = lb;
        s_out_cnt = 0u;
    }
    __syncthreads();

    const uint16_t thresh = (uint16_t)((hi_bin << 8) | s_lo_bin);
    for (uint32_t i = tid; i < n_loc; i += blockDim.x) {
        __half hv = sc_t[i];
        uint16_t o = f16_ord(__half_as_ushort(hv));
        if (o > thresh) {
            uint32_t pos_o = atomicAdd(&s_out_cnt, 1u);
            if (pos_o < K_out) { dst_idx[pos_o] = (int32_t)i; dst_sc[pos_o] = hv; }
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < n_loc; i += blockDim.x) {
        __half hv = sc_t[i];
        uint16_t o = f16_ord(__half_as_ushort(hv));
        if (o == thresh) {
            uint32_t pos_o = atomicAdd(&s_out_cnt, 1u);
            if (pos_o < K_out) { dst_idx[pos_o] = (int32_t)i; dst_sc[pos_o] = hv; }
        }
    }
}

// Merge local Top-K + peer Top-K (2 * K_top = 4096 candidates) -> keep ONLY local slots in exact global Top-K!
__global__ void dsa_splitkv_merge_global_topk_kernel(
    int32_t* __restrict__ out_local_sel, // [T, K_top] filtered local slots (-1 padding)
    int32_t* __restrict__ out_local_cnt, // [T] count of selected local slots
    const int32_t* __restrict__ my_slots, const __half* __restrict__ my_scores,
    const __half* __restrict__ peer_scores,
    uint32_t T, uint32_t K_top, uint32_t rank)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x; // 256 threads
    const int32_t* ms = my_slots + (uint64_t)t * K_top;
    const __half* msc = my_scores + (uint64_t)t * K_top;
    const __half* psc = peer_scores + (uint64_t)t * K_top;
    int32_t* os = out_local_sel + (uint64_t)t * K_top;

    auto f16_ord = [](uint16_t bits) -> uint16_t {
        return (bits & 0x8000u) ? (uint16_t)(~bits) : (uint16_t)(bits ^ 0x8000u);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bin, s_lo_bin, s_gt_cnt, s_eq_need, s_peer_eq, s_out_cnt, s_tot_valid;

    s_hist[tid] = 0u;
    if (tid == 0u) { s_tot_valid = 0u; s_out_cnt = 0u; s_peer_eq = 0u; }
    __syncthreads();
    uint32_t loc_valid = 0u;
    for (uint32_t i = tid; i < K_top; i += blockDim.x) {
        if (ms[i] >= 0) { atomicAdd(&s_hist[f16_ord(__half_as_ushort(msc[i])) >> 8], 1u); ++loc_valid; }
        uint16_t pb = __half_as_ushort(psc[i]);
        if (pb != __half_as_ushort(__float2half_rn(-65504.0f))) { atomicAdd(&s_hist[f16_ord(pb) >> 8], 1u); ++loc_valid; }
    }
    if (loc_valid > 0u) atomicAdd(&s_tot_valid, loc_valid);
    __syncthreads();

    if (s_tot_valid <= K_top) {
        for (uint32_t i = tid; i < K_top; i += blockDim.x) {
            if (ms[i] >= 0) {
                uint32_t po = atomicAdd(&s_out_cnt, 1u);
                if (po < K_top) os[po] = ms[i];
            }
        }
        __syncthreads();
        if (tid == 0u) out_local_cnt[t] = (int32_t)s_out_cnt;
        return;
    }

    if (tid == 0u) {
        uint32_t acc = 0u, hb = 0u;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= K_top) { hb = (uint32_t)b; break; }
            acc += s_hist[b];
        }
        s_hi_bin = hb; s_gt_cnt = acc;
    }
    __syncthreads();

    const uint32_t hi_bin = s_hi_bin;
    s_hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < K_top; i += blockDim.x) {
        if (ms[i] >= 0) {
            uint16_t o = f16_ord(__half_as_ushort(msc[i]));
            if ((o >> 8) == hi_bin) atomicAdd(&s_hist[o & 0xffu], 1u);
        }
        uint16_t pb = __half_as_ushort(psc[i]);
        if (pb != __half_as_ushort(__float2half_rn(-65504.0f))) {
            uint16_t o = f16_ord(pb);
            if ((o >> 8) == hi_bin) atomicAdd(&s_hist[o & 0xffu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = s_gt_cnt, lb = 0u;
        for (int b = 255; b >= 0; --b) {
            if (acc + s_hist[b] >= K_top) { lb = (uint32_t)b; break; }
            acc += s_hist[b];
        }
        s_lo_bin = lb;
        s_eq_need = (K_top > acc) ? (K_top - acc) : 0u;
        s_out_cnt = 0u;
    }
    __syncthreads();

    const uint16_t thresh = (uint16_t)((hi_bin << 8) | s_lo_bin);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    __shared__ uint32_t s_wcnt[8];

    auto emit_deterministic = [&](bool take, int32_t sl, uint32_t max_add) {
        uint32_t m = __ballot_sync(0xffffffffu, take);
        if (lane == 0u) s_wcnt[warp] = __popc(m);
        __syncthreads();
        uint32_t w_off = 0u;
        for (uint32_t w = 0u; w < warp; ++w) w_off += s_wcnt[w];
        uint32_t tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
        uint32_t my_idx = w_off + __popc(m & lane_mask);
        if (take && my_idx < max_add) {
            uint32_t po = s_out_cnt + my_idx;
            if (po < K_top) os[po] = sl;
        }
        __syncthreads();
        if (tid == 0u) s_out_cnt += (tot < max_add ? tot : max_add);
        __syncthreads();
    };

    uint32_t peq = 0u;
    for (uint32_t base = 0u; base < K_top; base += 256u) {
        uint32_t i = base + tid;
        int32_t sl = (i < K_top) ? ms[i] : -1;
        bool take = (sl >= 0 && f16_ord(__half_as_ushort(msc[i])) > thresh);
        emit_deterministic(take, sl, K_top);
        if (i < K_top && rank == 1u) {
            uint16_t pb = __half_as_ushort(psc[i]);
            if (pb != __half_as_ushort(__float2half_rn(-65504.0f)) && f16_ord(pb) == thresh) ++peq;
        }
    }
    if (peq > 0u) atomicAdd(&s_peer_eq, peq);
    __syncthreads();

    // Exact tie-break budget: rank 0 takes up to s_eq_need; rank 1 takes remaining (s_eq_need - peer_eq) -> exact K_top total!
    const uint32_t eq_budget = (rank == 0u) ? s_eq_need : ((s_eq_need > s_peer_eq) ? (s_eq_need - s_peer_eq) : 0u);
    if (eq_budget > 0u) {
        uint32_t eq_rem = eq_budget;
        for (uint32_t base = 0u; base < K_top && eq_rem > 0u; base += 256u) {
            uint32_t i = base + tid;
            int32_t sl = (i < K_top) ? ms[i] : -1;
            bool take = (sl >= 0 && f16_ord(__half_as_ushort(msc[i])) == thresh);
            uint32_t before = s_out_cnt;
            emit_deterministic(take, sl, eq_rem);
            uint32_t added = s_out_cnt - before;
            eq_rem = (eq_rem > added) ? (eq_rem - added) : 0u;
        }
    }
    __syncthreads();
    if (tid == 0u) out_local_cnt[t] = (int32_t)(s_out_cnt < K_top ? s_out_cnt : K_top);
}

// Split-KV Exact LSE MQA Attention (Q8_0 KV, 16 heads, D=256):
// Outputs normalized local O [T, 16, 256] + m [T, 16] + l [T, 16] for p2p_lse_merge_kernel!
// Grid = (16, T), Block = 256 (1 thread per dim d=0..255, 8 warps cooperating on dot product).
__global__ void attn_nope_mqa_q8_splitkv_lse_kernel(
    float* __restrict__ out_o,       // [T, 16, 256]
    float* __restrict__ out_m,       // [T, 16]
    float* __restrict__ out_l,       // [T, 16]
    const float* __restrict__ q,     // [T, 16, 256]
    const int8_t* __restrict__ k_q8, const __half* __restrict__ k_s,
    const int8_t* __restrict__ v_q8, const __half* __restrict__ v_s,
    const int32_t* __restrict__ sel_loc, const int32_t* __restrict__ sel_cnt,
    uint32_t T, uint32_t K_top, uint32_t pos0, const int32_t* __restrict__ d_pos, uint32_t rank)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..255
    if (h >= 16u || t >= T) return;

    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    const bool use_sparse = (sel_loc != nullptr && sel_cnt != nullptr && (p + 1u) > K_top);
    const uint32_t n_keys = use_sparse ? (uint32_t)sel_cnt[t] : ((p + 1u + (1u - rank)) >> 1);
    const int32_t* sel_t = use_sparse ? (sel_loc + (uint64_t)t * K_top) : nullptr;
    constexpr float scale = 0.0625f; // 1/sqrt(256)

    const float qv = q[((uint64_t)t * 16u + h) * 256u + d];
    const uint32_t b = d >> 5;
    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;

    __shared__ float s_wdot[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float o_run = 0.0f;

    for (uint32_t ki = 0u; ki < n_keys; ++ki) {
        const int32_t slot = use_sparse ? sel_t[ki] : (int32_t)ki;
        if (slot < 0) continue;
        const float ks = __half2float(__ldg(k_s + (uint64_t)slot * 8u + b));
        const float kv = (float)__ldg(k_q8 + (uint64_t)slot * 256u + d) * ks;
        float wd = qv * kv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wd += __shfl_xor_sync(0xffffffffu, wd, o);
        if (lane == 0u) s_wdot[warp] = wd;
        __syncthreads();
        const float sc = (s_wdot[0] + s_wdot[1] + s_wdot[2] + s_wdot[3]
                        + s_wdot[4] + s_wdot[5] + s_wdot[6] + s_wdot[7]) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float resc = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float w_e = expf(sc - m_new);
        const float vs = __half2float(__ldg(v_s + (uint64_t)slot * 8u + b));
        const float vv = (float)__ldg(v_q8 + (uint64_t)slot * 256u + d) * vs;
        o_run = o_run * resc + w_e * vv;
        l_run = l_run * resc + w_e;
        m_run = m_new;
        __syncthreads();
    }

    const uint64_t th = (uint64_t)t * 16u + h;
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    out_o[th * 256u + d] = o_run * inv_l;
    if (d == 0u) {
        out_m[th] = m_run;
        out_l[th] = l_run;
    }
}

// CUDA-Graph-safe P2P bidirectional raw exchange (1 block, 256 threads):
// Writes local src [n_u32] into peer's dst_peer, signals peer flag, spins until local flag reaches seq.
// Used for Split-KV DSA scores (4 KB/tok) and Split-KV LSE Reduce-Scatter (8 KB/tok) inside Decode CUDA Graphs!
// Issue #168: wait_behind lets consecutive exchanges in one batch share the previous completion point;
// the peer's p2p_signal_done_kernel (launched after its consumer kernel) releases the next overwrite.
__global__ void p2p_exchange_u32_kernel(
    const uint32_t* __restrict__ src_local,
    uint32_t* __restrict__ dst_peer,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ seq_ptr,
    uint32_t* __restrict__ local_done,
    int n_u32,
    int wait_behind)
{
    const int tid = (int)threadIdx.x;
    uint32_t seq = 0u;
    if (tid == 0) {
        seq = (*seq_ptr) + 1u;
        const uint32_t wb = (wait_behind > 0) ? (uint32_t)wait_behind : 1u;
        const uint32_t need = (seq > wb) ? (seq - wb) : 0u;
        while (p2p_ld_acq_sys_u32(local_done) < need) {
            // wait until peer finished consuming the previous data written here
        }
        *seq_ptr = seq;
    }
    __syncthreads();
    const int n4 = n_u32 >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_local);
    uint4* d4 = reinterpret_cast<uint4*>(dst_peer);
    for (int i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
    for (int i = (n4 << 2) + tid; i < n_u32; i += blockDim.x) dst_peer[i] = src_local[i];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_flag, seq);
        while (p2p_ld_acq_sys_u32(my_flag) < seq) {}
        __threadfence_system();
    }
    __syncthreads();
}

// Issue #113: Single CUDA-Graph-safe P2P exchange for the Split-KV LSE reduce-scatter.
// Reads strided local heads directly (O [T,H_src,D], m/l [T,H_src] at head_src_off..+H_loc-1)
// and writes the peer's contiguous pack [O T*H_loc*D][m T*H_loc][l T*H_loc] with ONE flag/seq handshake.
__global__ void p2p_lse_exchange_pack_kernel(
    const float* __restrict__ src_o,
    const float* __restrict__ src_m,
    const float* __restrict__ src_l,
    float* __restrict__ dst_peer,
    uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ seq_ptr,
    uint32_t* __restrict__ local_done,
    int T, int H_loc, int D, int head_src_off, int H_src, int wait_behind)
{
    const int tid = (int)threadIdx.x;
    uint32_t seq = 0u;
    if (tid == 0) {
        seq = (*seq_ptr) + 1u;
        const uint32_t wb = (wait_behind > 0) ? (uint32_t)wait_behind : 1u;
        const uint32_t need = (seq > wb) ? (seq - wb) : 0u;
        while (p2p_ld_acq_sys_u32(local_done) < need) {
            // wait until peer finished consuming the previous data written here
        }
        *seq_ptr = seq;
    }
    __syncthreads();
    const uint64_t o_elems = (uint64_t)T * (uint64_t)H_loc * (uint64_t)D;
    const int o4 = (int)(o_elems >> 2);
    float4* d4 = reinterpret_cast<float4*>(dst_peer);
    for (int i = tid; i < o4; i += (int)blockDim.x) {
        const uint64_t elem = (uint64_t)i * 4ull;
        const int th = (int)(elem / (uint64_t)D);
        const int d = (int)(elem - (uint64_t)th * (uint64_t)D);
        const int t = th / H_loc;
        const int h = th - t * H_loc;
        const float* sp = src_o + (((uint64_t)t * (uint64_t)H_src + (uint64_t)head_src_off + (uint64_t)h) * (uint64_t)D + (uint64_t)d);
        d4[i] = *reinterpret_cast<const float4*>(sp);
    }
    const int ml_elems = T * H_loc;
    float* dst_m = dst_peer + o_elems;
    float* dst_l = dst_m + ml_elems;
    for (int i = tid; i < ml_elems; i += (int)blockDim.x) {
        const int t = i / H_loc;
        const int h = i - t * H_loc;
        const int s = t * H_src + head_src_off + h;
        dst_m[i] = src_m[s];
        dst_l[i] = src_l[s];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_flag, seq);
        while (p2p_ld_acq_sys_u32(my_flag) < seq) {}
        __threadfence_system();
    }
    __syncthreads();
}

// Signals the peer that our consumer kernel finished reading the peer-written buffer for local_seq.
__global__ void p2p_signal_done_kernel(uint32_t* __restrict__ peer_done,
                                       const uint32_t* __restrict__ local_seq) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t seq = *local_seq;
        __threadfence_system();
        p2p_st_rel_sys_u32(peer_done, seq);
    }
}

// On-GPU exact argmax (+ optional softmax sum_exp) over V_loc logits per token (T <= 4).
// Grid = (T), Block = 256 -> writes out_idx[t], out_val[t], out_sum_exp[t] (12 bytes/tok vs 4 MB D2H!).
__global__ void tp2_logits_argmax_conf_kernel(
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_val,
    float* __restrict__ out_sum_exp, // nullable
    const float* __restrict__ logits,
    int V_loc, int v_offset, int T)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const float* row = logits + (uint64_t)t * (uint64_t)V_loc;

    float best_v = -3.4e38f;
    int best_i = 0;
    for (int i = tid; i < V_loc; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if ((tid & 31) == 0) { s_v[tid >> 5] = best_v; s_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        s_v[0] = bv; s_i[0] = bi;
        out_idx[t] = bi + v_offset;
        out_val[t] = bv;
    }
    __syncthreads();
    if (out_sum_exp != nullptr) {
        const float max_v = s_v[0];
        float se = 0.0f;
        for (int i = tid; i < V_loc; i += blockDim.x) se += expf(row[i] - max_v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
        __shared__ float s_e[8];
        if ((tid & 31) == 0) s_e[tid >> 5] = se;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_e[w];
            out_sum_exp[t] = tot;
        }
    }
}

// ============================================================================
// Issue #70: Volta WMMA Tensor Core Split-KV DSA Scorer (Prefill T >= 16)
// ============================================================================
__global__ void dsa_scores_q8_splitkv_wmma_kernel(
    __half* __restrict__ scores,
    const float* __restrict__ qi,       // [T, IH=4, ID=128]
    const float* __restrict__ wi,       // [T, IH=4]
    const int8_t* __restrict__ idx_k_q8,// [max_ctx/2, 128]
    const __half* __restrict__ idx_k_s, // [max_ctx/2, 4]
    uint32_t T, uint32_t max_loc, uint32_t pos0, uint32_t rank)
{
    using namespace nvcuda;
    const uint32_t j0 = blockIdx.x * 64u;
    const uint32_t t0 = blockIdx.y * 32u;
    if (t0 >= T || j0 >= max_loc) return;
    const uint32_t m_valid = (T - t0 < 32u) ? (T - t0) : 32u;
    const uint32_t max_p = pos0 + t0 + m_valid - 1u;
    const uint32_t max_nloc = (max_p + 1u + (1u - rank)) >> 1;
    if (j0 >= max_nloc) return;
    const uint32_t n_valid = (max_nloc - j0 < 64u) ? (max_nloc - j0) : 64u;

    const uint32_t tid = threadIdx.x; // 128 threads (4 warps)
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp >> 1) * 16u;
    const uint32_t n0 = (warp & 1u) * 32u;

    __shared__ __half sK[64][136];
    __shared__ __half sQ[32][136];
    __shared__ float  sOut[32][64];
    __shared__ float  sTmp[4][256];

    for (uint32_t idx8 = tid; idx8 < 64u * 16u; idx8 += 128u) {
        const uint32_t r = idx8 >> 4;
        const uint32_t d8 = (idx8 & 15u) << 3;
        __half* dst = &sK[r][d8];
        if (r < n_valid) {
            const uint32_t jp = j0 + r;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(idx_k_q8 + (uint64_t)jp * 128u + d8));
            const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
            const float ks = __half2float(__ldg(idx_k_s + (uint64_t)jp * 4u + (d8 >> 5)));
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) sOut[idx >> 6][idx & 63u] = 0.0f;
    __syncthreads();

    for (uint32_t ih = 0u; ih < 4u; ++ih) {
        for (uint32_t idx4 = tid; idx4 < 32u * 32u; idx4 += 128u) {
            const uint32_t r = idx4 >> 5;
            const uint32_t d4 = (idx4 & 31u) << 2;
            __half* dst = &sQ[r][d4];
            if (r < m_valid) {
                const float4 qv = __ldg(reinterpret_cast<const float4*>(qi + ((uint64_t)(t0 + r) * 4u + ih) * 128u + d4));
                dst[0] = __float2half_rn(clamp_f16_range(qv.x));
                dst[1] = __float2half_rn(clamp_f16_range(qv.y));
                dst[2] = __float2half_rn(clamp_f16_range(qv.z));
                dst[3] = __float2half_rn(clamp_f16_range(qv.w));
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        wmma::fill_fragment(c1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk0, fk1;
        #pragma unroll
        for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
            wmma::load_matrix_sync(fq,  &sQ[m0][k0], 136);
            wmma::load_matrix_sync(fk0, &sK[n0][k0], 136);
            wmma::load_matrix_sync(fk1, &sK[n0 + 16u][k0], 136);
            wmma::mma_sync(c0, fq, fk0, c0);
            wmma::mma_sync(c1, fq, fk1, c1);
        }
        wmma::store_matrix_sync(&sTmp[warp][0], c0, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            const uint32_t r = m0 + (i >> 4);
            const uint32_t lc = i & 15u;
            const float val = sTmp[warp][i];
            if (r < m_valid && val > 0.0f) sOut[r][n0 + lc] += __ldg(wi + (uint64_t)(t0 + r) * 4u + ih) * val;
        }
        __syncwarp();
        wmma::store_matrix_sync(&sTmp[warp][0], c1, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            const uint32_t r = m0 + (i >> 4);
            const uint32_t lc = i & 15u;
            const float val = sTmp[warp][i];
            if (r < m_valid && val > 0.0f) sOut[r][n0 + 16u + lc] += __ldg(wi + (uint64_t)(t0 + r) * 4u + ih) * val;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < m_valid * n_valid; idx += 128u) {
        const uint32_t r = idx / n_valid;
        const uint32_t c = idx % n_valid;
        const uint32_t jp = j0 + c;
        const uint32_t p = pos0 + t0 + r;
        const uint32_t gp = (jp << 1) + rank;
        scores[(uint64_t)(t0 + r) * max_loc + jp] = (gp <= p)
            ? __float2half_rn(fminf(65504.0f, sOut[r][c]))
            : __float2half_rn(-65504.0f);
    }
}

// ============================================================================
// Issue #70: Volta WMMA Tensor Core Split-KV Exact LSE MQA Attention (Prefill)
// Outputs (out_o [T,16,256], out_m [T,16], out_l [T,16]) for p2p_lse_merge_kernel!
// ============================================================================
__global__ void attn_nope_mqa_q8_splitkv_wmma_lse_kernel(
    float* __restrict__ out_o,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    const float* __restrict__ q,
    const int8_t* __restrict__ kv_k_q8, const __half* __restrict__ kv_k_s,
    const int8_t* __restrict__ kv_v_q8, const __half* __restrict__ kv_v_s,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_cnt,
    uint32_t T, uint32_t dsa_top_k, uint32_t pos0, uint32_t rank)
{
    using namespace nvcuda;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x; // 128 threads (4 warps)
    const uint32_t warp = tid >> 5;
    const uint32_t p = pos0 + t;
    const uint32_t n_loc = (p + 1u + (1u - rank)) >> 1;
    const bool use_sparse = (sel != nullptr && sel_cnt != nullptr && (p + 1u) > dsa_top_k);
    const uint32_t n_iter = use_sparse ? (uint32_t)sel_cnt[t] : n_loc;
    const int32_t* sel_t = use_sparse ? (sel + (uint64_t)t * dsa_top_k) : nullptr;
    constexpr float scale = 0.0625f;

    __shared__ __half sQ[16][264];
    __shared__ __half sKV[32][264];
    __shared__ float  sO[16][256];
    __shared__ float  sS[16][32];
    __shared__ __half sP[16][40];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_resc[16];
    __shared__ int32_t s_kp[32];

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        sO[h][d] = 0.0f;
        sQ[h][d] = __float2half_rn(clamp_f16_range(q[((uint64_t)t * 16u + h) * 256u + d]));
    }
    if (tid < 16u) { s_m[tid] = -3.4e38f; s_l[tid] = 0.0f; s_resc[tid] = 0.0f; }
    __syncthreads();

    for (uint32_t it0 = 0u; it0 < n_iter; it0 += 32u) {
        const uint32_t tile_n = (n_iter - it0 < 32u) ? (n_iter - it0) : 32u;
        if (tid < 32u) {
            int32_t kp = -1;
            if (tid < tile_n) {
                kp = use_sparse ? __ldg(sel_t + it0 + tid) : (int32_t)(it0 + tid);
                if (kp < 0 || (uint32_t)kp >= n_loc) kp = -1;
            }
            s_kp[tid] = kp;
        }
        __syncthreads();

        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            const uint32_t r = idx8 >> 5;
            const uint32_t d8 = (idx8 & 31u) << 3;
            const int32_t kp = s_kp[r];
            __half* dst = &sKV[r][d8];
            if (kp >= 0) {
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_k_q8 + (uint64_t)kp * 256u + d8));
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
                const float ks = __half2float(__ldg(kv_k_s + (uint64_t)kp * 8u + (d8 >> 5)));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)kb[k] * ks));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp < 2u) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
            #pragma unroll 4
            for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
                wmma::load_matrix_sync(fq, &sQ[0][k0], 264);
                wmma::load_matrix_sync(fk, &sKV[warp * 16u][k0], 264);
                wmma::mma_sync(acc_s, fq, fk, acc_s);
            }
            wmma::store_matrix_sync(&sS[0][warp * 16u], acc_s, 32, wmma::mem_row_major);
        }
        __syncthreads();

        if (tid < 16u) {
            const uint32_t h = tid;
            float m_tile = -3.4e38f;
            float sc[32];
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float v = (s_kp[c] >= 0) ? (sS[h][c] * scale) : -3.4e38f;
                sc[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_tile);
            const float resc = (s_l[h] > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_tile = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                float e = (sc[c] > -1e30f) ? expf(sc[c] - m_new) : 0.0f;
                sP[h][c] = __float2half_rn(e);
                l_tile += e;
            }
            s_resc[h] = resc;
            s_l[h] = s_l[h] * resc + l_tile;
            s_m[h] = m_new;
        }
        __syncthreads();

        for (uint32_t idx8 = tid; idx8 < 32u * 32u; idx8 += 128u) {
            const uint32_t r = idx8 >> 5;
            const uint32_t d8 = (idx8 & 31u) << 3;
            const int32_t kp = s_kp[r];
            __half* dst = &sKV[r][d8];
            if (kp >= 0) {
                const uint2 vu = __ldg(reinterpret_cast<const uint2*>(kv_v_q8 + (uint64_t)kp * 256u + d8));
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
                const float vs = __half2float(__ldg(kv_v_s + (uint64_t)kp * 8u + (d8 >> 5)));
                #pragma unroll
                for (int k = 0; k < 8; ++k) dst[k] = __float2half_rn(clamp_f16_range((float)vb[k] * vs));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
            sO[idx >> 8][idx & 255u] *= s_resc[idx >> 8];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
        wmma::load_matrix_sync(fp0, &sP[0][0], 40);
        wmma::load_matrix_sync(fp1, &sP[0][16], 40);
        #pragma unroll 4
        for (uint32_t d_tile = warp * 4u; d_tile < warp * 4u + 4u; ++d_tile) {
            const uint32_t d0 = d_tile * 16u;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &sO[0][d0], 256, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fv0, &sKV[0][d0], 264);
            wmma::load_matrix_sync(fv1, &sKV[16][d0], 264);
            wmma::mma_sync(acc_o, fp0, fv0, acc_o);
            wmma::mma_sync(acc_o, fp1, fv1, acc_o);
            wmma::store_matrix_sync(&sO[0][d0], acc_o, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const uint32_t h = idx >> 8;
        const uint32_t d = idx & 255u;
        const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        out_o[((uint64_t)t * 16u + h) * 256u + d] = sO[h][d] * inv_l;
    }
    if (tid < 16u) {
        out_m[(uint64_t)t * 16u + tid] = s_m[tid];
        out_l[(uint64_t)t * 16u + tid] = s_l[tid];
    }
}

// ============================================================================
// Issue #69: Split-K=8 Flash-Decoding Split-KV LSE Attention (Decode T <= 4)
// 16 heads x T x 8 splits = 128..512 blocks on V100 (100% SM occupancy!)
// ============================================================================
__global__ void attn_nope_mqa_q8_splitkv_decode_s8_kernel(
    float* __restrict__ part_o, // [T, 16, 8, 256]
    float* __restrict__ part_m, // [T, 16, 8]
    float* __restrict__ part_l, // [T, 16, 8]
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q8, const __half* __restrict__ k_s,
    const int8_t* __restrict__ v_q8, const __half* __restrict__ v_s,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_cnt,
    uint32_t T, uint32_t dsa_top_k, uint32_t pos0, const int32_t* __restrict__ d_pos, uint32_t rank)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t sp = blockIdx.z; // 0..7
    const uint32_t d = threadIdx.x; // 0..255
    if (h >= 16u || t >= T || sp >= 8u) return;

    const uint32_t p = (d_pos ? (uint32_t)(*d_pos) : pos0) + t;
    const uint32_t n_loc = (p + 1u + (1u - rank)) >> 1;
    const bool use_sparse = (sel != nullptr && sel_cnt != nullptr && (p + 1u) > dsa_top_k);
    const uint32_t n_keys = use_sparse ? (uint32_t)sel_cnt[t] : n_loc;
    const int32_t* sel_t = use_sparse ? (sel + (uint64_t)t * dsa_top_k) : nullptr;

    const uint32_t chunk = (n_keys + 7u) >> 3;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = (k0 + chunk < n_keys) ? (k0 + chunk) : n_keys;

    const float qv = q[((uint64_t)t * 16u + h) * 256u + d];
    constexpr float scale = 0.0625f;
    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t b = d >> 5;
    __shared__ float s_wdot[8];

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float o_run = 0.0f;

    for (uint32_t ki = k0; ki < k1; ++ki) {
        const int32_t slot = use_sparse ? __ldg(sel_t + ki) : (int32_t)ki;
        if (slot < 0) continue;
        const float ks = __half2float(__ldg(k_s + (uint64_t)slot * 8u + b));
        const float kv = (float)__ldg(k_q8 + (uint64_t)slot * 256u + d) * ks;
        float wd = qv * kv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wd += __shfl_xor_sync(0xffffffffu, wd, o);
        if (lane == 0u) s_wdot[warp] = wd;
        __syncthreads();
        const float sc = (s_wdot[0] + s_wdot[1] + s_wdot[2] + s_wdot[3]
                        + s_wdot[4] + s_wdot[5] + s_wdot[6] + s_wdot[7]) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float resc = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        const float w_e = expf(sc - m_new);
        const float vs = __half2float(__ldg(v_s + (uint64_t)slot * 8u + b));
        const float vv = (float)__ldg(v_q8 + (uint64_t)slot * 256u + d) * vs;
        o_run = o_run * resc + w_e * vv;
        l_run = l_run * resc + w_e;
        m_run = m_new;
        __syncthreads();
    }

    const uint64_t idx = ((uint64_t)t * 16u + h) * 8u + sp;
    part_o[idx * 256u + d] = o_run;
    if (d == 0u) {
        part_m[idx] = m_run;
        part_l[idx] = l_run;
    }
}

__global__ void attn_nope_mqa_q8_splitkv_reduce_s8_kernel(
    float* __restrict__ out_o, // [T, 16, 256]
    float* __restrict__ out_m, // [T, 16]
    float* __restrict__ out_l, // [T, 16]
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    uint32_t T)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..255
    if (h >= 16u || t >= T) return;
    const uint64_t base = ((uint64_t)t * 16u + h) * 8u;

    float m_max = -3.4e38f;
    #pragma unroll
    for (uint32_t sp = 0u; sp < 8u; ++sp) {
        if (part_l[base + sp] > 0.0f) m_max = fmaxf(m_max, part_m[base + sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (uint32_t sp = 0u; sp < 8u; ++sp) {
        const float lp = part_l[base + sp];
        if (lp > 0.0f) {
            const float w = expf(part_m[base + sp] - m_max);
            l_tot += lp * w;
            o_tot += part_o[(base + sp) * 256u + d] * w;
        }
    }
    const uint64_t th = (uint64_t)t * 16u + h;
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out_o[th * 256u + d] = o_tot * inv_l;
    if (d == 0u) {
        out_m[th] = m_max;
        out_l[th] = l_tot;
    }
}

} // namespace strata::mistral5::kernels

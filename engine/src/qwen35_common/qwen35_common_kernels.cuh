#pragma once
// src/qwen35_common/qwen35_common_kernels.cuh - the device kernels of the qwen35 trunk (Qwen3.8-27B): RMSNorm, gated-delta-net
// (sequential, tree and chunked-WY prefill), conv1d, the Q/K-norm + RoPE preparation of a GQA attention over an FP16 KV cache,
// argmax / softmax, and the MTP block (a plain GQA attention over its own one-layer KV cache).
//
// No kernel here knows which attention the trunk's full-attention layers run.
//
// Included by qwen35_trunk.cu ONLY: every kernel is compiled once, into strata_qwen35_common, so the families that link it share
// one device symbol and one host stub.  Other translation units launch them through ops.hpp and TrunkEngine.
#include "qwen35_math.cuh"
#include "qwen35_types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "SM70+ WMMA tensor cores required"
#endif

#include <cstdio>
#include <cstdlib>

namespace strata::qwen35_common {

static constexpr int kMtpAttnSplits = 64;   // Split-K partitions of the MTP block's flash decode

// ---- Basic elementwise & RMSNorm ----

__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}

__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[32];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}

__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void k_add_gated(float* dst, const float* base, const float* gate, const float* delta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = base[i] + gate[i] * delta[i];
}

__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = d_silu(g[i]) * u[i];
}

__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.0f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}

// ---- GDN kernels (Qwen3.5/3.8 exact, verify-safe) ----

__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.0f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = d_sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = d_softplus(acc + dt[r]) * ssm_a[r];
}

__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = d_softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = d_sigm(beta[i]);
}

__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = 0; t < T; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = d_silu(sum);
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write) return;
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

// Milestone 9: Parallel Prefill Conv1D + SiLU + QK L2Norm (100% bitwise identical to k_conv_seq)
__global__ void __launch_bounds__(128) k_conv_prefill(const float* __restrict__ hist,
                                                      const float* __restrict__ qkv,
                                                      const float* __restrict__ w,
                                                      float* __restrict__ h,
                                                      int C, int qk_heads, float eps, int T) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    const float v0 = (t >= 3) ? qkv[(size_t) (t - 3) * C + c] : hist[c * 3 + t];
    const float v1 = (t >= 2) ? qkv[(size_t) (t - 2) * C + c] : hist[c * 3 + t + 1];
    const float v2 = (t >= 1) ? qkv[(size_t) (t - 1) * C + c] : hist[c * 3 + t + 2];
    const float x  = qkv[(size_t) t * C + c];
    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = d_silu(sum);
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        __syncthreads();
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(128) k_conv_hist_update(float* __restrict__ hist,
                                                          const float* __restrict__ qkv,
                                                          int C, int T) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    hist[c * 3]     = qkv[(size_t) (T - 3) * C + c];
    hist[c * 3 + 1] = qkv[(size_t) (T - 2) * C + c];
    hist[c * 3 + 2] = qkv[(size_t) (T - 1) * C + c];
}

__global__ void __launch_bounds__(512) k_gdn_seq(uint16_t* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    uint16_t* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = bf16_bits_to_f32(__ldcs(&base[r * row_stride]));
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) {
            sk[tid] = ht[h_k * S + qh * S + tid];
            sq[tid] = ht[qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (y == nullptr) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = bf16_bits_to_f32(f32_to_bf16_bits(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
            }
            if (t + 1 < T) __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
                s[r] = bf16_bits_to_f32(f32_to_bf16_bits(sr));
            }
            red_o[rg][col] = o;
            __syncthreads();
            float oc = 0.0f, sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
                sq_part = oc * oc;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
            __syncthreads();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = rsqrtf(ss / (float) S + eps);
                const float zz = z[(size_t) t * ZV + head * S + col];
                y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * d_silu(zz);
            }
            __syncthreads();
        }
    }
    if (!write) return;
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = f32_to_bf16_bits(s[r]);
}

// FoRE Tree Conv1D + SiLU + QK L2Norm verification kernel (reads tree ancestors without mutating hist)
__global__ void __launch_bounds__(128) k_conv_tree_verify(
    const float* __restrict__ hist,
    const float* __restrict__ qkv,
    const float* __restrict__ w,
    float* __restrict__ h,
    const TreeDesc* __restrict__ td,
    int C, int qk_heads, float eps) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    const int d = (int) td->depth[t];
    auto fetch_lag = [&](int lag) -> float {
        if (d >= lag) {
            const int anc = (int) td->anc_at_depth[t][d - lag];
            return qkv[(size_t) anc * C + c];
        }
        return hist[c * 3 + (3 + d - lag)];
    };
    const float v0 = fetch_lag(3);
    const float v1 = fetch_lag(2);
    const float v2 = fetch_lag(1);
    const float x  = qkv[(size_t) t * C + c];
    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = d_silu(sum);
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        __syncthreads();
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// FoRE Design G2: Branch-parallel 48-layer GDN tree verify (HV * 2 CTAs; zero extra state registers, bit-exact)
__global__ void __launch_bounds__(512) k_gdn_tree_verify(
    const uint16_t* __restrict__ state,
    const float* __restrict__ h,
    int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ z,
    const float* __restrict__ gamma,
    float eps,
    float* __restrict__ y,
    const TreeDesc* __restrict__ td,
    int h_k, int h_v) {
    constexpr int S = 128, RG = 4, RPG = 32;
    const int branch = blockIdx.y;
    const int n = td->n;
    const int b_start = (int) td->branch_start;
    if (branch == 1 && b_start >= n) return;

    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    const uint16_t* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = bf16_bits_to_f32(__ldcs(&base[r * row_stride]));

    auto step_node = [&](int t, bool write_y) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) {
            sk[tid] = ht[h_k * S + qh * S + tid];
            sq[tid] = ht[qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!write_y) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = bf16_bits_to_f32(f32_to_bf16_bits(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
            }
            __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
                s[r] = bf16_bits_to_f32(f32_to_bf16_bits(sr));
            }
            red_o[rg][col] = o;
            __syncthreads();
            float oc = 0.0f, sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
                sq_part = oc * oc;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
            __syncthreads();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = rsqrtf(ss / (float) S + eps);
                const float zz = z[(size_t) t * ZV + head * S + col];
                y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * d_silu(zz);
            }
            __syncthreads();
        }
    };

    if (branch == 0) {
        const int lim = (b_start < n) ? b_start : n;
        for (int t = 0; t < lim; ++t) step_node(t, true);
    } else {
        step_node(0, false);
        for (int t = b_start; t < n; ++t) step_node(t, true);
    }
}

// Indexed Conv1D commit along accepted TreePath (TreePath passed by value -> zero st_gdn races)
__global__ void __launch_bounds__(128) k_conv_seq_indexed(
    float* __restrict__ hist,
    const float* __restrict__ qkv,
    const float* __restrict__ w,
    float* __restrict__ h,
    int C, int qk_heads, float eps, TreePath path) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int k = 0; k < path.n_kept; ++k) {
        const float x = qkv[(size_t) path.node[k] * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = d_silu(sum);
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) k * C + c] = y;
    }
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

// Indexed GDN state commit along accepted TreePath (`h` packed densely as [n_kept, C], gate/beta indexed by path.node[k])
__global__ void __launch_bounds__(512) k_gdn_seq_indexed(
    uint16_t* __restrict__ state,
    const float* __restrict__ h,
    int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    int h_k, int h_v, TreePath path) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S];
    __shared__ float red_kv[RG][S];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    float s[RPG];
    uint16_t* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = bf16_bits_to_f32(__ldcs(&base[r * row_stride]));
    for (int k = 0; k < path.n_kept; ++k) {
        const float* ht = h + (size_t) k * C;
        if (tid < S) sk[tid] = ht[h_k * S + qh * S + tid];
        __syncthreads();
        const int node = path.node[k];
        const float g = __expf(gate[(size_t) node * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) node * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = bf16_bits_to_f32(f32_to_bf16_bits(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
        }
        if (k + 1 < path.n_kept) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = f32_to_bf16_bits(s[r]);
}

// Chunked WY GDN prefill (B = kGdnChunk = 16, Volta HMMA.884 tensor cores).
// Inspired by Basalt (gdn_prompt.hpp), ninfer-volta, and flash-linear-attention
__global__ void __launch_bounds__(128) k_gdn_wy_prep(
    const float* __restrict__ h,       // [T, C]
    const float* __restrict__ gate,    // [T, h_v]
    const float* __restrict__ beta,    // [T, h_v]
    __half* __restrict__ W_buf,        // [h_v, n_chunks, 16, 128]
    float* __restrict__ U_buf,         // [h_v, n_chunks, 16, 128]
    __half* __restrict__ Q_sc_buf,     // [h_v, n_chunks, 16, 128]
    __half* __restrict__ K_sc_buf,     // [h_v, n_chunks, 16, 128]
    float* __restrict__ L_buf,         // [h_v, n_chunks, 16, 16]
    float* __restrict__ G_end_buf,     // [h_v, n_chunks]
    int C, int h_k, int h_v, int n_chunks) {
    constexpr int B = kGdnChunk;
    constexpr int S = 128;
    __shared__ float s_k[B][S];
    __shared__ float s_q[B][S];
    __shared__ float s_v[B][S];
    __shared__ float s_C[B];
    __shared__ float s_beta[B];
    __shared__ float s_A[B][B];
    __shared__ float s_M[B][B];
    __shared__ float s_L[B][B];

    const int head = blockIdx.x;
    const int chk  = blockIdx.y;
    const int qh   = head % h_k;
    const int tid  = threadIdx.x;
    const int t0   = chk * B;

    for (int i = 0; i < B; ++i) {
        const float* ht = h + (size_t) (t0 + i) * C;
        s_q[i][tid] = ht[qh * S + tid];
        s_k[i][tid] = ht[h_k * S + qh * S + tid];
        s_v[i][tid] = ht[2 * h_k * S + head * S + tid];
    }
    if (tid == 0) {
        float csum = 0.0f;
        for (int i = 0; i < B; ++i) {
            csum += gate[(size_t) (t0 + i) * h_v + head];
            s_C[i] = csum;
            s_beta[i] = beta[(size_t) (t0 + i) * h_v + head];
        }
    }
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    for (int i = wid; i < B; i += 4) {
        const float Ci = s_C[i];
        const float bi = s_beta[i];
        for (int j = 0; j < B; ++j) {
            if (j <= i) {
                float dq = 0.0f, dk = 0.0f;
#pragma unroll
                for (int d = lane; d < S; d += 32) {
                    const float kj = s_k[j][d];
                    dq = fmaf(s_q[i][d], kj, dq);
                    if (j < i) dk = fmaf(s_k[i][d], kj, dk);
                }
                for (int o = 16; o > 0; o >>= 1) {
                    dq += __shfl_xor_sync(0xffffffffu, dq, o);
                    dk += __shfl_xor_sync(0xffffffffu, dk, o);
                }
                if (lane == 0) {
                    const float decay = __expf(Ci - s_C[j]);
                    s_L[i][j] = decay * dq;
                    s_A[i][j] = (j < i) ? (bi * decay * dk) : 0.0f;
                }
            } else if (lane == 0) {
                s_L[i][j] = 0.0f;
                s_A[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid < B) {
        const int j = tid;
        for (int i = 0; i < j; ++i) s_M[i][j] = 0.0f;
        s_M[j][j] = 1.0f;
        for (int i = j + 1; i < B; ++i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) acc = fmaf(s_A[i][m], s_M[m][j], acc);
            s_M[i][j] = -acc;
        }
    }
    __syncthreads();

    const size_t base = ((size_t) head * n_chunks + chk) * B * S;
    const float C_end = s_C[B - 1];
    float b_expC[B];
#pragma unroll
    for (int j = 0; j < B; ++j) b_expC[j] = s_beta[j] * __expf(s_C[j]);

    for (int i = 0; i < B; ++i) {
        float wv = 0.0f, uv = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float mj = s_M[i][j];
            wv = fmaf(mj * b_expC[j], s_k[j][tid], wv);
            uv = fmaf(mj * s_beta[j], s_v[j][tid], uv);
        }
        W_buf[base + i * S + tid]    = __float2half(wv);
        U_buf[base + i * S + tid]    = uv;
        Q_sc_buf[base + i * S + tid] = __float2half(__expf(s_C[i]) * s_q[i][tid]);
        K_sc_buf[base + i * S + tid] = __float2half(__expf(C_end - s_C[i]) * s_k[i][tid]);
    }

    const size_t lbase = ((size_t) head * n_chunks + chk) * B * B;
    L_buf[lbase + tid]       = s_L[tid >> 4][tid & 15];
    L_buf[lbase + 128 + tid] = s_L[(tid + 128) >> 4][(tid + 128) & 15];
    if (tid == 0) G_end_buf[(size_t) head * n_chunks + chk] = __expf(C_end);
}

__global__ void __launch_bounds__(128) k_gdn_wy_recur(
    uint16_t* __restrict__ state,        // [128, h_v, 128] BF16
    const __half* __restrict__ W_buf,    // [h_v, n_chunks, 16, 128]
    const float* __restrict__ U_buf,     // [h_v, n_chunks, 16, 128]
    const __half* __restrict__ Q_sc_buf, // [h_v, n_chunks, 16, 128]
    const __half* __restrict__ K_sc_buf, // [h_v, n_chunks, 16, 128]
    const float* __restrict__ L_buf,     // [h_v, n_chunks, 16, 16]
    const float* __restrict__ G_end_buf, // [h_v, n_chunks]
    float* __restrict__ o_raw,           // [T, h_v, 128]
    int h_v, int n_chunks) {
    using namespace nvcuda;
    constexpr int B = kGdnChunk;
    constexpr int S = 128;
    __shared__ float  sm_S_f32[S][32];
    __shared__ __half sm_S_h[S][32];
    __shared__ __half sm_W[B][S];
    __shared__ __half sm_Q[B][S];
    __shared__ __half sm_K[B][S];
    __shared__ float  sm_ws[B][32];
    __shared__ float  sm_qs[B][32];
    __shared__ float  sm_delta_f[B][32];
    __shared__ __half sm_delta_h[B][32];
    __shared__ float  sm_L[B][B];

    const int head  = blockIdx.x;
    const int ctile = blockIdx.y; // 0..3
    const int tid   = threadIdx.x; // 0..127
    const int wid   = tid >> 5;    // 0..3
    const int c0    = ctile * 32;
    const size_t row_stride = (size_t) h_v * S;

    // Load initial BF16 state [128, 32] into sm_S_f32 and sm_S_h (32 elements/thread)
    for (int idx = tid; idx < S * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const float sv = bf16_bits_to_f32(__ldcs(&state[(size_t) r * row_stride + head * S + c0 + c]));
        sm_S_f32[r][c] = sv;
        sm_S_h[r][c]   = __float2half(sv);
    }
    __syncthreads();

    const float inv_sqrt_s = rsqrtf((float) S);
    const size_t zv = (size_t) h_v * S;

    for (int chk = 0; chk < n_chunks; ++chk) {
        const size_t base  = ((size_t) head * n_chunks + chk) * B * S;
        const size_t lbase = ((size_t) head * n_chunks + chk) * B * B;
        // Coalesced FP16 loads: 16 halves/thread
        for (int i = 0; i < B; ++i) {
            sm_W[i][tid] = W_buf[base + i * S + tid];
            sm_Q[i][tid] = Q_sc_buf[base + i * S + tid];
            sm_K[i][tid] = K_sc_buf[base + i * S + tid];
        }
        sm_L[tid >> 4][tid & 15]                 = L_buf[lbase + tid];
        sm_L[(tid + 128) >> 4][(tid + 128) & 15] = L_buf[lbase + 128 + tid];
        const float g_end = G_end_buf[(size_t) head * n_chunks + chk];
        __syncthreads();

        // Warps 0,1: W[16,128] @ S_h[128,32] -> sm_ws[16,32]
        // Warps 2,3: Q[16,128] @ S_h[128,32] -> sm_qs[16,32]
        {
            const __half* A_ptr = (wid < 2) ? &sm_W[0][0] : &sm_Q[0][0];
            float* C_ptr        = (wid < 2) ? &sm_ws[0][0] : &sm_qs[0][0];
            const int n_col     = (wid & 1) * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
#pragma unroll
            for (int k = 0; k < S; k += 16) {
                wmma::load_matrix_sync(fa, A_ptr + k, S);
                wmma::load_matrix_sync(fb, &sm_S_h[k][n_col], 32);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(C_ptr + n_col, fc, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // Compute delta = U - W@S (4 elements/thread)
        for (int idx = tid; idx < B * 32; idx += 128) {
            const int i = idx >> 5;
            const int c = idx & 31;
            const float dv = U_buf[base + i * S + c0 + c] - sm_ws[i][c];
            sm_delta_f[i][c] = dv;
            sm_delta_h[i][c] = __float2half(dv);
        }
        // Decay S_f32 in-place while delta is ready
        for (int idx = tid; idx < S * 32; idx += 128) {
            sm_S_f32[idx >> 5][idx & 31] *= g_end;
        }
        __syncthreads();

        // Compute o_raw = (Q@S + L @ delta) * rsqrt(128) (4 elements/thread)
        for (int idx = tid; idx < B * 32; idx += 128) {
            const int i = idx >> 5;
            const int c = idx & 31;
            float oi = sm_qs[i][c];
            for (int j = 0; j <= i; ++j) oi = fmaf(sm_L[i][j], sm_delta_f[j][c], oi);
            o_raw[(size_t) (chk * B + i) * zv + head * S + c0 + c] = oi * inv_sqrt_s;
        }

        // Update S_f32 += K_sc^T @ delta via WMMA (4 tiles/warp, 16 tiles total)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fkt;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fd0, fd1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
            wmma::load_matrix_sync(fd0, &sm_delta_h[0][0], 32);
            wmma::load_matrix_sync(fd1, &sm_delta_h[0][16], 32);
#pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                const int r0 = (wid * 2 + rt) * 16;
                wmma::load_matrix_sync(fkt, &sm_K[0][r0], S);
                wmma::load_matrix_sync(fs, &sm_S_f32[r0][0], 32, wmma::mem_row_major);
                wmma::mma_sync(fs, fkt, fd0, fs);
                wmma::store_matrix_sync(&sm_S_f32[r0][0], fs, 32, wmma::mem_row_major);

                wmma::load_matrix_sync(fs, &sm_S_f32[r0][16], 32, wmma::mem_row_major);
                wmma::mma_sync(fs, fkt, fd1, fs);
                wmma::store_matrix_sync(&sm_S_f32[r0][16], fs, 32, wmma::mem_row_major);
            }
        }
        __syncthreads();

        if (chk + 1 < n_chunks) {
            for (int idx = tid; idx < S * 32; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                sm_S_h[r][c] = __float2half(sm_S_f32[r][c]);
            }
            __syncthreads();
        }
    }

    // Store final BF16 state
    for (int idx = tid; idx < S * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        state[(size_t) r * row_stride + head * S + c0 + c] = f32_to_bf16_bits(sm_S_f32[r][c]);
    }
}

__global__ void __launch_bounds__(128) k_gdn_rmsnorm_gate(
    const float* __restrict__ o_raw,  // [T, h_v, 128]
    const float* __restrict__ z,      // [T, h_v, 128]
    const float* __restrict__ gamma,  // [128]
    float* __restrict__ y,            // [T, h_v, 128]
    int h_v, float eps) {
    __shared__ float wsum[4];
    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int col  = threadIdx.x;
    const size_t off = ((size_t) t * h_v + head) * 128 + col;
    const float oc = o_raw[off];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    y[off] = oc * scale * gamma[col] * d_silu(z[off]);
}

// ---- Attention Prep (FP16 KV cache: [HKV, ctx, HD]) ----

__global__ void k_attn_prep_f16(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                                float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot,
                                const int32_t* d_pos, int ctx, float base, float eps, bool write_kv) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.0f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else if (write_kv && pos < ctx) {
        const int kh = head - H;
        kc[((size_t) kh * ctx + pos) * HD + i] = __float2half(v);
        vc[((size_t) kh * ctx + pos) * HD + i] = __float2half(vx[((size_t) t * HKV + kh) * HD + i]);
    }
}

// ============================================================================
// 64-CTA parallel argmax + softmax max-prob (replaces 1-CTA 248K vocab scan!)
// Uses 64 SMs instead of 1 SM (~20x faster on PG500 / V100).
// ============================================================================
static constexpr int kArgmaxSplits = 64;

// Native Qwen3.8 MTP (blk.64) helpers: eh_proj RMSNorm+concat & split-K causal attention over the block's own KV cache
__global__ void k_mtp_eh_concat_rms(const float* emb, const float* hid,
                                    const float* enorm, const float* hnorm,
                                    float* out_cat, int N, float eps) {
    const int which = blockIdx.x; // 0 = emb, 1 = hid
    const int t = blockIdx.y;
    const float* src = (which == 0 ? emb : hid) + (size_t) t * N;
    const float* w   = (which == 0 ? enorm : hnorm);
    float* dst       = out_cat + (size_t) t * (2 * N) + (size_t) which * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = src[i];
        ss += v * v;
    }
    __shared__ float sh[32];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        dst[i] = src[i] * inv * w[i];
    }
}

__device__ __forceinline__ void mtp_write_kv_vec(
    float val, uint8_t* cache, int kh, int pos, int ctx, int HD, int fmt, int i) {
    const int warp = i >> 5;
    const int lane = i & 31;
    const size_t row_bytes = mtp_kv_row_bytes(fmt, HD);
    uint8_t* row = cache + ((size_t) kh * ctx + pos) * row_bytes;
    if (fmt == kMtpKvFp16) {
        reinterpret_cast<__half*>(row)[i] = __float2half(val);
    } else if (fmt == kMtpKvQ8_0) {
        float amx = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, o));
        const __half d_h = __float2half(amx / 127.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = __float2int_rn(val * inv_d);
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        uint8_t* dst = row + (size_t) warp * 34;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        dst[2 + lane] = (uint8_t) ((int8_t) q);
    } else {
        float mx = val;
        float amx = fabsf(val);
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
        int q = (int) floorf(val * inv_d + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t* dst = row + (size_t) warp * 18;
        if (lane == 0) {
            const uint16_t raw = __half_as_ushort(d_h);
            dst[0] = (uint8_t) (raw & 0xFFu);
            dst[1] = (uint8_t) (raw >> 8);
        }
        if (lane < 16) {
            dst[2 + lane] = (uint8_t) ((q & 0xF) | ((q_hi & 0xF) << 4));
        }
    }
}

__global__ void k_attn_prep_mtp_quant(
    const float* qg, const float* kx, const float* vx,
    const float* qw, const float* kw,
    float* q, float* gate, uint8_t* kc, uint8_t* vc,
    int H, int HKV, int HD, int n_rot,
    const int32_t* d_pos, int ctx, float base, float eps,
    bool write_kv, bool kv_only, int k_fmt, int v_fmt) {
    const int pos0 = *d_pos;
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    const bool isq = (!kv_only) && (head < H);
    const int kh = kv_only ? head : (head - H);
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + kh) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.0f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else if (write_kv && pos >= 0 && pos < ctx) {
        mtp_write_kv_vec(v, kc, kh, pos, ctx, HD, k_fmt, i);
        const float vv = vx[((size_t) t * HKV + kh) * HD + i];
        mtp_write_kv_vec(vv, vc, kh, pos, ctx, HD, v_fmt, i);
    }
}

template <int FMT>
__device__ __forceinline__ float load_mtp_block_elem(
    const uint8_t* __restrict__ base, int j, int HD, int warp, int lane, int i) {
    if constexpr (FMT == kMtpKvFp16) {
        const __half* row = reinterpret_cast<const __half*>(base) + (size_t) j * HD;
        return __half2float(__ldg(row + i));
    } else if constexpr (FMT == kMtpKvQ8_0) {
        const size_t row_bytes = (size_t) (HD / 32) * 34;
        const uint8_t* blk = base + (size_t) j * row_bytes + (size_t) warp * 34;
        float d = 0.0f;
        if (lane == 0) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(blk);
            d = __half2float(__ushort_as_half(raw));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        return (float) ((int8_t) blk[2 + lane]) * d;
    } else {
        const size_t row_bytes = (size_t) (HD / 32) * 18;
        const uint8_t* blk = base + (size_t) j * row_bytes + (size_t) warp * 18;
        float d = 0.0f;
        if (lane == 0) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(blk);
            d = __half2float(__ushort_as_half(raw));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        const uint8_t qb = blk[2 + (lane & 15)];
        const int q = (lane < 16) ? (int) (qb & 0xFu) : (int) (qb >> 4);
        return (float) (q - 8) * d;
    }
}

template <int K_FMT, int V_FMT, int G = 6>
__global__ void __launch_bounds__(256)
k_mtp_flash_decode_part(const float* __restrict__ q,
                        const uint8_t* __restrict__ kc,
                        const uint8_t* __restrict__ vc,
                        float* __restrict__ pacc,
                        float* __restrict__ pm,
                        float* __restrict__ pl,
                        const int32_t* __restrict__ d_pos,
                        int H, int HKV, int ctx, float scale) {
    constexpr int HD = 256;
    constexpr int kTile = 4;
    (void) H;
    (void) HKV;
    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;
    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;

    const int pos = *d_pos;
    const int j_max = (pos < ctx) ? pos : (ctx - 1);
    const int n_tot = j_max + 1;
    const int chunk = (n_tot + kMtpAttnSplits - 1) / kMtpAttnSplits;
    const int j_start = min(n_tot, sp * chunk);
    const int j_end = min(n_tot, j_start + chunk);

    float q_reg[G];
    float acc[G];
    float m[G];
    float l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        q_reg[g] = q[(size_t) h * HD + i];
        acc[g] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    const size_t k_row_bytes = mtp_kv_row_bytes(K_FMT, HD);
    const size_t v_row_bytes = mtp_kv_row_bytes(V_FMT, HD);
    const uint8_t* Kh = kc + (size_t) kvh * ctx * k_row_bytes;
    const uint8_t* Vh = vc + (size_t) kvh * ctx * v_row_bytes;

    __shared__ float sh_dot[2][kTile][G][8];
    int buf = 0;

    for (int j0 = j_start; j0 < j_end; j0 += kTile) {
        float vv[kTile] = {};
#pragma unroll
        for (int b = 0; b < kTile; ++b) {
            const int j = j0 + b;
            if (j < j_end) {
                const float kv = load_mtp_block_elem<K_FMT>(Kh, j, HD, warp, lane, i);
                vv[b] = load_mtp_block_elem<V_FMT>(Vh, j, HD, warp, lane, i);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float d = q_reg[g] * kv;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (lane == 0) sh_dot[buf][b][g][warp] = d;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < kTile; ++b) {
            const int j = j0 + b;
            if (j < j_end) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s += sh_dot[buf][b][g][w];
                    const float score = s * scale;
                    const float mn = fmaxf(m[g], score);
                    const float e1 = (m[g] == -INFINITY) ? 0.0f : expf(m[g] - mn);
                    const float e2 = expf(score - mn);
                    acc[g] = acc[g] * e1 + e2 * vv[b];
                    l[g] = l[g] * e1 + e2;
                    m[g] = mn;
                }
            }
        }
        buf ^= 1;
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        const int out_idx = h * kMtpAttnSplits + sp;
        pacc[(size_t) out_idx * HD + i] = acc[g];
        if (i == 0) {
            pm[out_idx] = m[g];
            pl[out_idx] = l[g];
        }
    }
}

__global__ void k_mtp_attn_merge_f16(const float* __restrict__ pacc,
                                           const float* __restrict__ pm,
                                           const float* __restrict__ pl,
                                           const float* __restrict__ gate,
                                           float* __restrict__ out,
                                           int n_splits) {
    constexpr int HD = 256;
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const size_t base = (size_t) row * n_splits;

    float m_all = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (pl[base + sp] > 0.0f) m_all = fmaxf(m_all, pm[base + sp]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float lsp = pl[base + sp];
        if (lsp > 0.0f) {
            const float w = expf(pm[base + sp] - m_all);
            l_all += lsp * w;
            acc += pacc[(base + sp) * HD + i] * w;
        }
    }
    const float o = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    const float g = d_sigm(gate[(size_t) row * HD + i]);
    out[(size_t) row * HD + i] = o * g;
}

inline void launch_mtp_flash_decode_part(
    const float* q, const uint8_t* kc, const uint8_t* vc,
    float* pacc, float* pm, float* pl,
    const int32_t* d_pos, int H, int HKV, int HD, int ctx,
    float scale, int k_fmt, int v_fmt, cudaStream_t st) {
    if (HD != 256 || H != HKV * 6) {
        std::fprintf(stderr, "strata: MTP Flash-Decode requires HD=256 and G=6 (got H=%d HKV=%d HD=%d)\n", H, HKV, HD);
        std::abort();
    }
    const dim3 grid(kMtpAttnSplits, HKV);
    const int fmt_pair = (k_fmt << 2) | v_fmt;
    switch (fmt_pair) {
        case (kMtpKvFp16 << 2) | kMtpKvFp16:
            k_mtp_flash_decode_part<kMtpKvFp16, kMtpKvFp16, 6><<<grid, kThreads, 0, st>>>(
                q, kc, vc, pacc, pm, pl, d_pos, H, HKV, ctx, scale);
            break;
        case (kMtpKvQ8_0 << 2) | kMtpKvQ8_0:
            k_mtp_flash_decode_part<kMtpKvQ8_0, kMtpKvQ8_0, 6><<<grid, kThreads, 0, st>>>(
                q, kc, vc, pacc, pm, pl, d_pos, H, HKV, ctx, scale);
            break;
        case (kMtpKvQ8_0 << 2) | kMtpKvQ4_0:
            k_mtp_flash_decode_part<kMtpKvQ8_0, kMtpKvQ4_0, 6><<<grid, kThreads, 0, st>>>(
                q, kc, vc, pacc, pm, pl, d_pos, H, HKV, ctx, scale);
            break;
        case (kMtpKvQ4_0 << 2) | kMtpKvQ4_0:
            k_mtp_flash_decode_part<kMtpKvQ4_0, kMtpKvQ4_0, 6><<<grid, kThreads, 0, st>>>(
                q, kc, vc, pacc, pm, pl, d_pos, H, HKV, ctx, scale);
            break;
        case (kMtpKvQ4_0 << 2) | kMtpKvQ8_0:
            k_mtp_flash_decode_part<kMtpKvQ4_0, kMtpKvQ8_0, 6><<<grid, kThreads, 0, st>>>(
                q, kc, vc, pacc, pm, pl, d_pos, H, HKV, ctx, scale);
            break;
        default:
            std::fprintf(stderr, "strata: unsupported MTP KV format pair k=%d v=%d\n", k_fmt, v_fmt);
            std::abort();
    }
}

__global__ void k_argmax_part(const float* __restrict__ logits,
                              float* __restrict__ pmax,
                              int32_t* __restrict__ pidx,
                              int vocab) {
    __shared__ float smax[8];
    __shared__ int sidx[8];
    const int row_i = blockIdx.y;
    const int sp = blockIdx.x;
    const int chunk = (vocab + kArgmaxSplits - 1) / kArgmaxSplits;
    const int i0 = sp * chunk;
    const int i1 = min(vocab, i0 + chunk);
    const float* row = logits + (size_t) row_i * vocab;

    float bm = -1e30f;
    int bi = 0;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = row[i];
        if (v > bm) { bm = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { smax[threadIdx.x >> 5] = bm; sidx[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fm = smax[0]; int fi = sidx[0];
        for (int w = 1; w < 8; ++w) {
            if (smax[w] > fm || (smax[w] == fm && sidx[w] < fi)) { fm = smax[w]; fi = sidx[w]; }
        }
        pmax[row_i * kArgmaxSplits + sp] = fm;
        pidx[row_i * kArgmaxSplits + sp] = fi;
    }
}

__global__ void k_argmax_merge(const float* __restrict__ pmax,
                               const int32_t* __restrict__ pidx,
                               int32_t* __restrict__ out_id,
                               float* __restrict__ out_max) {
    const int row_i = blockIdx.x;
    const int tid = threadIdx.x;
    float bm = (tid < kArgmaxSplits) ? pmax[row_i * kArgmaxSplits + tid] : -1e30f;
    int bi   = (tid < kArgmaxSplits) ? pidx[row_i * kArgmaxSplits + tid] : 0;
    // 64 threads -> 2 warps
    __shared__ float smax[2];
    __shared__ int sidx[2];
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
    }
    if ((tid & 31) == 0 && (tid >> 5) < 2) { smax[tid >> 5] = bm; sidx[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fm = smax[0]; int fi = sidx[0];
        if (smax[1] > fm || (smax[1] == fm && sidx[1] < fi)) { fm = smax[1]; fi = sidx[1]; }
        out_id[row_i] = fi;
        if (out_max) out_max[row_i] = fm;
    }
}

__global__ void k_softmax_sum_part(const float* __restrict__ logits,
                                   const float* __restrict__ max_val,
                                   float* __restrict__ psum,
                                   int vocab) {
    __shared__ float sh[8];
    const int sp = blockIdx.x;
    const int chunk = (vocab + kArgmaxSplits - 1) / kArgmaxSplits;
    const int i0 = sp * chunk;
    const int i1 = min(vocab, i0 + chunk);
    const float mv = max_val[0];
    float ls = 0.0f;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        ls += __expf(logits[i] - mv);
    }
    const float tot = block_sum(ls, sh);
    if (threadIdx.x == 0) psum[sp] = tot;
}

__global__ void k_softmax_prob_merge(const float* __restrict__ psum, float* __restrict__ out_prob) {
    const int tid = threadIdx.x;
    float v = (tid < kArgmaxSplits) ? psum[tid] : 0.0f;
    __shared__ float sh[2];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0 && (tid >> 5) < 2) sh[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        const float tot = sh[0] + sh[1];
        out_prob[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

// Top-2 argmax & softmax probabilities for FoRE MTP 1-step fork candidates (A1, B1)
__device__ __forceinline__ void top2_push(float& m1, int& i1, float& m2, int& i2, float v, int idx) {
    if (idx < 0) return;
    if (i1 < 0 || v > m1 || (v == m1 && idx < i1)) {
        if (idx != i1) { m2 = m1; i2 = i1; }
        m1 = v;
        i1 = idx;
    } else if (idx != i1 && (i2 < 0 || v > m2 || (v == m2 && idx < i2))) {
        m2 = v;
        i2 = idx;
    }
}

__global__ void k_argmax_top2_part(const float* __restrict__ logits,
                                   float* __restrict__ pmax1, int32_t* __restrict__ pidx1,
                                   float* __restrict__ pmax2, int32_t* __restrict__ pidx2,
                                   int vocab) {
    __shared__ float sm1[8], sm2[8];
    __shared__ int si1[8], si2[8];
    const int sp = blockIdx.x;
    const int chunk = (vocab + kArgmaxSplits - 1) / kArgmaxSplits;
    const int i0 = sp * chunk;
    const int i1_lim = min(vocab, i0 + chunk);

    float m1 = -1e30f, m2 = -1e30f;
    int i1 = -1, i2 = -1;
    for (int i = i0 + threadIdx.x; i < i1_lim; i += blockDim.x) {
        top2_push(m1, i1, m2, i2, logits[i], i);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om1 = __shfl_xor_sync(0xffffffffu, m1, o);
        const int   oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, m2, o);
        const int   oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        top2_push(m1, i1, m2, i2, om1, oi1);
        top2_push(m1, i1, m2, i2, om2, oi2);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sm1[warp] = m1; si1[warp] = i1;
        sm2[warp] = m2; si2[warp] = i2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fm1 = -1e30f, fm2 = -1e30f;
        int fi1 = -1, fi2 = -1;
        for (int w = 0; w < 8; ++w) {
            top2_push(fm1, fi1, fm2, fi2, sm1[w], si1[w]);
            top2_push(fm1, fi1, fm2, fi2, sm2[w], si2[w]);
        }
        pmax1[sp] = fm1; pidx1[sp] = fi1;
        pmax2[sp] = fm2; pidx2[sp] = fi2;
    }
}

__global__ void k_argmax_top2_merge(const float* __restrict__ pmax1, const int32_t* __restrict__ pidx1,
                                    const float* __restrict__ pmax2, const int32_t* __restrict__ pidx2,
                                    int32_t* __restrict__ out_id1, float* __restrict__ out_max1,
                                    int32_t* __restrict__ out_id2, float* __restrict__ out_max2) {
    __shared__ float sm1[2], sm2[2];
    __shared__ int32_t si1[2], si2[2];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float m1 = (tid < kArgmaxSplits) ? pmax1[tid] : -1e30f;
    int   i1 = (tid < kArgmaxSplits) ? pidx1[tid] : -1;
    float m2 = (tid < kArgmaxSplits) ? pmax2[tid] : -1e30f;
    int   i2 = (tid < kArgmaxSplits) ? pidx2[tid] : -1;
    for (int o = 16; o > 0; o >>= 1) {
        const float om1 = __shfl_xor_sync(0xffffffffu, m1, o);
        const int   oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, m2, o);
        const int   oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        top2_push(m1, i1, m2, i2, om1, oi1);
        top2_push(m1, i1, m2, i2, om2, oi2);
    }
    if (lane == 0 && warp < 2) {
        sm1[warp] = m1; si1[warp] = i1;
        sm2[warp] = m2; si2[warp] = i2;
    }
    __syncthreads();
    if (tid == 0) {
        float fm1 = sm1[0], fm2 = sm2[0];
        int   fi1 = si1[0], fi2 = si2[0];
        top2_push(fm1, fi1, fm2, fi2, sm1[1], si1[1]);
        top2_push(fm1, fi1, fm2, fi2, sm2[1], si2[1]);
        out_id1[0] = fi1;
        out_max1[0] = fm1;
        out_id2[0] = fi2;
        out_max2[0] = fm2;
    }
}

__global__ void k_softmax_top2_prob_merge(const float* __restrict__ psum,
                                          const float* __restrict__ max1,
                                          const float* __restrict__ max2,
                                          float* __restrict__ out_p1,
                                          float* __restrict__ out_p2) {
    const int tid = threadIdx.x;
    float v = (tid < kArgmaxSplits) ? psum[tid] : 0.0f;
    __shared__ float sh[2];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0 && (tid >> 5) < 2) sh[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        const float tot = sh[0] + sh[1];
        const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        out_p1[0] = inv;
        out_p2[0] = inv * __expf(max2[0] - max1[0]);
    }
}

__global__ void k_gather_embd_q8_0(const uint8_t* __restrict__ table_q8, int row_idx,
                                   float* __restrict__ dst, int n_embd) {
    const int b = blockIdx.x;
    const int i = threadIdx.x; // 0..31
    const int nb = n_embd >> 5;
    if (b >= nb) return;
    const uint8_t* blk = table_q8 + ((size_t) row_idx * (size_t) nb + (size_t) b) * 34;
    const uint16_t d16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(d16));
    const int8_t q = (int8_t) blk[2 + i];
    dst[(b << 5) + i] = d * (float) q;
}

// ---- Row-wise full-vocab log-softmax and double-precision KL evaluation ----

__device__ __forceinline__ void d_block_argmax(float v, int idx, float* sm, int* si, float& out_max, int& out_idx) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { sm[warp] = v; si[warp] = idx; }
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    float wv = (threadIdx.x < nwarps) ? sm[threadIdx.x] : -1e38f;
    int wi = (threadIdx.x < nwarps) ? si[threadIdx.x] : 0x7fffffff;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sm[0] = wv; si[0] = wi; }
    }
    __syncthreads();
    out_max = sm[0];
    out_idx = si[0];
    __syncthreads();
}

__device__ __forceinline__ double d_block_sum_f64(double v, double* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const double res = sh[0];
    __syncthreads();
    return res;
}

__global__ void k_log_softmax_f32(const float* __restrict__ logits, float* __restrict__ logp,
                                  int32_t* __restrict__ top1_out, int V) {
    __shared__ float sm[32];
    __shared__ int si[32];
    __shared__ double sd[kThreads];
    const int row = blockIdx.x;
    const size_t base = (size_t) row * (size_t) V;

    float mt = -1e38f;
    int it = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = logits[base + (size_t) i];
        if (v > mt) { mt = v; it = i; }
    }
    float rmax = 0.0f;
    int rtop = 0;
    d_block_argmax(mt, it, sm, si, rmax, rtop);
    if (threadIdx.x == 0 && top1_out) top1_out[row] = (int32_t) rtop;

    double sexp = 0.0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        sexp += exp((double) logits[base + (size_t) i] - (double) rmax);
    }
    const double tot = d_block_sum_f64(sexp, sd);
    const float lse = (float) ((double) rmax + log(tot > 0.0 ? tot : 1e-30));

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        logp[base + (size_t) i] = logits[base + (size_t) i] - lse;
    }
}

__global__ void k_eval_kl_f32(const float* __restrict__ lp_t, const float* __restrict__ lp_s,
                              const int32_t* __restrict__ targets, int V, int special_id,
                              float* __restrict__ out_metrics) {
    __shared__ float sm[32];
    __shared__ int si[32];
    __shared__ double sd[kThreads];
    const int row = blockIdx.x;
    const size_t base = (size_t) row * (size_t) V;

    double fkl = 0.0;
    double rkl = 0.0;
    float mt = -1e38f, ms = -1e38f;
    int it = 0x7fffffff, is = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float lt = lp_t[base + (size_t) i];
        const float ls = lp_s[base + (size_t) i];
        if (lt > mt) { mt = lt; it = i; }
        if (ls > ms) { ms = ls; is = i; }
        const double dlt = (double) lt;
        const double dls = (double) ls;
        const double pt = exp(dlt);
        const double ps = exp(dls);
        if (pt > 0.0) fkl += pt * (dlt - dls);
        if (ps > 0.0) rkl += ps * (dls - dlt);
    }
    const double fkl_sum = d_block_sum_f64(fkl, sd);
    const double rkl_sum = d_block_sum_f64(rkl, sd);
    float max_t = 0.0f, max_s = 0.0f;
    int top_t = 0, top_s = 0;
    d_block_argmax(mt, it, sm, si, max_t, top_t);
    d_block_argmax(ms, is, sm, si, max_s, top_s);
    (void) max_t;
    (void) max_s;

    if (threadIdx.x == 0) {
        const int tgt = (int) targets[row];
        float* m = out_metrics + (size_t) row * 8;
        m[0] = (float) fkl_sum;
        m[1] = (float) rkl_sum;
        m[2] = (top_t == top_s) ? 1.0f : 0.0f;
        m[3] = (tgt >= 0 && tgt < V) ? -lp_s[base + (size_t) tgt] : 0.0f;
        m[4] = (tgt >= 0 && tgt < V) ? -lp_t[base + (size_t) tgt] : 0.0f;
        m[5] = (special_id >= 0 && special_id < V) ? lp_s[base + (size_t) special_id] : 0.0f;
        m[6] = (special_id >= 0 && special_id < V) ? lp_t[base + (size_t) special_id] : 0.0f;
        m[7] = (top_s == tgt) ? 1.0f : 0.0f;
    }
}

}  // namespace strata::qwen35_common
